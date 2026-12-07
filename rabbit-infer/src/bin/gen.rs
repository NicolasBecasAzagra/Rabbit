// SPDX-License-Identifier: GPL-2.0-only
//! Synthetic model generator for developing the runtime.
//!
//! The real weights are not available while the runtime is written, so this
//! development tool writes a `safetensors` file with the same tensor names and
//! shapes a Llama-style decoder uses, a `config.json` with the parameters the
//! shapes cannot carry, and a byte level `vocab.json`. The values come from a
//! fixed seed, so every run writes byte-for-byte identical files and the
//! generated token ids can be asserted as a golden value.
//!
//! The weights come from [`rabbit_infer::synthetic`], which also writes the same
//! weights as a GGUF file of the `llama` architecture: `--gguf` adds
//! `model.gguf`, with the rows of the query and key projections permuted as the
//! `llama.cpp` converter does, and `--gguf-unpermuted` adds
//! `model-nopermute.gguf`, the same file without the permutation, which a
//! reader that rotates adjacent pairs must get wrong. `--gguf-q8` writes the
//! same model with the matrices in `Q8_0`: `model-q8.gguf` and
//! `model-q8-nopermute.gguf`, whose blocks are those of the quantizer of the
//! runtime applied to the rows of the file (after the permutation, as the
//! converter and `llama-quantize` write them), and `model-q8-twin.safetensors`,
//! the same quantized bytes in the `rabbit-q8b32` format with the rows of the
//! query and key projections back in the order of the checkpoint (see
//! [`rabbit_infer::synthetic::safetensors_q8_bytes`]). The widths of the model
//! must be multiples of the 32 weights of a block. The files the generator wrote
//! before these flags existed are unchanged, byte for byte.
//!
//! `--qwen3` writes the Qwen3 layout instead, one value at a time, so the model
//! can be larger than the memory of the host: `model.safetensors`, `config.json`
//! and `generation_config.json`. The tokenizer files are those of the real
//! checkpoint and are not written here.
//!
//! This binary is not part of the runtime: it is built on the host by
//! `make infer-model` and its output is packed into the test initramfs.

#![deny(unsafe_op_in_unsafe_fn)]

use std::fs;
use std::path::PathBuf;

use rabbit_infer::quant;
use rabbit_infer::synthetic::{
    self, gguf_builder, safetensors_bytes, safetensors_q8_bytes, Permutation, Spec, Storage, Tensor,
};
use rabbit_infer::vocab::token_for_byte;

/// Arguments with the dimensions the model is built from.
struct Args {
    spec: Spec,
    interleaved: bool,
    gguf: bool,
    gguf_unpermuted: bool,
    gguf_q8: bool,
    qwen3: bool,
    out: PathBuf,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            spec: Spec::default(),
            interleaved: false,
            gguf: false,
            gguf_unpermuted: false,
            gguf_q8: false,
            qwen3: false,
            out: PathBuf::from("rabbit-infer-model"),
        }
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("rabbit-infer-gen: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    args.spec.validate().map_err(|error| error.to_string())?;
    let spec = args.spec;

    fs::create_dir_all(&args.out).map_err(|error| format!("cannot create output: {error}"))?;

    if args.qwen3 {
        return write_qwen3(&args);
    }

    let tensors = synthetic::weights(&spec);

    fs::write(
        args.out.join("model.safetensors"),
        safetensors_bytes(&tensors),
    )
    .map_err(|error| format!("cannot write model: {error}"))?;
    write_vocab(&args.out.join("vocab.json"), spec.vocab)?;
    write_config(&args.out.join("config.json"), &args)?;
    if args.gguf {
        write_gguf(
            &args.out.join("model.gguf"),
            &spec,
            &tensors,
            Permutation::Converter,
            Storage::F32,
        )?;
    }
    if args.gguf_unpermuted {
        write_gguf(
            &args.out.join("model-nopermute.gguf"),
            &spec,
            &tensors,
            Permutation::None,
            Storage::F32,
        )?;
    }
    if args.gguf_q8 {
        if !spec.hidden.is_multiple_of(quant::BLOCK) || !spec.ffn.is_multiple_of(quant::BLOCK) {
            return Err(format!(
                "--gguf-q8 needs a hidden size and an ffn size that are multiples of {}",
                quant::BLOCK
            ));
        }
        write_gguf(
            &args.out.join("model-q8.gguf"),
            &spec,
            &tensors,
            Permutation::Converter,
            Storage::Q8_0,
        )?;
        write_gguf(
            &args.out.join("model-q8-nopermute.gguf"),
            &spec,
            &tensors,
            Permutation::None,
            Storage::Q8_0,
        )?;
        fs::write(
            args.out.join("model-q8-twin.safetensors"),
            safetensors_q8_bytes(&spec, &tensors),
        )
        .map_err(|error| format!("cannot write the quantized twin: {error}"))?;
    }

    let params: usize = tensors
        .iter()
        .map(|tensor| tensor.shape.iter().product::<usize>())
        .sum();
    println!(
        "rabbit-infer-gen: wrote {} tensors, {} parameters, dims hidden={} layers={} q_heads={} kv_heads={} head_dim={} ffn={} vocab={}",
        tensors.len(),
        params,
        spec.hidden,
        spec.layers,
        spec.heads,
        spec.kv_heads,
        spec.head_dim(),
        spec.ffn,
        spec.vocab
    );
    Ok(())
}

/// Write the Qwen3 shaped checkpoint and its two configs.
fn write_qwen3(args: &Args) -> Result<(), String> {
    let spec = args.spec;
    if args.gguf || args.gguf_unpermuted || args.gguf_q8 || args.interleaved {
        return Err("--qwen3 takes no GGUF or RoPE flag".to_string());
    }
    if spec.vocab <= synthetic::QWEN3_EOS[0] as usize {
        return Err(format!(
            "--qwen3 needs --vocab above {}",
            synthetic::QWEN3_EOS[0]
        ));
    }
    let failed = |error: std::io::Error| format!("cannot write the Qwen3 model: {error}");
    let file = fs::File::create(args.out.join("model.safetensors")).map_err(failed)?;
    let mut file = std::io::BufWriter::new(file);
    synthetic::write_qwen3(&spec, &mut file).map_err(failed)?;
    std::io::Write::flush(&mut file).map_err(failed)?;
    fs::write(
        args.out.join("config.json"),
        synthetic::qwen3_config_json(&spec),
    )
    .map_err(failed)?;
    let [eos, end_of_text] = synthetic::QWEN3_EOS;
    fs::write(
        args.out.join("generation_config.json"),
        format!("{{\"eos_token_id\":[{eos},{end_of_text}]}}"),
    )
    .map_err(failed)?;
    println!(
        "rabbit-infer-gen: wrote a qwen3 model, hidden={} layers={} q_heads={} kv_heads={} head_dim={} ffn={} vocab={}",
        spec.hidden,
        spec.layers,
        spec.heads,
        spec.kv_heads,
        spec.head_dim(),
        spec.ffn,
        spec.vocab
    );
    Ok(())
}

/// Write the GGUF twin of the checkpoint, with the matrices stored as `storage`.
fn write_gguf(
    path: &PathBuf,
    spec: &Spec,
    tensors: &[Tensor],
    permutation: Permutation,
    storage: Storage,
) -> Result<(), String> {
    let bytes = gguf_builder(spec, tensors, permutation, storage).to_bytes();
    fs::write(path, bytes).map_err(|error| format!("cannot write gguf: {error}"))
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut iterator = std::env::args().skip(1);
    while let Some(argument) = iterator.next() {
        match argument.as_str() {
            "--hidden" => args.spec.hidden = parse_usize(iterator.next(), "--hidden")?,
            "--layers" => args.spec.layers = parse_usize(iterator.next(), "--layers")?,
            "--heads" => args.spec.heads = parse_usize(iterator.next(), "--heads")?,
            "--kv-heads" => args.spec.kv_heads = parse_usize(iterator.next(), "--kv-heads")?,
            "--ffn" => args.spec.ffn = parse_usize(iterator.next(), "--ffn")?,
            "--vocab" => args.spec.vocab = parse_usize(iterator.next(), "--vocab")?,
            "--eps" => args.spec.eps = parse_f32(iterator.next(), "--eps")?,
            "--theta" => args.spec.theta = parse_f32(iterator.next(), "--theta")?,
            "--interleaved" => args.interleaved = true,
            "--gguf" => args.gguf = true,
            "--gguf-unpermuted" => args.gguf_unpermuted = true,
            "--gguf-q8" => args.gguf_q8 = true,
            "--qwen3" => args.qwen3 = true,
            "--out" => {
                args.out = PathBuf::from(
                    iterator
                        .next()
                        .ok_or_else(|| "--out needs a directory".to_string())?,
                )
            }
            "--help" | "-h" => {
                println!(
                    "usage: rabbit-infer-gen [--hidden N] [--layers N] [--heads N] \
                     [--kv-heads N] [--ffn N] [--vocab N] [--eps F] [--theta F] \
                     [--interleaved] [--gguf] [--gguf-unpermuted] [--gguf-q8] [--qwen3] [--out DIR]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(args)
}

fn parse_usize(value: Option<String>, name: &str) -> Result<usize, String> {
    value
        .ok_or_else(|| format!("{name} needs a value"))?
        .parse::<usize>()
        .map_err(|_| format!("{name} needs a non-negative integer"))
}

fn parse_f32(value: Option<String>, name: &str) -> Result<f32, String> {
    value
        .ok_or_else(|| format!("{name} needs a value"))?
        .parse::<f32>()
        .map_err(|_| format!("{name} needs a number"))
}

/// Write the byte level vocabulary.
fn write_vocab(path: &PathBuf, vocab_size: usize) -> Result<(), String> {
    let mut json = String::from("{");
    for id in 0..vocab_size {
        if id != 0 {
            json.push(',');
        }
        let token = if id < 256 {
            token_for_byte(id as u8)
        } else {
            format!("<extra{id}>")
        };
        json.push('"');
        push_escaped(&mut json, &token);
        json.push_str("\":");
        json.push_str(&id.to_string());
    }
    json.push('}');
    fs::write(path, json).map_err(|error| format!("cannot write vocabulary: {error}"))
}

/// Write the parameters the tensor shapes cannot carry.
fn write_config(path: &PathBuf, args: &Args) -> Result<(), String> {
    fs::write(path, synthetic::config_json(&args.spec, args.interleaved))
        .map_err(|error| format!("cannot write config: {error}"))
}

/// Escape the characters JSON strings cannot carry raw.
fn push_escaped(out: &mut String, text: &str) {
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            character if (character as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", character as u32));
            }
            character => out.push(character),
        }
    }
}
