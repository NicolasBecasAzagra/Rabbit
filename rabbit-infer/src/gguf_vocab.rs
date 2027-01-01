// SPDX-License-Identifier: GPL-2.0-only
//! The tokenizer a GGUF file carries, so that one file is a whole model.
//!
//! Only byte level BPE is read. Every detail was checked against
//! `ggml-org/llama.cpp` at commit `08b5e67`:
//!
//! * the keys, `gguf-py/gguf/constants.py` (`Keys.Tokenizer`): `tokenizer.ggml.`
//!   `model`, `pre`, `tokens`, `merges` (`first second`, in rank order),
//!   `token_type`, `eos_token_id`, `eot_token_id`, `add_bos_token`,
//!   `add_eos_token`, and `tokenizer.chat_template`;
//! * the token types, `TokenType` of the same file: 3 is `CONTROL` and 4
//!   `USER_DEFINED`, the tokens a text is split on;
//! * the values of `model` and `pre`, `llama_vocab::impl::load` of
//!   `src/llama-vocab.cpp`: `gpt2` is byte level BPE, `qwen2` selects the
//!   Qwen2 pattern, `smollm` splits every digit and then as GPT-2, and `gpt-2`
//!   is the GPT-2 pattern alone;
//! * the end of turn tokens, which the same function finds by their text
//!   because files do not always name them: a chat model may give another id as
//!   `eos_token_id` than the `<|im_end|>` that ends its turns;
//! * `llama-bpe` is Llama 3, whose expression and `ignore_merges` the same
//!   function sets;
//! * the chat templates, `llm_chat_detect_template` of `src/llama-chat.cpp`.
//!
//! Another pre-tokenizer is refused and not approximated: the model would read
//! other tokens than the ones it was trained on.

use crate::bpe::PreTokenizer;
use crate::chat::ChatFormat;
use crate::error::{Error, Result};
use crate::gguf::{Gguf, GgufError, Value, ValueType};
use crate::mapping::Mapping;
use crate::spm::Table;
use crate::vocab::Vocab;

/// The `token_type` values a text is split on.
const NORMAL: i32 = 1;
const UNKNOWN: i32 = 2;
const BYTE: i32 = 6;
const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;

/// The end of turn tokens `llama.cpp` finds by their text, those of the
/// vocabularies this runtime can meet.
const STOP_TEXTS: [&str; 7] = [
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<|end|>",
    "<|end_of_text|>",
    "<end_of_turn>",
];

/// The most bytes of a file read to find the end of its metadata.
const MAX_HEADER: usize = 64 << 20;

/// What the metadata of a file says of its tokenizer.
pub struct GgufTokenizer {
    /// The tokens, with those the encoder splits a text on.
    pub vocab: Vocab,
    /// The merges, as a `merges.txt`.
    pub merges: Vec<u8>,
    /// The pattern that splits a text before the merges run.
    pub pre_tokenizer: PreTokenizer,
    /// The ids that end an answer.
    pub stop: Vec<u32>,
    /// The chat template, when the file has one.
    pub chat_template: Option<String>,
    /// The scores of a SentencePiece file, which has no merges and no
    /// pre-tokenizer.
    pub spm: Option<Table>,
}

/// Read the tokenizer out of a parsed file.
pub fn tokenizer(gguf: &Gguf<'_>) -> Result<GgufTokenizer> {
    let text = |key: &str| {
        gguf.get_str(key)
            .map_err(|error| Error::new(format!("gguf: tokenizer: {error}")))
    };
    match text("tokenizer.ggml.model")? {
        "gpt2" => {}
        "llama" => return spm_tokenizer(gguf),
        model => {
            return Err(Error::new(format!(
                "gguf: tokenizer `{model}` is not supported, only byte level BPE (`gpt2`) \
                 and SentencePiece (`llama`)"
            )))
        }
    }
    let pre_tokenizer = match text("tokenizer.ggml.pre")? {
        "gpt-2" => PreTokenizer::Gpt2,
        "qwen2" => PreTokenizer::Qwen2,
        "smollm" => PreTokenizer::Smollm,
        "llama-bpe" => PreTokenizer::Llama3,
        other => {
            return Err(Error::new(format!(
                "gguf: pre-tokenizer `{other}` is not supported (gpt-2, qwen2, smollm or llama-bpe)"
            )))
        }
    };
    // Only a Llama 3 prompt starts with the beginning of text token: the others
    // start at their first marker, without either.
    for (key, written) in [
        (
            "tokenizer.ggml.add_bos_token",
            pre_tokenizer == PreTokenizer::Llama3,
        ),
        ("tokenizer.ggml.add_eos_token", false),
    ] {
        if !written && gguf.get(key) == Some(&Value::Bool(true)) {
            return Err(Error::new(format!("gguf: `{key}` is not supported")));
        }
    }

    let strings = |key: &str| {
        gguf.get(key)
            .and_then(Value::strings)
            .ok_or_else(|| Error::new(format!("gguf: tokenizer: `{key}` is not a list of strings")))
    };
    let types = match gguf.get("tokenizer.ggml.token_type") {
        Some(Value::Array {
            element: ValueType::I32,
            bytes,
            ..
        }) => bytes,
        _ => {
            return Err(Error::new(
                "gguf: tokenizer: `tokenizer.ggml.token_type` is not a list of i32",
            ))
        }
    };
    let added = types
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .filter(|(_, four)| {
            let kind = i32::from_le_bytes(**four);
            kind == CONTROL || kind == USER_DEFINED
        })
        .map(|(id, _)| id as u32)
        .collect();
    let vocab = Vocab::from_tokens(strings("tokenizer.ggml.tokens")?, added)?;
    if vocab.token_count() != types.len() / 4 {
        return Err(Error::new(
            "gguf: tokenizer: as many token types as tokens are needed",
        ));
    }

    // The header line keeps a first merge that starts with `#` from being read
    // as one.
    let mut merges = b"#version: 0.2\n".to_vec();
    for pair in strings("tokenizer.ggml.merges")? {
        if pair.contains(['\n', '\r']) {
            return Err(Error::new("gguf: tokenizer: a merge holds a new line"));
        }
        merges.extend_from_slice(pair.as_bytes());
        merges.push(b'\n');
    }

    let stop = stop_ids(gguf, &vocab);

    Ok(GgufTokenizer {
        vocab,
        merges,
        pre_tokenizer,
        stop,
        chat_template: gguf
            .get_str("tokenizer.chat_template")
            .ok()
            .map(str::to_string),
        spm: None,
    })
}

/// The tokenizer of a SentencePiece file.
fn spm_tokenizer(gguf: &Gguf<'_>) -> Result<GgufTokenizer> {
    // The prompts here write the first token themselves, and what changes a
    // text otherwise was not compared.
    for key in [
        "tokenizer.ggml.add_eos_token",
        "tokenizer.ggml.remove_extra_whitespaces",
    ] {
        if gguf.get(key) == Some(&Value::Bool(true)) {
            return Err(Error::new(format!("gguf: `{key}` is not supported")));
        }
    }
    let words = |key: &str, element: ValueType| match gguf.get(key) {
        Some(Value::Array {
            element: found,
            bytes,
            ..
        }) if *found == element => Ok(bytes.as_chunks::<4>().0),
        _ => Err(Error::new(format!(
            "gguf: tokenizer: `{key}` is not a list of {element:?}"
        ))),
    };
    let types = words("tokenizer.ggml.token_type", ValueType::I32)?;
    let scores: Vec<f32> = words("tokenizer.ggml.scores", ValueType::F32)?
        .iter()
        .map(|four| f32::from_le_bytes(*four))
        .collect();
    let mut normal = Vec::with_capacity(types.len());
    for four in types {
        match i32::from_le_bytes(*four) {
            NORMAL | BYTE => normal.push(true),
            UNKNOWN | CONTROL => normal.push(false),
            // A user defined token is split out of any text, which is not done
            // here.
            other => {
                return Err(Error::new(format!(
                    "gguf: tokenizer: token type {other} is not supported"
                )))
            }
        }
    }
    let strings = gguf
        .get("tokenizer.ggml.tokens")
        .and_then(Value::strings)
        .ok_or_else(|| {
            Error::new("gguf: tokenizer: `tokenizer.ggml.tokens` is not a list of strings")
        })?;
    let vocab = Vocab::from_spm(strings, &normal)?;
    let add_space_prefix = gguf.get("tokenizer.ggml.add_space_prefix") != Some(&Value::Bool(false));
    let mut stop = stop_ids(gguf, &vocab);
    // Without the key `llama.cpp` takes the id of `</s>` of SentencePiece, which
    // is no text of [`STOP_TEXTS`] since a byte level vocabulary may use it.
    if gguf.get("tokenizer.ggml.eos_token_id").is_none() {
        stop.extend(vocab.find_token("</s>").filter(|id| !stop.contains(id)));
    }
    Ok(GgufTokenizer {
        vocab,
        merges: Vec::new(),
        pre_tokenizer: PreTokenizer::default(),
        stop,
        chat_template: gguf
            .get_str("tokenizer.chat_template")
            .ok()
            .map(str::to_string),
        spm: Some(Table {
            scores,
            normal,
            add_space_prefix,
        }),
    })
}

/// The ids that end an answer.
fn stop_ids(gguf: &Gguf<'_>, vocab: &Vocab) -> Vec<u32> {
    let mut stop: Vec<u32> = STOP_TEXTS
        .iter()
        .filter_map(|token| vocab.find_token(token))
        .collect();
    for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
        if let Ok(id) = gguf.get_u32(key) {
            if (id as usize) < vocab.token_count() && !stop.contains(&id) {
                stop.push(id);
            }
        }
    }
    stop
}

/// Why the prompts of [`crate::chat`] are not those of a chat template; `None`
/// when they are. A file without a template is refused: a base model has the
/// markers in its vocabulary and was never trained on them. The Llama 3 format
/// goes with the `llama-bpe` pre-tokenizer and with no other, which is all that
/// was compared with `llama.cpp`.
pub fn refuse_template(
    template: Option<&str>,
    pre_tokenizer: Option<PreTokenizer>,
) -> Option<&'static str> {
    let Some(template) = template else {
        return Some("gguf: no chat template, a base model cannot be asked questions");
    };
    let Some(format) = ChatFormat::detect(template) else {
        return Some("gguf: the chat template is none of ChatML, Llama 3 and Mistral 1 or 3");
    };
    let fits = match format {
        ChatFormat::ChatMl | ChatFormat::Qwen3 => {
            pre_tokenizer.is_some_and(|pre| pre != PreTokenizer::Llama3)
        }
        ChatFormat::Llama3 => pre_tokenizer == Some(PreTokenizer::Llama3),
        ChatFormat::MistralV1 | ChatFormat::MistralV3 => pre_tokenizer.is_none(),
    };
    (!fits).then_some("gguf: the chat template and the tokenizer are of different families")
}

/// What a prompt encoder needs besides the vocabulary.
pub struct Splitter {
    /// `merges.txt`, or the merges of the tokenizer of a GGUF file.
    pub merges: Vec<u8>,
    /// The pre-tokenizer and the chat template of the tokenizer of a GGUF file,
    /// when the merges are its.
    pub gguf: Option<(PreTokenizer, Option<String>)>,
    /// Set for a SentencePiece tokenizer, which has no merges.
    pub spm: Option<Table>,
}

/// The tokenizer of a run that takes it from its GGUF file. `gguf` is that file
/// when it is the model, and `side_file` says that there is a `vocab.json` or a
/// `merges.txt`, which come first.
pub fn for_run(gguf: Option<&Mapping>, side_file: bool) -> Result<Option<GgufTokenizer>> {
    gguf.filter(|_| !side_file).map(of_file).transpose()
}

/// Read the tokenizer of a mapped file. The header is read where it is, and the
/// file is copied only when the header ends in its final partial page.
fn of_file(mapping: &Mapping) -> Result<GgufTokenizer> {
    let file_len = mapping.file_len();
    let copy;
    let parsed = match Gguf::parse_head(mapping.prefix(), file_len) {
        Err(GgufError::Truncated) if mapping.mapped_len() < file_len && file_len <= MAX_HEADER => {
            copy = mapping.read_bytes(0, file_len)?;
            Gguf::parse_head(&copy, file_len)
        }
        other => other,
    };
    tokenizer(&parsed.map_err(|error| Error::new(format!("gguf: {error}")))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpe::Bpe;
    use crate::vocab::byte_to_character;

    fn string(out: &mut Vec<u8>, text: &str) {
        out.extend_from_slice(&(text.len() as u64).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
    }

    fn strings<S: AsRef<str>>(items: &[S]) -> Vec<u8> {
        let mut value = 8u32.to_le_bytes().to_vec();
        value.extend_from_slice(&(items.len() as u64).to_le_bytes());
        items
            .iter()
            .for_each(|item| string(&mut value, item.as_ref()));
        value
    }

    fn text(value: &str) -> Vec<u8> {
        let mut out = Vec::new();
        string(&mut out, value);
        out
    }

    /// A file of metadata alone: every byte, `ab`, the two ChatML markers and
    /// `1 2` as a merge no digit split lets happen.
    fn file(change: &[(&str, u32, Vec<u8>)]) -> Vec<u8> {
        let mut tokens: Vec<String> = (0..=255u8)
            .map(|byte| byte_to_character(byte).to_string())
            .collect();
        tokens.extend(["ab", "12", "<|im_start|>", "<|im_end|>"].map(String::from));
        let mut types = 5u32.to_le_bytes().to_vec();
        types.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for id in 0..tokens.len() {
            let kind: i32 = if id < 258 { 1 } else { CONTROL };
            types.extend_from_slice(&kind.to_le_bytes());
        }
        let mut pairs = vec![
            ("tokenizer.ggml.model", 8, text("gpt2")),
            ("tokenizer.ggml.pre", 8, text("smollm")),
            ("tokenizer.ggml.tokens", 9, strings(&tokens)),
            ("tokenizer.ggml.token_type", 9, types),
            ("tokenizer.ggml.merges", 9, strings(&["a b", "1 2"])),
            (
                "tokenizer.ggml.eos_token_id",
                4,
                0u32.to_le_bytes().to_vec(),
            ),
        ];
        for (key, kind, value) in change {
            pairs.retain(|(name, ..)| name != key);
            pairs.push((key, *kind, value.clone()));
        }
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(pairs.len() as u64).to_le_bytes());
        for (key, kind, value) in pairs {
            string(&mut out, key);
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&value);
        }
        out
    }

    fn parse(bytes: &[u8]) -> Result<GgufTokenizer> {
        tokenizer(&Gguf::parse(bytes).unwrap())
    }

    #[test]
    fn the_metadata_is_a_whole_tokenizer() {
        let read = parse(&file(&[])).unwrap();
        // The end of turn marker stops an answer though `eos_token_id` is 0.
        assert_eq!(read.stop, [259, 0]);
        assert!(read.chat_template.is_none());
        let bpe = Bpe::new(&read.merges)
            .unwrap()
            .with_pre_tokenizer(read.pre_tokenizer);
        let ids = bpe.encode(&read.vocab, "<|im_start|>ab12").unwrap();
        let byte = |b: u8| u32::from(b);
        assert_eq!(ids, [258, 256, byte(b'1'), byte(b'2')]);
    }

    #[test]
    fn what_is_not_read_is_named() {
        for (change, named) in [
            (("tokenizer.ggml.model", 8, text("bert")), "`bert`"),
            (("tokenizer.ggml.pre", 8, text("falcon3")), "`falcon3`"),
            (
                ("tokenizer.ggml.add_bos_token", 7, vec![1]),
                "add_bos_token",
            ),
            (("tokenizer.ggml.merges", 4, vec![0; 4]), "merges"),
            (("tokenizer.ggml.token_type", 4, vec![0; 4]), "token_type"),
        ] {
            let error = parse(&file(&[change])).err().unwrap().to_string();
            assert!(error.contains(named), "{error}");
        }
    }

    #[test]
    fn only_the_written_templates_are_accepted() {
        let smollm = Some(PreTokenizer::Smollm);
        let llama_bpe = Some(PreTokenizer::Llama3);
        let chatml = "{{'<|im_start|>' + role + '<|im_end|>'}}";
        let llama3 = "<|start_header_id|><|end_header_id|>";
        assert!(refuse_template(Some(chatml), smollm).is_none());
        assert!(refuse_template(Some(llama3), llama_bpe).is_none());
        assert!(refuse_template(Some(llama3), smollm).is_some());
        assert!(refuse_template(Some(chatml), llama_bpe).is_some());
        assert!(refuse_template(None, smollm).is_some());
        for other in [
            "[INST] {{ content }} [/INST]",
            "<|im_start|><|im_sep|><|im_end|>",
            "<|im_start|><|im_end|><end_of_utterance>",
        ] {
            assert!(refuse_template(Some(other), smollm).is_some(), "{other}");
        }
    }

    #[test]
    fn a_sentencepiece_file_without_an_eos_key_stops_at_its_end_token() {
        let tokens = ["<unk>", "<s>", "</s>", "a"];
        let list = |kind: u32, words: [[u8; 4]; 4]| {
            let mut value = kind.to_le_bytes().to_vec();
            value.extend_from_slice(&4u64.to_le_bytes());
            value.extend(words.concat());
            value
        };
        let spm = [
            ("tokenizer.ggml.model", 8, text("llama")),
            ("tokenizer.ggml.tokens", 9, strings(&tokens)),
            (
                "tokenizer.ggml.token_type",
                9,
                list(5, [2i32, 3, 3, 1].map(i32::to_le_bytes)),
            ),
            (
                "tokenizer.ggml.scores",
                9,
                list(6, [0.0f32; 4].map(f32::to_le_bytes)),
            ),
            (
                "tokenizer.ggml.eos_token_id",
                4,
                3u32.to_le_bytes().to_vec(),
            ),
        ];
        assert_eq!(parse(&file(&spm)).unwrap().stop, [3]);
        // The same file with no key: the builder keeps its own, which is dropped.
        let mut bytes = file(&spm[..4]);
        let key = b"tokenizer.ggml.eos_token_id";
        let at = bytes.windows(key.len()).position(|w| w == key).unwrap();
        bytes[at..at + key.len()].copy_from_slice(b"tokenizer.ggml.unused_token");
        assert_eq!(parse(&bytes).unwrap().stop, [2]);
    }

    #[test]
    fn side_files_come_before_the_file_and_a_long_header_is_read() {
        assert!(for_run(None, false).unwrap().is_none());
        // A header far longer than the first pages.
        let filler = ("general.description", 8, text(&"x".repeat(3 << 20)));
        let gguf = Mapping::from_bytes(file(&[filler]));
        let found = for_run(Some(&gguf), false).unwrap().unwrap();
        assert_eq!(found.vocab.token_count(), 260);
        assert!(for_run(Some(&gguf), true).unwrap().is_none());
    }

    /// The tokenizer of a real converted file gives the ids of the `vocab.json`
    /// and `merges.txt` of the same checkpoint, when this host has both.
    #[test]
    fn a_real_file_encodes_as_the_files_of_its_checkpoint() {
        let Some(home) = std::env::var_os("HOME") else {
            return;
        };
        let cache = std::path::Path::new(&home).join(".cache/rabbit");
        let (Ok(vocab), Ok(merges), Some(read)) = (
            std::fs::read(cache.join("models/smollm2/vocab.json")),
            std::fs::read(cache.join("models/smollm2/merges.txt")),
            cache
                .join("llama-on-linux/smollm2/model.gguf")
                .to_str()
                .and_then(|path| of_file(&Mapping::open(path).ok()?).ok()),
        ) else {
            eprintln!("SKIP: no SmolLM2 GGUF and files");
            return;
        };
        let vocab = Vocab::parse(&vocab).unwrap();
        let files = Bpe::new(&merges).unwrap();
        let carried = Bpe::new(&read.merges)
            .unwrap()
            .with_pre_tokenizer(read.pre_tokenizer);
        for text in [
            "",
            "The capital of France is",
            "system\nYou are a helpful assistant.\n",
            "I'm 42 years old, born 1984-02-29... isn't it?",
            "¿Cuál es la capital de España? Ñandú, 東京, 🐇!",
            "  two  spaces\t\ttabs\n\n\nlines   \n",
            "fn main() { let x = 0x1F; }  // 100% <|im_end|>",
        ] {
            assert_eq!(
                carried.encode_literal(&read.vocab, text).unwrap(),
                files.encode_literal(&vocab, text).unwrap(),
                "{text:?}"
            );
        }
        // Its `eos_token_id` is 0, and `<|im_end|>` is 2.
        assert!(read.stop.contains(&2), "{:?}", read.stop);
    }
}
