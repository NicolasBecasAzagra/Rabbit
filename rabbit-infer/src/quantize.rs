// SPDX-License-Identifier: GPL-2.0-only
//! Rewrite a `safetensors` checkpoint in the `Q4B32` block format.
//!
//! The function reads the tensor directory of `input/model.safetensors`, or of
//! every shard `input/model.safetensors.index.json` names when that file is
//! absent, quantizes every two dimensional matrix into blocks of thirty-two
//! weights, keeps the one dimensional norm weights in the type they were
//! written with (`F16` ones become `F32`, since the runtime reads no `F16`
//! `safetensors`), and writes the result as one `safetensors` file. The tensors
//! keep the order of their header, shard after shard by file name. One tensor
//! at a time is held in memory. It copies the
//! configs, the vocabulary and the merges next to it when they are there,
//! so the output directory is a model root the runtime opens as it is.
//!
//! When `config.json` sets `tie_word_embeddings` and the checkpoint stores
//! `lm_head.weight` all the same, the tensor is left out after its bytes are
//! compared with `model.embed_tokens.weight`. A head that differs is an error.
//!
//! The format is described in `docs/QUANTIZATION.md`. The code is a host tool,
//! shared by the `rabbit-infer-quantize` binary and by the gate that checks
//! that the quantized development model answers like the floating point one. It
//! has no dependency: the digest uses [`crate::sha256`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::json::Scanner;
use crate::quant;
use crate::safetensors::{self, DType, Header, TensorInfo};
use crate::sha256;

/// Files the runtime reads from the model root, copied next to the weights.
const COMPANIONS: [&str; 5] = [
    "config.json",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
    "tokenizer_config.json",
];

const LM_HEAD: &str = "lm_head.weight";
const EMBEDDINGS: &str = "model.embed_tokens.weight";

/// Bytes of each tensor held while two of them are compared.
const COMPARE_BYTES: usize = 1 << 16;

/// How many bits per weight the output holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Width {
    /// Four bits in blocks of thirty-two: 4.5 bits per weight.
    Four,
    /// Eight bits in the same blocks: 8.5 bits per weight.
    Eight,
}

impl Width {
    /// Bits per weight, without the scale.
    pub fn bits(self) -> usize {
        match self {
            Self::Four => 4,
            Self::Eight => 8,
        }
    }

    /// Tensor type as the header spells it.
    pub fn dtype(self) -> &'static str {
        match self {
            Self::Four => "Q4B32",
            Self::Eight => "Q8B32",
        }
    }

    /// Format name as `__metadata__` spells it.
    pub fn format(self) -> &'static str {
        match self {
            Self::Four => quant::FORMAT_NAME,
            Self::Eight => quant::Q8_FORMAT_NAME,
        }
    }

    /// Bytes one row of `columns` weights occupies.
    fn row_bytes(self, columns: usize) -> Result<usize> {
        match self {
            Self::Four => quant::row_bytes(columns),
            Self::Eight => quant::q8_row_bytes(columns),
        }
    }

    /// Bytes one block occupies.
    fn block_bytes(self) -> usize {
        match self {
            Self::Four => quant::BLOCK_BYTES,
            Self::Eight => quant::Q8_BLOCK_BYTES,
        }
    }

    /// Pack one block of `BLOCK` values into `out`.
    fn quantize_block(self, values: &[f32], out: &mut [u8]) -> Result<()> {
        match self {
            Self::Four => quant::quantize_block(values, out),
            Self::Eight => quant::quantize_block_q8(values, out),
        }
    }
}

impl core::fmt::Display for Width {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(formatter, "{}", self.bits())
    }
}

/// What one conversion wrote.
#[derive(Clone, Debug)]
pub struct Report {
    /// Path of the quantized checkpoint.
    pub model: String,
    /// Bytes of the quantized checkpoint.
    pub bytes: usize,
    /// Bytes of the source checkpoint.
    pub source_bytes: usize,
    /// Tensors in the checkpoint.
    pub tensors: usize,
    /// Tensors rewritten in the block format.
    pub quantized: usize,
    /// Tensors copied unchanged.
    pub kept: usize,
    /// Bits per weight of the quantized tensors.
    pub width: Width,
    /// SHA-256 of the quantized checkpoint.
    pub digest: [u8; 32],
}

impl Report {
    /// The digest in lower case hexadecimal.
    pub fn digest_hex(&self) -> String {
        sha256::hex(&self.digest)
    }

    /// Size of the quantized checkpoint against the source.
    pub fn ratio(&self) -> f64 {
        if self.source_bytes == 0 {
            0.0
        } else {
            self.bytes as f64 / self.source_bytes as f64
        }
    }
}

/// Quantize the checkpoint in `input` into `output/model.safetensors`.
pub fn checkpoint(input: &Path, output: &Path, width: Width) -> Result<Report> {
    let mut shards = open_checkpoint(input)?;
    let drop_head = stores_tied_head(input, &shards)?;

    fs::create_dir_all(output)
        .map_err(|error| Error::new(format!("cannot create {}: {error}", output.display())))?;

    // Every size follows from the source headers, so the output header is
    // complete before the first tensor is read.
    let mut out_header = String::from("{\"__metadata__\":{\"format\":\"");
    out_header.push_str(width.format());
    out_header.push_str("\",\"block\":\"32\",\"scale\":\"");
    out_header.push_str(quant::SCALE_NAME);
    out_header.push_str("\"}");
    let mut offset = 0usize;
    let mut tensors = 0usize;
    let mut quantized = 0usize;
    let mut kept = 0usize;

    for shard in &shards {
        for info in shard.directory.tensors() {
            let name = shard.directory.name(info);
            if drop_head && name == LM_HEAD {
                continue;
            }
            out_header.push_str(",\"");
            out_header.push_str(&escape(name));
            out_header.push_str("\":{\"dtype\":\"");
            let size;
            if info.shape().len() == 1 && info.dtype == DType::F16 {
                size = info.element_count() * 4;
                out_header.push_str(DType::F32.name());
                kept += 1;
            } else if info.shape().len() == 2 {
                size = width.row_bytes(info.shape()[1])? * info.shape()[0];
                out_header.push_str(width.dtype());
                quantized += 1;
            } else {
                size = info.byte_len();
                out_header.push_str(info.dtype.name());
                kept += 1;
            }
            out_header.push_str("\",\"shape\":[");
            for (index, dimension) in info.shape().iter().enumerate() {
                if index != 0 {
                    out_header.push(',');
                }
                out_header.push_str(&dimension.to_string());
            }
            out_header.push_str("],\"data_offsets\":[");
            out_header.push_str(&offset.to_string());
            out_header.push(',');
            out_header.push_str(&(offset + size).to_string());
            out_header.push_str("]}");
            offset += size;
            tensors += 1;
        }
    }
    out_header.push('}');
    // Safetensors pads the JSON so the data starts on an eight byte boundary.
    while !out_header.len().is_multiple_of(8) {
        out_header.push(' ');
    }

    let destination = output.join("model.safetensors");
    let partial = output.join("model.safetensors.partial");
    let digest = match write_checkpoint(&mut shards, &partial, &out_header, width, drop_head) {
        Ok(digest) => digest,
        Err(error) => {
            // The conversion error is the one to report.
            let _ = fs::remove_file(&partial);
            return Err(error);
        }
    };
    fs::rename(&partial, &destination)
        .map_err(|error| Error::new(format!("cannot write {}: {error}", destination.display())))?;
    for companion in COMPANIONS {
        let from = input.join(companion);
        if from.is_file() {
            let to = output.join(companion);
            fs::copy(&from, &to).map_err(|error| {
                Error::new(format!(
                    "cannot copy {} to {}: {error}",
                    from.display(),
                    to.display()
                ))
            })?;
        }
    }

    Ok(Report {
        model: destination.display().to_string(),
        bytes: 8 + out_header.len() + offset,
        source_bytes: shards.iter().map(|shard| shard.bytes).sum(),
        tensors,
        quantized,
        kept,
        width,
        digest,
    })
}

/// Write the header and then one converted tensor at a time, returning the
/// digest of everything written.
fn write_checkpoint(
    shards: &mut [Shard],
    path: &Path,
    header: &str,
    width: Width,
    drop_head: bool,
) -> Result<[u8; 32]> {
    let failed =
        |error: std::io::Error| Error::new(format!("cannot write {}: {error}", path.display()));
    let mut file = File::create(path).map_err(failed)?;
    let mut hasher = sha256::Sha256::new();
    let mut write = |bytes: &[u8]| {
        hasher.update(bytes);
        file.write_all(bytes).map_err(failed)
    };
    write(&(header.len() as u64).to_le_bytes())?;
    write(header.as_bytes())?;
    for shard in shards {
        for info in shard.directory.tensors() {
            let name = shard.directory.name(info);
            if drop_head && name == LM_HEAD {
                continue;
            }
            let body = read_tensor(&mut shard.file, shard.data_start, info).map_err(|error| {
                Error::new(format!("cannot read {}: {error}", shard.path.display()))
            })?;
            if info.shape().len() != 2 {
                if info.dtype == DType::F16 {
                    let wide: Vec<u8> = decode_elements(&body, info.dtype, name)?
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect();
                    write(&wide)?;
                    continue;
                }
                write(&body)?;
                continue;
            }
            let values = decode_elements(&body, info.dtype, name)?;
            drop(body);
            if values.len() != info.element_count() {
                return Err(Error::new(format!(
                    "{name}: the data does not match the shape"
                )));
            }
            let rows = info.shape()[0];
            let columns = info.shape()[1];
            let row_bytes = width.row_bytes(columns)?;
            let mut packed = vec![0u8; row_bytes * rows];
            for row in 0..rows {
                for block in 0..quant::blocks(columns) {
                    let value_start = row * columns + block * quant::BLOCK;
                    let byte_start = row * row_bytes + block * width.block_bytes();
                    width.quantize_block(
                        &values[value_start..value_start + quant::BLOCK],
                        &mut packed[byte_start..byte_start + width.block_bytes()],
                    )?;
                }
            }
            write(&packed)?;
        }
    }
    Ok(hasher.finish())
}

/// Whether the checkpoint stores, as `lm_head.weight`, a copy of the
/// embeddings that `config.json` ties it to.
fn stores_tied_head(input: &Path, shards: &[Shard]) -> Result<bool> {
    let config = input.join("config.json");
    if !config.is_file() {
        return Ok(false);
    }
    let failed =
        |error: &dyn core::fmt::Display| Error::new(format!("{}: {error}", config.display()));
    let text = fs::read(&config).map_err(|error| failed(&error))?;
    if !ties_embeddings(&text).map_err(|error| failed(&error))? {
        return Ok(false);
    }
    let find = |name| {
        shards
            .iter()
            .find_map(|shard| Some((shard, shard.directory.find(name)?)))
    };
    let Some((head_shard, head)) = find(LM_HEAD) else {
        return Ok(false);
    };
    let Some((shard, embeddings)) = find(EMBEDDINGS) else {
        return Err(Error::new(format!(
            "the checkpoint has {LM_HEAD} but no {EMBEDDINGS} to tie it to"
        )));
    };
    let same = head.dtype == embeddings.dtype
        && head.shape() == embeddings.shape()
        && head.byte_len() == embeddings.byte_len()
        && same_bytes((head_shard, head), (shard, embeddings))
            .map_err(|error| Error::new(format!("cannot compare {LM_HEAD}: {error}")))?;
    if !same {
        return Err(Error::new(format!(
            "config.json sets tie_word_embeddings but {LM_HEAD} differs from {EMBEDDINGS}"
        )));
    }
    Ok(true)
}

/// The `tie_word_embeddings` of a `config.json`, `false` when it is not there.
fn ties_embeddings(config: &[u8]) -> Result<bool> {
    let mut scanner = Scanner::new(config);
    scanner.skip_whitespace();
    scanner.expect(b'{')?;
    loop {
        scanner.skip_whitespace();
        if scanner.peek() == Some(b'}') {
            return Ok(false);
        }
        let key = scanner.parse_string()?;
        scanner.skip_whitespace();
        scanner.expect(b':')?;
        scanner.skip_whitespace();
        if key == "tie_word_embeddings" {
            return Ok(scanner.peek() == Some(b't') && scanner.parse_bool()?);
        }
        scanner.skip_value()?;
        scanner.skip_whitespace();
        if scanner.peek() != Some(b'}') {
            scanner.expect(b',')?;
        }
    }
}

/// Compare the bytes of two tensors of one length, a chunk at a time.
fn same_bytes(left: (&Shard, &TensorInfo), right: (&Shard, &TensorInfo)) -> std::io::Result<bool> {
    let open = |(shard, info): (&Shard, &TensorInfo)| -> std::io::Result<File> {
        let mut file = File::open(&shard.path)?;
        file.seek(SeekFrom::Start(shard.data_start + info.start as u64))?;
        Ok(file)
    };
    let mut remaining = left.1.byte_len();
    let (mut left, mut right) = (open(left)?, open(right)?);
    let mut first = vec![0u8; COMPARE_BYTES];
    let mut second = vec![0u8; COMPARE_BYTES];
    while remaining > 0 {
        let count = remaining.min(COMPARE_BYTES);
        left.read_exact(&mut first[..count])?;
        right.read_exact(&mut second[..count])?;
        if first[..count] != second[..count] {
            return Ok(false);
        }
        remaining -= count;
    }
    Ok(true)
}

/// One `safetensors` file of the source, with its data left on disk.
struct Shard {
    path: PathBuf,
    file: File,
    directory: Header,
    data_start: u64,
    /// Header and data bytes, without the header length.
    bytes: usize,
}

/// Open `model.safetensors`, or else every shard the index names.
fn open_checkpoint(input: &Path) -> Result<Vec<Shard>> {
    let single = input.join("model.safetensors");
    let index = input.join("model.safetensors.index.json");
    if single.exists() || !index.exists() {
        return Ok(vec![open_shard(single)?]);
    }
    let text = fs::read(&index)
        .map_err(|error| Error::new(format!("cannot read {}: {error}", index.display())))?;
    let mut weights = parse_weight_map(&text)
        .map_err(|error| Error::new(format!("{}: {error}", index.display())))?;
    let names: BTreeSet<String> = weights.values().cloned().collect();
    let mut shards = Vec::new();
    for file_name in names {
        if Path::new(&file_name).file_name() != Some(file_name.as_ref()) {
            return Err(Error::new(format!(
                "{}: {file_name} is not a file name",
                index.display()
            )));
        }
        let shard = open_shard(input.join(&file_name))?;
        for info in shard.directory.tensors() {
            let name = shard.directory.name(info);
            if weights.remove(name).as_ref() != Some(&file_name) {
                return Err(Error::new(format!(
                    "{}: the index does not place {name} there",
                    shard.path.display()
                )));
            }
        }
        shards.push(shard);
    }
    if let Some((name, file_name)) = weights.first_key_value() {
        return Err(Error::new(format!(
            "{}: {name} is not in {file_name}",
            index.display()
        )));
    }
    if shards.is_empty() {
        return Err(Error::new(format!(
            "{}: the weight map is empty",
            index.display()
        )));
    }
    Ok(shards)
}

/// Read the header of one `safetensors` file.
fn open_shard(path: PathBuf) -> Result<Shard> {
    let failed =
        |error: std::io::Error| Error::new(format!("cannot read {}: {error}", path.display()));
    let mut file = File::open(&path).map_err(failed)?;
    let length = file.metadata().map_err(failed)?.len();
    if length < 8 {
        return Err(Error::new("the file is shorter than the header length"));
    }
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix).map_err(failed)?;
    let header_len = u64::from_le_bytes(prefix);
    if header_len > length - 8 {
        return Err(Error::new("the header is longer than the file"));
    }
    let too_large = |_| Error::new("the file does not fit this target");
    let mut header = vec![0u8; usize::try_from(header_len).map_err(too_large)?];
    file.read_exact(&mut header).map_err(failed)?;
    let data_len = usize::try_from(length - 8 - header_len).map_err(too_large)?;
    let directory = safetensors::parse(&header, data_len)
        .and_then(|directory| with_half_types(&header, directory))
        .map_err(|error| Error::new(format!("{}: {error}", path.display())))?;
    Ok(Shard {
        path,
        file,
        directory,
        data_start: 8 + header_len,
        bytes: header.len() + data_len,
    })
}

/// `directory` with the `F16` tensors of `header` typed as such. The reader of
/// the runtime files them under [`DType::Other`], because the runtime does not
/// load them; the converter does.
fn with_half_types(header: &[u8], directory: Header) -> Result<Header> {
    let halves = half_names(header)?;
    if halves.is_empty() {
        return Ok(directory);
    }
    let mut typed = Header::empty();
    for info in directory.tensors() {
        let name = directory.name(info);
        let dtype = if halves.contains(name) {
            if info.element_count().checked_mul(2) != Some(info.byte_len()) {
                return Err(Error::new(format!(
                    "{name}: the data does not match the shape"
                )));
            }
            DType::F16
        } else {
            info.dtype
        };
        typed.push(name, dtype, info.shape(), info.start, info.end)?;
    }
    Ok(typed)
}

/// The names of the tensors a `safetensors` header calls `F16`.
fn half_names(header: &[u8]) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    let mut scanner = Scanner::new(header);
    scanner.skip_whitespace();
    scanner.expect(b'{')?;
    loop {
        scanner.skip_whitespace();
        if scanner.peek() == Some(b'}') {
            return Ok(names);
        }
        let name = scanner.parse_string()?;
        scanner.skip_whitespace();
        scanner.expect(b':')?;
        scanner.skip_whitespace();
        if name == "__metadata__" {
            scanner.skip_value()?;
        } else {
            scanner.expect(b'{')?;
            loop {
                scanner.skip_whitespace();
                let field = scanner.parse_string()?;
                scanner.skip_whitespace();
                scanner.expect(b':')?;
                scanner.skip_whitespace();
                if field == "dtype" {
                    if scanner.parse_string()? == "F16" {
                        names.insert(name.clone());
                    }
                } else {
                    scanner.skip_value()?;
                }
                scanner.skip_whitespace();
                match scanner.bump()? {
                    b',' => continue,
                    b'}' => break,
                    _ => return Err(Error::new("expected ',' or '}' in a tensor")),
                }
            }
        }
        scanner.skip_whitespace();
        if scanner.peek() != Some(b'}') {
            scanner.expect(b',')?;
        }
    }
}

/// Read the bytes of one tensor.
fn read_tensor(file: &mut File, data_start: u64, info: &TensorInfo) -> std::io::Result<Vec<u8>> {
    let mut body = vec![0u8; info.byte_len()];
    file.seek(SeekFrom::Start(data_start + info.start as u64))?;
    file.read_exact(&mut body)?;
    Ok(body)
}

/// Read the `weight_map` object of a shard index: tensor name to file name.
fn parse_weight_map(bytes: &[u8]) -> Result<BTreeMap<String, String>> {
    let mut scanner = Scanner::new(bytes);
    let mut weights = BTreeMap::new();
    scanner.skip_whitespace();
    scanner.expect(b'{')?;
    loop {
        scanner.skip_whitespace();
        let key = scanner.parse_string()?;
        scanner.skip_whitespace();
        scanner.expect(b':')?;
        scanner.skip_whitespace();
        if key == "weight_map" {
            scanner.expect(b'{')?;
            loop {
                scanner.skip_whitespace();
                let name = scanner.parse_string()?;
                scanner.skip_whitespace();
                scanner.expect(b':')?;
                scanner.skip_whitespace();
                let file_name = scanner.parse_string()?;
                if weights.insert(name, file_name).is_some() {
                    return Err(Error::new("the weight map repeats a tensor"));
                }
                scanner.skip_whitespace();
                match scanner.bump()? {
                    b',' => continue,
                    b'}' => break,
                    _ => return Err(Error::new("expected ',' or '}' in the weight map")),
                }
            }
        } else {
            scanner.skip_value()?;
        }
        scanner.skip_whitespace();
        match scanner.bump()? {
            b',' => continue,
            b'}' => return Ok(weights),
            _ => return Err(Error::new("expected ',' or '}' in the index")),
        }
    }
}

/// Decode a tensor body into `f32`, refusing a type the format cannot read.
fn decode_elements(body: &[u8], dtype: DType, name: &str) -> Result<Vec<f32>> {
    match dtype {
        DType::Bf16 => {
            if !body.len().is_multiple_of(2) {
                return Err(Error::new(format!(
                    "{name}: BF16 data is not a whole number of elements"
                )));
            }
            Ok(body
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| f32::from_bits((u16::from_le_bytes(*pair) as u32) << 16))
                .collect())
        }
        DType::F32 => {
            if !body.len().is_multiple_of(4) {
                return Err(Error::new(format!(
                    "{name}: F32 data is not a whole number of elements"
                )));
            }
            Ok(body
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_bits(u32::from_le_bytes(*word)))
                .collect())
        }
        DType::Q4B32 | DType::Q8B32 | DType::Q5_0 | DType::Q4K | DType::Q6K => Err(Error::new(
            format!("{name}: the checkpoint is already quantized"),
        )),
        DType::F16 => {
            if !body.len().is_multiple_of(2) {
                return Err(Error::new(format!(
                    "{name}: F16 data is not a whole number of elements"
                )));
            }
            Ok(body
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| quant::half_to_f32(u16::from_le_bytes(*pair)))
                .collect())
        }
        DType::Other => Err(Error::new(format!("{name}: unsupported source dtype"))),
    }
}

/// Escape a tensor name for the JSON header.
fn escape(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for character in name.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            character => out.push(character),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};

    use super::{checkpoint, decode_elements, escape, Width};
    use crate::config::Config;
    use crate::model::{Model, ModelFile};
    use crate::quant;
    use crate::safetensors::{self, DType};
    use crate::sha256;

    /// The conversion as it was when it held the whole checkpoint in memory.
    fn in_memory(bytes: &[u8], width: Width) -> Vec<u8> {
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let (header, data) = bytes[8..].split_at(header_len);
        let directory = safetensors::parse(header, data.len()).unwrap();
        let mut out_data = Vec::new();
        let mut out_header = String::from("{\"__metadata__\":{\"format\":\"");
        out_header.push_str(width.format());
        out_header.push_str("\",\"block\":\"32\",\"scale\":\"");
        out_header.push_str(quant::SCALE_NAME);
        out_header.push_str("\"}");
        for info in directory.tensors() {
            let name = directory.name(info);
            let body = &data[info.start..info.end];
            out_header.push_str(",\"");
            out_header.push_str(&escape(name));
            out_header.push_str("\":{\"dtype\":\"");
            let payload = if info.shape().len() == 2 {
                let values = decode_elements(body, info.dtype, name).unwrap();
                let rows = info.shape()[0];
                let columns = info.shape()[1];
                let row_bytes = width.row_bytes(columns).unwrap();
                let mut packed = vec![0u8; row_bytes * rows];
                for row in 0..rows {
                    for block in 0..quant::blocks(columns) {
                        let value_start = row * columns + block * quant::BLOCK;
                        let byte_start = row * row_bytes + block * width.block_bytes();
                        width
                            .quantize_block(
                                &values[value_start..value_start + quant::BLOCK],
                                &mut packed[byte_start..byte_start + width.block_bytes()],
                            )
                            .unwrap();
                    }
                }
                out_header.push_str(width.dtype());
                packed
            } else {
                out_header.push_str(info.dtype.name());
                body.to_vec()
            };
            out_header.push_str("\",\"shape\":[");
            for (index, dimension) in info.shape().iter().enumerate() {
                if index != 0 {
                    out_header.push(',');
                }
                out_header.push_str(&dimension.to_string());
            }
            out_header.push_str("],\"data_offsets\":[");
            let offset = out_data.len();
            out_header.push_str(&offset.to_string());
            out_header.push(',');
            out_header.push_str(&(offset + payload.len()).to_string());
            out_header.push_str("]}");
            out_data.extend_from_slice(&payload);
        }
        out_header.push('}');
        while !out_header.len().is_multiple_of(8) {
            out_header.push(' ');
        }
        let mut file = Vec::new();
        file.extend_from_slice(&(out_header.len() as u64).to_le_bytes());
        file.extend_from_slice(out_header.as_bytes());
        file.extend_from_slice(&out_data);
        file
    }

    type Tensor = (&'static str, DType, Vec<usize>);

    /// A one layer Qwen3 checkpoint, with the `lm_head.weight` the published one
    /// carries, in an order that is not the order of the names.
    fn qwen3() -> Vec<Tensor> {
        use DType::{Bf16, F32};
        vec![
            ("model.norm.weight", Bf16, vec![64]),
            ("model.embed_tokens.weight", Bf16, vec![4, 64]),
            ("model.layers.0.self_attn.q_proj.weight", Bf16, vec![64, 64]),
            ("model.layers.0.self_attn.k_proj.weight", F32, vec![32, 64]),
            ("model.layers.0.self_attn.v_proj.weight", Bf16, vec![32, 64]),
            ("model.layers.0.self_attn.o_proj.weight", Bf16, vec![64, 64]),
            ("model.layers.0.self_attn.q_norm.weight", Bf16, vec![32]),
            ("model.layers.0.self_attn.k_norm.weight", Bf16, vec![32]),
            ("model.layers.0.mlp.gate_proj.weight", Bf16, vec![64, 64]),
            ("model.layers.0.mlp.up_proj.weight", Bf16, vec![64, 64]),
            ("model.layers.0.mlp.down_proj.weight", Bf16, vec![64, 64]),
            ("model.layers.0.input_layernorm.weight", F32, vec![64]),
            (
                "model.layers.0.post_attention_layernorm.weight",
                Bf16,
                vec![64],
            ),
            ("lm_head.weight", Bf16, vec![4, 64]),
        ]
    }

    /// The bytes of one tensor, different for every name.
    fn body(tensor: &Tensor) -> Vec<u8> {
        let (name, dtype, shape) = tensor;
        let seed: usize = name.bytes().map(usize::from).sum();
        (0..shape.iter().product())
            .flat_map(|index: usize| {
                let value = ((index * 7 + seed) % 23) as f32 * 0.125 - 1.25;
                match dtype {
                    DType::F32 => value.to_le_bytes().to_vec(),
                    DType::F16 => quant::f32_to_half(value).to_le_bytes().to_vec(),
                    _ => ((value.to_bits() >> 16) as u16).to_le_bytes().to_vec(),
                }
            })
            .collect()
    }

    fn file(tensors: &[Tensor]) -> Vec<u8> {
        let mut header = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
        let mut data = Vec::new();
        for tensor in tensors {
            let start = data.len();
            data.extend(body(tensor));
            header.push_str(&format!(
                ",\"{}\":{{\"dtype\":\"{}\",\"shape\":{:?},\"data_offsets\":[{start},{}]}}",
                tensor.0,
                tensor.1.name(),
                tensor.2,
                data.len()
            ));
        }
        header.push('}');
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend(data);
        bytes
    }

    fn directory(name: &str) -> PathBuf {
        let path =
            std::env::temp_dir().join(format!("rabbit-quantize-{}-{name}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        path
    }

    /// Write the tensors as two shards with their index.
    fn shards(root: &Path, tensors: &[Tensor]) {
        let (first, second) = tensors.split_at(tensors.len() - 1);
        let mut map = Vec::new();
        for (file_name, part) in [
            ("model-00001-of-00002.safetensors", first),
            ("model-00002-of-00002.safetensors", second),
        ] {
            fs::write(root.join(file_name), file(part)).unwrap();
            map.extend(
                part.iter()
                    .map(|tensor| format!("\"{}\":\"{file_name}\"", tensor.0)),
            );
        }
        map.reverse();
        let index = format!(
            "{{\"metadata\":{{\"total_size\":1}},\"weight_map\":{{{}}}}}",
            map.join(",")
        );
        fs::write(root.join("model.safetensors.index.json"), index).unwrap();
    }

    #[test]
    fn one_file_and_shards_write_the_bytes_of_the_in_memory_conversion() {
        let tensors = qwen3();
        let single = directory("single");
        fs::write(single.join("model.safetensors"), file(&tensors)).unwrap();
        let sharded = directory("sharded");
        shards(&sharded, &tensors);
        for width in [Width::Four, Width::Eight] {
            let expected = in_memory(&file(&tensors), width);
            for input in [&single, &sharded] {
                let output = input.join(width.dtype());
                let report = checkpoint(input, &output, width).unwrap();
                assert_eq!(
                    fs::read(output.join("model.safetensors")).unwrap(),
                    expected
                );
                assert_eq!(report.bytes, expected.len());
                assert_eq!(report.digest, sha256::digest(&expected));
                assert_eq!((report.quantized, report.kept), (9, 5));
                assert!(!output.join("model.safetensors.partial").exists());
            }
        }
        fs::remove_dir_all(single).unwrap();
        fs::remove_dir_all(sharded).unwrap();
    }

    #[test]
    fn a_quantized_qwen3_keeps_the_query_and_key_norms() {
        let tensors = qwen3();
        let input = directory("qwen3");
        shards(&input, &tensors);
        let output = input.join("q8");
        checkpoint(&input, &output, Width::Eight).unwrap();
        let bytes = fs::read(output.join("model.safetensors")).unwrap();
        fs::remove_dir_all(input).unwrap();

        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let data = &bytes[8 + header_len..];
        let header = safetensors::parse(&bytes[8..8 + header_len], data.len()).unwrap();
        for name in ["q_norm", "k_norm"] {
            let name = format!("model.layers.0.self_attn.{name}.weight");
            let info = header.find(&name).unwrap();
            assert_eq!((info.dtype, info.shape()), (DType::Bf16, &[32][..]));
            let source = tensors.iter().find(|tensor| tensor.0 == name).unwrap();
            assert_eq!(&data[info.start..info.end], body(source));
        }

        let config = Config::parse(
            br#"{"model_type":"qwen3","hidden_size":64,"num_hidden_layers":1,
                 "num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,
                 "intermediate_size":64,"vocab_size":4,"tie_word_embeddings":true,
                 "eos_token_id":0}"#,
        )
        .unwrap();
        let file = ModelFile::from_bytes(bytes).unwrap();
        let model = Model::new(&file, &config).unwrap();
        assert_eq!(model.weight_dtype(), "Q8B32");
        model.session(1).unwrap().forward(1).unwrap();
    }

    /// The Qwen3 checkpoint with embeddings longer than one compared chunk and
    /// a head that holds their bytes, written in `root` as one file or as
    /// shards. The last byte of the head is flipped when `differs`.
    fn tied(root: &Path, config: &str, sharded: bool, differs: bool) -> Vec<Tensor> {
        let mut tensors = qwen3();
        for tensor in &mut tensors {
            if tensor.0 == "model.embed_tokens.weight" || tensor.0 == "lm_head.weight" {
                tensor.2 = vec![1024, 64];
            }
        }
        let name = if sharded {
            shards(root, &tensors);
            "model-00002-of-00002.safetensors"
        } else {
            fs::write(root.join("model.safetensors"), file(&tensors)).unwrap();
            "model.safetensors"
        };
        let embeddings = body(&tensors[1]);
        let mut bytes = fs::read(root.join(name)).unwrap();
        let start = bytes.len() - embeddings.len();
        bytes[start..].copy_from_slice(&embeddings);
        *bytes.last_mut().unwrap() ^= u8::from(differs);
        fs::write(root.join(name), bytes).unwrap();
        fs::write(root.join("config.json"), config).unwrap();
        tensors
    }

    const TIED: &str = r#"{"rms_norm_eps":1e-06,"rope_scaling":null,"tie_word_embeddings":true}"#;

    #[test]
    fn a_tied_head_that_repeats_the_embeddings_is_left_out() {
        for (name, sharded) in [("tied-single", false), ("tied-sharded", true)] {
            let input = directory(name);
            let mut tensors = tied(&input, TIED, sharded, false);
            assert_eq!(tensors.pop().unwrap().0, "lm_head.weight");
            let output = input.join("out");
            let report = checkpoint(&input, &output, Width::Eight).unwrap();
            assert_eq!(
                fs::read(output.join("model.safetensors")).unwrap(),
                in_memory(&file(&tensors), Width::Eight)
            );
            assert_eq!((report.tensors, report.quantized, report.kept), (13, 8, 5));
            fs::remove_dir_all(input).unwrap();
        }
    }

    #[test]
    fn a_tied_head_that_differs_is_refused() {
        let input = directory("tied-differs");
        tied(&input, TIED, true, true);
        let output = input.join("out");
        let error = checkpoint(&input, &output, Width::Eight).unwrap_err();
        assert!(error
            .to_string()
            .contains("lm_head.weight differs from model.embed_tokens.weight"));
        assert!(!output.exists());

        // The same two tensors of an untied checkpoint are both kept.
        fs::write(
            input.join("config.json"),
            r#"{"tie_word_embeddings":false}"#,
        )
        .unwrap();
        let report = checkpoint(&input, &output, Width::Eight).unwrap();
        assert_eq!(report.tensors, 14);
        fs::remove_dir_all(input).unwrap();
    }

    /// The tensors of `qwen3` as a checkpoint in `dtype` holds them.
    fn retyped(dtype: DType) -> Vec<Tensor> {
        qwen3()
            .into_iter()
            .map(|(name, _, shape)| (name, dtype, shape))
            .collect()
    }

    #[test]
    fn an_f16_checkpoint_quantizes_like_the_f32_one_with_the_same_values() {
        // `body` only writes values that binary16 and bfloat16 hold exactly.
        let half = directory("f16");
        fs::write(half.join("model.safetensors"), file(&retyped(DType::F16))).unwrap();
        let single = directory("f16-as-f32");
        fs::write(single.join("model.safetensors"), file(&retyped(DType::F32))).unwrap();
        for width in [Width::Four, Width::Eight] {
            let outputs = [&half, &single].map(|input| {
                let output = input.join(width.dtype());
                checkpoint(input, &output, width).unwrap();
                fs::read(output.join("model.safetensors")).unwrap()
            });
            // The one dimensional weights of the F16 source come out as F32,
            // which the runtime reads, so the two files are the same.
            assert_eq!(outputs[0], outputs[1]);
        }
        fs::remove_dir_all(half).unwrap();
        fs::remove_dir_all(single).unwrap();
    }

    #[test]
    fn f16_elements_decode_exactly() {
        // One, the smallest and the largest subnormal, minus zero, the
        // infinities.
        let halves: [u16; 6] = [0x3c00, 0x0001, 0x03ff, 0x8000, 0x7c00, 0xfc00];
        let body: Vec<u8> = halves.iter().flat_map(|half| half.to_le_bytes()).collect();
        let values = decode_elements(&body, DType::F16, "a").unwrap();
        let bits: Vec<u32> = values.iter().map(|value| value.to_bits()).collect();
        let unit = 2f32.powi(-24);
        let expected = [
            1.0,
            unit,
            1023.0 * unit,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        assert_eq!(bits, expected.map(f32::to_bits));
        assert!(decode_elements(&[0], DType::F16, "a").is_err());
    }

    #[test]
    fn bf16_elements_keep_their_subnormals_and_infinities() {
        let body: Vec<u8> = [0x0001u16, 0x7f80, 0xff80]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let values = decode_elements(&body, DType::Bf16, "a").unwrap();
        let bits: Vec<u32> = values.iter().map(|value| value.to_bits()).collect();
        assert_eq!(bits, [0x0001_0000, 0x7f80_0000, 0xff80_0000]);
    }

    #[test]
    fn an_index_that_disagrees_with_its_shards_is_refused() {
        let tensors = qwen3();
        let input = directory("disagree");
        shards(&input, &tensors);
        fs::write(
            input.join("model-00002-of-00002.safetensors"),
            file(&tensors[..1]),
        )
        .unwrap();
        assert!(checkpoint(&input, &input.join("out"), Width::Eight).is_err());
        assert!(!input.join("out").join("model.safetensors").exists());
        fs::remove_dir_all(input).unwrap();
    }
}
