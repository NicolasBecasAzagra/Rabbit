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
//! * the ChatML templates, `llm_chat_detect_template` of `src/llama-chat.cpp`.
//!
//! Another pre-tokenizer is refused and not approximated: the model would read
//! other tokens than the ones it was trained on.

use crate::bpe::PreTokenizer;
use crate::error::{Error, Result};
use crate::gguf::{Gguf, GgufError, Value, ValueType};
use crate::mapping::open_readonly_optional;
use crate::paths::Paths;
use crate::vocab::Vocab;

/// The `token_type` values a text is split on.
const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;

/// The end of turn tokens `llama.cpp` finds by their text, those of the
/// vocabularies this runtime can meet.
const STOP_TEXTS: [&str; 6] = [
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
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
}

/// Read the tokenizer out of a parsed file.
pub fn tokenizer(gguf: &Gguf<'_>) -> Result<GgufTokenizer> {
    let text = |key: &str| {
        gguf.get_str(key)
            .map_err(|error| Error::new(format!("gguf: tokenizer: {error}")))
    };
    let model = text("tokenizer.ggml.model")?;
    if model != "gpt2" {
        return Err(Error::new(format!(
            "gguf: tokenizer `{model}` is not supported, only byte level BPE (`gpt2`)"
        )));
    }
    let pre_tokenizer = match text("tokenizer.ggml.pre")? {
        "gpt-2" => PreTokenizer::Gpt2,
        "qwen2" => PreTokenizer::Qwen2,
        "smollm" => PreTokenizer::Smollm,
        other => {
            return Err(Error::new(format!(
                "gguf: pre-tokenizer `{other}` is not supported (gpt-2, qwen2 or smollm)"
            )))
        }
    };
    // The prompts here start at their first marker, without either.
    for key in [
        "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.add_eos_token",
    ] {
        if gguf.get(key) == Some(&Value::Bool(true)) {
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

    Ok(GgufTokenizer {
        vocab,
        merges,
        pre_tokenizer,
        stop,
        chat_template: gguf
            .get_str("tokenizer.chat_template")
            .ok()
            .map(str::to_string),
    })
}

/// Why the prompts of [`crate::chat`], which are ChatML, are not those of a
/// chat template; `None` when they are. A file without a template is refused: a
/// base model has the ChatML markers in its vocabulary and was never trained on
/// them.
pub fn refuse_template(template: Option<&str>) -> Option<&'static str> {
    let Some(template) = template else {
        return Some("gguf: no chat template, a base model cannot be asked questions");
    };
    let has = |marker: &str| template.contains(marker);
    let chatml = has("<|im_start|>") && has("<|im_end|>");
    (!chatml || has("<|im_sep|>") || has("<end_of_utterance>"))
        .then_some("gguf: the chat template is not ChatML, the only one that is written")
}

/// The tokenizer of a run that takes it from its GGUF file: there is no
/// `safetensors` model, and no `vocab.json` or `merges.txt`, which come first.
pub fn for_run(paths: &Paths) -> Result<Option<GgufTokenizer>> {
    for path in [&paths.model, &paths.vocab, &paths.merges] {
        if open_readonly_optional(path)?.is_some() {
            return Ok(None);
        }
    }
    read(&paths.gguf)
}

/// Read the tokenizer of the file at `path`, `None` without the file. Only as
/// much of the file is read as its header takes.
fn read(path: &str) -> Result<Option<GgufTokenizer>> {
    use std::io::Read;
    let Some(mut file) = open_readonly_optional(path)? else {
        return Ok(None);
    };
    let file_len = usize::try_from(file.metadata()?.len())
        .map_err(|_| Error::new("gguf: the file is too large for this target"))?;
    let mut head = Vec::new();
    // A stack buffer, as the runtime reads its other files.
    let mut buffer = [0u8; 4096];
    let mut wanted = 1usize << 20;
    loop {
        while head.len() < wanted.min(file_len) {
            let count = file.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            head.extend_from_slice(&buffer[..count]);
        }
        match Gguf::parse_head(&head, file_len) {
            Ok(gguf) => return tokenizer(&gguf).map(Some),
            Err(GgufError::Truncated) if head.len() >= wanted && wanted < MAX_HEADER => {
                wanted *= 2;
            }
            Err(error) => return Err(Error::new(format!("gguf: {error}"))),
        }
    }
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
            (("tokenizer.ggml.model", 8, text("llama")), "`llama`"),
            (("tokenizer.ggml.pre", 8, text("llama-bpe")), "`llama-bpe`"),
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
    fn only_chatml_templates_are_written() {
        assert!(refuse_template(Some("{{'<|im_start|>' + role + '<|im_end|>'}}")).is_none());
        assert!(refuse_template(None).is_some());
        for other in [
            "[INST] {{ content }} [/INST]",
            "<|im_start|><|im_sep|><|im_end|>",
            "<|im_start|><|im_end|><end_of_utterance>",
        ] {
            assert!(refuse_template(Some(other)).is_some(), "{other}");
        }
    }

    #[test]
    fn side_files_come_before_the_file_and_a_long_header_is_read() {
        let directory = std::env::temp_dir().join(format!("rabbit-vocab-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let paths = Paths::under(directory.to_str().unwrap().to_string());
        assert!(for_run(&paths).unwrap().is_none());
        // Past the first read, so the header is asked for again.
        let filler = ("general.description", 8, text(&"x".repeat(3 << 20)));
        std::fs::write(&paths.gguf, file(&[filler])).unwrap();
        let read = for_run(&paths).unwrap().unwrap();
        assert_eq!(read.vocab.token_count(), 260);
        for side in [&paths.merges, &paths.vocab, &paths.model] {
            std::fs::write(side, b"").unwrap();
            assert!(for_run(&paths).unwrap().is_none(), "{side}");
            std::fs::remove_file(side).unwrap();
        }
        std::fs::remove_dir_all(&directory).unwrap();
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
                .and_then(|path| read(path).ok().flatten()),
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
