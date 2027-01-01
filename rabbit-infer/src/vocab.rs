// SPDX-License-Identifier: GPL-2.0-only
//! The vocabulary and the byte level decoder.
//!
//! The vocabulary file is a flat JSON object whose keys are token strings and
//! whose values are their ids, for example `{"\u0120the": 260, "!": 1}`. The
//! runtime builds the inverse map, id to token string, while it reads the file:
//! the decoder needs the string for an id, not the id for a string.
//!
//! Decoding maps every character of a token string back to a byte with the
//! byte-to-unicode table the GPT-2 style byte level tokenizers use, so the
//! original bytes are recovered without a merges file. Merges and a
//! `tokenizer.json` are only needed to encode; this runtime receives already
//! encoded prompt ids from the binary and only decodes.
//!
//! The scanner is the one in [`crate::json`], written for the flat object this
//! file is. A character outside the byte table is written as its own UTF-8
//! bytes and counted in [`Decoded::outside_alphabet`], which keeps a special
//! token visible and makes the fallback explicit in the log.
//!
//! A Qwen3 checkpoint keeps its added tokens, such as `<|im_start|>`, out of
//! `vocab.json`: [`Vocab::add_tokens`] reads them from `tokenizer_config.json`.
//!
//! Token strings live in one buffer with `(start, end)` offsets. A real
//! vocabulary has tens of thousands of entries; one allocation per string would
//! exhaust a kernel's fixed user mapping table long before the model runs.

use core::cmp::Reverse;
use std::collections::BTreeSet;
use std::sync::OnceLock;

use crate::error::{Error, Result};
use crate::json::Scanner;

/// Ids a `vocab.json` may use. The map is an array indexed by id, so an id has to
/// be bounded before it sizes the array.
const MAX_TOKEN_IDS: usize = 1 << 20;

/// The vocabulary, indexed by token id.
#[derive(Debug, Default)]
pub struct Vocab {
    text: String,
    tokens: Vec<Option<(usize, usize)>>,
    added: Vec<u32>,
    /// For a SentencePiece vocabulary, `true` for a token that stands for text:
    /// empty for a byte level BPE one.
    spm: Vec<bool>,
    /// The ids in the order of their strings, made by the first
    /// [`Vocab::find_token`]: four bytes a token, with no second copy of one.
    sorted: OnceLock<Vec<u32>>,
}

impl Vocab {
    /// Parse a flat token string to token id object and invert it.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut scanner = Scanner::new(bytes);
        let mut text = String::with_capacity(bytes.len());
        let mut tokens: Vec<Option<(usize, usize)>> = Vec::with_capacity(bytes.len() / 4 + 1);
        let mut scratch = Vec::with_capacity(256);

        scanner.skip_whitespace();
        scanner.expect(b'{')?;
        scanner.skip_whitespace();
        if scanner.peek() == Some(b'}') {
            scanner.expect(b'}')?;
            return Ok(Self {
                text,
                tokens,
                added: Vec::new(),
                spm: Vec::new(),
                sorted: OnceLock::new(),
            });
        }

        loop {
            scanner.skip_whitespace();
            scanner.parse_string_into(&mut scratch)?;
            let token = core::str::from_utf8(&scratch)
                .map_err(|_| Error::new("vocab: token is not valid UTF-8"))?;
            scanner.skip_whitespace();
            scanner.expect(b':')?;
            scanner.skip_whitespace();
            let id = scanner.parse_usize()?;
            if id >= MAX_TOKEN_IDS {
                return Err(Error::new(format!("vocab: token id {id} is too large")));
            }
            let start = text.len();
            text.push_str(token);
            if tokens.len() <= id {
                tokens.resize(id + 1, None);
            }
            if tokens[id].is_some() {
                return Err(Error::new(format!("vocab: duplicate token id {id}")));
            }
            tokens[id] = Some((start, text.len()));
            scanner.skip_whitespace();
            match scanner.bump()? {
                b',' => continue,
                b'}' => break,
                _ => return Err(Error::new("vocab: expected ',' or '}'")),
            }
        }
        if !scanner.at_end() {
            return Err(Error::new("vocab: trailing bytes after the object"));
        }
        Ok(Self {
            text,
            tokens,
            added: Vec::new(),
            spm: Vec::new(),
            sorted: OnceLock::new(),
        })
    }

    /// The map of a SentencePiece vocabulary, whose tokens write a space as
    /// U+2581 and a single byte as `<0xNN>`. `normal` is `false` for a control
    /// or unknown token, which stands for no text.
    pub fn from_spm<'a>(strings: impl Iterator<Item = &'a str>, normal: &[bool]) -> Result<Self> {
        let mut vocab = Self::from_tokens(strings, Vec::new())?;
        if normal.len() != vocab.tokens.len() {
            return Err(Error::new("vocab: one type per token"));
        }
        vocab.spm = normal.to_vec();
        Ok(vocab)
    }

    /// Build the map of a list of token strings, each at its own index, the form
    /// the metadata of a GGUF file has. The `added` ids are those the encoder
    /// splits a text on before the merges run.
    pub fn from_tokens<'a>(
        strings: impl Iterator<Item = &'a str>,
        added: Vec<u32>,
    ) -> Result<Self> {
        let mut vocab = Self::default();
        for token in strings {
            if vocab.tokens.len() >= MAX_TOKEN_IDS {
                return Err(Error::new("vocab: too many tokens"));
            }
            let start = vocab.text.len();
            vocab.text.push_str(token);
            vocab.tokens.push(Some((start, vocab.text.len())));
        }
        vocab.added = added;
        Ok(vocab)
    }

    /// Add the tokens of the `added_tokens_decoder` of a
    /// `tokenizer_config.json`.
    ///
    /// Each one takes its own id, and the encoder splits a text on it before
    /// the merges run. A config without any, one with an id at or above
    /// `vocab_size`, one that gives a taken id another string, or one that
    /// gives a string a second id is an error, and the vocabulary is left as
    /// it was.
    pub fn add_tokens(&mut self, tokenizer_config: &[u8], vocab_size: usize) -> Result<()> {
        let mut added = Vec::new();
        members(&mut Scanner::new(tokenizer_config), |key, scanner| {
            if key != "added_tokens_decoder" {
                return scanner.skip_value();
            }
            members(scanner, |id, scanner| {
                let id: u32 = id
                    .parse()
                    .map_err(|_| Error::new(format!("vocab: added token id {id:?}")))?;
                let mut content = String::new();
                members(scanner, |key, scanner| {
                    if key != "content" {
                        return scanner.skip_value();
                    }
                    content = scanner.parse_string()?;
                    Ok(())
                })?;
                added.push((id, content));
                Ok(())
            })
        })?;
        if added.is_empty() {
            return Err(Error::new(
                "vocab: tokenizer_config.json has no added token",
            ));
        }
        // Everything is checked before the first edit.
        let mut ids = BTreeSet::new();
        let mut contents = BTreeSet::new();
        for (id, content) in &added {
            if content.is_empty() {
                return Err(Error::new(format!("vocab: added token {id} is empty")));
            }
            if *id as usize >= vocab_size {
                return Err(Error::new(format!(
                    "vocab: added token id {id} is outside the {vocab_size} ids of the model"
                )));
            }
            if !ids.insert(*id) || self.token(*id).is_some_and(|token| token != content) {
                return Err(Error::new(format!("vocab: duplicate token id {id}")));
            }
            if !contents.insert(content) || self.find_token(content).is_some_and(|at| at != *id) {
                return Err(Error::new(format!("vocab: duplicate token {content:?}")));
            }
        }
        self.sorted = OnceLock::new();
        for (id, content) in added {
            let index = id as usize;
            if self.tokens.len() <= index {
                self.tokens.resize(index + 1, None);
            }
            if self.tokens[index].is_none() {
                let start = self.text.len();
                self.text.push_str(&content);
                self.tokens[index] = Some((start, self.text.len()));
            }
            self.added.push(id);
        }
        Ok(())
    }

    /// The first added token in `text`, as its byte range and its id. The
    /// longest one wins at one position.
    pub(crate) fn next_added(&self, text: &str) -> Option<(usize, usize, u32)> {
        self.added
            .iter()
            .filter_map(|&id| {
                let token = self.token(id)?;
                let start = text.find(token)?;
                Some((start, start + token.len(), id))
            })
            .min_by_key(|&(start, end, _)| (start, Reverse(end)))
    }

    /// Number of ids the map covers, including a gap for a missing id.
    ///
    /// A complete vocabulary has this equal to the model vocabulary size; an
    /// id at or above it has no token string.
    pub fn token_count(&self) -> usize {
        self.tokens.len()
    }

    /// The id of an exact token string, if the map holds it: the lowest one
    /// when two ids have it.
    ///
    /// The encoders ask for every new piece of a text, found or not, so this is
    /// a binary search over the ids in the order of their strings.
    pub fn find_token(&self, token: &str) -> Option<u32> {
        let sorted = self.sorted.get_or_init(|| {
            let mut ids: Vec<u32> = (0..self.tokens.len() as u32)
                .filter(|&id| self.token(id).is_some())
                .collect();
            // Stable, so equal strings stay in the order of their ids.
            ids.sort_by_key(|&id| self.token(id));
            ids
        });
        let at = sorted.partition_point(|&id| self.token(id) < Some(token));
        sorted
            .get(at)
            .copied()
            .filter(|&id| self.token(id) == Some(token))
    }

    /// A fingerprint of the vocabulary.
    ///
    /// A cache that holds a mask of tokens must not hand it to another
    /// vocabulary. The fingerprint covers the token count and the bytes of the
    /// token strings, so two vocabularies with the same count but different
    /// tokens get different values and the cache is rebuilt.
    pub fn fingerprint(&self) -> u64 {
        let count = self.tokens.len().to_le_bytes();
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for byte in self.text.as_bytes().iter().chain(count.iter()) {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash
    }

    /// `true` when every id in `0..size` has a token string.
    ///
    /// The inverse map must be complete for the model vocabulary: a missing id
    /// would turn into an "unknown token" only when the model samples it.
    pub fn covers(&self, size: usize) -> bool {
        self.tokens.len() == size && self.tokens.iter().all(Option::is_some)
    }

    /// The token string of one id.
    pub fn token(&self, id: u32) -> Option<&str> {
        let (start, end) = self.tokens.get(id as usize).copied().flatten()?;
        self.text.get(start..end)
    }

    /// Drop the space SentencePiece writes before the first word of a text, as
    /// `llama_vocab::impl::detokenize` does: `text` is the start of an answer.
    /// A byte level vocabulary keeps it.
    pub fn trim_answer_start(&self, text: &mut Vec<u8>) {
        if !self.spm.is_empty() && text.first() == Some(&b' ') {
            text.remove(0);
        }
    }

    /// Decode token ids into the original bytes.
    ///
    /// A character in the byte-to-unicode table contributes its byte. A
    /// character outside it is not part of the byte-level alphabet: it is
    /// written as its own UTF-8 bytes and counted, so the runtime can report
    /// the fallback instead of applying it silently.
    pub fn decode(&self, ids: &[u32]) -> Result<Decoded> {
        let mut bytes = Vec::new();
        let mut outside_alphabet = 0usize;
        for &id in ids {
            if !self.spm.is_empty() {
                let mut one = Vec::new();
                if self.token_bytes_into(id, &mut one) {
                    bytes.append(&mut one);
                } else {
                    outside_alphabet += 1;
                }
                continue;
            }
            let token = self
                .token(id)
                .ok_or_else(|| Error::new(format!("vocab: unknown token id {id}")))?;
            for character in token.chars() {
                match character_to_byte(character) {
                    Some(byte) => bytes.push(byte),
                    None => {
                        outside_alphabet += 1;
                        let mut buffer = [0u8; 4];
                        bytes.extend_from_slice(character.encode_utf8(&mut buffer).as_bytes());
                    }
                }
            }
        }
        Ok(Decoded {
            bytes,
            outside_alphabet,
        })
    }

    /// The original bytes of one token id.
    ///
    /// The GPT-2 style byte level alphabet writes one character per byte, so
    /// every character of the token string maps back to its byte. `None` means
    /// the id has no token string or the string has a character outside that
    /// alphabet (a special token, for example), which a byte grammar cannot
    /// consume.
    pub fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        let mut bytes = Vec::new();
        self.token_bytes_into(id, &mut bytes).then_some(bytes)
    }

    /// Write the original bytes of one token id into `out`.
    ///
    /// `out` is cleared first. Returns `false` when the id has no token string
    /// or a character outside the byte level alphabet. The buffer form exists
    /// for [`crate::grammar::Grammar::allowed_tokens`], which tests every token
    /// of a vocabulary against one state.
    pub fn token_bytes_into(&self, id: u32, out: &mut Vec<u8>) -> bool {
        out.clear();
        let Some(token) = self.token(id) else {
            return false;
        };
        if !self.spm.is_empty() {
            if self.spm.get(id as usize) != Some(&true) {
                return false;
            }
            let byte = token
                .strip_prefix("<0x")
                .and_then(|rest| rest.strip_suffix('>'))
                .filter(|hex| hex.len() == 2)
                .and_then(|hex| u8::from_str_radix(hex, 16).ok());
            match byte {
                Some(byte) => out.push(byte),
                None => out.extend_from_slice(token.replace('\u{2581}', " ").as_bytes()),
            }
            return true;
        }
        for character in token.chars() {
            match character_to_byte(character) {
                Some(byte) => out.push(byte),
                None => {
                    out.clear();
                    return false;
                }
            }
        }
        true
    }
}

/// Read one JSON object and hand every member to `member`, which has to
/// consume the value.
fn members(
    scanner: &mut Scanner<'_>,
    mut member: impl FnMut(&str, &mut Scanner<'_>) -> Result<()>,
) -> Result<()> {
    scanner.skip_whitespace();
    scanner.expect(b'{')?;
    scanner.skip_whitespace();
    if scanner.peek() == Some(b'}') {
        return scanner.expect(b'}');
    }
    loop {
        scanner.skip_whitespace();
        let key = scanner.parse_string()?;
        scanner.skip_whitespace();
        scanner.expect(b':')?;
        scanner.skip_whitespace();
        member(&key, scanner)?;
        scanner.skip_whitespace();
        match scanner.bump()? {
            b',' => continue,
            b'}' => return Ok(()),
            _ => return Err(Error::new("vocab: expected ',' or '}'")),
        }
    }
}

/// The bytes of a decoded token sequence.
#[derive(Debug)]
pub struct Decoded {
    /// Raw bytes, ready to be interpreted as UTF-8 text.
    pub bytes: Vec<u8>,
    /// Characters that were not in the byte-level alphabet and were written
    /// as their own UTF-8 bytes.
    pub outside_alphabet: usize,
}

/// `true` when the byte is printed as itself in the GPT-2 table.
fn is_direct(byte: u8) -> bool {
    matches!(byte, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff)
}

/// The character a byte level tokenizer uses for one byte.
pub fn byte_to_character(byte: u8) -> char {
    if is_direct(byte) {
        return char::from(byte);
    }
    let mut offset = 0u32;
    for candidate in 0..byte {
        if !is_direct(candidate) {
            offset += 1;
        }
    }
    char::from_u32(0x100 + offset).unwrap_or(char::REPLACEMENT_CHARACTER)
}

/// The one character token string of one byte.
pub fn token_for_byte(byte: u8) -> String {
    let mut buffer = [0u8; 4];
    byte_to_character(byte).encode_utf8(&mut buffer).to_string()
}

/// The byte a character of the GPT-2 table stands for.
///
/// This is the inverse of [`byte_to_character`]: every byte has exactly one
/// character and every character produced by the table maps back to that byte.
/// `None` means the character is not part of the byte level alphabet.
pub fn character_to_byte(character: char) -> Option<u8> {
    let code = character as u32;
    if let Ok(byte) = u8::try_from(code) {
        if is_direct(byte) {
            return Some(byte);
        }
    }
    if !(0x100..=0x143).contains(&code) {
        return None;
    }
    let target = code - 0x100;
    let mut offset = 0u32;
    for byte in 0..=255u8 {
        if !is_direct(byte) {
            if offset == target {
                return Some(byte);
            }
            offset += 1;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{byte_to_character, character_to_byte, token_for_byte, Vocab};
    use std::path::{Path, PathBuf};

    #[test]
    fn an_answer_of_sentencepiece_starts_without_its_space() {
        let spm = Vocab::from_spm(["\u{2581}a"].into_iter(), &[true]).unwrap();
        let mut text = spm.token_bytes(0).unwrap();
        spm.trim_answer_start(&mut text);
        assert_eq!(text, b"a");
        let mut two = b"  a".to_vec();
        spm.trim_answer_start(&mut two);
        assert_eq!(two, b" a");
        let bpe = Vocab::from_tokens(["a"].into_iter(), Vec::new()).unwrap();
        let mut kept = b" a".to_vec();
        bpe.trim_answer_start(&mut kept);
        assert_eq!(kept, b" a");
    }

    #[test]
    fn a_token_is_found_by_its_string_and_the_lowest_id_wins() {
        let mut vocab = Vocab::from_tokens(["b", "a", "c", "a"].into_iter(), Vec::new()).unwrap();
        assert_eq!(vocab.find_token("a"), Some(1));
        assert_eq!(vocab.find_token("c"), Some(2));
        assert_eq!(vocab.find_token("d"), None);
        // The index is made again after an edit.
        vocab
            .add_tokens(br#"{"added_tokens_decoder":{"5":{"content":"d"}}}"#, 6)
            .unwrap();
        assert_eq!(vocab.find_token("d"), Some(5));
    }

    #[test]
    fn the_inverse_table_round_trips_every_byte() {
        for byte in 0..=255u8 {
            assert_eq!(character_to_byte(byte_to_character(byte)), Some(byte));
        }
        assert_eq!(character_to_byte('\u{0144}'), None);
    }

    #[test]
    fn the_inverse_map_reproduces_a_host_vocabulary() {
        let Some(path) = host_vocab() else {
            return;
        };
        let bytes = std::fs::read(&path).expect("the host vocabulary is readable");
        let vocab = Vocab::parse(&bytes).expect("the host vocabulary parses");
        let mut raw = Vec::new();
        let mut checked = 0usize;
        for index in 0..vocab.token_count() {
            let Ok(id) = u32::try_from(index) else {
                break;
            };
            let Some(token) = vocab.token(id) else {
                continue;
            };
            if !vocab.token_bytes_into(id, &mut raw) {
                continue;
            }
            let rebuilt: String = raw.iter().map(|&byte| byte_to_character(byte)).collect();
            assert_eq!(rebuilt, token, "token {id} does not round trip");
            checked += 1;
        }
        assert!(checked > 1000, "only {checked} tokens round tripped");
    }

    /// The vocabulary the native comparison uses, when this host has it.
    fn host_vocab() -> Option<PathBuf> {
        if let Ok(root) = std::env::var("RABBIT_INFER_ROOT") {
            let path = Path::new(&root).join("vocab.json");
            if path.is_file() {
                return Some(path);
            }
        }
        let home = std::env::var_os("HOME")?;
        let path = Path::new(&home)
            .join("rabbit")
            .join("artifacts")
            .join("model")
            .join("vocab.json");
        path.is_file().then_some(path)
    }

    #[test]
    fn every_byte_round_trips_through_the_table() {
        let mut ids = Vec::new();
        let mut json = String::from("{");
        for byte in 0..=255u8 {
            let token = token_for_byte(byte);
            ids.push(u32::from(byte));
            if byte != 0 {
                json.push(',');
            }
            json.push_str(&format!("\"{}\":{byte}", escape(&token)));
        }
        json.push('}');
        let vocab = Vocab::parse(json.as_bytes()).unwrap();
        let decoded = vocab.decode(&ids).unwrap();
        assert_eq!(decoded.bytes, (0..=255u8).collect::<Vec<u8>>());
        assert_eq!(decoded.outside_alphabet, 0);
    }

    #[test]
    fn parses_a_small_file_and_reports_unknown_ids() {
        let vocab = Vocab::parse(br#"{"\u0120":0,"a":2}"#).unwrap();
        assert_eq!(vocab.token(0), Some("\u{0120}"));
        assert_eq!(vocab.token(1), None);
        assert_eq!(vocab.token(2), Some("a"));
        assert_eq!(vocab.token(3), None);
        assert_eq!(vocab.decode(&[0, 2]).unwrap().bytes, vec![b' ', b'a']);
        assert!(vocab.decode(&[7]).is_err());
    }

    #[test]
    fn counts_characters_outside_the_byte_alphabet() {
        let vocab = Vocab::parse("{\"\u{0144}\":0}".as_bytes()).unwrap();
        let decoded = vocab.decode(&[0]).unwrap();
        assert_eq!(decoded.outside_alphabet, 1);
        assert_eq!(decoded.bytes, "\u{0144}".as_bytes());
    }

    #[test]
    fn covers_requires_every_id_in_range() {
        let vocab = Vocab::parse(br#"{"a":0,"b":2}"#).unwrap();
        assert!(!vocab.covers(3));
        let vocab = Vocab::parse(br#"{"a":0,"b":1}"#).unwrap();
        assert!(vocab.covers(2));
        assert!(!vocab.covers(3));
    }

    #[test]
    fn rejects_a_duplicate_id() {
        assert!(Vocab::parse(br#"{"a":0,"b":0}"#).is_err());
    }

    #[test]
    fn rejects_an_id_too_large_to_index() {
        for id in [super::MAX_TOKEN_IDS, usize::MAX] {
            let json = format!(r#"{{"a":{id}}}"#);
            assert!(Vocab::parse(json.as_bytes()).is_err(), "{id}");
        }
        let json = format!(r#"{{"a":{}}}"#, super::MAX_TOKEN_IDS - 1);
        assert!(Vocab::parse(json.as_bytes()).is_ok());
    }

    #[test]
    fn an_added_token_has_an_id_a_text_and_its_bytes() {
        let mut vocab = Vocab::parse(br#"{"a":0,"b":1}"#).unwrap();
        vocab
            .add_tokens(
                br#"{"x":[1],"added_tokens_decoder":{"2":{"content":"<s>","special":true}}}"#,
                3,
            )
            .unwrap();
        assert!(vocab.covers(3));
        assert_eq!(vocab.find_token("<s>"), Some(2));
        assert_eq!(vocab.decode(&[0, 2]).unwrap().bytes, b"a<s>");
        assert_eq!(vocab.next_added("ab<s>"), Some((2, 5, 2)));
    }

    #[test]
    fn rejects_added_tokens_that_are_missing_or_clash() {
        for config in [
            &br#"{}"#[..],
            br#"{"added_tokens_decoder":{}}"#,
            br#"{"added_tokens_decoder":{"0":{"content":"b"}}}"#,
            br#"{"added_tokens_decoder":{"1":{"special":true}}}"#,
        ] {
            let mut vocab = Vocab::parse(br#"{"a":0}"#).unwrap();
            assert!(vocab.add_tokens(config, 8).is_err(), "{config:?}");
        }
    }

    #[test]
    fn a_refused_config_leaves_the_vocabulary_as_it_was() {
        for second in [
            r#""8":{"content":"y"}"#,
            r#""4294967295":{"content":"y"}"#,
            r#""2":{"content":"x"}"#,
            r#""2":{"content":"a"}"#,
            r#""1":{"content":"y"}"#,
            r#""0":{"content":"y"}"#,
            r#""2":{"content":""}"#,
        ] {
            let config =
                format!(r#"{{"added_tokens_decoder":{{"1":{{"content":"x"}},{second}}}}}"#);
            let mut vocab = Vocab::parse(br#"{"a":0}"#).unwrap();
            let before = vocab.fingerprint();
            assert!(vocab.add_tokens(config.as_bytes(), 8).is_err(), "{second}");
            assert_eq!(vocab.token_count(), 1, "{second}");
            assert_eq!(vocab.fingerprint(), before, "{second}");
            assert_eq!(vocab.next_added("x"), None, "{second}");
        }
    }

    #[test]
    fn direct_bytes_keep_their_character() {
        assert_eq!(byte_to_character(b'!'), '!');
        assert_eq!(byte_to_character(b' '), '\u{0120}');
    }

    fn escape(token: &str) -> String {
        let mut out = String::new();
        for character in token.chars() {
            match character {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                _ => out.push(character),
            }
        }
        out
    }
}
