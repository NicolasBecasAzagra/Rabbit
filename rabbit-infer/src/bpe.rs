// SPDX-License-Identifier: GPL-2.0-only
//! The byte pair merge encoder.
//!
//! A checkpoint is trained on the pieces of its pre-tokenizer and on the
//! merges of its own `merges.txt`. A prompt that the caller builds at run time
//! reaches the model as text, so the runtime needs both halves to produce the
//! ids the reference tokenizer would produce.
//!
//! The default pre-tokenizer is the GPT-2 pattern
//!
//! ```text
//! 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//! ```
//!
//! written by hand because this crate has no dependencies. The alternatives are
//! tried in that order at every position, the character classes come from the
//! standard library (`char::is_alphabetic` stands for `\p{L}`, although it also
//! holds some marks, letter numbers and symbols, and `char::is_numeric` for
//! `\p{N}`), and `\s+(?!\S)` is a whitespace run whose look-ahead must not see a
//! non-space: a run that a word follows gives up its last space, which is what
//! makes the space join the next piece.
//!
//! A Qwen3 checkpoint uses the Qwen2 pattern of its `tokenizer.json`
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//! ```
//!
//! whose `\p{L}` and `\p{N}` are the tables at the end of this file, taken from
//! the regex engine of the reference tokenizer. The added tokens of the
//! vocabulary, such as `<|im_start|>`, are one id each: the text is split on
//! them before the pattern runs. The reference also applies NFC to the text; the
//! encoder does not.
//!
//! Every piece is then written in the byte level alphabet of the runtime
//! ([`crate::vocab::byte_to_character`]), a byte that is printable stays
//! itself, and every other byte becomes one character outside ASCII. The
//! checkpoint writes its merges in that alphabet, so a pair is compared as the
//! bytes of the two symbols.
//!
//! ## Storage of the merges
//!
//! A checkpoint has tens of thousands of merges and the guest gives the
//! program a small heap, so the table is not one `String` per merge. It is one
//! flat buffer with an index: the records are stored back to back in rank
//! order, the index holds the offset of every record plus the length of its
//! first side, and a second index lists the ranks sorted by pair, which is what
//! the binary search reads. A pair of a few bytes therefore costs its bytes
//! plus ten bytes of index, and the whole table costs four allocations.
//!
//! For `SmolLM2-135M`, whose file has 48,900 merges, the records take 417,477
//! bytes, the offsets 195,604, the first side lengths 97,800 and the sorted
//! ranks 195,600: 906,481 bytes, about 885 KiB, in four allocations.

use core::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap};

use crate::config::Architecture;
use crate::error::{Error, Result};
use crate::vocab::{byte_to_character, Vocab};

/// The contractions of the pattern, in the order it tries them.
const CONTRACTIONS: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];

/// The pattern that splits a text before the merges run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PreTokenizer {
    /// The GPT-2 pattern.
    #[default]
    Gpt2,
    /// The pattern of a Qwen2 or Qwen3 `tokenizer.json`.
    Qwen2,
    /// Every digit alone, then the GPT-2 pattern, as SmolLM is split.
    Smollm,
    /// The pattern of Llama 3 (`llama-bpe`): up to three digits together, and a
    /// piece that is itself a token is not merged.
    Llama3,
}

impl From<Architecture> for PreTokenizer {
    fn from(architecture: Architecture) -> Self {
        match architecture {
            Architecture::Llama => Self::Gpt2,
            Architecture::Qwen2 | Architecture::Qwen3 => Self::Qwen2,
        }
    }
}

/// The merges of a checkpoint.
pub struct Bpe {
    /// The pattern [`Bpe::encode`] splits with.
    pre_tokenizer: PreTokenizer,
    /// Every pair record, `first second`, in rank order, without the newline.
    records: Vec<u8>,
    /// Offset of every record in `records`, plus one past the last record.
    starts: Vec<u32>,
    /// Length of the first side of every record.
    first: Vec<u16>,
    /// Every rank, ordered by the bytes of its record.
    sorted: Vec<u32>,
}

impl Bpe {
    /// Parse the merges of a checkpoint.
    ///
    /// The file is the GPT-2 format: an optional `#version: 0.2` line, then one
    /// pair per line, two strings separated by one space. The rank of a pair is
    /// its line in the file, counted from zero after the header. The bytes are
    /// not interpreted as text: a pair is compared as bytes, so a malformed
    /// UTF-8 line cannot make the parser fail.
    pub fn new(merges: &[u8]) -> Result<Self> {
        let mut records = Vec::with_capacity(merges.len());
        let mut starts: Vec<u32> = Vec::with_capacity(merges.len() / 8 + 2);
        let mut first: Vec<u16> = Vec::with_capacity(merges.len() / 8 + 1);
        starts.push(0);

        for (index, line) in merges.split(|byte| *byte == b'\n').enumerate() {
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            if line.is_empty() {
                continue;
            }
            if index == 0 && line.starts_with(b"#") {
                continue;
            }
            let Some(space) = line.iter().position(|byte| *byte == b' ') else {
                return Err(Error::new(format!(
                    "bpe: merges line {} has no separator",
                    index + 1
                )));
            };
            if space == 0 || space + 1 == line.len() || line[space + 1..].contains(&b' ') {
                return Err(Error::new(format!(
                    "bpe: merges line {} is not two tokens",
                    index + 1
                )));
            }
            let Ok(first_length) = u16::try_from(space) else {
                return Err(Error::new(format!(
                    "bpe: merges line {} has a token longer than 65535 bytes",
                    index + 1
                )));
            };
            records.extend_from_slice(line);
            let Ok(end) = u32::try_from(records.len()) else {
                return Err(Error::new("bpe: the merges file is larger than 4 GiB"));
            };
            starts.push(end);
            first.push(first_length);
        }

        let count = u32::try_from(first.len())
            .map_err(|_| Error::new("bpe: the merges file has more than 2^32 pairs"))?;
        let mut sorted: Vec<u32> = (0..count).collect();
        sorted.sort_unstable_by(|left, right| {
            record(&records, &starts, *left).cmp(record(&records, &starts, *right))
        });
        for pair in sorted.windows(2) {
            let left = record(&records, &starts, pair[0]);
            let right = record(&records, &starts, pair[1]);
            if left == right {
                return Err(Error::new(format!(
                    "bpe: duplicate merge {}",
                    String::from_utf8_lossy(left)
                )));
            }
        }

        Ok(Self {
            pre_tokenizer: PreTokenizer::Gpt2,
            records,
            starts,
            first,
            sorted,
        })
    }

    /// The same merges behind another pre-tokenizer.
    pub fn with_pre_tokenizer(mut self, pre_tokenizer: PreTokenizer) -> Self {
        self.pre_tokenizer = pre_tokenizer;
        self
    }

    /// Encode text into the token ids of `vocab`.
    ///
    /// The text is split on the added tokens of `vocab`, then by the
    /// pre-tokenizer, every piece is written in the byte level alphabet, the merge loop joins symbols while a pair has a
    /// rank, and every symbol that is left is looked up in the vocabulary. A
    /// vocabulary without the token of a final symbol is an error: the model
    /// would read a conversation the caller never wrote.
    pub fn encode(&self, vocab: &Vocab, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut rest = text;
        while let Some((start, end, id)) = vocab.next_added(rest) {
            self.encode_plain(vocab, &rest[..start], &mut ids)?;
            ids.push(id);
            rest = &rest[end..];
        }
        self.encode_plain(vocab, rest, &mut ids)?;
        Ok(ids)
    }

    /// Encode text that must not name an added token, such as the content of a
    /// chat message: one written inside it becomes ordinary tokens.
    pub fn encode_literal(&self, vocab: &Vocab, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        self.encode_plain(vocab, text, &mut ids)?;
        Ok(ids)
    }

    /// Append the ids of a text without splitting it on added tokens.
    fn encode_plain(&self, vocab: &Vocab, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        let alphabet: [char; 256] = core::array::from_fn(|byte| byte_to_character(byte as u8));
        let mut piece = String::new();
        let mut symbols = Vec::new();
        // [`Vocab::find_token`] reads the whole vocabulary, and a long text asks
        // for the same symbols again and again.
        let mut known: BTreeMap<String, u32> = BTreeMap::new();

        for (start, end) in pieces(text, self.pre_tokenizer) {
            piece.clear();
            for byte in &text.as_bytes()[start..end] {
                piece.push(alphabet[*byte as usize]);
            }
            // `ignore_merges` of `llama.cpp`: a piece that is a token is that
            // token, whether the merges reach it or not.
            if self.pre_tokenizer == PreTokenizer::Llama3 {
                let whole = match known.get(&piece) {
                    Some(&id) => Some(id),
                    None => vocab.find_token(&piece),
                };
                if let Some(id) = whole {
                    known.insert(piece.clone(), id);
                    ids.push(id);
                    continue;
                }
            }
            self.merge(&piece, &mut symbols);
            ids.reserve(symbols.len());
            for &(symbol_start, symbol_end) in &symbols {
                let token = &piece[symbol_start..symbol_end];
                let id = match known.get(token) {
                    Some(&id) => id,
                    None => {
                        let id = vocab.find_token(token).ok_or_else(|| {
                            Error::new(format!("bpe: the vocabulary has no token for {token:?}"))
                        })?;
                        known.insert(token.to_string(), id);
                        id
                    }
                };
                ids.push(id);
            }
        }
        Ok(())
    }

    /// The rank of a pair, when the table holds it.
    fn rank(&self, first: &[u8], second: &[u8]) -> Option<u32> {
        let mut low = 0usize;
        let mut high = self.sorted.len();
        while low < high {
            let middle = low + (high - low) / 2;
            let rank = self.sorted[middle];
            let ordering = match self.sides(rank) {
                Some((stored_first, stored_second)) => stored_first
                    .cmp(first)
                    .then_with(|| stored_second.cmp(second)),
                None => Ordering::Less,
            };
            match ordering {
                Ordering::Less => low = middle + 1,
                Ordering::Greater => high = middle,
                Ordering::Equal => return Some(rank),
            }
        }
        None
    }

    /// Join the adjacent pair with the lowest rank, the leftmost of them when
    /// it stands in several places, until no pair has one.
    ///
    /// `symbols` is refilled with the byte ranges of the symbols that are left,
    /// so a merged symbol is always one range of `piece` and the concatenation
    /// is never copied.
    ///
    /// The pairs that have a rank wait in a heap, and a merge asks only for the
    /// two pairs it made, so a long piece costs `n log n` and not the square of
    /// its length. A pair that a merge took apart stays in the heap and is
    /// dropped when it comes out: its symbols no longer end where they did.
    fn merge(&self, piece: &str, symbols: &mut Vec<(usize, usize)>) {
        symbols.clear();
        symbols.extend(
            piece
                .char_indices()
                .map(|(at, character)| (at, at + character.len_utf8())),
        );
        let count = symbols.len();
        if count < 2 {
            return;
        }
        let bytes = piece.as_bytes();
        // The symbols that are left, as a list over the vector: `count` is past
        // the last one, and a symbol that was joined to its left is empty.
        let mut next: Vec<usize> = (1..=count).collect();
        let mut previous: Vec<usize> = (0..count).map(|at| at.saturating_sub(1)).collect();
        // Lowest rank first, then the leftmost: (rank, left symbol, end of the pair).
        let mut pairs = BinaryHeap::new();
        let ranked = |symbols: &[(usize, usize)], left: usize, right: usize| {
            let (start, middle) = symbols[left];
            let end = symbols[right].1;
            let rank = self.rank(&bytes[start..middle], &bytes[middle..end])?;
            Some(Reverse((rank, left, end)))
        };
        pairs.extend((1..count).filter_map(|right| ranked(symbols, right - 1, right)));
        while let Some(Reverse((_, left, end))) = pairs.pop() {
            let right = next[left];
            let joined_to_its_left = symbols[left].0 == symbols[left].1;
            if joined_to_its_left || right == count || symbols[right].1 != end {
                continue;
            }
            symbols[left].1 = end;
            symbols[right] = (end, end);
            let after = next[right];
            next[left] = after;
            if after < count {
                previous[after] = left;
                if let Some(pair) = ranked(symbols, left, after) {
                    pairs.push(pair);
                }
            }
            if left > 0 {
                if let Some(pair) = ranked(symbols, previous[left], left) {
                    pairs.push(pair);
                }
            }
        }
        symbols.retain(|&(start, end)| start < end);
    }

    /// The record of one rank.
    fn record(&self, rank: u32) -> &[u8] {
        record(&self.records, &self.starts, rank)
    }

    /// The two sides of the record of one rank, when the index is consistent.
    fn sides(&self, rank: u32) -> Option<(&[u8], &[u8])> {
        let record = self.record(rank);
        let length = usize::from(*self.first.get(rank as usize)?);
        if record.get(length) != Some(&b' ') {
            return None;
        }
        Some((record.get(..length)?, record.get(length + 1..)?))
    }
}

/// One record of the flat buffer, `first second`, without the newline.
fn record<'a>(records: &'a [u8], starts: &[u32], rank: u32) -> &'a [u8] {
    let start = starts.get(rank as usize).copied().unwrap_or(0) as usize;
    let end = starts.get(rank as usize + 1).copied().unwrap_or(0) as usize;
    records.get(start..end).unwrap_or(&[])
}

/// The byte ranges of the pieces of `text`.
fn pieces(text: &str, pre_tokenizer: PreTokenizer) -> Vec<(usize, usize)> {
    let next = match pre_tokenizer {
        PreTokenizer::Smollm => return smollm_pieces(text),
        PreTokenizer::Gpt2 => next_piece,
        PreTokenizer::Qwen2 => next_qwen2_piece,
        PreTokenizer::Llama3 => next_llama3_piece,
    };
    let mut pieces = Vec::new();
    let mut at = 0usize;
    while at < text.len() {
        let end = next(text, at);
        pieces.push((at, end));
        at = end;
    }
    pieces
}

/// Every digit is a piece, and the GPT-2 pattern splits what is between two of
/// them on its own, so that its look-ahead does not see past a digit.
fn smollm_pieces(text: &str) -> Vec<(usize, usize)> {
    let mut split = Vec::new();
    let mut from = 0;
    let plain = |from: usize, to: usize, split: &mut Vec<(usize, usize)>| {
        split.extend(
            pieces(&text[from..to], PreTokenizer::Gpt2)
                .into_iter()
                .map(|(start, end)| (from + start, from + end)),
        );
    };
    for (at, digit) in text.char_indices().filter(|(_, c)| c.is_numeric()) {
        plain(from, at, &mut split);
        from = at + digit.len_utf8();
        split.push((at, from));
    }
    plain(from, text.len(), &mut split);
    split
}

/// The end of the GPT-2 piece that starts at `at`.
///
/// The alternatives run in the order of the pattern. The optional space is
/// ASCII: a tab or a non-breaking space is whitespace, not the space the
/// pattern can keep.
fn next_piece(text: &str, at: usize) -> usize {
    let rest = &text[at..];
    for contraction in CONTRACTIONS {
        if rest.starts_with(contraction) {
            return at + contraction.len();
        }
    }
    let after_space = if char_at(text, at) == Some(' ') {
        at + 1
    } else {
        at
    };
    for member in [is_letter, is_number, is_other] {
        let end = run_end(text, after_space, member);
        if end > after_space {
            return end;
        }
    }

    // `\s+(?!\S)`: a greedy run that gives its last space back when a word
    // follows, because the look-ahead must not see a non-space there.
    let mut end = at;
    let mut last = at;
    while let Some(character) = char_at(text, end) {
        if !character.is_whitespace() {
            break;
        }
        last = end;
        end += character.len_utf8();
    }
    if end == text.len() {
        return end;
    }
    if last > at {
        return last;
    }
    if end > at {
        // `\s+` with one whitespace character before a word.
        return end;
    }

    // Every character is a letter, a number, whitespace or something else, so
    // one of the alternatives always matches. Keep the fallback total anyway.
    match char_at(text, at) {
        Some(character) => at + character.len_utf8(),
        None => text.len(),
    }
}

/// The end of the Qwen2 piece that starts at `at`.
fn next_qwen2_piece(text: &str, at: usize) -> usize {
    // `(?i:'s|'t|'re|'ve|'m|'ll|'d)`
    match contraction_end(text, at) {
        Some(end) => end,
        None => next_word_piece(text, at, 1),
    }
}

/// The end of the Llama 3 piece that starts at `at`, by the expression of
/// `LLAMA_VOCAB_PRE_TYPE_LLAMA3` of `llama-vocab.cpp`: its contractions are
/// `'[sS]` and so on, ASCII only, and its digits `\p{N}{1,3}`.
fn next_llama3_piece(text: &str, at: usize) -> usize {
    let rest = &text.as_bytes()[at..];
    let contraction = CONTRACTIONS.iter().find(|contraction| {
        rest.get(..contraction.len())
            .is_some_and(|start| start.eq_ignore_ascii_case(contraction.as_bytes()))
    });
    match contraction {
        Some(contraction) => at + contraction.len(),
        None => next_word_piece(text, at, 3),
    }
}

/// The alternatives Qwen2 and Llama 3 share after the contractions, with at
/// most `digits` numbers in one piece.
fn next_word_piece(text: &str, at: usize, digits: usize) -> usize {
    let Some(first) = char_at(text, at) else {
        return text.len();
    };
    let after_first = at + first.len_utf8();

    // `[^\r\n\p{L}\p{N}]?\p{L}+`
    let prefixed = !is_newline(first) && !is_qwen2_letter(first) && !is_qwen2_number(first);
    let word = if prefixed { after_first } else { at };
    let end = run_end(text, word, is_qwen2_letter);
    if end > word {
        return end;
    }
    // `\p{N}`, or up to `digits` of them.
    if is_qwen2_number(first) {
        return text[at..]
            .char_indices()
            .take(digits)
            .take_while(|&(_, c)| is_qwen2_number(c))
            .last()
            .map_or(after_first, |(last, c)| at + last + c.len_utf8());
    }
    // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
    let after_space = if first == ' ' { after_first } else { at };
    let end = run_end(text, after_space, is_qwen2_other);
    if end > after_space {
        return run_end(text, end, is_newline);
    }

    // Only whitespace is left. `\s*[\r\n]+` ends after the last newline of the
    // run, and `\s+(?!\S)|\s+` take the run as the GPT-2 pattern does.
    let end = run_end(text, at, char::is_whitespace);
    let Some(run) = text.get(at..end) else {
        return after_first;
    };
    if let Some(newline) = run.rfind(is_newline) {
        return at + newline + 1;
    }
    match run.char_indices().next_back() {
        Some((last, _)) if last > 0 && end < text.len() => at + last,
        Some(_) => end,
        None => after_first,
    }
}

/// The end of the contraction at `at`, in either case.
///
/// The case folding of the reference also reads U+017F, the long s, as `s`.
fn contraction_end(text: &str, at: usize) -> Option<usize> {
    CONTRACTIONS.iter().find_map(|contraction| {
        let mut characters = text.get(at..)?.chars();
        let mut end = at;
        for expected in contraction.chars() {
            let character = characters.next()?;
            let folded = match character {
                '\u{17f}' => 's',
                _ => character.to_ascii_lowercase(),
            };
            if folded != expected {
                return None;
            }
            end += character.len_utf8();
        }
        Some(end)
    })
}

/// The character at one byte offset of `text`, which must be a boundary.
fn char_at(text: &str, at: usize) -> Option<char> {
    text.get(at..)?.chars().next()
}

/// The end of the run of characters of `member` that starts at `at`.
fn run_end(text: &str, at: usize, member: fn(char) -> bool) -> usize {
    let mut end = at;
    while let Some(character) = char_at(text, end) {
        if !member(character) {
            break;
        }
        end += character.len_utf8();
    }
    end
}

/// `\p{L}`.
fn is_letter(character: char) -> bool {
    character.is_alphabetic()
}

/// `\p{N}`.
fn is_number(character: char) -> bool {
    character.is_numeric()
}

/// `[^\s\p{L}\p{N}]`.
fn is_other(character: char) -> bool {
    !character.is_whitespace() && !character.is_alphabetic() && !character.is_numeric()
}

/// `\r` or `\n`.
fn is_newline(character: char) -> bool {
    matches!(character, '\r' | '\n')
}

/// `\p{L}` of the Qwen2 pattern.
fn is_qwen2_letter(character: char) -> bool {
    in_ranges(&LETTERS, character)
}

/// `\p{N}` of the Qwen2 pattern.
fn is_qwen2_number(character: char) -> bool {
    in_ranges(&NUMBERS, character)
}

/// `[^\s\p{L}\p{N}]` of the Qwen2 pattern.
fn is_qwen2_other(character: char) -> bool {
    !character.is_whitespace() && !is_qwen2_letter(character) && !is_qwen2_number(character)
}

/// `true` when one of the sorted ranges holds the character.
fn in_ranges(ranges: &[(u32, u32)], character: char) -> bool {
    let code = u32::from(character);
    let after = ranges.partition_point(|&(first, _)| first <= code);
    ranges[..after]
        .last()
        .is_some_and(|&(_, last)| code <= last)
}

/// `\p{L}` of the reference tokenizer, as ranges of code points.
#[rustfmt::skip]
const LETTERS: [(u32, u32); 677] = [
    (0x41, 0x5a), (0x61, 0x7a), (0xaa, 0xaa), (0xb5, 0xb5), (0xba, 0xba),
    (0xc0, 0xd6), (0xd8, 0xf6), (0xf8, 0x2c1), (0x2c6, 0x2d1), (0x2e0, 0x2e4),
    (0x2ec, 0x2ec), (0x2ee, 0x2ee), (0x370, 0x374), (0x376, 0x377), (0x37a, 0x37d),
    (0x37f, 0x37f), (0x386, 0x386), (0x388, 0x38a), (0x38c, 0x38c), (0x38e, 0x3a1),
    (0x3a3, 0x3f5), (0x3f7, 0x481), (0x48a, 0x52f), (0x531, 0x556), (0x559, 0x559),
    (0x560, 0x588), (0x5d0, 0x5ea), (0x5ef, 0x5f2), (0x620, 0x64a), (0x66e, 0x66f),
    (0x671, 0x6d3), (0x6d5, 0x6d5), (0x6e5, 0x6e6), (0x6ee, 0x6ef), (0x6fa, 0x6fc),
    (0x6ff, 0x6ff), (0x710, 0x710), (0x712, 0x72f), (0x74d, 0x7a5), (0x7b1, 0x7b1),
    (0x7ca, 0x7ea), (0x7f4, 0x7f5), (0x7fa, 0x7fa), (0x800, 0x815), (0x81a, 0x81a),
    (0x824, 0x824), (0x828, 0x828), (0x840, 0x858), (0x860, 0x86a), (0x870, 0x887),
    (0x889, 0x88e), (0x8a0, 0x8c9), (0x904, 0x939), (0x93d, 0x93d), (0x950, 0x950),
    (0x958, 0x961), (0x971, 0x980), (0x985, 0x98c), (0x98f, 0x990), (0x993, 0x9a8),
    (0x9aa, 0x9b0), (0x9b2, 0x9b2), (0x9b6, 0x9b9), (0x9bd, 0x9bd), (0x9ce, 0x9ce),
    (0x9dc, 0x9dd), (0x9df, 0x9e1), (0x9f0, 0x9f1), (0x9fc, 0x9fc), (0xa05, 0xa0a),
    (0xa0f, 0xa10), (0xa13, 0xa28), (0xa2a, 0xa30), (0xa32, 0xa33), (0xa35, 0xa36),
    (0xa38, 0xa39), (0xa59, 0xa5c), (0xa5e, 0xa5e), (0xa72, 0xa74), (0xa85, 0xa8d),
    (0xa8f, 0xa91), (0xa93, 0xaa8), (0xaaa, 0xab0), (0xab2, 0xab3), (0xab5, 0xab9),
    (0xabd, 0xabd), (0xad0, 0xad0), (0xae0, 0xae1), (0xaf9, 0xaf9), (0xb05, 0xb0c),
    (0xb0f, 0xb10), (0xb13, 0xb28), (0xb2a, 0xb30), (0xb32, 0xb33), (0xb35, 0xb39),
    (0xb3d, 0xb3d), (0xb5c, 0xb5d), (0xb5f, 0xb61), (0xb71, 0xb71), (0xb83, 0xb83),
    (0xb85, 0xb8a), (0xb8e, 0xb90), (0xb92, 0xb95), (0xb99, 0xb9a), (0xb9c, 0xb9c),
    (0xb9e, 0xb9f), (0xba3, 0xba4), (0xba8, 0xbaa), (0xbae, 0xbb9), (0xbd0, 0xbd0),
    (0xc05, 0xc0c), (0xc0e, 0xc10), (0xc12, 0xc28), (0xc2a, 0xc39), (0xc3d, 0xc3d),
    (0xc58, 0xc5a), (0xc5d, 0xc5d), (0xc60, 0xc61), (0xc80, 0xc80), (0xc85, 0xc8c),
    (0xc8e, 0xc90), (0xc92, 0xca8), (0xcaa, 0xcb3), (0xcb5, 0xcb9), (0xcbd, 0xcbd),
    (0xcdd, 0xcde), (0xce0, 0xce1), (0xcf1, 0xcf2), (0xd04, 0xd0c), (0xd0e, 0xd10),
    (0xd12, 0xd3a), (0xd3d, 0xd3d), (0xd4e, 0xd4e), (0xd54, 0xd56), (0xd5f, 0xd61),
    (0xd7a, 0xd7f), (0xd85, 0xd96), (0xd9a, 0xdb1), (0xdb3, 0xdbb), (0xdbd, 0xdbd),
    (0xdc0, 0xdc6), (0xe01, 0xe30), (0xe32, 0xe33), (0xe40, 0xe46), (0xe81, 0xe82),
    (0xe84, 0xe84), (0xe86, 0xe8a), (0xe8c, 0xea3), (0xea5, 0xea5), (0xea7, 0xeb0),
    (0xeb2, 0xeb3), (0xebd, 0xebd), (0xec0, 0xec4), (0xec6, 0xec6), (0xedc, 0xedf),
    (0xf00, 0xf00), (0xf40, 0xf47), (0xf49, 0xf6c), (0xf88, 0xf8c), (0x1000, 0x102a),
    (0x103f, 0x103f), (0x1050, 0x1055), (0x105a, 0x105d), (0x1061, 0x1061), (0x1065, 0x1066),
    (0x106e, 0x1070), (0x1075, 0x1081), (0x108e, 0x108e), (0x10a0, 0x10c5), (0x10c7, 0x10c7),
    (0x10cd, 0x10cd), (0x10d0, 0x10fa), (0x10fc, 0x1248), (0x124a, 0x124d), (0x1250, 0x1256),
    (0x1258, 0x1258), (0x125a, 0x125d), (0x1260, 0x1288), (0x128a, 0x128d), (0x1290, 0x12b0),
    (0x12b2, 0x12b5), (0x12b8, 0x12be), (0x12c0, 0x12c0), (0x12c2, 0x12c5), (0x12c8, 0x12d6),
    (0x12d8, 0x1310), (0x1312, 0x1315), (0x1318, 0x135a), (0x1380, 0x138f), (0x13a0, 0x13f5),
    (0x13f8, 0x13fd), (0x1401, 0x166c), (0x166f, 0x167f), (0x1681, 0x169a), (0x16a0, 0x16ea),
    (0x16f1, 0x16f8), (0x1700, 0x1711), (0x171f, 0x1731), (0x1740, 0x1751), (0x1760, 0x176c),
    (0x176e, 0x1770), (0x1780, 0x17b3), (0x17d7, 0x17d7), (0x17dc, 0x17dc), (0x1820, 0x1878),
    (0x1880, 0x1884), (0x1887, 0x18a8), (0x18aa, 0x18aa), (0x18b0, 0x18f5), (0x1900, 0x191e),
    (0x1950, 0x196d), (0x1970, 0x1974), (0x1980, 0x19ab), (0x19b0, 0x19c9), (0x1a00, 0x1a16),
    (0x1a20, 0x1a54), (0x1aa7, 0x1aa7), (0x1b05, 0x1b33), (0x1b45, 0x1b4c), (0x1b83, 0x1ba0),
    (0x1bae, 0x1baf), (0x1bba, 0x1be5), (0x1c00, 0x1c23), (0x1c4d, 0x1c4f), (0x1c5a, 0x1c7d),
    (0x1c80, 0x1c8a), (0x1c90, 0x1cba), (0x1cbd, 0x1cbf), (0x1ce9, 0x1cec), (0x1cee, 0x1cf3),
    (0x1cf5, 0x1cf6), (0x1cfa, 0x1cfa), (0x1d00, 0x1dbf), (0x1e00, 0x1f15), (0x1f18, 0x1f1d),
    (0x1f20, 0x1f45), (0x1f48, 0x1f4d), (0x1f50, 0x1f57), (0x1f59, 0x1f59), (0x1f5b, 0x1f5b),
    (0x1f5d, 0x1f5d), (0x1f5f, 0x1f7d), (0x1f80, 0x1fb4), (0x1fb6, 0x1fbc), (0x1fbe, 0x1fbe),
    (0x1fc2, 0x1fc4), (0x1fc6, 0x1fcc), (0x1fd0, 0x1fd3), (0x1fd6, 0x1fdb), (0x1fe0, 0x1fec),
    (0x1ff2, 0x1ff4), (0x1ff6, 0x1ffc), (0x2071, 0x2071), (0x207f, 0x207f), (0x2090, 0x209c),
    (0x2102, 0x2102), (0x2107, 0x2107), (0x210a, 0x2113), (0x2115, 0x2115), (0x2119, 0x211d),
    (0x2124, 0x2124), (0x2126, 0x2126), (0x2128, 0x2128), (0x212a, 0x212d), (0x212f, 0x2139),
    (0x213c, 0x213f), (0x2145, 0x2149), (0x214e, 0x214e), (0x2183, 0x2184), (0x2c00, 0x2ce4),
    (0x2ceb, 0x2cee), (0x2cf2, 0x2cf3), (0x2d00, 0x2d25), (0x2d27, 0x2d27), (0x2d2d, 0x2d2d),
    (0x2d30, 0x2d67), (0x2d6f, 0x2d6f), (0x2d80, 0x2d96), (0x2da0, 0x2da6), (0x2da8, 0x2dae),
    (0x2db0, 0x2db6), (0x2db8, 0x2dbe), (0x2dc0, 0x2dc6), (0x2dc8, 0x2dce), (0x2dd0, 0x2dd6),
    (0x2dd8, 0x2dde), (0x2e2f, 0x2e2f), (0x3005, 0x3006), (0x3031, 0x3035), (0x303b, 0x303c),
    (0x3041, 0x3096), (0x309d, 0x309f), (0x30a1, 0x30fa), (0x30fc, 0x30ff), (0x3105, 0x312f),
    (0x3131, 0x318e), (0x31a0, 0x31bf), (0x31f0, 0x31ff), (0x3400, 0x4dbf), (0x4e00, 0xa48c),
    (0xa4d0, 0xa4fd), (0xa500, 0xa60c), (0xa610, 0xa61f), (0xa62a, 0xa62b), (0xa640, 0xa66e),
    (0xa67f, 0xa69d), (0xa6a0, 0xa6e5), (0xa717, 0xa71f), (0xa722, 0xa788), (0xa78b, 0xa7cd),
    (0xa7d0, 0xa7d1), (0xa7d3, 0xa7d3), (0xa7d5, 0xa7dc), (0xa7f2, 0xa801), (0xa803, 0xa805),
    (0xa807, 0xa80a), (0xa80c, 0xa822), (0xa840, 0xa873), (0xa882, 0xa8b3), (0xa8f2, 0xa8f7),
    (0xa8fb, 0xa8fb), (0xa8fd, 0xa8fe), (0xa90a, 0xa925), (0xa930, 0xa946), (0xa960, 0xa97c),
    (0xa984, 0xa9b2), (0xa9cf, 0xa9cf), (0xa9e0, 0xa9e4), (0xa9e6, 0xa9ef), (0xa9fa, 0xa9fe),
    (0xaa00, 0xaa28), (0xaa40, 0xaa42), (0xaa44, 0xaa4b), (0xaa60, 0xaa76), (0xaa7a, 0xaa7a),
    (0xaa7e, 0xaaaf), (0xaab1, 0xaab1), (0xaab5, 0xaab6), (0xaab9, 0xaabd), (0xaac0, 0xaac0),
    (0xaac2, 0xaac2), (0xaadb, 0xaadd), (0xaae0, 0xaaea), (0xaaf2, 0xaaf4), (0xab01, 0xab06),
    (0xab09, 0xab0e), (0xab11, 0xab16), (0xab20, 0xab26), (0xab28, 0xab2e), (0xab30, 0xab5a),
    (0xab5c, 0xab69), (0xab70, 0xabe2), (0xac00, 0xd7a3), (0xd7b0, 0xd7c6), (0xd7cb, 0xd7fb),
    (0xf900, 0xfa6d), (0xfa70, 0xfad9), (0xfb00, 0xfb06), (0xfb13, 0xfb17), (0xfb1d, 0xfb1d),
    (0xfb1f, 0xfb28), (0xfb2a, 0xfb36), (0xfb38, 0xfb3c), (0xfb3e, 0xfb3e), (0xfb40, 0xfb41),
    (0xfb43, 0xfb44), (0xfb46, 0xfbb1), (0xfbd3, 0xfd3d), (0xfd50, 0xfd8f), (0xfd92, 0xfdc7),
    (0xfdf0, 0xfdfb), (0xfe70, 0xfe74), (0xfe76, 0xfefc), (0xff21, 0xff3a), (0xff41, 0xff5a),
    (0xff66, 0xffbe), (0xffc2, 0xffc7), (0xffca, 0xffcf), (0xffd2, 0xffd7), (0xffda, 0xffdc),
    (0x10000, 0x1000b), (0x1000d, 0x10026), (0x10028, 0x1003a), (0x1003c, 0x1003d), (0x1003f, 0x1004d),
    (0x10050, 0x1005d), (0x10080, 0x100fa), (0x10280, 0x1029c), (0x102a0, 0x102d0), (0x10300, 0x1031f),
    (0x1032d, 0x10340), (0x10342, 0x10349), (0x10350, 0x10375), (0x10380, 0x1039d), (0x103a0, 0x103c3),
    (0x103c8, 0x103cf), (0x10400, 0x1049d), (0x104b0, 0x104d3), (0x104d8, 0x104fb), (0x10500, 0x10527),
    (0x10530, 0x10563), (0x10570, 0x1057a), (0x1057c, 0x1058a), (0x1058c, 0x10592), (0x10594, 0x10595),
    (0x10597, 0x105a1), (0x105a3, 0x105b1), (0x105b3, 0x105b9), (0x105bb, 0x105bc), (0x105c0, 0x105f3),
    (0x10600, 0x10736), (0x10740, 0x10755), (0x10760, 0x10767), (0x10780, 0x10785), (0x10787, 0x107b0),
    (0x107b2, 0x107ba), (0x10800, 0x10805), (0x10808, 0x10808), (0x1080a, 0x10835), (0x10837, 0x10838),
    (0x1083c, 0x1083c), (0x1083f, 0x10855), (0x10860, 0x10876), (0x10880, 0x1089e), (0x108e0, 0x108f2),
    (0x108f4, 0x108f5), (0x10900, 0x10915), (0x10920, 0x10939), (0x10980, 0x109b7), (0x109be, 0x109bf),
    (0x10a00, 0x10a00), (0x10a10, 0x10a13), (0x10a15, 0x10a17), (0x10a19, 0x10a35), (0x10a60, 0x10a7c),
    (0x10a80, 0x10a9c), (0x10ac0, 0x10ac7), (0x10ac9, 0x10ae4), (0x10b00, 0x10b35), (0x10b40, 0x10b55),
    (0x10b60, 0x10b72), (0x10b80, 0x10b91), (0x10c00, 0x10c48), (0x10c80, 0x10cb2), (0x10cc0, 0x10cf2),
    (0x10d00, 0x10d23), (0x10d4a, 0x10d65), (0x10d6f, 0x10d85), (0x10e80, 0x10ea9), (0x10eb0, 0x10eb1),
    (0x10ec2, 0x10ec4), (0x10f00, 0x10f1c), (0x10f27, 0x10f27), (0x10f30, 0x10f45), (0x10f70, 0x10f81),
    (0x10fb0, 0x10fc4), (0x10fe0, 0x10ff6), (0x11003, 0x11037), (0x11071, 0x11072), (0x11075, 0x11075),
    (0x11083, 0x110af), (0x110d0, 0x110e8), (0x11103, 0x11126), (0x11144, 0x11144), (0x11147, 0x11147),
    (0x11150, 0x11172), (0x11176, 0x11176), (0x11183, 0x111b2), (0x111c1, 0x111c4), (0x111da, 0x111da),
    (0x111dc, 0x111dc), (0x11200, 0x11211), (0x11213, 0x1122b), (0x1123f, 0x11240), (0x11280, 0x11286),
    (0x11288, 0x11288), (0x1128a, 0x1128d), (0x1128f, 0x1129d), (0x1129f, 0x112a8), (0x112b0, 0x112de),
    (0x11305, 0x1130c), (0x1130f, 0x11310), (0x11313, 0x11328), (0x1132a, 0x11330), (0x11332, 0x11333),
    (0x11335, 0x11339), (0x1133d, 0x1133d), (0x11350, 0x11350), (0x1135d, 0x11361), (0x11380, 0x11389),
    (0x1138b, 0x1138b), (0x1138e, 0x1138e), (0x11390, 0x113b5), (0x113b7, 0x113b7), (0x113d1, 0x113d1),
    (0x113d3, 0x113d3), (0x11400, 0x11434), (0x11447, 0x1144a), (0x1145f, 0x11461), (0x11480, 0x114af),
    (0x114c4, 0x114c5), (0x114c7, 0x114c7), (0x11580, 0x115ae), (0x115d8, 0x115db), (0x11600, 0x1162f),
    (0x11644, 0x11644), (0x11680, 0x116aa), (0x116b8, 0x116b8), (0x11700, 0x1171a), (0x11740, 0x11746),
    (0x11800, 0x1182b), (0x118a0, 0x118df), (0x118ff, 0x11906), (0x11909, 0x11909), (0x1190c, 0x11913),
    (0x11915, 0x11916), (0x11918, 0x1192f), (0x1193f, 0x1193f), (0x11941, 0x11941), (0x119a0, 0x119a7),
    (0x119aa, 0x119d0), (0x119e1, 0x119e1), (0x119e3, 0x119e3), (0x11a00, 0x11a00), (0x11a0b, 0x11a32),
    (0x11a3a, 0x11a3a), (0x11a50, 0x11a50), (0x11a5c, 0x11a89), (0x11a9d, 0x11a9d), (0x11ab0, 0x11af8),
    (0x11bc0, 0x11be0), (0x11c00, 0x11c08), (0x11c0a, 0x11c2e), (0x11c40, 0x11c40), (0x11c72, 0x11c8f),
    (0x11d00, 0x11d06), (0x11d08, 0x11d09), (0x11d0b, 0x11d30), (0x11d46, 0x11d46), (0x11d60, 0x11d65),
    (0x11d67, 0x11d68), (0x11d6a, 0x11d89), (0x11d98, 0x11d98), (0x11ee0, 0x11ef2), (0x11f02, 0x11f02),
    (0x11f04, 0x11f10), (0x11f12, 0x11f33), (0x11fb0, 0x11fb0), (0x12000, 0x12399), (0x12480, 0x12543),
    (0x12f90, 0x12ff0), (0x13000, 0x1342f), (0x13441, 0x13446), (0x13460, 0x143fa), (0x14400, 0x14646),
    (0x16100, 0x1611d), (0x16800, 0x16a38), (0x16a40, 0x16a5e), (0x16a70, 0x16abe), (0x16ad0, 0x16aed),
    (0x16b00, 0x16b2f), (0x16b40, 0x16b43), (0x16b63, 0x16b77), (0x16b7d, 0x16b8f), (0x16d40, 0x16d6c),
    (0x16e40, 0x16e7f), (0x16f00, 0x16f4a), (0x16f50, 0x16f50), (0x16f93, 0x16f9f), (0x16fe0, 0x16fe1),
    (0x16fe3, 0x16fe3), (0x17000, 0x187f7), (0x18800, 0x18cd5), (0x18cff, 0x18d08), (0x1aff0, 0x1aff3),
    (0x1aff5, 0x1affb), (0x1affd, 0x1affe), (0x1b000, 0x1b122), (0x1b132, 0x1b132), (0x1b150, 0x1b152),
    (0x1b155, 0x1b155), (0x1b164, 0x1b167), (0x1b170, 0x1b2fb), (0x1bc00, 0x1bc6a), (0x1bc70, 0x1bc7c),
    (0x1bc80, 0x1bc88), (0x1bc90, 0x1bc99), (0x1d400, 0x1d454), (0x1d456, 0x1d49c), (0x1d49e, 0x1d49f),
    (0x1d4a2, 0x1d4a2), (0x1d4a5, 0x1d4a6), (0x1d4a9, 0x1d4ac), (0x1d4ae, 0x1d4b9), (0x1d4bb, 0x1d4bb),
    (0x1d4bd, 0x1d4c3), (0x1d4c5, 0x1d505), (0x1d507, 0x1d50a), (0x1d50d, 0x1d514), (0x1d516, 0x1d51c),
    (0x1d51e, 0x1d539), (0x1d53b, 0x1d53e), (0x1d540, 0x1d544), (0x1d546, 0x1d546), (0x1d54a, 0x1d550),
    (0x1d552, 0x1d6a5), (0x1d6a8, 0x1d6c0), (0x1d6c2, 0x1d6da), (0x1d6dc, 0x1d6fa), (0x1d6fc, 0x1d714),
    (0x1d716, 0x1d734), (0x1d736, 0x1d74e), (0x1d750, 0x1d76e), (0x1d770, 0x1d788), (0x1d78a, 0x1d7a8),
    (0x1d7aa, 0x1d7c2), (0x1d7c4, 0x1d7cb), (0x1df00, 0x1df1e), (0x1df25, 0x1df2a), (0x1e030, 0x1e06d),
    (0x1e100, 0x1e12c), (0x1e137, 0x1e13d), (0x1e14e, 0x1e14e), (0x1e290, 0x1e2ad), (0x1e2c0, 0x1e2eb),
    (0x1e4d0, 0x1e4eb), (0x1e5d0, 0x1e5ed), (0x1e5f0, 0x1e5f0), (0x1e7e0, 0x1e7e6), (0x1e7e8, 0x1e7eb),
    (0x1e7ed, 0x1e7ee), (0x1e7f0, 0x1e7fe), (0x1e800, 0x1e8c4), (0x1e900, 0x1e943), (0x1e94b, 0x1e94b),
    (0x1ee00, 0x1ee03), (0x1ee05, 0x1ee1f), (0x1ee21, 0x1ee22), (0x1ee24, 0x1ee24), (0x1ee27, 0x1ee27),
    (0x1ee29, 0x1ee32), (0x1ee34, 0x1ee37), (0x1ee39, 0x1ee39), (0x1ee3b, 0x1ee3b), (0x1ee42, 0x1ee42),
    (0x1ee47, 0x1ee47), (0x1ee49, 0x1ee49), (0x1ee4b, 0x1ee4b), (0x1ee4d, 0x1ee4f), (0x1ee51, 0x1ee52),
    (0x1ee54, 0x1ee54), (0x1ee57, 0x1ee57), (0x1ee59, 0x1ee59), (0x1ee5b, 0x1ee5b), (0x1ee5d, 0x1ee5d),
    (0x1ee5f, 0x1ee5f), (0x1ee61, 0x1ee62), (0x1ee64, 0x1ee64), (0x1ee67, 0x1ee6a), (0x1ee6c, 0x1ee72),
    (0x1ee74, 0x1ee77), (0x1ee79, 0x1ee7c), (0x1ee7e, 0x1ee7e), (0x1ee80, 0x1ee89), (0x1ee8b, 0x1ee9b),
    (0x1eea1, 0x1eea3), (0x1eea5, 0x1eea9), (0x1eeab, 0x1eebb), (0x20000, 0x2a6df), (0x2a700, 0x2b739),
    (0x2b740, 0x2b81d), (0x2b820, 0x2cea1), (0x2ceb0, 0x2ebe0), (0x2ebf0, 0x2ee5d), (0x2f800, 0x2fa1d),
    (0x30000, 0x3134a), (0x31350, 0x323af),
];
/// `\p{N}` of the reference tokenizer, as ranges of code points.
#[rustfmt::skip]
const NUMBERS: [(u32, u32); 144] = [
    (0x30, 0x39), (0xb2, 0xb3), (0xb9, 0xb9), (0xbc, 0xbe), (0x660, 0x669),
    (0x6f0, 0x6f9), (0x7c0, 0x7c9), (0x966, 0x96f), (0x9e6, 0x9ef), (0x9f4, 0x9f9),
    (0xa66, 0xa6f), (0xae6, 0xaef), (0xb66, 0xb6f), (0xb72, 0xb77), (0xbe6, 0xbf2),
    (0xc66, 0xc6f), (0xc78, 0xc7e), (0xce6, 0xcef), (0xd58, 0xd5e), (0xd66, 0xd78),
    (0xde6, 0xdef), (0xe50, 0xe59), (0xed0, 0xed9), (0xf20, 0xf33), (0x1040, 0x1049),
    (0x1090, 0x1099), (0x1369, 0x137c), (0x16ee, 0x16f0), (0x17e0, 0x17e9), (0x17f0, 0x17f9),
    (0x1810, 0x1819), (0x1946, 0x194f), (0x19d0, 0x19da), (0x1a80, 0x1a89), (0x1a90, 0x1a99),
    (0x1b50, 0x1b59), (0x1bb0, 0x1bb9), (0x1c40, 0x1c49), (0x1c50, 0x1c59), (0x2070, 0x2070),
    (0x2074, 0x2079), (0x2080, 0x2089), (0x2150, 0x2182), (0x2185, 0x2189), (0x2460, 0x249b),
    (0x24ea, 0x24ff), (0x2776, 0x2793), (0x2cfd, 0x2cfd), (0x3007, 0x3007), (0x3021, 0x3029),
    (0x3038, 0x303a), (0x3192, 0x3195), (0x3220, 0x3229), (0x3248, 0x324f), (0x3251, 0x325f),
    (0x3280, 0x3289), (0x32b1, 0x32bf), (0xa620, 0xa629), (0xa6e6, 0xa6ef), (0xa830, 0xa835),
    (0xa8d0, 0xa8d9), (0xa900, 0xa909), (0xa9d0, 0xa9d9), (0xa9f0, 0xa9f9), (0xaa50, 0xaa59),
    (0xabf0, 0xabf9), (0xff10, 0xff19), (0x10107, 0x10133), (0x10140, 0x10178), (0x1018a, 0x1018b),
    (0x102e1, 0x102fb), (0x10320, 0x10323), (0x10341, 0x10341), (0x1034a, 0x1034a), (0x103d1, 0x103d5),
    (0x104a0, 0x104a9), (0x10858, 0x1085f), (0x10879, 0x1087f), (0x108a7, 0x108af), (0x108fb, 0x108ff),
    (0x10916, 0x1091b), (0x109bc, 0x109bd), (0x109c0, 0x109cf), (0x109d2, 0x109ff), (0x10a40, 0x10a48),
    (0x10a7d, 0x10a7e), (0x10a9d, 0x10a9f), (0x10aeb, 0x10aef), (0x10b58, 0x10b5f), (0x10b78, 0x10b7f),
    (0x10ba9, 0x10baf), (0x10cfa, 0x10cff), (0x10d30, 0x10d39), (0x10d40, 0x10d49), (0x10e60, 0x10e7e),
    (0x10f1d, 0x10f26), (0x10f51, 0x10f54), (0x10fc5, 0x10fcb), (0x11052, 0x1106f), (0x110f0, 0x110f9),
    (0x11136, 0x1113f), (0x111d0, 0x111d9), (0x111e1, 0x111f4), (0x112f0, 0x112f9), (0x11450, 0x11459),
    (0x114d0, 0x114d9), (0x11650, 0x11659), (0x116c0, 0x116c9), (0x116d0, 0x116e3), (0x11730, 0x1173b),
    (0x118e0, 0x118f2), (0x11950, 0x11959), (0x11bf0, 0x11bf9), (0x11c50, 0x11c6c), (0x11d50, 0x11d59),
    (0x11da0, 0x11da9), (0x11f50, 0x11f59), (0x11fc0, 0x11fd4), (0x12400, 0x1246e), (0x16130, 0x16139),
    (0x16a60, 0x16a69), (0x16ac0, 0x16ac9), (0x16b50, 0x16b59), (0x16b5b, 0x16b61), (0x16d70, 0x16d79),
    (0x16e80, 0x16e96), (0x1ccf0, 0x1ccf9), (0x1d2c0, 0x1d2d3), (0x1d2e0, 0x1d2f3), (0x1d360, 0x1d378),
    (0x1d7ce, 0x1d7ff), (0x1e140, 0x1e149), (0x1e2f0, 0x1e2f9), (0x1e4f0, 0x1e4f9), (0x1e5f1, 0x1e5fa),
    (0x1e8c7, 0x1e8cf), (0x1e950, 0x1e959), (0x1ec71, 0x1ecab), (0x1ecad, 0x1ecaf), (0x1ecb1, 0x1ecb4),
    (0x1ed01, 0x1ed2d), (0x1ed2f, 0x1ed3d), (0x1f100, 0x1f10c), (0x1fbf0, 0x1fbf9),
];

#[cfg(test)]
mod tests {
    use super::{is_qwen2_letter, is_qwen2_number, pieces, Bpe, PreTokenizer};
    use crate::config::Config;
    use crate::json::Scanner;
    use crate::sha256;
    use crate::vocab::{token_for_byte, Vocab};
    use std::io::Write;
    use std::path::{Path, PathBuf};

    /// The reference run of `scripts/gen-tokenizer-fixtures.py`.
    const QWEN3_FIXTURES: &[u8] = include_bytes!("../tests/fixtures/qwen3_tokenizer.json");

    /// The regex `next_qwen2_piece` implements.
    const QWEN2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    /// One text of the fixtures. A text with added tokens has no pieces.
    #[derive(Default)]
    struct Case {
        name: String,
        text: String,
        added_tokens: bool,
        pieces: Vec<String>,
        ids: Vec<usize>,
    }

    #[derive(Default)]
    struct Fixtures {
        pattern: String,
        letter_sha256: String,
        number_sha256: String,
        space_sha256: String,
        cases: Vec<Case>,
    }

    /// The GPT-2 pieces of `text`, as strings.
    fn split(text: &str) -> Vec<&str> {
        split_with(text, PreTokenizer::Gpt2)
    }

    fn split_with(text: &str, pre_tokenizer: PreTokenizer) -> Vec<&str> {
        pieces(text, pre_tokenizer)
            .into_iter()
            .map(|(start, end)| &text[start..end])
            .collect()
    }

    /// A byte level vocabulary with the extra tokens at ids 256 and above.
    fn synthetic_vocab(extra: &[&str]) -> Vocab {
        let mut tokens: Vec<String> = (0..=255u8).map(token_for_byte).collect();
        tokens.extend(extra.iter().map(|token| (*token).to_string()));
        let mut json = String::from("{");
        for (id, token) in tokens.iter().enumerate() {
            if id != 0 {
                json.push(',');
            }
            json.push('"');
            for character in token.chars() {
                match character {
                    '"' => json.push_str("\\\""),
                    '\\' => json.push_str("\\\\"),
                    _ => json.push(character),
                }
            }
            json.push_str("\":");
            json.push_str(&id.to_string());
        }
        json.push('}');
        Vocab::parse(json.as_bytes()).expect("the synthetic vocabulary is valid")
    }

    #[test]
    fn the_pre_tokenizer_splits_like_the_pattern() {
        assert_eq!(split("Hello, world!"), ["Hello", ",", " world", "!"]);
        // A word after a run of two spaces takes the second space: the
        // look-ahead of `\s+(?!\S)` refuses to end the run before a word, so
        // the run gives its last space back and ` ?\p{L}+` takes it.
        assert_eq!(split("  double  spaces"), [" ", " double", " ", " spaces"]);
        assert_eq!(split("don't"), ["don", "'t"]);
        assert_eq!(
            split("The capital of France is"),
            ["The", " capital", " of", " France", " is"]
        );
        assert_eq!(split("42 + 7"), ["42", " +", " 7"]);
        assert_eq!(split("  "), ["  "]);
    }

    #[test]
    fn the_rank_is_the_line_after_the_header() {
        let bpe = Bpe::new(b"#version: 0.2\nfirst second\nthird fourth\n")
            .expect("the file is well formed");
        assert_eq!(bpe.rank(b"first", b"second"), Some(0));
        assert_eq!(bpe.rank(b"third", b"fourth"), Some(1));
        assert_eq!(bpe.rank(b"first", b"fourth"), None);
        assert_eq!(bpe.rank(b"second", b"first"), None);
    }

    /// The merge loop written the plain way, the reference of [`Bpe::merge`]:
    /// look at every pair, join the leftmost of those with the lowest rank, and
    /// start again. It costs the square of the piece.
    fn merge_by_rescan(bpe: &Bpe, piece: &str) -> Vec<(usize, usize)> {
        let mut symbols: Vec<(usize, usize)> = piece
            .char_indices()
            .map(|(at, character)| (at, at + character.len_utf8()))
            .collect();
        let bytes = piece.as_bytes();
        loop {
            let best = symbols
                .windows(2)
                .enumerate()
                .filter_map(|(index, pair)| {
                    let first = &bytes[pair[0].0..pair[0].1];
                    let second = &bytes[pair[1].0..pair[1].1];
                    bpe.rank(first, second).map(|rank| (rank, index))
                })
                .min();
            let Some((_, index)) = best else {
                return symbols;
            };
            symbols[index].1 = symbols[index + 1].1;
            symbols.remove(index + 1);
        }
    }

    #[test]
    fn the_merge_joins_what_the_rescan_of_every_pair_joins() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move |bound: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % bound as u64) as usize
        };
        // Few letters and many rules made of the results of other rules: long
        // runs, overlapping pairs and the same rank in many places.
        let letters = ["a", "b", "c", "é"];
        let mut symbols_seen = 0;
        for table in 0..300 {
            let mut parts: Vec<String> =
                letters[..1 + table % 4].iter().map(|&l| l.into()).collect();
            let mut pairs: Vec<String> = Vec::new();
            for _ in 0..next(40) {
                let first = parts[next(parts.len())].clone();
                let second = parts[next(parts.len())].clone();
                let pair = format!("{first} {second}");
                if !pairs.contains(&pair) {
                    parts.push(first + &second);
                    pairs.push(pair);
                }
            }
            let merges = format!("#version: 0.2\n{}\n", pairs.join("\n"));
            let bpe = Bpe::new(merges.as_bytes()).expect("the table is valid");
            let mut symbols = Vec::new();
            for case in 0..100 {
                let length = next(if case == 0 { 400 } else { 40 });
                // Pieces made of whole results too, so that high ranks are hit.
                let piece: String = match case % 3 {
                    0 => (0..length).map(|_| letters[0]).collect(),
                    1 => (0..length).map(|_| letters[next(letters.len())]).collect(),
                    _ => (0..length / 4)
                        .map(|_| parts[next(parts.len())].as_str())
                        .collect(),
                };
                bpe.merge(&piece, &mut symbols);
                assert_eq!(
                    symbols,
                    merge_by_rescan(&bpe, &piece),
                    "{merges:?} {piece:?}"
                );
                symbols_seen += symbols.len();
            }
        }
        assert!(symbols_seen > 10_000);
    }

    #[test]
    fn a_long_piece_is_merged_without_looking_at_every_pair_again() {
        // The rescan of every pair takes hours on this.
        let bpe = Bpe::new(b"#version: 0.2\na a\naa aa\n").expect("the table is valid");
        let mut symbols = Vec::new();
        bpe.merge(&"a".repeat(1 << 20), &mut symbols);
        assert_eq!(symbols.len(), 1 << 18);
    }

    #[test]
    fn a_merge_joins_its_pair_and_takes_the_lowest_rank() {
        let vocab = synthetic_vocab(&["ab", "Ġc"]);
        let bpe = Bpe::new("#version: 0.2\na b\nĠ c\n".as_bytes()).expect("the merges parse");
        let ids = bpe
            .encode(&vocab, "ab c")
            .expect("every symbol has a token");
        assert_eq!(ids, [256, 257]);
    }

    #[test]
    fn an_added_token_is_one_id_and_splits_the_text() {
        let mut vocab = synthetic_vocab(&[]);
        vocab
            .add_tokens(
                br#"{"added_tokens_decoder":{"256":{"content":"<s>"}}}"#,
                257,
            )
            .expect("the added token parses");
        let bpe = Bpe::new(b"a b\n").expect("the merges parse");
        assert_eq!(
            bpe.encode(&vocab, "<s>c<s><s>").expect("the text encodes"),
            [256, u32::from(b'c'), 256, 256]
        );
    }

    #[test]
    fn a_symbol_outside_the_vocabulary_is_refused() {
        let vocab = synthetic_vocab(&[]);
        let bpe = Bpe::new(b"a b\n").expect("the merges parse");
        assert!(bpe.encode(&vocab, "ab").is_err());
    }

    #[test]
    fn the_reference_prompt_encodes_to_the_published_ids() {
        let Some((vocab, bpe)) = host_model() else {
            return;
        };
        let ids = bpe
            .encode(&vocab, "The capital of France is")
            .expect("the reference prompt encodes");
        assert_eq!(ids, [504, 3575, 282, 4649, 314]);
    }

    #[test]
    fn the_greeting_encodes_to_the_published_ids() {
        let Some((vocab, bpe)) = host_model() else {
            return;
        };
        let ids = bpe
            .encode(&vocab, "Hello, world!")
            .expect("the greeting encodes");
        assert_eq!(ids, [19556, 28, 905, 17]);
    }

    #[test]
    fn the_ids_decode_back_to_the_bytes_of_the_text() {
        let Some((vocab, bpe)) = host_model() else {
            return;
        };
        for text in [
            "The capital of France is",
            "Hello, world!",
            "  double  spaces",
            "distinct bh 8.6",
        ] {
            let ids = bpe.encode(&vocab, text).expect("the text encodes");
            let decoded = vocab.decode(&ids).expect("the ids decode");
            assert_eq!(
                decoded.bytes,
                text.as_bytes(),
                "{text:?} does not round trip"
            );
            assert_eq!(decoded.outside_alphabet, 0);
        }
    }

    #[test]
    fn a_qwen3_config_selects_the_qwen2_pre_tokenizer() {
        for (json, expected) in [
            (r#"{"model_type":"qwen3"}"#, PreTokenizer::Qwen2),
            (r#"{"model_type":"llama"}"#, PreTokenizer::Gpt2),
            ("{}", PreTokenizer::Gpt2),
        ] {
            let config = Config::parse(json.as_bytes()).expect("the config parses");
            assert_eq!(PreTokenizer::from(config.architecture), expected, "{json}");
        }
        let bpe = Bpe::new(b"a b\n").expect("the merges parse");
        assert_eq!(bpe.pre_tokenizer, PreTokenizer::Gpt2);
    }

    #[test]
    fn the_qwen2_pre_tokenizer_splits_like_the_reference() {
        let fixtures = fixtures();
        assert_eq!(fixtures.pattern, QWEN2_PATTERN);
        let mut checked = 0usize;
        for case in fixtures.cases.iter().filter(|case| !case.added_tokens) {
            assert_eq!(
                split_with(&case.text, PreTokenizer::Qwen2),
                case.pieces,
                "{}",
                case.name
            );
            checked += 1;
        }
        assert!(checked >= 20, "only {checked} cases");
    }

    #[test]
    fn the_qwen2_classes_are_those_of_the_reference() {
        let fixtures = fixtures();
        assert_eq!(class_sha256(is_qwen2_letter), fixtures.letter_sha256);
        assert_eq!(class_sha256(is_qwen2_number), fixtures.number_sha256);
        assert_eq!(class_sha256(char::is_whitespace), fixtures.space_sha256);
    }

    #[test]
    fn the_qwen2_ids_equal_the_reference_ids() {
        let Some((vocab, bpe)) = host_qwen3_tokenizer() else {
            // Written to the stream itself, which the test harness does not capture.
            writeln!(
                std::io::stderr(),
                "SKIP the_qwen2_ids_equal_the_reference_ids: no Qwen3 tokenizer files"
            )
            .expect("stderr is writable");
            return;
        };
        assert_eq!(vocab.find_token("<|im_end|>"), Some(151_645));
        assert_eq!(vocab.token(151_643), Some("<|endoftext|>"));
        assert_eq!(vocab.token(151_668), Some("</think>"));
        assert!(vocab.covers(151_669));
        for case in &fixtures().cases {
            let ids = bpe.encode(&vocab, &case.text).expect("the text encodes");
            let ids: Vec<usize> = ids.into_iter().map(|id| id as usize).collect();
            assert_eq!(ids, case.ids, "{}", case.name);
        }
    }

    /// The Qwen3 files the fixture script downloads, when this host has them.
    fn host_qwen3_tokenizer() -> Option<(Vocab, Bpe)> {
        let directory = std::env::var_os("RABBIT_QWEN3_TOKENIZER_DIR")
            .map(PathBuf::from)
            .or_else(|| {
                let home = std::env::var_os("HOME")?;
                Some(Path::new(&home).join(".cache/rabbit/qwen3-tokenizer"))
            })?;
        let vocab = std::fs::read(directory.join("vocab.json")).ok()?;
        let merges = std::fs::read(directory.join("merges.txt")).ok()?;
        let config = std::fs::read(directory.join("tokenizer_config.json")).ok()?;
        let mut vocab = Vocab::parse(&vocab).expect("the Qwen3 vocabulary parses");
        vocab
            .add_tokens(&config, 151_936)
            .expect("the added tokens parse");
        let bpe = Bpe::new(&merges).expect("the Qwen3 merges parse");
        Some((vocab, bpe.with_pre_tokenizer(PreTokenizer::Qwen2)))
    }

    /// The digest of the ranges of one class, as the fixture script writes it.
    fn class_sha256(member: fn(char) -> bool) -> String {
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        for character in ('\0'..=char::MAX).filter(|character| member(*character)) {
            let code = u32::from(character);
            match ranges.last_mut() {
                Some(range) if range.1 + 1 == code => range.1 = code,
                _ => ranges.push((code, code)),
            }
        }
        let text: String = ranges
            .iter()
            .map(|(first, last)| format!("{first:x} {last:x}\n"))
            .collect();
        sha256::hex(&sha256::digest(text.as_bytes()))
    }

    fn fixtures() -> Fixtures {
        let mut fixtures = Fixtures::default();
        let mut scanner = Scanner::new(QWEN3_FIXTURES);
        object(&mut scanner, |key, scanner| match key {
            "pattern" => fixtures.pattern = string(scanner),
            "letter_sha256" => fixtures.letter_sha256 = string(scanner),
            "number_sha256" => fixtures.number_sha256 = string(scanner),
            "space_sha256" => fixtures.space_sha256 = string(scanner),
            "cases" => array(scanner, |scanner| {
                let mut case = Case::default();
                object(scanner, |key, scanner| match key {
                    "name" => case.name = string(scanner),
                    "text" => case.text = string(scanner),
                    "added_tokens" => {
                        case.added_tokens = scanner.parse_bool().expect("a boolean");
                    }
                    "pieces" => array(scanner, |scanner| case.pieces.push(string(scanner))),
                    "ids" => case.ids = scanner.parse_usize_array().expect("an id array"),
                    _ => panic!("unknown case member {key}"),
                });
                fixtures.cases.push(case);
            }),
            _ => scanner.skip_value().expect("a value"),
        });
        fixtures
    }

    fn string(scanner: &mut Scanner<'_>) -> String {
        scanner.skip_whitespace();
        scanner.parse_string().expect("a string")
    }

    fn object(scanner: &mut Scanner<'_>, mut member: impl FnMut(&str, &mut Scanner<'_>)) {
        scanner.skip_whitespace();
        scanner.expect(b'{').expect("an object");
        loop {
            let key = string(scanner);
            scanner.skip_whitespace();
            scanner.expect(b':').expect("a colon");
            scanner.skip_whitespace();
            member(&key, scanner);
            scanner.skip_whitespace();
            if scanner.bump().expect("an object end") == b'}' {
                break;
            }
        }
    }

    fn array(scanner: &mut Scanner<'_>, mut item: impl FnMut(&mut Scanner<'_>)) {
        scanner.skip_whitespace();
        scanner.expect(b'[').expect("an array");
        scanner.skip_whitespace();
        if scanner.peek() == Some(b']') {
            scanner.bump().expect("an array end");
            return;
        }
        loop {
            scanner.skip_whitespace();
            item(scanner);
            scanner.skip_whitespace();
            if scanner.bump().expect("an array end") == b']' {
                break;
            }
        }
    }

    /// The vocabulary and the merges the native comparison uses, when this
    /// host has them (`bench/fetch-model.sh` puts them in the model root).
    fn host_model() -> Option<(Vocab, Bpe)> {
        let directory = host_model_directory()?;
        let vocab = std::fs::read(directory.join("vocab.json")).ok()?;
        let merges = std::fs::read(directory.join("merges.txt")).ok()?;
        let vocab = Vocab::parse(&vocab).ok()?;
        let bpe = Bpe::new(&merges).ok()?;
        Some((vocab, bpe))
    }

    fn host_model_directory() -> Option<PathBuf> {
        if let Ok(root) = std::env::var("RABBIT_INFER_ROOT") {
            let path = Path::new(&root).to_path_buf();
            if path.join("merges.txt").is_file() {
                return Some(path);
            }
        }
        let home = std::env::var_os("HOME")?;
        let path = Path::new(&home)
            .join("rabbit")
            .join("artifacts")
            .join("model");
        path.join("merges.txt").is_file().then_some(path)
    }
}
