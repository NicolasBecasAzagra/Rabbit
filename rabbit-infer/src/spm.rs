// SPDX-License-Identifier: GPL-2.0-only
//! The SentencePiece tokenizer of a GGUF file, `tokenizer.ggml.model` `llama`,
//! as Mistral 7B uses it.
//!
//! Every step is that of `llm_tokenizer_spm_session` and of the `SPM` case of
//! `llama_vocab::impl::tokenize` in `src/llama-vocab.cpp` of `llama.cpp` at
//! commit `79c69f4b06805fe53c91596de6c958f86dbbdf41`:
//!
//! * a text that starts the prompt or follows a control token gets a space in
//!   front (`tokenizer.ggml.add_space_prefix`, true when absent), and every
//!   space becomes U+2581;
//! * the text starts as its characters, and the adjacent pair whose join is the
//!   token with the highest score is joined, the leftmost of equals;
//! * a symbol that is no token is written as its byte tokens `<0xNN>`.
//!
//! One difference is deliberate: a control or unknown token spelled inside a
//! text never becomes that token, as for the other tokenizers here.

use std::collections::{BinaryHeap, HashMap};

use crate::chat::Part;
use crate::error::{Error, Result};
use crate::vocab::Vocab;

/// The character SentencePiece writes for a space.
pub const SPACE: char = '\u{2581}';

/// What the encoder needs of a file besides its tokens.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Table {
    /// The score of every token, in id order.
    pub scores: Vec<f32>,
    /// `true` for a token a text can be written with: not a control or unknown one.
    pub normal: Vec<bool>,
    /// Whether a text gets a space in front.
    pub add_space_prefix: bool,
}

/// The encoder of one vocabulary.
pub struct Spm {
    ids: HashMap<String, u32>,
    bytes: [u32; 256],
    scores: Vec<f32>,
    add_space_prefix: bool,
}

/// A pair that can be joined: the best score first, then the leftmost.
struct Pair {
    score: f32,
    left: usize,
    right: usize,
    length: usize,
}

impl Ord for Pair {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl PartialOrd for Pair {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Pair {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Pair {}

impl Spm {
    /// Index the tokens of `vocab`. Every byte needs its `<0xNN>` token.
    pub fn new(vocab: &Vocab, table: &Table) -> Result<Self> {
        let count = vocab.token_count();
        if table.scores.len() != count || table.normal.len() != count {
            return Err(Error::new("spm: one score and one type per token"));
        }
        let mut ids = HashMap::with_capacity(count);
        for id in 0..count as u32 {
            if let Some(token) = vocab.token(id) {
                if table.normal[id as usize] {
                    ids.insert(token.to_string(), id);
                }
            }
        }
        let mut bytes = [0u32; 256];
        for (byte, slot) in bytes.iter_mut().enumerate() {
            *slot = *ids
                .get(&format!("<0x{byte:02X}>"))
                .ok_or_else(|| Error::new(format!("spm: no token for the byte {byte}")))?;
        }
        Ok(Self {
            ids,
            bytes,
            scores: table.scores.clone(),
            add_space_prefix: table.add_space_prefix,
        })
    }

    /// Encode a prompt: a marker the vocabulary has is that token, and one it
    /// has not (`[INST]` before Mistral 0.3) is text of the prompt.
    pub fn encode(&self, vocab: &Vocab, prompt: &[Part]) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut text = String::new();
        for part in prompt {
            match part {
                Part::Marker(marker) => match vocab.find_token(marker) {
                    Some(id) => {
                        self.encode_text(&text, &mut ids);
                        text.clear();
                        ids.push(id);
                    }
                    None => text.push_str(marker),
                },
                Part::Text(part) => text.push_str(part),
            }
        }
        self.encode_text(&text, &mut ids);
        Ok(ids)
    }

    /// Append the ids of one text between two control tokens.
    pub fn encode_text(&self, text: &str, ids: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let mut escaped = String::with_capacity(text.len() * 2);
        if self.add_space_prefix {
            escaped.push(SPACE);
        }
        escaped.extend(text.chars().map(|c| if c == ' ' { SPACE } else { c }));

        // The symbols as a list over the characters: start, length, neighbours.
        let mut symbols: Vec<(usize, usize)> = escaped
            .char_indices()
            .map(|(at, c)| (at, c.len_utf8()))
            .collect();
        let count = symbols.len();
        let mut next: Vec<usize> = (1..=count).collect();
        let mut previous: Vec<Option<usize>> = (0..count).map(|at| at.checked_sub(1)).collect();
        let mut pairs = BinaryHeap::new();
        let pair = |symbols: &[(usize, usize)], left: usize, right: usize| {
            let start = symbols[left].0;
            let length = symbols[left].1 + symbols[right].1;
            let id = *self.ids.get(&escaped[start..start + length])?;
            Some(Pair {
                score: self.scores[id as usize],
                left,
                right,
                length,
            })
        };
        pairs.extend((1..count).filter_map(|right| pair(&symbols, right - 1, right)));
        while let Some(best) = pairs.pop() {
            let (left, right) = (best.left, best.right);
            if symbols[left].1 == 0
                || symbols[right].1 == 0
                || symbols[left].1 + symbols[right].1 != best.length
            {
                continue;
            }
            symbols[left].1 += symbols[right].1;
            symbols[right].1 = 0;
            next[left] = next[right];
            if next[left] < count {
                previous[next[left]] = Some(left);
            }
            if let Some(before) = previous[left] {
                pairs.extend(pair(&symbols, before, left));
            }
            if next[left] < count {
                pairs.extend(pair(&symbols, left, next[left]));
            }
        }
        for &(start, length) in symbols.iter().filter(|symbol| symbol.1 > 0) {
            let token = &escaped[start..start + length];
            match self.ids.get(token) {
                Some(&id) => ids.push(id),
                None => ids.extend(token.bytes().map(|byte| self.bytes[usize::from(byte)])),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Spm, Table};
    use crate::chat::Part;
    use crate::vocab::Vocab;

    /// `</s>`, the bytes, then `a`, `b`, `c`, `ab`, `bc`, `▁`, `▁a`.
    fn vocab(ab: f32, bc: f32) -> (Vocab, Spm) {
        let mut tokens = vec![String::from("</s>")];
        tokens.extend((0..=255u8).map(|byte| format!("<0x{byte:02X}>")));
        tokens.extend(["a", "b", "c", "ab", "bc", "\u{2581}", "\u{2581}a"].map(String::from));
        let count = tokens.len();
        let mut scores = vec![0.0; count];
        scores[260] = ab;
        scores[261] = bc;
        scores[263] = -100.0;
        let mut normal = vec![true; count];
        normal[0] = false;
        let vocab = Vocab::from_spm(tokens.iter().map(String::as_str), &normal).unwrap();
        let table = Table {
            scores,
            normal,
            add_space_prefix: true,
        };
        let spm = Spm::new(&vocab, &table).unwrap();
        (vocab, spm)
    }

    fn ids(spm: &Spm, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        spm.encode_text(text, &mut ids);
        ids
    }

    #[test]
    fn the_pair_with_the_best_score_joins_first() {
        let (_, spm) = vocab(-1.0, -2.0);
        assert_eq!(ids(&spm, "abc"), [262, 260, 259]);
        let (_, spm) = vocab(-2.0, -1.0);
        assert_eq!(ids(&spm, "abc"), [263, 261]);
    }

    #[test]
    fn what_has_no_token_is_written_as_bytes() {
        let (_, spm) = vocab(-1.0, -2.0);
        assert_eq!(ids(&spm, "é"), [262, 1 + 0xc3, 1 + 0xa9]);
    }

    #[test]
    fn a_control_token_in_a_text_stays_text_and_a_marker_does_not() {
        let (vocab, spm) = vocab(-1.0, -2.0);
        assert!(!ids(&spm, "</s>").contains(&0));
        let prompt = [Part::Marker("</s>"), Part::Text("ab".into())];
        assert_eq!(spm.encode(&vocab, &prompt).unwrap(), [0, 262, 260]);
    }

    #[test]
    fn the_bytes_of_a_token_are_those_it_stands_for() {
        let (vocab, _) = vocab(-1.0, -2.0);
        assert_eq!(vocab.token_bytes(263), Some(b" a".to_vec()));
        assert_eq!(vocab.token_bytes(1 + 0xc3), Some(vec![0xc3]));
        assert_eq!(vocab.token_bytes(0), None);
    }
}
