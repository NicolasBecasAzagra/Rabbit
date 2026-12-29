// SPDX-License-Identifier: GPL-2.0-only
//! The framebuffer the firmware left on, as a word of the command line.
//!
//! The PVH start info has no place for it, and a word before `--` is one the
//! user program never sees: `rabbit.screen=BASE,WIDTH,HEIGHT,STRIDE`, the base
//! in hexadecimal, the sizes in pixels of 32 bits, decimal.

use core::fmt::{self, Write};

/// The name of the word.
const KEY: &[u8] = b"rabbit.screen=";

/// Largest side of a picture that is believed.
const MAX_SIDE: u32 = 16384;

/// A linear framebuffer of 32 bit pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Screen {
    pub base: u64,
    pub width: u32,
    pub height: u32,
    /// Pixels from the start of a line to the start of the next.
    pub stride: u32,
    /// Red is the lowest byte of a pixel rather than blue.
    pub red_first: bool,
}

impl Screen {
    /// Bytes from the base to one past the last line.
    pub fn bytes(&self) -> u64 {
        u64::from(self.stride) * u64::from(self.height) * 4
    }

    fn plausible(&self) -> bool {
        self.base != 0
            && self.base % 4 == 0
            && self.width != 0
            && self.height != 0
            && self.width <= self.stride
            && self.stride <= MAX_SIDE
            && self.height <= MAX_SIDE
            && self.base.checked_add(self.bytes()).is_some()
    }

    /// The first word of the command line, before `--`, that describes a screen.
    pub fn from_command_line(line: &[u8]) -> Option<Self> {
        let value = line
            .split(|byte| matches!(byte, 0 | b' '))
            .take_while(|word| *word != b"--")
            .find_map(|word| word.strip_prefix(KEY))?;
        let mut fields = core::str::from_utf8(value).ok()?.split(',');
        let screen = Self {
            base: u64::from_str_radix(fields.next()?, 16).ok()?,
            width: fields.next()?.parse().ok()?,
            height: fields.next()?.parse().ok()?,
            stride: fields.next()?.parse().ok()?,
            red_first: match fields.next() {
                None | Some("bgr") => false,
                Some("rgb") => true,
                Some(_) => return None,
            },
        };
        (fields.next().is_none() && screen.plausible()).then_some(screen)
    }

    /// Write the word, followed by a space, into `out`, and answer its length.
    /// `None` when it does not fit or the screen makes no sense.
    pub fn write_word(&self, out: &mut [u8]) -> Option<usize> {
        struct Cursor<'a>(&'a mut [u8], usize);
        impl Write for Cursor<'_> {
            fn write_str(&mut self, text: &str) -> fmt::Result {
                let end = self.1 + text.len();
                self.0
                    .get_mut(self.1..end)
                    .ok_or(fmt::Error)?
                    .copy_from_slice(text.as_bytes());
                self.1 = end;
                Ok(())
            }
        }
        if !self.plausible() {
            return None;
        }
        let mut cursor = Cursor(out, 0);
        write!(
            cursor,
            "rabbit.screen={:x},{},{},{},{} ",
            self.base,
            self.width,
            self.height,
            self.stride,
            if self.red_first { "rgb" } else { "bgr" }
        )
        .ok()?;
        Some(cursor.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCREEN: Screen = Screen {
        base: 0x8000_0000,
        width: 1280,
        height: 800,
        stride: 1280,
        red_first: false,
    };

    #[test]
    fn the_word_it_writes_is_the_word_it_reads() {
        let mut out = [0u8; 64];
        let length = SCREEN.write_word(&mut out).unwrap();
        out[length..length + 6].copy_from_slice(b"-- one");
        assert_eq!(Screen::from_command_line(&out), Some(SCREEN));
        assert_eq!(SCREEN.write_word(&mut [0; 8]), None);
    }

    #[test]
    fn only_a_sensible_word_before_the_separator_counts() {
        for line in [
            &b"-- rabbit.screen=80000000,1280,800,1280"[..],
            b"rabbit.screen=0,1280,800,1280",
            b"rabbit.screen=80000000,1280,800,1000",
            b"rabbit.screen=80000000,1280,800",
            b"rabbit.screen=80000000,1280,800,1280,1",
            b"rabbit.screen=80000001,1280,800,1280",
            b"rabbit.screen=fffffffffffffffc,1280,800,1280",
            b"rabbit.screen=zz,1280,800,1280",
            b"",
        ] {
            assert_eq!(Screen::from_command_line(line), None, "{line:?}");
        }
    }
}
