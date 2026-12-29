// SPDX-License-Identifier: GPL-2.0-only
//! The keyboard behind an 8042 controller, which many machines have or emulate.
//! It is polled. The layout is that of a US keyboard.

use rabbit_arch::port;

const DATA: u16 = 0x60;
const STATUS: u16 = 0x64;
const COMMAND: u16 = 0x64;

/// A byte waits to be read.
const OUTPUT_FULL: u8 = 1 << 0;
/// The controller has not taken the last byte written to it.
const INPUT_FULL: u8 = 1 << 1;
/// The waiting byte is of the mouse.
const AUXILIARY: u8 = 1 << 5;

/// Configuration: interrupts of the two ports, and translation to the first set
/// of scan codes.
const INTERRUPTS: u8 = 0b11;
const TRANSLATE: u8 = 1 << 6;

/// Times the status is read before the controller is given up on.
const PATIENCE: u32 = 100_000;

fn wait(mask: u8, set: bool) -> bool {
    (0..PATIENCE).any(|_| (port::inb(STATUS) & mask != 0) == set)
}

/// Have the controller send the first set of scan codes and raise no interrupt.
/// `false` when there is no controller: a port nothing answers reads all ones.
pub fn init() -> bool {
    if port::inb(STATUS) == 0xff || !wait(INPUT_FULL, false) {
        return false;
    }
    // What was typed before is not for us.
    for _ in 0..16 {
        if port::inb(STATUS) & OUTPUT_FULL == 0 {
            break;
        }
        port::inb(DATA);
    }
    port::outb(COMMAND, 0x20);
    if !wait(OUTPUT_FULL, true) {
        return false;
    }
    let configuration = port::inb(DATA);
    if !wait(INPUT_FULL, false) {
        return false;
    }
    port::outb(COMMAND, 0x60);
    if !wait(INPUT_FULL, false) {
        return false;
    }
    port::outb(DATA, (configuration | TRANSLATE) & !INTERRUPTS);
    if !wait(INPUT_FULL, false) {
        return false;
    }
    // Enable the port of the keyboard.
    port::outb(COMMAND, 0xae);
    true
}

/// The next scan code of the keyboard, if one waits.
pub fn scan_code() -> Option<u8> {
    let status = port::inb(STATUS);
    if status & OUTPUT_FULL == 0 {
        return None;
    }
    let byte = port::inb(DATA);
    (status & AUXILIARY == 0).then_some(byte)
}

/// The bytes one key stroke types, as a terminal sends them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Typed {
    bytes: [u8; 4],
    length: usize,
}

impl Typed {
    fn one(byte: u8) -> Self {
        Self {
            bytes: [byte, 0, 0, 0],
            length: 1,
        }
    }

    /// `ESC [`, then what tells which key it was.
    fn sequence(tail: &[u8]) -> Self {
        let mut bytes = [0x1b, b'[', 0, 0];
        bytes[2..2 + tail.len()].copy_from_slice(tail);
        Self {
            bytes,
            length: 2 + tail.len(),
        }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes[..self.length]
    }
}

/// The keys from `0x02` to `0x35`, bare and with shift. A zero types nothing.
const BARE: &[u8; 52] = b"1234567890-=\x7f\tqwertyuiop[]\r\0asdfghjkl;'`\0\\zxcvbnm,./";
const SHIFTED: &[u8; 52] = b"!@#$%^&*()_+\x7f\tQWERTYUIOP{}\r\0ASDFGHJKL:\"~\0|ZXCVBNM<>?";

/// What the keys held down make of the next one.
#[derive(Default)]
pub struct Keyboard {
    left_shift: bool,
    right_shift: bool,
    control: bool,
    caps: bool,
    extended: bool,
}

impl Keyboard {
    pub const fn new() -> Self {
        Self {
            left_shift: false,
            right_shift: false,
            control: false,
            caps: false,
            extended: false,
        }
    }

    /// Take a scan code of the first set.
    pub fn take(&mut self, code: u8) -> Option<Typed> {
        if code == 0xe0 {
            self.extended = true;
            return None;
        }
        let extended = core::mem::take(&mut self.extended);
        let pressed = code & 0x80 == 0;
        let key = code & 0x7f;
        match (extended, key) {
            (false, 0x2a) => self.left_shift = pressed,
            (false, 0x36) => self.right_shift = pressed,
            (_, 0x1d) => self.control = pressed,
            (false, 0x3a) if pressed => self.caps = !self.caps,
            _ if !pressed => {}
            (false, 0x01) => return Some(Typed::one(0x1b)),
            (false, 0x39) => return Some(Typed::one(b' ')),
            (false, 0x02..=0x35) => return self.character(usize::from(key - 0x02)),
            // The keypad: its enter and its divide.
            (true, 0x1c) => return Some(Typed::one(b'\r')),
            (true, 0x35) => return Some(Typed::one(b'/')),
            (true, 0x48) => return Some(Typed::sequence(b"A")),
            (true, 0x50) => return Some(Typed::sequence(b"B")),
            (true, 0x4d) => return Some(Typed::sequence(b"C")),
            (true, 0x4b) => return Some(Typed::sequence(b"D")),
            (true, 0x47) => return Some(Typed::sequence(b"H")),
            (true, 0x4f) => return Some(Typed::sequence(b"F")),
            (true, 0x53) => return Some(Typed::sequence(b"3~")),
            _ => {}
        }
        None
    }

    fn character(&self, index: usize) -> Option<Typed> {
        let shift = self.left_shift || self.right_shift;
        let letter = BARE[index].is_ascii_lowercase();
        // Caps lock turns letters only.
        let upper = shift != (self.caps && letter);
        let byte = if upper { SHIFTED[index] } else { BARE[index] };
        if byte == 0 {
            return None;
        }
        // With control, a letter and the signs around them make a control code.
        if self.control && (0x40..=0x7f).contains(&byte) && byte != 0x7f {
            return Some(Typed::one(byte & 0x1f));
        }
        Some(Typed::one(byte))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    fn typed(codes: &[u8]) -> Vec<u8> {
        let mut keyboard = Keyboard::new();
        codes
            .iter()
            .filter_map(|&code| keyboard.take(code))
            .flat_map(|typed| typed.bytes().to_vec())
            .collect()
    }

    #[test]
    fn letters_digits_and_shift() {
        // l, s, space, -, l, enter, each pressed and let go.
        let codes = [0x26, 0xa6, 0x1f, 0x9f, 0x39, 0x0c, 0x26, 0x1c];
        assert_eq!(typed(&codes), b"ls -l\r");
        assert_eq!(typed(&[0x2a, 0x10, 0x02, 0xaa, 0x10]), b"Q!q");
        assert_eq!(typed(&[0x36, 0x2b, 0xb6, 0x2b]), b"|\\");
    }

    #[test]
    fn caps_lock_turns_letters_and_nothing_else() {
        assert_eq!(typed(&[0x3a, 0x1e, 0x02, 0x2a, 0x1e, 0x02]), b"A1a!");
    }

    #[test]
    fn control_and_the_keys_of_their_own() {
        // Control and c, then c alone, then backspace.
        assert_eq!(typed(&[0x1d, 0x2e, 0x9d, 0x2e, 0x0e]), b"\x03c\x7f");
        assert_eq!(typed(&[0xe0, 0x1d, 0x20]), [4]);
        assert_eq!(typed(&[0xe0, 0x48, 0xe0, 0xc8]), b"\x1b[A");
        assert_eq!(typed(&[0xe0, 0x53]), b"\x1b[3~");
        // A key with nothing to type.
        assert_eq!(typed(&[0x3b, 0x1d]), b"");
    }
}
