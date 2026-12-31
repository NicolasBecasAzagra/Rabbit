// SPDX-License-Identifier: GPL-2.0-only
//! The keyboard behind an 8042 controller, which many machines have or emulate.
//! It is polled. The layout is one of [`crate::keymap`].

use core::sync::atomic::{AtomicPtr, Ordering};

use rabbit_arch::port;

use crate::keymap::{Layout, KEYS, LAYOUTS};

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

/// The bytes one key stroke types, as a terminal sends them: at most two
/// characters of UTF-8, or a sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Typed {
    bytes: [u8; 8],
    length: usize,
}

impl Typed {
    const NOTHING: Self = Self {
        bytes: [0; 8],
        length: 0,
    };

    fn push(&mut self, character: char) {
        if self.length + character.len_utf8() <= self.bytes.len() {
            self.length += character.encode_utf8(&mut self.bytes[self.length..]).len();
        }
    }

    fn one(character: char) -> Self {
        let mut typed = Self::NOTHING;
        typed.push(character);
        typed
    }

    /// `ESC [`, then what tells which key it was.
    fn sequence(tail: &[u8]) -> Self {
        let mut typed = Self::one('\x1b');
        typed.push('[');
        tail.iter().for_each(|&byte| typed.push(char::from(byte)));
        typed
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes[..self.length]
    }
}

/// What a key asks of the text kept above the screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scroll {
    /// Shift and page up.
    Up,
    /// Shift and page down.
    Down,
    /// Anything typed: back to the last line.
    End,
}

/// The `fn(Scroll)` of [`on_scroll`], null until one is set.
static SCROLL: AtomicPtr<()> = AtomicPtr::new(core::ptr::null_mut());

/// Have `hook` told of the keys that scroll, by every [`Keyboard`].
pub fn on_scroll(hook: fn(Scroll)) {
    SCROLL.store(hook as *mut (), Ordering::Release);
}

fn scroll(how: Scroll) {
    let hook = SCROLL.load(Ordering::Acquire);
    if !hook.is_null() {
        // SAFETY: only `on_scroll` stores here, and what it stores is a
        // `fn(Scroll)`.
        let hook = unsafe { core::mem::transmute::<*mut (), fn(Scroll)>(hook) };
        hook(how);
    }
}

/// Where the key of a scan code is in the tables of a layout.
const fn position(code: u8) -> Option<usize> {
    let code = code as usize;
    Some(match code {
        0x29 => 0,
        // The digits and the two signs after them.
        0x02..=0x0d => code - 0x02 + 1,
        0x10..=0x1b => code - 0x10 + 13,
        0x1e..=0x28 => code - 0x1e + 25,
        0x2b => 36,
        0x56 => 37,
        0x2c..=0x35 => code - 0x2c + 38,
        0x73 => KEYS - 1,
        _ => return None,
    })
}

/// The character a dead key makes of `base`, and the mark it stands for alone.
fn composed(mark: char, base: char) -> Option<char> {
    let (from, to) = match mark {
        '\u{300}' => ("aeiouAEIOU", "àèìòùÀÈÌÒÙ"),
        '\u{301}' => ("aeiouyAEIOUYcC", "áéíóúýÁÉÍÓÚÝćĆ"),
        '\u{302}' => ("aeiouAEIOU", "âêîôûÂÊÎÔÛ"),
        '\u{303}' => ("anoANO", "ãñõÃÑÕ"),
        '\u{308}' => ("aeiouyAEIOU", "äëïöüÿÄËÏÖÜ"),
        '\u{327}' => ("cC", "çÇ"),
        _ => return None,
    };
    let at = from.chars().position(|character| character == base)?;
    to.chars().nth(at)
}

const fn alone(mark: char) -> char {
    match mark {
        '\u{300}' => '`',
        '\u{301}' => '´',
        '\u{302}' => '^',
        '\u{303}' => '~',
        '\u{308}' => '¨',
        _ => '¸',
    }
}

const fn is_mark(character: char) -> bool {
    matches!(
        character,
        '\u{300}' | '\u{301}' | '\u{302}' | '\u{303}' | '\u{308}' | '\u{327}'
    )
}

/// What the keys held down make of the next one.
pub struct Keyboard {
    left_shift: bool,
    right_shift: bool,
    control: bool,
    alt_graph: bool,
    caps: bool,
    extended: bool,
    /// The dead key that waits for its letter.
    dead: Option<char>,
    layout: &'static Layout,
}

impl Default for Keyboard {
    fn default() -> Self {
        Self::new()
    }
}

impl Keyboard {
    pub const fn new() -> Self {
        Self {
            left_shift: false,
            right_shift: false,
            control: false,
            alt_graph: false,
            caps: false,
            extended: false,
            dead: None,
            layout: &LAYOUTS[0],
        }
    }

    pub fn set_layout(&mut self, layout: &'static Layout) {
        self.layout = layout;
        self.dead = None;
    }

    pub fn layout(&self) -> &'static Layout {
        self.layout
    }

    /// Take a scan code of the first set. Shift with page up or page down types
    /// nothing: it scrolls, see [`on_scroll`].
    pub fn take(&mut self, code: u8) -> Option<Typed> {
        let typed = self.decode(code);
        if typed.is_some() {
            scroll(Scroll::End);
        }
        typed
    }

    fn decode(&mut self, code: u8) -> Option<Typed> {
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
            // The Alt at the right, AltGr where a layout uses it.
            (true, 0x38) => self.alt_graph = pressed,
            (false, 0x3a) if pressed => self.caps = !self.caps,
            _ if !pressed => {}
            (true, 0x49) if self.left_shift || self.right_shift => scroll(Scroll::Up),
            (true, 0x51) if self.left_shift || self.right_shift => scroll(Scroll::Down),
            (false, 0x39) => return Some(self.character(' ')),
            (false, 0x01) => return Some(self.other(Typed::one('\x1b'))),
            (false, 0x0e) => return Some(self.other(Typed::one('\x7f'))),
            (false, 0x0f) => return Some(self.other(Typed::one('\t'))),
            // Enter, and that of the keypad.
            (_, 0x1c) => return Some(self.other(Typed::one('\r'))),
            // The keypad, with its numbers.
            (true, 0x35) => return Some(self.character('/')),
            (false, 0x37) => return Some(self.character('*')),
            (false, 0x4a) => return Some(self.character('-')),
            (false, 0x4e) => return Some(self.character('+')),
            (false, 0x47..=0x49) => return Some(self.character(char::from(b'7' + key - 0x47))),
            (false, 0x4b..=0x4d) => return Some(self.character(char::from(b'4' + key - 0x4b))),
            (false, 0x4f..=0x51) => return Some(self.character(char::from(b'1' + key - 0x4f))),
            (false, 0x52) => return Some(self.character('0')),
            (false, 0x53) => return Some(self.character('.')),
            (true, 0x48) => return Some(self.other(Typed::sequence(b"A"))),
            (true, 0x50) => return Some(self.other(Typed::sequence(b"B"))),
            (true, 0x4d) => return Some(self.other(Typed::sequence(b"C"))),
            (true, 0x4b) => return Some(self.other(Typed::sequence(b"D"))),
            (true, 0x47) => return Some(self.other(Typed::sequence(b"H"))),
            (true, 0x4f) => return Some(self.other(Typed::sequence(b"F"))),
            (true, 0x52) => return Some(self.other(Typed::sequence(b"2~"))),
            (true, 0x53) => return Some(self.other(Typed::sequence(b"3~"))),
            (true, 0x49) => return Some(self.other(Typed::sequence(b"5~"))),
            (true, 0x51) => return Some(self.other(Typed::sequence(b"6~"))),
            (false, _) => return self.of_the_layout(key),
            _ => {}
        }
        None
    }

    /// A key that writes no letter: a dead key before it is forgotten.
    fn other(&mut self, typed: Typed) -> Typed {
        self.dead = None;
        typed
    }

    /// Write `character`, with the dead key that waited for it.
    fn character(&mut self, character: char) -> Typed {
        let Some(mark) = self.dead.take() else {
            return Typed::one(character);
        };
        if character == ' ' {
            return Typed::one(alone(mark));
        }
        composed(mark, character).map_or_else(
            || {
                let mut both = Typed::one(alone(mark));
                both.push(character);
                both
            },
            Typed::one,
        )
    }

    fn of_the_layout(&mut self, key: u8) -> Option<Typed> {
        let index = position(key)?;
        let [bare, shifted, third] = &self.layout.levels;
        let shift = self.left_shift || self.right_shift;
        // Caps lock turns letters only.
        let letter = bare[index].is_lowercase() && shifted[index].is_uppercase();
        let mut character = if self.alt_graph && third[index] != '\0' {
            third[index]
        } else if shift != (self.caps && letter) {
            shifted[index]
        } else {
            bare[index]
        };
        if character == '\0' {
            return None;
        }
        // With control, a letter and the signs around them make a control code.
        // A layout with other letters on those keys keeps the US ones for it.
        if self.control {
            if !character.is_ascii() {
                character = LAYOUTS[0].levels[usize::from(shift)][index];
            }
            if ('\x40'..'\x7f').contains(&character) {
                return Some(self.other(Typed::one(char::from(character as u8 & 0x1f))));
            }
        }
        if is_mark(character) {
            // Pressed twice, a dead key writes its mark.
            return match self.dead.replace(character) {
                Some(mark) => {
                    self.dead = None;
                    Some(Typed::one(alone(mark)))
                }
                None => None,
            };
        }
        Some(self.character(character))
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

    std::thread_local! {
        static SCROLLED: core::cell::RefCell<Vec<Scroll>> = Default::default();
    }

    #[test]
    fn shift_and_the_page_keys_scroll_and_type_nothing() {
        on_scroll(|how| SCROLLED.with(|seen| seen.borrow_mut().push(how)));
        let seen = || SCROLLED.with(|seen| seen.take());
        // As a PS/2 keyboard sends it: the shift is let go and pressed again
        // around the key, with a prefix.
        let codes = [0x2a, 0xe0, 0xaa, 0xe0, 0x49, 0xe0, 0xc9, 0xe0, 0x2a, 0xaa];
        assert_eq!(typed(&codes), b"");
        assert_eq!(seen(), [Scroll::Up]);
        // As a USB one: the right shift.
        assert_eq!(typed(&[0x36, 0xe0, 0x51, 0xb6]), b"");
        assert_eq!(seen(), [Scroll::Down]);
        // Without shift the key is the program's, and typing goes back.
        assert_eq!(typed(&[0xe0, 0x49, 0x1e]), b"\x1b[5~a");
        assert_eq!(seen(), [Scroll::End, Scroll::End]);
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

    fn typed_with(name: &str, codes: &[u8]) -> std::string::String {
        let mut keyboard = Keyboard::new();
        keyboard.set_layout(crate::keymap::named(name.as_bytes()).unwrap());
        let bytes: Vec<u8> = codes
            .iter()
            .filter_map(|&code| keyboard.take(code))
            .flat_map(|typed| typed.bytes().to_vec())
            .collect();
        std::string::String::from_utf8(bytes).unwrap()
    }

    #[test]
    fn spanish_signs_and_accents() {
        // The key of the n with tilde, bare, with shift and with caps lock.
        assert_eq!(
            typed_with("es", &[0x27, 0x2a, 0x27, 0xaa, 0x3a, 0x27]),
            "ñÑÑ"
        );
        // AltGr and 1, 2, 3, 5, e: the signs a shell needs.
        let codes = [0xe0, 0x38, 0x02, 0x03, 0x04, 0x06, 0x12, 0xe0, 0xb8, 0x02];
        assert_eq!(typed_with("es", &codes), "|@#€€1");
        // The dead acute before a vowel, a space, a consonant and itself.
        let codes = [0x28, 0x1e, 0x28, 0x39, 0x28, 0x14, 0x28, 0x28, 0x1e];
        assert_eq!(typed_with("es", &codes), "á´´t´a");
        // Diaeresis on u, and a dead key forgotten by an arrow.
        assert_eq!(typed_with("es", &[0x2a, 0x28, 0xaa, 0x16]), "ü");
        assert_eq!(typed_with("es", &[0x28, 0xe0, 0x48, 0x1e]), "\x1b[Aa");
        // The key more of a European keyboard, and control with an ñ key.
        assert_eq!(typed_with("es", &[0x56, 0x2a, 0x56]), "<>");
        assert_eq!(typed_with("es", &[0x1d, 0x2e]), "\x03");
    }

    #[test]
    fn other_layouts() {
        // The first six letters of the top row.
        let row = [0x10, 0x11, 0x12, 0x13, 0x14, 0x15];
        assert_eq!(typed_with("us", &row), "qwerty");
        assert_eq!(typed_with("de", &row), "qwertz");
        assert_eq!(typed_with("fr", &row), "azerty");
        assert_eq!(typed_with("dvorak", &row), "\',.pyf");
        assert_eq!(typed_with("colemak", &row), "qwfpgj");
        assert_eq!(typed_with("uk", &[0x2a, 0x04, 0xaa, 0x2b]), "£#");
        assert_eq!(typed_with("br", &[0x27, 0x73]), "ç/");
    }

    #[test]
    fn the_keypad() {
        assert_eq!(
            typed(&[0x47, 0x4b, 0x4f, 0x52, 0x53, 0x4e, 0xe0, 0x35]),
            b"7410.+/"
        );
    }

    #[test]
    fn every_layout_has_the_letters_and_signs_of_a_shell() {
        for layout in &crate::keymap::LAYOUTS {
            let all: Vec<char> = layout.levels.iter().flatten().copied().collect();
            for wanted in "abcdefghijklmnopqrstuvwxyz0123456789|&;<>$\\/'\"-_=*?!#".chars() {
                assert!(all.contains(&wanted), "{} lacks {wanted}", layout.name);
            }
        }
    }
}
