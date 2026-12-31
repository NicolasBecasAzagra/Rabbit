// SPDX-License-Identifier: GPL-2.0-only
//! Text on a linear framebuffer, for a machine with no serial port (issue 26).
//!
//! The font is drawn for this project: 5 by 7 dots, and two more rows for what
//! hangs under a line, in a cell of 6 by 10. A dot is as many pixels as the size
//! of the screen asks for, see [`TextScreen::scale_for`].
//! The screen is never read back (reading video memory is very slow): what each
//! cell shows is kept in memory, and after the last line a quarter of the screen
//! is scrolled at once. A write marks the cells it changes and then draws them a
//! line of pixels at a time, composed in memory and copied in one run, which
//! suits a write combining framebuffer.
//!
//! With a [`Scrollback`], the lines that leave the top are kept and
//! [`TextScreen::scroll`] looks back at them. What is written meanwhile does not
//! move the view; a dashed line along the bottom says that there is more below.

use core::sync::atomic::{AtomicBool, Ordering};

use crate::ps2::Scroll;
use crate::scrollback::Scrollback;

/// Dots of a glyph.
const GLYPH_ROWS: usize = 9;
/// Squares of the grid a cell is described on, two for each dot: fine enough for
/// the signs that are not made of dots.
const DOT: usize = 2;
const GRID_WIDTH: usize = 6 * DOT;
const GRID_HEIGHT: usize = 10 * DOT;
/// Pixels of a dot at most.
const MAX_SCALE: usize = 16;
/// Columns and lines a screen keeps before its text grows.
const LEAST_COLUMNS: usize = 80;
const LEAST_LINES: usize = 25;

/// The sixteen colours, as red, green and blue: the eight of a terminal, then
/// their bright ones. The first is the background.
const PALETTE: [u32; 16] = [
    0x0b0e14, 0xe06c75, 0x8fd694, 0xe5c07b, 0x4a63ff, 0xc678dd, 0x56d4dd, 0xd7dae0, 0x5c6370,
    0xff7b85, 0xa9f0a9, 0xffd787, 0x8fa2ff, 0xdf9bf0, 0x7ee8f0, 0xffffff,
];
/// The colour of text nothing chose one for, and of the cursor.
const INK: u8 = 7;
const PAPER: u8 = 0;
const CURSOR: u8 = 14;

/// Lines of the grid of a cell where the cursor is drawn, under the glyph.
const CURSOR_ROWS: core::ops::Range<usize> = 17..19;

/// Lines of text a screen has at most.
const MAX_ROWS: usize = 160;
/// Pixels of one line composed in memory before they are copied to the screen.
const RUN: usize = 256;

/// Lines of the grid of a cell of the dashes under a view of earlier lines.
const MORE_ROWS: core::ops::Range<usize> = 18..GRID_HEIGHT;

/// Glyphs from here are the 256 patterns of braille, drawn as dots.
const BRAILLE: u16 = 0x100;
/// Glyphs from here are lines from the middle of a cell to its sides, one bit
/// of the offset for each side: [`LEFT`], [`RIGHT`], [`UP`] and [`DOWN`].
const BOX: u16 = 0x200;
const LEFT: u8 = 1;
const RIGHT: u8 = 2;
const UP: u8 = 4;
const DOWN: u8 = 8;
/// Glyphs from here are the block elements, in the order they have from U+2580.
const BLOCK: u16 = 0x210;
/// Glyphs from here are drawn from [`SIGNS`].
const SIGN: u16 = 0x230;
/// Glyphs from here are drawn from [`EXTRA`].
const LATIN: u16 = 0x300;

/// The signs of a prompt that are drawn finer than by dots.
const SIGNS: [char; 3] = [
    '\u{279c}', // arrow
    '\u{27a4}', // arrowhead
    '\u{00b7}', // middle dot
];

/// What a cell shows: a byte, its colour in the low half of `colours` and the
/// colour behind it in the high one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Cell {
    /// A byte of ASCII, or [`BRAILLE`] plus its dots, [`BOX`] plus its sides,
    /// [`BLOCK`] plus its number, or one of [`SIGNS`] or of [`EXTRA`]. In two
    /// bytes, so that a cell takes three.
    glyph: [u8; 2],
    colours: u8,
}

impl Cell {
    pub const BLANK: Self = Self {
        glyph: (b' ' as u16).to_le_bytes(),
        colours: INK | PAPER << 4,
    };

    fn glyph(self) -> u16 {
        u16::from_le_bytes(self.glyph)
    }

    /// Whether it shows nothing: a space on the plain background.
    pub(crate) fn is_empty(self) -> bool {
        self.glyph() == u16::from(b' ') && self.colours >> 4 == PAPER
    }

    #[cfg(test)]
    pub(crate) fn of(glyph: u16) -> Self {
        Self {
            glyph: glyph.to_le_bytes(),
            ..Self::BLANK
        }
    }
}

/// The first byte the font has a glyph for. It ends at `~`.
pub const FIRST: u8 = 0x20;

/// One glyph per printable ASCII byte: nine rows, the last two below the line,
/// bit 4 the leftmost dot.
#[rustfmt::skip]
pub const FONT: [[u8; GLYPH_ROWS]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // space
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04, 0x00, 0x00], // !
    [0x0a, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // "
    [0x0a, 0x1f, 0x0a, 0x0a, 0x0a, 0x1f, 0x0a, 0x00, 0x00], // #
    [0x04, 0x0f, 0x14, 0x0e, 0x05, 0x1e, 0x04, 0x00, 0x00], // $
    [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03, 0x00, 0x00], // %
    [0x0c, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0d, 0x00, 0x00], // &
    [0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // '
    [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02, 0x00, 0x00], // (
    [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08, 0x00, 0x00], // )
    [0x00, 0x0a, 0x04, 0x1f, 0x04, 0x0a, 0x00, 0x00, 0x00], // *
    [0x00, 0x04, 0x04, 0x1f, 0x04, 0x04, 0x00, 0x00, 0x00], // +
    [0x00, 0x00, 0x00, 0x00, 0x0c, 0x04, 0x08, 0x00, 0x00], // ,
    [0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00, 0x00, 0x00], // -
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c, 0x00, 0x00], // .
    [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00, 0x00, 0x00], // /
    [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e, 0x00, 0x00], // 0
    [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e, 0x00, 0x00], // 1
    [0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f, 0x00, 0x00], // 2
    [0x1f, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0e, 0x00, 0x00], // 3
    [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02, 0x00, 0x00], // 4
    [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e, 0x00, 0x00], // 5
    [0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e, 0x00, 0x00], // 6
    [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08, 0x00, 0x00], // 7
    [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e, 0x00, 0x00], // 8
    [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c, 0x00, 0x00], // 9
    [0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x0c, 0x00, 0x00, 0x00], // :
    [0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x04, 0x08, 0x00, 0x00], // ;
    [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02, 0x00, 0x00], // <
    [0x00, 0x00, 0x1f, 0x00, 0x1f, 0x00, 0x00, 0x00, 0x00], // =
    [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08, 0x00, 0x00], // >
    [0x0e, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04, 0x00, 0x00], // ?
    [0x0e, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0e, 0x00, 0x00], // @
    [0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11, 0x00, 0x00], // A
    [0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e, 0x00, 0x00], // B
    [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e, 0x00, 0x00], // C
    [0x1c, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1c, 0x00, 0x00], // D
    [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f, 0x00, 0x00], // E
    [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10, 0x00, 0x00], // F
    [0x0e, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0f, 0x00, 0x00], // G
    [0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11, 0x00, 0x00], // H
    [0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e, 0x00, 0x00], // I
    [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0c, 0x00, 0x00], // J
    [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11, 0x00, 0x00], // K
    [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f, 0x00, 0x00], // L
    [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11, 0x00, 0x00], // M
    [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x00, 0x00], // N
    [0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e, 0x00, 0x00], // O
    [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10, 0x00, 0x00], // P
    [0x0e, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0d, 0x00, 0x00], // Q
    [0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11, 0x00, 0x00], // R
    [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e, 0x00, 0x00], // S
    [0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x00], // T
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e, 0x00, 0x00], // U
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04, 0x00, 0x00], // V
    [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0a, 0x00, 0x00], // W
    [0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11, 0x00, 0x00], // X
    [0x11, 0x11, 0x0a, 0x04, 0x04, 0x04, 0x04, 0x00, 0x00], // Y
    [0x1f, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1f, 0x00, 0x00], // Z
    [0x0e, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0e, 0x00, 0x00], // [
    [0x00, 0x10, 0x08, 0x04, 0x02, 0x01, 0x00, 0x00, 0x00], // backslash
    [0x0e, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0e, 0x00, 0x00], // ]
    [0x04, 0x0a, 0x11, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // ^
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1f, 0x00, 0x00], // _
    [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // `
    [0x00, 0x00, 0x0e, 0x01, 0x0f, 0x11, 0x0f, 0x00, 0x00], // a
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1e, 0x00, 0x00], // b
    [0x00, 0x00, 0x0e, 0x10, 0x10, 0x11, 0x0e, 0x00, 0x00], // c
    [0x01, 0x01, 0x0d, 0x13, 0x11, 0x11, 0x0f, 0x00, 0x00], // d
    [0x00, 0x00, 0x0e, 0x11, 0x1f, 0x10, 0x0e, 0x00, 0x00], // e
    [0x06, 0x09, 0x08, 0x1c, 0x08, 0x08, 0x08, 0x00, 0x00], // f
    [0x00, 0x00, 0x0f, 0x11, 0x11, 0x11, 0x0f, 0x01, 0x0e], // g
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11, 0x00, 0x00], // h
    [0x04, 0x00, 0x0c, 0x04, 0x04, 0x04, 0x0e, 0x00, 0x00], // i
    [0x02, 0x00, 0x06, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0c], // j
    [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12, 0x00, 0x00], // k
    [0x0c, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e, 0x00, 0x00], // l
    [0x00, 0x00, 0x1a, 0x15, 0x15, 0x15, 0x15, 0x00, 0x00], // m
    [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11, 0x00, 0x00], // n
    [0x00, 0x00, 0x0e, 0x11, 0x11, 0x11, 0x0e, 0x00, 0x00], // o
    [0x00, 0x00, 0x1e, 0x11, 0x11, 0x11, 0x1e, 0x10, 0x10], // p
    [0x00, 0x00, 0x0f, 0x11, 0x11, 0x11, 0x0f, 0x01, 0x01], // q
    [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10, 0x00, 0x00], // r
    [0x00, 0x00, 0x0f, 0x10, 0x0e, 0x01, 0x1e, 0x00, 0x00], // s
    [0x08, 0x08, 0x1c, 0x08, 0x08, 0x09, 0x06, 0x00, 0x00], // t
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0d, 0x00, 0x00], // u
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x0a, 0x04, 0x00, 0x00], // v
    [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0a, 0x00, 0x00], // w
    [0x00, 0x00, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x00, 0x00], // x
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x11, 0x0f, 0x01, 0x0e], // y
    [0x00, 0x00, 0x1f, 0x02, 0x04, 0x08, 0x1f, 0x00, 0x00], // z
    [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02, 0x00, 0x00], // {
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x00], // |
    [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08, 0x00, 0x00], // }
    [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00, 0x00, 0x00], // ~
];

/// The letters and signs past ASCII that the layouts of a keyboard type, then
/// the punctuation and the signs a model writes.
#[rustfmt::skip]
const EXTRA: [(char, [u8; GLYPH_ROWS]); 111] = [
    ('¡', [0x04, 0x00, 0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x00]),
    ('¢', [0x00, 0x04, 0x0e, 0x14, 0x14, 0x0e, 0x04, 0x00, 0x00]),
    ('£', [0x06, 0x09, 0x08, 0x1c, 0x08, 0x08, 0x1f, 0x00, 0x00]),
    ('¤', [0x00, 0x11, 0x0e, 0x0a, 0x0e, 0x11, 0x00, 0x00, 0x00]),
    ('¥', [0x11, 0x0a, 0x04, 0x1f, 0x04, 0x1f, 0x04, 0x00, 0x00]),
    ('¦', [0x04, 0x04, 0x04, 0x00, 0x04, 0x04, 0x04, 0x00, 0x00]),
    ('§', [0x0e, 0x10, 0x0c, 0x12, 0x0c, 0x02, 0x1c, 0x00, 0x00]),
    ('¨', [0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
    ('©', [0x0e, 0x11, 0x17, 0x15, 0x17, 0x11, 0x0e, 0x00, 0x00]),
    ('ª', [0x0c, 0x02, 0x0e, 0x0e, 0x00, 0x1e, 0x00, 0x00, 0x00]),
    ('«', [0x00, 0x05, 0x0a, 0x14, 0x0a, 0x05, 0x00, 0x00, 0x00]),
    ('¬', [0x00, 0x00, 0x1f, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00]),
    ('®', [0x0e, 0x11, 0x1d, 0x1d, 0x1b, 0x11, 0x0e, 0x00, 0x00]),
    ('°', [0x0c, 0x12, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
    ('±', [0x04, 0x04, 0x1f, 0x04, 0x04, 0x00, 0x1f, 0x00, 0x00]),
    ('²', [0x18, 0x04, 0x08, 0x1c, 0x00, 0x00, 0x00, 0x00, 0x00]),
    ('³', [0x18, 0x04, 0x08, 0x04, 0x18, 0x00, 0x00, 0x00, 0x00]),
    ('´', [0x02, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
    ('µ', [0x00, 0x00, 0x12, 0x12, 0x12, 0x12, 0x1d, 0x10, 0x10]),
    ('¸', [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x0c]),
    ('¹', [0x08, 0x18, 0x08, 0x08, 0x1c, 0x00, 0x00, 0x00, 0x00]),
    ('º', [0x0c, 0x12, 0x0c, 0x00, 0x1e, 0x00, 0x00, 0x00, 0x00]),
    ('»', [0x00, 0x14, 0x0a, 0x05, 0x0a, 0x14, 0x00, 0x00, 0x00]),
    ('¼', [0x11, 0x12, 0x04, 0x0a, 0x16, 0x0f, 0x02, 0x00, 0x00]),
    ('½', [0x11, 0x12, 0x04, 0x08, 0x16, 0x02, 0x07, 0x00, 0x00]),
    ('¾', [0x1a, 0x0a, 0x1a, 0x04, 0x0a, 0x17, 0x02, 0x00, 0x00]),
    ('¿', [0x04, 0x00, 0x04, 0x08, 0x10, 0x11, 0x0e, 0x00, 0x00]),
    ('À', [0x08, 0x04, 0x0e, 0x1f, 0x11, 0x11, 0x11, 0x00, 0x00]),
    ('Á', [0x02, 0x04, 0x0e, 0x1f, 0x11, 0x11, 0x11, 0x00, 0x00]),
    ('Â', [0x04, 0x0a, 0x0e, 0x1f, 0x11, 0x11, 0x11, 0x00, 0x00]),
    ('Ã', [0x0d, 0x16, 0x0e, 0x1f, 0x11, 0x11, 0x11, 0x00, 0x00]),
    ('Ä', [0x0a, 0x00, 0x0e, 0x1f, 0x11, 0x11, 0x11, 0x00, 0x00]),
    ('Ç', [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e, 0x04, 0x0c]),
    ('È', [0x08, 0x04, 0x1f, 0x1e, 0x10, 0x10, 0x1f, 0x00, 0x00]),
    ('É', [0x02, 0x04, 0x1f, 0x1e, 0x10, 0x10, 0x1f, 0x00, 0x00]),
    ('Ê', [0x04, 0x0a, 0x1f, 0x1e, 0x10, 0x10, 0x1f, 0x00, 0x00]),
    ('Ë', [0x0a, 0x00, 0x1f, 0x1e, 0x10, 0x10, 0x1f, 0x00, 0x00]),
    ('Ì', [0x08, 0x04, 0x0e, 0x04, 0x04, 0x04, 0x0e, 0x00, 0x00]),
    ('Í', [0x02, 0x04, 0x0e, 0x04, 0x04, 0x04, 0x0e, 0x00, 0x00]),
    ('Î', [0x04, 0x0a, 0x0e, 0x04, 0x04, 0x04, 0x0e, 0x00, 0x00]),
    ('Ï', [0x0a, 0x00, 0x0e, 0x04, 0x04, 0x04, 0x0e, 0x00, 0x00]),
    ('Ñ', [0x0d, 0x16, 0x11, 0x19, 0x15, 0x13, 0x11, 0x00, 0x00]),
    ('Ò', [0x08, 0x04, 0x0e, 0x11, 0x11, 0x11, 0x0e, 0x00, 0x00]),
    ('Ó', [0x02, 0x04, 0x0e, 0x11, 0x11, 0x11, 0x0e, 0x00, 0x00]),
    ('Ô', [0x04, 0x0a, 0x0e, 0x11, 0x11, 0x11, 0x0e, 0x00, 0x00]),
    ('Õ', [0x0d, 0x16, 0x0e, 0x11, 0x11, 0x11, 0x0e, 0x00, 0x00]),
    ('Ö', [0x0a, 0x00, 0x0e, 0x11, 0x11, 0x11, 0x0e, 0x00, 0x00]),
    ('×', [0x00, 0x00, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x00, 0x00]),
    ('Ù', [0x08, 0x04, 0x11, 0x11, 0x11, 0x11, 0x0e, 0x00, 0x00]),
    ('Ú', [0x02, 0x04, 0x11, 0x11, 0x11, 0x11, 0x0e, 0x00, 0x00]),
    ('Û', [0x04, 0x0a, 0x11, 0x11, 0x11, 0x11, 0x0e, 0x00, 0x00]),
    ('Ü', [0x0a, 0x00, 0x11, 0x11, 0x11, 0x11, 0x0e, 0x00, 0x00]),
    ('Ý', [0x02, 0x04, 0x11, 0x0a, 0x04, 0x04, 0x04, 0x00, 0x00]),
    ('ß', [0x0c, 0x12, 0x14, 0x12, 0x11, 0x11, 0x16, 0x10, 0x00]),
    ('à', [0x08, 0x04, 0x00, 0x0e, 0x0f, 0x11, 0x0f, 0x00, 0x00]),
    ('á', [0x02, 0x04, 0x00, 0x0e, 0x0f, 0x11, 0x0f, 0x00, 0x00]),
    ('â', [0x04, 0x0a, 0x00, 0x0e, 0x0f, 0x11, 0x0f, 0x00, 0x00]),
    ('ã', [0x0d, 0x16, 0x00, 0x0e, 0x0f, 0x11, 0x0f, 0x00, 0x00]),
    ('ä', [0x00, 0x0a, 0x00, 0x0e, 0x0f, 0x11, 0x0f, 0x00, 0x00]),
    ('ç', [0x00, 0x00, 0x0e, 0x10, 0x10, 0x11, 0x0e, 0x04, 0x0c]),
    ('è', [0x08, 0x04, 0x00, 0x0e, 0x1f, 0x10, 0x0e, 0x00, 0x00]),
    ('é', [0x02, 0x04, 0x00, 0x0e, 0x1f, 0x10, 0x0e, 0x00, 0x00]),
    ('ê', [0x04, 0x0a, 0x00, 0x0e, 0x1f, 0x10, 0x0e, 0x00, 0x00]),
    ('ë', [0x00, 0x0a, 0x00, 0x0e, 0x1f, 0x10, 0x0e, 0x00, 0x00]),
    ('ì', [0x08, 0x04, 0x00, 0x0c, 0x04, 0x04, 0x0e, 0x00, 0x00]),
    ('í', [0x02, 0x04, 0x00, 0x0c, 0x04, 0x04, 0x0e, 0x00, 0x00]),
    ('î', [0x04, 0x0a, 0x00, 0x0c, 0x04, 0x04, 0x0e, 0x00, 0x00]),
    ('ï', [0x00, 0x0a, 0x00, 0x0c, 0x04, 0x04, 0x0e, 0x00, 0x00]),
    ('ñ', [0x0d, 0x16, 0x00, 0x16, 0x19, 0x11, 0x11, 0x00, 0x00]),
    ('ò', [0x08, 0x04, 0x00, 0x0e, 0x11, 0x11, 0x0e, 0x00, 0x00]),
    ('ó', [0x02, 0x04, 0x00, 0x0e, 0x11, 0x11, 0x0e, 0x00, 0x00]),
    ('ô', [0x04, 0x0a, 0x00, 0x0e, 0x11, 0x11, 0x0e, 0x00, 0x00]),
    ('õ', [0x0d, 0x16, 0x00, 0x0e, 0x11, 0x11, 0x0e, 0x00, 0x00]),
    ('ö', [0x00, 0x0a, 0x00, 0x0e, 0x11, 0x11, 0x0e, 0x00, 0x00]),
    ('÷', [0x00, 0x04, 0x00, 0x1f, 0x00, 0x04, 0x00, 0x00, 0x00]),
    ('ù', [0x08, 0x04, 0x00, 0x11, 0x11, 0x13, 0x0d, 0x00, 0x00]),
    ('ú', [0x02, 0x04, 0x00, 0x11, 0x11, 0x13, 0x0d, 0x00, 0x00]),
    ('û', [0x04, 0x0a, 0x00, 0x11, 0x11, 0x13, 0x0d, 0x00, 0x00]),
    ('ü', [0x00, 0x0a, 0x00, 0x11, 0x11, 0x13, 0x0d, 0x00, 0x00]),
    ('ý', [0x02, 0x04, 0x00, 0x11, 0x11, 0x11, 0x0f, 0x01, 0x0e]),
    ('ÿ', [0x00, 0x0a, 0x00, 0x11, 0x11, 0x11, 0x0f, 0x01, 0x0e]),
    ('Ć', [0x02, 0x04, 0x0e, 0x11, 0x10, 0x11, 0x0e, 0x00, 0x00]),
    ('ć', [0x02, 0x04, 0x00, 0x0e, 0x10, 0x11, 0x0e, 0x00, 0x00]),
    ('€', [0x07, 0x08, 0x1e, 0x08, 0x1e, 0x08, 0x07, 0x00, 0x00]),
    ('…', [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x15, 0x00, 0x00]),
    ('•', [0x00, 0x00, 0x0e, 0x1f, 0x1f, 0x0e, 0x00, 0x00, 0x00]),
    ('←', [0x00, 0x00, 0x04, 0x08, 0x1f, 0x08, 0x04, 0x00, 0x00]),
    ('→', [0x00, 0x00, 0x04, 0x02, 0x1f, 0x02, 0x04, 0x00, 0x00]),
    ('↑', [0x04, 0x0e, 0x15, 0x04, 0x04, 0x04, 0x04, 0x00, 0x00]),
    ('↓', [0x04, 0x04, 0x04, 0x04, 0x15, 0x0e, 0x04, 0x00, 0x00]),
    ('↔', [0x00, 0x00, 0x00, 0x0a, 0x1f, 0x0a, 0x00, 0x00, 0x00]),
    ('⇐', [0x00, 0x00, 0x04, 0x0f, 0x10, 0x0f, 0x04, 0x00, 0x00]),
    ('⇒', [0x00, 0x00, 0x04, 0x1e, 0x01, 0x1e, 0x04, 0x00, 0x00]),
    ('⇔', [0x00, 0x00, 0x0a, 0x1f, 0x00, 0x1f, 0x0a, 0x00, 0x00]),
    ('✓', [0x00, 0x00, 0x01, 0x02, 0x14, 0x08, 0x00, 0x00, 0x00]),
    ('✗', [0x00, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x00, 0x00, 0x00]),
    ('≤', [0x02, 0x04, 0x08, 0x04, 0x02, 0x00, 0x0e, 0x00, 0x00]),
    ('≥', [0x08, 0x04, 0x02, 0x04, 0x08, 0x00, 0x0e, 0x00, 0x00]),
    ('≠', [0x00, 0x02, 0x1f, 0x04, 0x1f, 0x08, 0x00, 0x00, 0x00]),
    ('≈', [0x00, 0x08, 0x15, 0x02, 0x08, 0x15, 0x02, 0x00, 0x00]),
    ('√', [0x03, 0x02, 0x02, 0x02, 0x12, 0x0a, 0x04, 0x00, 0x00]),
    ('∞', [0x00, 0x00, 0x0a, 0x15, 0x15, 0x0a, 0x00, 0x00, 0x00]),
    ('■', [0x00, 0x00, 0x1f, 0x1f, 0x1f, 0x1f, 0x1f, 0x00, 0x00]),
    ('□', [0x00, 0x00, 0x1f, 0x11, 0x11, 0x11, 0x1f, 0x00, 0x00]),
    ('▶', [0x00, 0x08, 0x0c, 0x0e, 0x0c, 0x08, 0x00, 0x00, 0x00]),
    ('◀', [0x00, 0x02, 0x06, 0x0e, 0x06, 0x02, 0x00, 0x00, 0x00]),
    ('▲', [0x00, 0x00, 0x04, 0x0e, 0x0e, 0x1f, 0x1f, 0x00, 0x00]),
    ('▼', [0x00, 0x00, 0x1f, 0x1f, 0x0e, 0x0e, 0x04, 0x00, 0x00]),
    ('○', [0x00, 0x00, 0x0e, 0x11, 0x11, 0x11, 0x0e, 0x00, 0x00]),
    ('●', [0x00, 0x00, 0x0e, 0x1f, 0x1f, 0x1f, 0x0e, 0x00, 0x00]),
    ('◆', [0x00, 0x04, 0x0e, 0x1f, 0x0e, 0x04, 0x00, 0x00, 0x00]),
];

/// A character drawn as another that the font has.
const fn alike(value: u32) -> u32 {
    let to = match value {
        // Quotes, primes, hyphens, spaces and other forms of ASCII.
        0x2018..=0x201b | 0x2032 => '\'',
        0x201c..=0x201f | 0x2033 => '"',
        0x2010..=0x2013 | 0x2212 => '-',
        0x00a0 | 0x2000..=0x200a | 0x202f | 0x205f | 0x3000 => ' ',
        0x2039 => '<',
        0x203a => '>',
        0x2044 | 0x2215 => '/',
        0x2217 => '*',
        // A long dash is a line across the cell.
        0x2014 | 0x2015 => '\u{2500}',
        0x2219 | 0x22c5 => '\u{00b7}',
        0x2023 | 0x25b8 | 0x25ba => '\u{25b6}',
        0x25c2 | 0x25c4 => '\u{25c0}',
        0x25b4 => '\u{25b2}',
        0x25be => '\u{25bc}',
        0x25aa | 0x25fc | 0x25fe => '\u{25a0}',
        0x25ab | 0x25fb | 0x25fd | 0x2610 => '\u{25a1}',
        0x25e6 => '\u{25cb}',
        0x2714 | 0x2705 => '\u{2713}',
        0x2718 | 0x274c | 0x2715 | 0x2716 => '\u{2717}',
        0x2794 | 0x27f6 => '\u{2192}',
        0x27f5 => '\u{2190}',
        0x27f9 => '\u{21d2}',
        _ => return value,
    };
    to as u32
}

/// Whether a character takes no room: joiners, marks of direction and of the
/// look of the one before, and combining accents.
const fn takes_no_room(value: u32) -> bool {
    matches!(
        value,
        0x00ad | 0x0300..=0x036f | 0x200b..=0x200f | 0x2060 | 0xfe00..=0xfe0f | 0xfeff
    )
}

/// The sides the lines of a box drawing character reach. A heavy, double,
/// dashed or rounded line is drawn as a plain one.
const fn sides(value: u32) -> u8 {
    match value {
        0x2500 | 0x2501 | 0x2504 | 0x2505 | 0x2508 | 0x2509 => LEFT | RIGHT,
        0x254c | 0x254d | 0x2550 | 0x257c | 0x257e => LEFT | RIGHT,
        0x2502 | 0x2503 | 0x2506 | 0x2507 | 0x250a | 0x250b => UP | DOWN,
        0x254e | 0x254f | 0x2551 | 0x257d | 0x257f => UP | DOWN,
        0x250c..=0x250f | 0x2552..=0x2554 | 0x256d => RIGHT | DOWN,
        0x2510..=0x2513 | 0x2555..=0x2557 | 0x256e => LEFT | DOWN,
        0x2514..=0x2517 | 0x2558..=0x255a | 0x2570 => RIGHT | UP,
        0x2518..=0x251b | 0x255b..=0x255d | 0x256f => LEFT | UP,
        0x251c..=0x2523 | 0x255e..=0x2560 => RIGHT | UP | DOWN,
        0x2524..=0x252b | 0x2561..=0x2563 => LEFT | UP | DOWN,
        0x252c..=0x2533 | 0x2564..=0x2566 => LEFT | RIGHT | DOWN,
        0x2534..=0x253b | 0x2567..=0x2569 => LEFT | RIGHT | UP,
        0x2574 | 0x2578 => LEFT,
        0x2575 | 0x2579 => UP,
        0x2576 | 0x257a => RIGHT,
        0x2577 | 0x257b => DOWN,
        _ => LEFT | RIGHT | UP | DOWN,
    }
}

/// The glyph of a character: `?` for one there is none for, and `None` for one
/// that takes no room.
fn glyph_of(value: u32) -> Option<u16> {
    if takes_no_room(value) {
        return None;
    }
    let value = match alike(value) {
        // The three diagonals of the box drawing block.
        0x2571 => u32::from('/'),
        0x2572 => u32::from('\\'),
        0x2573 => u32::from('X'),
        other => other,
    };
    Some(match value {
        0x2800..=0x28ff => BRAILLE + (value - 0x2800) as u16,
        0x2500..=0x257f => BOX + u16::from(sides(value)),
        0x2580..=0x259f => BLOCK + (value - 0x2580) as u16,
        0x20..=0x7e => value as u16,
        _ => {
            if let Some(at) = EXTRA.iter().position(|&(sign, _)| u32::from(sign) == value) {
                LATIN + at as u16
            } else {
                SIGNS
                    .iter()
                    .position(|&sign| u32::from(sign) == value)
                    .map_or(u16::from(b'?'), |at| SIGN + at as u16)
            }
        }
    })
}

/// Whether the square `x`, `y` of the grid is in the block element `number`.
fn block(number: u16, x: usize, y: usize) -> bool {
    let number = usize::from(number);
    // The pattern of a shade goes by squares of a dot.
    let (odd_column, odd_row) = (x / DOT % 2 == 1, y / DOT % 2 == 1);
    match number {
        0 => y < GRID_HEIGHT / 2,
        // Eighths from the bottom, then from the left.
        1..=8 => y >= GRID_HEIGHT - (number * GRID_HEIGHT + 4) / 8,
        9..=15 => x < ((16 - number) * GRID_WIDTH + 4) / 8,
        16 => x >= GRID_WIDTH / 2,
        17 => !odd_column && !odd_row,
        18 => odd_column == odd_row,
        19 => !(odd_column && odd_row),
        20 => y < GRID_HEIGHT / 8,
        21 => x >= GRID_WIDTH - DOT,
        _ => {
            // Quadrants: top left, top right, bottom left, bottom right.
            const QUADRANTS: [u8; 10] = [4, 8, 1, 13, 9, 7, 11, 2, 6, 14];
            let quadrant = u8::from(x >= GRID_WIDTH / 2) + 2 * u8::from(y >= GRID_HEIGHT / 2);
            QUADRANTS
                .get(number - 22)
                .is_some_and(|set| set >> quadrant & 1 != 0)
        }
    }
}

/// Whether the square at `x`, `y` of the grid of `glyph` is ink.
fn lit(glyph: u16, x: usize, y: usize) -> bool {
    if (BOX..BLOCK).contains(&glyph) {
        // The middle of the cell, where the lines of neighbours meet.
        let (across, down) = ((5..7).contains(&x), (9..11).contains(&y));
        let reaches = |side: u8| (glyph - BOX) as u8 & side != 0;
        return down && (reaches(LEFT) && x < 7 || reaches(RIGHT) && x >= 5)
            || across && (reaches(UP) && y < 11 || reaches(DOWN) && y >= 9);
    }
    if (BLOCK..SIGN).contains(&glyph) {
        return block(glyph - BLOCK, x, y);
    }
    if (SIGN..LATIN).contains(&glyph) {
        let (across, down) = ((5..7).contains(&x), (9..11).contains(&y));
        return match glyph - SIGN {
            // A shaft and a head.
            0 => down && x < 9 || x >= 5 && x + y.abs_diff(10) <= 11 && y.abs_diff(10) <= 5,
            1 => x >= 1 && y.abs_diff(10) * 3 <= (11 - x) * 2,
            _ => across && down,
        };
    }
    if (BRAILLE..BOX).contains(&glyph) {
        // Two dots across and four down, with a gap between them.
        let (column, row) = (x / 6, y / 5);
        if x % 6 >= 4 || y % 5 >= 4 {
            return false;
        }
        // The bits of braille go down the first column, then the second, and the
        // fourth row came later.
        let bit = match (column, row) {
            (_, 3) => 6 + column,
            _ => column * 3 + row,
        };
        return (glyph - BRAILLE) >> bit & 1 != 0;
    }
    let drawn = match glyph.checked_sub(LATIN) {
        Some(at) => EXTRA.get(usize::from(at)).map(|(_, rows)| rows),
        None => glyph
            .checked_sub(u16::from(FIRST))
            .and_then(|at| FONT.get(usize::from(at))),
    };
    let rows = drawn.unwrap_or(&FONT[usize::from(b'?' - FIRST)]);
    let dot = x / DOT;
    let bits = rows.get(y / DOT).copied().unwrap_or(0);
    dot < 5 && bits & (0x10 >> dot) != 0
}

/// A text console over a framebuffer of 32 bit pixels.
pub struct TextScreen {
    /// Once set, nothing more is drawn: another writer has taken the picture.
    stop: Option<&'static AtomicBool>,
    pixels: *mut u32,
    stride: usize,
    columns: usize,
    rows: usize,
    /// Pixels of a dot.
    scale: usize,
    column: usize,
    row: usize,
    cells: &'static mut [Cell],
    /// Whether red is the lowest byte of a pixel rather than blue.
    red_first: bool,
    foreground: u8,
    background: u8,
    bold: bool,
    escape: Escape,
    /// The character being read from several bytes, and how many are to come.
    pending: (u32, u8),
    /// For each line, the columns that changed since they were drawn: from the
    /// first to before the second, none when they are equal.
    dirty: [(u16, u16); MAX_ROWS],
    /// The lines that left the top, if any are kept, and how many of them the
    /// view is above the last line.
    history: Option<Scrollback>,
    back: usize,
}

/// Where in a control sequence the writer is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Escape {
    No,
    /// After `ESC`.
    Started,
    /// After `ESC [`, until the byte that ends it: the numbers read so far, how
    /// many, and whether it is a private one, which does nothing here.
    Sequence {
        numbers: [u16; 4],
        count: usize,
        private: bool,
    },
}

// SAFETY: the pointer is to video memory that only this value writes, and the
// methods that write take `&mut self`.
unsafe impl Send for TextScreen {}

impl TextScreen {
    /// Pixels of a dot on a picture of `width` by `height`: two up to 1080
    /// lines or so, then more in proportion to the height, so that text on a
    /// large panel stays readable, and fewer on a picture too small to keep 80
    /// columns and 25 lines that way.
    pub const fn scale_for(width: usize, height: usize) -> usize {
        let mut scale = (height.saturating_add(270)) / 540;
        if scale < 2 {
            scale = 2;
        }
        if scale > MAX_SCALE {
            scale = MAX_SCALE;
        }
        while scale > 1
            && (width / (6 * scale) < LEAST_COLUMNS || height / (10 * scale) < LEAST_LINES)
        {
            scale -= 1;
        }
        scale
    }

    /// A console over `height` lines of `width` visible pixels, `stride` pixels
    /// apart, that remembers its cells in `cells`: as many lines as those hold.
    /// `None` when not even one line fits or the sizes disagree.
    ///
    /// # Safety
    ///
    /// `pixels` must be valid for writes of `stride * height` words for as long
    /// as the value lives, and nothing else may write them meanwhile.
    pub unsafe fn new(
        pixels: *mut u32,
        width: usize,
        height: usize,
        stride: usize,
        red_first: bool,
        cells: &'static mut [Cell],
    ) -> Option<Self> {
        let scale = Self::scale_for(width, height);
        // SAFETY: the caller's promise is the one `with_scale` asks for.
        unsafe { Self::with_scale(pixels, width, height, stride, red_first, cells, scale) }
    }

    /// [`Self::new`] with the pixels of a dot chosen.
    ///
    /// # Safety
    ///
    /// As [`Self::new`].
    unsafe fn with_scale(
        pixels: *mut u32,
        width: usize,
        height: usize,
        stride: usize,
        red_first: bool,
        cells: &'static mut [Cell],
        scale: usize,
    ) -> Option<Self> {
        let (columns, rows) = (width / (6 * scale), height / (10 * scale));
        if pixels.is_null() || columns == 0 || stride < width {
            return None;
        }
        let rows = rows.min(cells.len() / columns).min(MAX_ROWS);
        if rows == 0 {
            return None;
        }
        cells.fill(Cell::BLANK);
        let mut screen = Self {
            stop: None,
            pixels,
            stride,
            columns,
            rows,
            scale,
            column: 0,
            row: 0,
            cells,
            red_first,
            foreground: INK,
            background: PAPER,
            bold: false,
            escape: Escape::No,
            pending: (0, 0),
            dirty: [(0, 0); MAX_ROWS],
            history: None,
            back: 0,
        };
        // The margins too, so that nothing of the firmware stays around.
        let run = [screen.pixel_of(PAPER); RUN];
        for y in 0..height {
            for x in (0..width).step_by(RUN) {
                screen.copy(x, y, &run[..RUN.min(width - x)]);
            }
        }
        screen.mark_cursor();
        screen.flush();
        Some(screen)
    }

    /// Stop drawing, in the middle of a write too, once `flag` is set.
    pub fn stop_on(&mut self, flag: &'static AtomicBool) {
        self.stop = Some(flag);
    }

    /// Keep the lines that leave the top in `history`.
    pub fn keep(&mut self, history: Scrollback) {
        self.history = Some(history);
    }

    /// Look at earlier lines, a screen but one at a time, or go back.
    pub fn scroll(&mut self, how: Scroll) {
        let kept = self.history.as_ref().map_or(0, Scrollback::len);
        let page = (self.rows - 1).max(1);
        let back = match how {
            Scroll::Up => (self.back + page).min(kept),
            Scroll::Down => self.back.saturating_sub(page),
            Scroll::End => 0,
        };
        if back != self.back {
            self.back = back;
            self.mark_all();
            self.flush();
        }
    }

    fn stopped(&self) -> bool {
        self.stop.is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    /// Characters that fit in a line, and lines.
    pub fn size(&self) -> (usize, usize) {
        (self.columns, self.rows)
    }

    /// Show `bytes`. A newline ends the line, a carriage return goes to its
    /// start, a backspace one cell back and a byte with no glyph shows as `?`.
    /// Of the control sequences of a terminal, those that move the cursor, erase
    /// and choose colours do so; the others are not shown.
    pub fn write(&mut self, bytes: &[u8]) {
        self.mark_cursor();
        for &byte in bytes {
            match self.escape {
                Escape::Started => {
                    self.escape = if byte == b'[' {
                        Escape::Sequence {
                            numbers: [0; 4],
                            count: 0,
                            private: false,
                        }
                    } else {
                        Escape::No
                    };
                }
                Escape::Sequence {
                    mut numbers,
                    mut count,
                    mut private,
                } => {
                    if (0x40..=0x7e).contains(&byte) {
                        self.escape = Escape::No;
                        if !private {
                            self.control(byte, &numbers[..(count + 1).min(numbers.len())]);
                        }
                        continue;
                    }
                    match byte {
                        b'0'..=b'9' if count < numbers.len() => {
                            numbers[count] = numbers[count]
                                .saturating_mul(10)
                                .saturating_add(u16::from(byte - b'0'));
                        }
                        b';' => count += 1,
                        _ => private = true,
                    }
                    self.escape = Escape::Sequence {
                        numbers,
                        count,
                        private,
                    };
                }
                Escape::No => match byte {
                    b'\n' => self.next_line(),
                    b'\r' => self.column = 0,
                    0x08 => self.column = self.column.saturating_sub(1),
                    0x07 => {}
                    0x1b => self.escape = Escape::Started,
                    b'\t' => {
                        for _ in 0..8 - self.column % 8 {
                            self.put(u16::from(b' '));
                        }
                    }
                    0x20..=0x7e => {
                        // A character cut short is dropped.
                        self.pending = (0, 0);
                        self.put(u16::from(byte));
                    }
                    _ => self.decode(byte),
                },
            }
        }
        self.mark_cursor();
        self.flush();
    }

    /// One byte of a character past ASCII, in UTF-8. A character with no glyph,
    /// or bytes that are none, show as `?`.
    fn decode(&mut self, byte: u8) {
        let (value, left) = self.pending;
        if byte & 0xc0 == 0x80 && left > 0 {
            let value = value << 6 | u32::from(byte & 0x3f);
            self.pending = (value, left - 1);
            if left == 1 {
                if let Some(glyph) = glyph_of(value) {
                    self.put(glyph);
                }
            }
            return;
        }
        self.pending = match byte {
            0xc2..=0xdf => (u32::from(byte & 0x1f), 1),
            0xe0..=0xef => (u32::from(byte & 0x0f), 2),
            0xf0..=0xf4 => (u32::from(byte & 0x07), 3),
            _ => {
                self.put(u16::from(b'?'));
                (0, 0)
            }
        };
    }

    /// Forget a half read sequence or character and go back to the colours of
    /// plain text, so that what is written next can be seen whatever was
    /// written before it.
    pub fn reset(&mut self) {
        self.escape = Escape::No;
        self.pending = (0, 0);
        self.foreground = INK;
        self.background = PAPER;
        self.bold = false;
        // What comes next has to be seen, over all of the picture.
        self.back = 0;
        self.mark_all();
    }

    /// Carry out the sequence that ends with `last`.
    fn control(&mut self, last: u8, numbers: &[u16]) {
        let first = usize::from(numbers.first().copied().unwrap_or(0));
        let count = first.max(1);
        match last {
            b'A' => self.row = self.row.saturating_sub(count),
            b'B' => self.row = (self.row + count).min(self.rows - 1),
            b'C' => self.column = (self.column + count).min(self.columns - 1),
            b'D' => self.column = self.column.saturating_sub(count),
            b'G' => self.column = (count - 1).min(self.columns - 1),
            b'H' | b'f' => {
                self.row = (count - 1).min(self.rows - 1);
                let column = usize::from(numbers.get(1).copied().unwrap_or(0)).max(1);
                self.column = (column - 1).min(self.columns - 1);
            }
            b'J' => {
                let at = self.row * self.columns + self.column.min(self.columns);
                let all = self.rows * self.columns;
                match first {
                    0 => self.erase(at, all),
                    1 => self.erase(0, at),
                    // The lines kept above, and nothing of the screen.
                    3 => self.forget(),
                    _ => self.erase(0, all),
                }
            }
            b'K' => {
                let start = self.row * self.columns;
                let at = start + self.column.min(self.columns);
                match first {
                    0 => self.erase(at, start + self.columns),
                    1 => self.erase(start, at),
                    _ => self.erase(start, start + self.columns),
                }
            }
            b'm' => {
                for &number in numbers {
                    self.choose(number);
                }
            }
            _ => {}
        }
    }

    fn forget(&mut self) {
        if let Some(history) = &mut self.history {
            history.clear();
        }
        self.back = 0;
        self.mark_all();
    }

    /// One number of `ESC [ m`.
    fn choose(&mut self, number: u16) {
        let low = (number % 10) as u8;
        match number {
            0 => (self.foreground, self.background, self.bold) = (INK, PAPER, false),
            1 => self.bold = true,
            22 => self.bold = false,
            7 => (self.foreground, self.background) = (self.background, self.foreground),
            30..=37 => self.foreground = low,
            39 => self.foreground = INK,
            40..=47 => self.background = low,
            49 => self.background = PAPER,
            90..=97 => self.foreground = low + 8,
            100..=107 => self.background = low + 8,
            _ => {}
        }
    }

    /// A cell of the colours chosen. Bold is the bright twin of a colour.
    fn cell(&self, glyph: u16) -> Cell {
        let bright = self.bold && self.foreground < 8;
        let foreground = self.foreground + if bright { 8 } else { 0 };
        Cell {
            glyph: glyph.to_le_bytes(),
            colours: foreground | self.background << 4,
        }
    }

    fn erase(&mut self, from: usize, to: usize) {
        let blank = self.cell(u16::from(b' '));
        for index in from..to {
            self.set(index, blank);
        }
    }

    fn next_line(&mut self) {
        self.column = 0;
        if self.row + 1 < self.rows {
            self.row += 1;
            return;
        }
        // Many lines at once: one at a time would draw the screen for each.
        let lines = (self.rows / 4).max(1);
        let moved = (self.rows - lines) * self.columns;
        if let Some(history) = &mut self.history {
            for row in self.cells.chunks(self.columns).take(lines) {
                history.push(row);
            }
            if self.back > 0 {
                // The view stays on the lines it shows.
                let wanted = self.back + lines;
                self.back = wanted.min(history.len());
                if self.back != wanted {
                    self.mark_all();
                }
            }
        }
        for index in 0..self.rows * self.columns {
            let cell = if index < moved {
                self.cells[index + lines * self.columns]
            } else {
                Cell::BLANK
            };
            self.set(index, cell);
        }
        self.row = self.rows - lines;
    }

    fn put(&mut self, glyph: u16) {
        if self.column == self.columns {
            self.next_line();
        }
        let cell = self.cell(glyph);
        self.set(self.row * self.columns + self.column, cell);
        self.column += 1;
    }

    /// Make the cell `index` show `cell`, to be drawn if it does not yet.
    fn set(&mut self, index: usize, cell: Cell) {
        if self.cells[index] != cell {
            self.cells[index] = cell;
            self.mark(index / self.columns, index % self.columns);
        }
    }

    /// Mark a cell of the screen, which a view of earlier lines shows further
    /// down or not at all.
    fn mark(&mut self, row: usize, column: usize) {
        let row = row + self.back;
        if row >= self.rows {
            return;
        }
        let (from, to) = self.dirty[row];
        let (column, after) = (column as u16, column as u16 + 1);
        self.dirty[row] = if from == to {
            (column, after)
        } else {
            (from.min(column), to.max(after))
        };
    }

    /// Mark every line of the view.
    fn mark_all(&mut self) {
        self.dirty[..self.rows].fill((0, self.columns as u16));
    }

    /// The cell the view has at `row`, `column`.
    fn shown(&self, row: usize, column: usize) -> Cell {
        if let Some(history) = &self.history {
            if row < self.back {
                let line = history.line(history.len() - self.back + row);
                return line.get(column).copied().unwrap_or(Cell::BLANK);
            }
        }
        self.cells[(row - self.back) * self.columns + column]
    }

    /// The column the cursor is drawn in.
    fn cursor_column(&self) -> usize {
        self.column.min(self.columns - 1)
    }

    fn mark_cursor(&mut self) {
        self.mark(self.row, self.cursor_column());
    }

    /// Draw the cells marked.
    fn flush(&mut self) {
        for row in 0..self.rows {
            let (from, to) = core::mem::take(&mut self.dirty[row]);
            if from != to {
                self.draw(row, usize::from(from), usize::from(to));
            }
        }
        rabbit_arch::cpu::store_fence();
    }

    /// Pixels of a character cell, across and down.
    fn cell_size(&self) -> (usize, usize) {
        (6 * self.scale, 10 * self.scale)
    }

    /// Draw the columns `from` to before `to` of a line.
    fn draw(&mut self, row: usize, from: usize, to: usize) {
        let (width, height) = self.cell_size();
        let mut run = [0; RUN];
        for first in (from..to).step_by(RUN / width) {
            let count = (to - first).min(RUN / width);
            // The line of the grid the run holds: a large dot repeats it.
            let mut composed = usize::MAX;
            for y in 0..height {
                if self.stopped() {
                    return;
                }
                let line = y * DOT / self.scale;
                if line != composed {
                    composed = line;
                    for (at, pixels) in run.chunks_mut(width).take(count).enumerate() {
                        self.compose(row, first + at, line, pixels);
                    }
                }
                self.copy(first * width, row * height + y, &run[..count * width]);
            }
        }
    }

    /// The pixels of a cell that line `line` of its grid gives.
    fn compose(&self, row: usize, column: usize, line: usize, pixels: &mut [u32]) {
        let cell = self.shown(row, column);
        let ink = self.pixel_of(cell.colours & 0x0f);
        let paper = self.pixel_of(cell.colours >> 4);
        let cursor = self.back == 0
            && row == self.row
            && column == self.cursor_column()
            && CURSOR_ROWS.contains(&line);
        let more = self.back > 0 && row == self.rows - 1 && MORE_ROWS.contains(&line);
        let accent = self.pixel_of(CURSOR);
        for (x, pixel) in pixels.iter_mut().enumerate() {
            let x = x * DOT / self.scale;
            *pixel = if (cursor || more) && x < GRID_WIDTH - DOT {
                accent
            } else if lit(cell.glyph(), x, line) {
                ink
            } else {
                paper
            };
        }
    }

    /// The word of video memory of a colour of the palette.
    fn pixel_of(&self, colour: u8) -> u32 {
        let value = PALETTE[usize::from(colour & 0x0f)];
        if self.red_first {
            value >> 16 & 0xff | value & 0xff00 | (value & 0xff) << 16
        } else {
            value
        }
    }

    /// Copy `run` to the picture, from `x`, `y` to the right.
    fn copy(&mut self, x: usize, y: usize, run: &[u32]) {
        // SAFETY: the callers keep `x + run.len()` within the visible width and
        // `y` below the height, so the words are inside what `new` was given,
        // and `run` is a buffer of its own.
        unsafe {
            core::ptr::copy_nonoverlapping(
                run.as_ptr(),
                self.pixels.add(y * self.stride + x),
                run.len(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scrollback::Line;
    use std::string::String;
    use std::vec;
    use std::vec::Vec;

    /// Read the text of a line back by matching each cell with the font: what is
    /// lit is what differs from the last pixel of the cell, which nothing draws.
    fn line(pixels: &[u32], stride: usize, columns: usize, row: usize) -> String {
        (0..columns)
            .map(|column| {
                let left = column * CELL_WIDTH;
                let paper =
                    pixels[(row * CELL_HEIGHT + CELL_HEIGHT - 1) * stride + left + CELL_WIDTH - 1];
                let mut glyph = [0u8; GLYPH_ROWS];
                for (y, bits) in glyph.iter_mut().enumerate() {
                    for dot in 0..5 {
                        let at = (row * CELL_HEIGHT + y * DOT) * stride + left + dot * DOT;
                        if pixels[at] != paper {
                            *bits |= 0x10 >> dot;
                        }
                    }
                }
                let index = FONT.iter().position(|known| *known == glyph);
                index.map_or('#', |index| char::from(FIRST + index as u8))
            })
            .collect()
    }

    /// The cell of a screen of the tests, which draws two pixels to a dot.
    const CELL_WIDTH: usize = GRID_WIDTH;
    const CELL_HEIGHT: usize = 10 * DOT;

    fn screen(columns: usize, rows: usize) -> (Vec<u32>, TextScreen, usize) {
        let (width, height) = (columns * CELL_WIDTH, rows * CELL_HEIGHT);
        // A stride wider than the picture, and dirt in the memory.
        let stride = width + 3;
        let mut pixels = vec![0x1234u32; stride * height];
        let cells = vec![Cell::BLANK; columns * rows].leak();
        // SAFETY: the buffer holds `stride * height` words and outlives the screen.
        let screen = unsafe {
            TextScreen::with_scale(
                pixels.as_mut_ptr(),
                width,
                height,
                stride,
                false,
                cells,
                DOT,
            )
        };
        (pixels, screen.expect("fits"), stride)
    }

    #[test]
    fn the_text_grows_with_the_screen_and_keeps_80_by_25() {
        for (width, height, scale) in [
            (640, 480, 1),
            (800, 600, 1),
            (1024, 768, 2),
            (1280, 800, 2),
            (1920, 1080, 2),
            (2560, 1440, 3),
            (3840, 2160, 4),
            (5120, 1440, 3),
            (1080, 1920, 2),
        ] {
            assert_eq!(
                TextScreen::scale_for(width, height),
                scale,
                "{width}x{height}"
            );
            assert!(width / (6 * scale) >= 80 && height / (10 * scale) >= 25);
        }
    }

    #[test]
    fn a_dot_is_as_many_pixels_as_the_scale() {
        for scale in 1..=4 {
            let (width, height) = (3 * 6 * scale, 10 * scale);
            let mut pixels = vec![0u32; width * height];
            let cells = vec![Cell::BLANK; 3].leak();
            // SAFETY: the buffer holds `width * height` words and outlives the screen.
            let mut screen = unsafe {
                TextScreen::with_scale(
                    pixels.as_mut_ptr(),
                    width,
                    height,
                    width,
                    false,
                    cells,
                    scale,
                )
            }
            .expect("fits");
            screen.write(b"T!");
            let rows = &FONT[usize::from(b'T' - FIRST)];
            for y in 0..GLYPH_ROWS * scale {
                for x in 0..6 * scale {
                    let ink = x / scale < 5 && rows[y / scale] & (0x10 >> (x / scale)) != 0;
                    assert_eq!(
                        pixels[y * width + x] == PALETTE[7],
                        ink,
                        "{scale}: {x}, {y}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_reset_shows_the_text_after_a_cut_sequence_and_hidden_colours() {
        let (pixels, mut screen, stride) = screen(4, 2);
        // Black on black, then a sequence that never ends.
        screen.write(b"\x1b[30;40m\x1b[3");
        screen.reset();
        screen.write(b"ok");
        assert_eq!(line(&pixels, stride, 4, 0).trim_end(), "ok");
    }

    #[test]
    fn nothing_is_drawn_once_the_picture_is_taken() {
        static TAKEN: AtomicBool = AtomicBool::new(false);
        let (pixels, mut screen, _) = screen(4, 2);
        screen.stop_on(&TAKEN);
        TAKEN.store(true, Ordering::Relaxed);
        let before = pixels.clone();
        screen.write(b"abcdefghijklmn\n\n\n");
        assert_eq!(pixels, before);
    }

    #[test]
    fn every_glyph_is_different_and_five_dots_wide() {
        for (index, glyph) in FONT.iter().enumerate() {
            assert!(glyph.iter().all(|row| *row < 0x20), "glyph {index}");
            assert!(
                !FONT[..index].contains(glyph),
                "glyph {index} is a copy of an earlier one"
            );
        }
    }

    #[test]
    fn writes_wraps_and_scrolls() {
        let (pixels, mut screen, stride) = screen(8, 4);
        screen.write(b"Rabbit\r\nboot OK");
        assert_eq!(line(&pixels, stride, 8, 0), "Rabbit  ");
        assert_eq!(line(&pixels, stride, 8, 1), "boot OK ");
        // A long line wraps, and after the last row the text moves up.
        screen.write(b"\n0123456789\nlast");
        assert_eq!(line(&pixels, stride, 8, 0), "boot OK ");
        assert_eq!(line(&pixels, stride, 8, 1), "01234567");
        assert_eq!(line(&pixels, stride, 8, 2), "89      ");
        assert_eq!(line(&pixels, stride, 8, 3), "last    ");
        // The pixels past the visible width are never written.
        assert!(pixels
            .chunks(stride)
            .all(|row| row[stride - 3..] == [0x1234; 3]));
    }

    #[test]
    fn takes_back_erases_and_moves() {
        let (pixels, mut screen, stride) = screen(8, 2);
        screen.write(b"sumz\x08 \x08med\x1b[6n");
        assert_eq!(line(&pixels, stride, 8, 0), "summed  ");
        screen.write(b"\x08\x08\x08\x1b[J");
        assert_eq!(line(&pixels, stride, 8, 0), "sum     ");
        // A sequence cut in two writes is still one, and a private one is hidden.
        screen.write(b"\x1b[1;");
        screen.write(b"32mok\x1b[?25l");
        assert_eq!(line(&pixels, stride, 8, 0), "sumok   ");
        screen.write(b"\x1b[2J\x1b[2;3Hat\x1b[1;1Htop");
        assert_eq!(line(&pixels, stride, 8, 0), "top     ");
        assert_eq!(line(&pixels, stride, 8, 1), "  at    ");
    }

    #[test]
    fn colours_are_chosen_and_the_byte_order_followed() {
        let (pixels, mut screen, stride) = screen(3, 1);
        // Red on blue: the letter `I` has its second dot of the first row lit.
        screen.write(b"\x1b[31;44mI\x1b[0mI");
        assert_eq!(pixels[2], PALETTE[1]);
        assert_eq!(pixels[0], PALETTE[4]);
        assert_eq!(pixels[CELL_WIDTH + 2], PALETTE[7]);
        screen.red_first = true;
        screen.write(b"\x1b[31mI");
        assert_eq!(pixels[2 * CELL_WIDTH + 2], 0x756ce0);
        assert_eq!(stride, 3 * CELL_WIDTH + 3);
    }

    #[test]
    fn refuses_what_does_not_fit_and_shows_unknown_bytes() {
        let mut small = [0u32; 4];
        let cells = vec![Cell::BLANK; 4].leak();
        // SAFETY: four words, and the call refuses before writing.
        assert!(unsafe { TextScreen::new(small.as_mut_ptr(), 2, 2, 2, false, cells) }.is_none());
        let (pixels, mut screen, stride) = screen(3, 2);
        screen.write(&[0x80, b'a', 0x01]);
        assert_eq!(line(&pixels, stride, 3, 0), "?a?");
    }

    #[test]
    fn characters_past_ascii_come_in_utf8() {
        let (pixels, mut screen, stride) = screen(6, 2);
        // All eight dots, a full block, one with no glyph and a stray byte.
        screen.write("\u{28ff}\u{2588}\u{4e2d}".as_bytes());
        screen.write(&[0xa0]);
        let lit_at = |x: usize, y: usize| pixels[y * stride + x] == PALETTE[7];
        assert!(lit_at(0, 0) && lit_at(6, 15) && !lit_at(4, 0) && !lit_at(0, 4));
        assert!(lit_at(CELL_WIDTH, 0) && lit_at(2 * CELL_WIDTH - 1, CELL_HEIGHT - 1));
        assert_eq!(&line(&pixels, stride, 6, 0)[2..4], "??");
        // A character cut between two writes is still one.
        screen.write(&[0x0a, 0xe2, 0x94]);
        screen.write(&[0x80]);
        assert!(pixels[(CELL_HEIGHT + 9) * stride] == PALETTE[7]);
    }

    #[test]
    fn what_a_model_writes_has_a_glyph() {
        let sample = "\u{2018}It\u{2019}s\u{2019} \u{201c}done\u{201d} \u{2013} or \u{2014} not\u{2026} \
            \u{2022} one \u{2192} two \u{21d2} \u{2190}\u{2191}\u{2193}\u{2194} \u{2264}\u{2265}\u{2260}\u{2248} \u{221a} \u{2212}5\u{00a0}\u{00b0} \
            \u{2713}\u{2714}\u{2717}\u{2705}\u{274c} \u{25aa}\u{25e6}\u{2023} \u{256d}\u{2500}\u{256e} \u{2551}\u{2550}\u{256c} \u{251c}\u{2524}\u{252c}\u{2534}\u{253c} \u{258f}\u{2588}\u{2591}";
        for character in sample.chars() {
            assert!(
                glyph_of(character.into()) != Some(u16::from(b'?')),
                "{:x} shows as ?",
                u32::from(character)
            );
        }
        // The whole of the box drawing and block elements, and every glyph of
        // them has ink.
        for value in 0x2500..=0x259f {
            let glyph = glyph_of(value).expect("takes room");
            assert_ne!(glyph, u16::from(b'?'), "{value:x}");
            assert!(
                (0..GRID_HEIGHT).any(|y| (0..GRID_WIDTH).any(|x| lit(glyph, x, y))),
                "{value:x} is blank"
            );
        }
        // Joiners and the marks of an emoji take no cell.
        let (pixels, mut screen, stride) = screen(4, 1);
        screen.write("a\u{200d}\u{fe0f}b\u{4e2d}".as_bytes());
        assert_eq!(line(&pixels, stride, 4, 0), "ab? ");
    }

    #[test]
    fn corners_of_a_box_meet_their_lines() {
        let ink = |character: char, x, y| lit(glyph_of(character.into()).expect("drawn"), x, y);
        // The right end of the top left corner meets the line across, and its
        // bottom the line down.
        assert!(ink('\u{250c}', 11, 9) && ink('\u{2500}', 0, 9) && !ink('\u{250c}', 0, 9));
        assert!(ink('\u{2518}', 0, 9) && ink('\u{2518}', 5, 0) && !ink('\u{2518}', 11, 9));
        assert!(ink('\u{250c}', 5, 19) && ink('\u{2502}', 5, 0) && !ink('\u{250c}', 5, 0));
    }

    /// The text of a screen that keeps two hundred cells of earlier lines.
    fn kept(columns: usize, rows: usize) -> (Vec<u32>, TextScreen, usize) {
        let (pixels, mut screen, stride) = screen(columns, rows);
        screen.keep(Scrollback::new(
            vec![Cell::BLANK; 200].leak(),
            vec![Line::EMPTY; 20].leak(),
        ));
        (pixels, screen, stride)
    }

    fn view(pixels: &[u32], stride: usize, rows: usize) -> Vec<String> {
        (0..rows)
            .map(|row| line(pixels, stride, 4, row).trim_end().into())
            .collect()
    }

    #[test]
    fn earlier_lines_are_looked_at_and_stay_while_more_is_written() {
        let (pixels, mut screen, stride) = kept(4, 4);
        screen.write(b"a\nb\nc\nd\ne\nf\ng");
        assert_eq!(view(&pixels, stride, 4), ["d", "e", "f", "g"]);
        screen.scroll(Scroll::Up);
        assert_eq!(view(&pixels, stride, 4), ["a", "b", "c", "d"]);
        // There is no more above, and the dashes say there is more below.
        screen.scroll(Scroll::Up);
        let dashes = |pixels: &[u32]| pixels[(4 * CELL_HEIGHT - 1) * stride] == PALETTE[14];
        assert!(dashes(&pixels));
        screen.write(b"\nh\ni\nj");
        assert_eq!(view(&pixels, stride, 4), ["a", "b", "c", "d"]);
        screen.scroll(Scroll::Down);
        assert_eq!(view(&pixels, stride, 4), ["d", "e", "f", "g"]);
        screen.scroll(Scroll::End);
        assert_eq!(view(&pixels, stride, 4), ["g", "h", "i", "j"]);
        assert!(!dashes(&pixels));
        // A reset, which a fatal report does, shows the last lines again.
        screen.scroll(Scroll::Up);
        screen.reset();
        screen.write(b"!");
        assert_eq!(view(&pixels, stride, 4), ["g", "h", "i", "j!"]);
        // What `clear` sends forgets them.
        screen.write(b"\x1b[3J");
        screen.scroll(Scroll::Up);
        assert_eq!(view(&pixels, stride, 4), ["g", "h", "i", "j!"]);
    }

    #[test]
    fn each_dot_of_braille_is_where_it_belongs() {
        let dots = [
            (0, 0),
            (0, 1),
            (0, 2),
            (1, 0),
            (1, 1),
            (1, 2),
            (0, 3),
            (1, 3),
        ];
        for (bit, (column, row)) in dots.into_iter().enumerate() {
            let glyph = BRAILLE + (1 << bit);
            assert!(lit(glyph, column * 6, row * 5), "dot {bit}");
            let ink = (0..CELL_HEIGHT)
                .flat_map(|y| (0..CELL_WIDTH).map(move |x| (x, y)))
                .filter(|&(x, y)| lit(glyph, x, y))
                .count();
            assert_eq!(ink, 16, "dot {bit}");
        }
    }

    #[test]
    fn every_character_of_every_layout_has_a_glyph() {
        for layout in &crate::keymap::LAYOUTS {
            for &character in layout.levels.iter().flatten() {
                // A dead key writes nothing by itself.
                if character == '\0' || ('\u{300}'..='\u{36f}').contains(&character) {
                    continue;
                }
                assert!(
                    character == '?' || glyph_of(character.into()) != Some(u16::from(b'?')),
                    "{} types {character}, which shows as ?",
                    layout.name
                );
            }
        }
    }

    #[test]
    fn a_letter_with_an_accent_is_drawn_as_the_font_has_it() {
        for &(character, rows) in &EXTRA {
            let glyph = glyph_of(character.into()).expect("takes room");
            for y in 0..GLYPH_ROWS * DOT {
                for x in 0..CELL_WIDTH {
                    let dot = x / DOT;
                    let ink = dot < 5 && rows[y / DOT] & (0x10 >> dot) != 0;
                    assert_eq!(lit(glyph, x, y), ink, "{character} at {x}, {y}");
                }
            }
        }
    }
}
