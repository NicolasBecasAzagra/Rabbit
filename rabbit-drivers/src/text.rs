// SPDX-License-Identifier: GPL-2.0-only
//! Text on a linear framebuffer, for a machine with no serial port (issue 26).
//!
//! The font is drawn for this project: 5 by 7 dots in a cell of 6 by 9, doubled.
//! White and black have the same value in every byte order a framebuffer uses,
//! so the pixel format does not matter. The screen is never read back (reading
//! video memory is very slow), so it does not scroll: after the last line the
//! text starts again at the top, clearing each line before it writes it.

/// Dots of a glyph, and pixels of a dot.
const GLYPH_ROWS: usize = 7;
const SCALE: usize = 2;
/// Pixels of a character cell.
pub const CELL_WIDTH: usize = 6 * SCALE;
pub const CELL_HEIGHT: usize = 9 * SCALE;

const INK: u32 = 0x00ff_ffff;
const PAPER: u32 = 0;

/// The first byte the font has a glyph for. It ends at `~`.
pub const FIRST: u8 = 0x20;

/// One glyph per printable ASCII byte: seven rows, bit 4 the leftmost dot.
#[rustfmt::skip]
pub const FONT: [[u8; GLYPH_ROWS]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // space
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04], // !
    [0x0a, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00], // "
    [0x0a, 0x1f, 0x0a, 0x0a, 0x0a, 0x1f, 0x0a], // #
    [0x04, 0x0f, 0x14, 0x0e, 0x05, 0x1e, 0x04], // $
    [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03], // %
    [0x0c, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0d], // &
    [0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00], // '
    [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02], // (
    [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08], // )
    [0x00, 0x0a, 0x04, 0x1f, 0x04, 0x0a, 0x00], // *
    [0x00, 0x04, 0x04, 0x1f, 0x04, 0x04, 0x00], // +
    [0x00, 0x00, 0x00, 0x00, 0x0c, 0x04, 0x08], // ,
    [0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00], // -
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c], // .
    [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00], // /
    [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e], // 0
    [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e], // 1
    [0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f], // 2
    [0x1f, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0e], // 3
    [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02], // 4
    [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e], // 5
    [0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e], // 6
    [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08], // 7
    [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e], // 8
    [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c], // 9
    [0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x0c, 0x00], // :
    [0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x04, 0x08], // ;
    [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02], // <
    [0x00, 0x00, 0x1f, 0x00, 0x1f, 0x00, 0x00], // =
    [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08], // >
    [0x0e, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04], // ?
    [0x0e, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0e], // @
    [0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11], // A
    [0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e], // B
    [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e], // C
    [0x1c, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1c], // D
    [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f], // E
    [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10], // F
    [0x0e, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0f], // G
    [0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11], // H
    [0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e], // I
    [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0c], // J
    [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11], // K
    [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f], // L
    [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11], // M
    [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11], // N
    [0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e], // O
    [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10], // P
    [0x0e, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0d], // Q
    [0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11], // R
    [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e], // S
    [0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // T
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e], // U
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04], // V
    [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0a], // W
    [0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11], // X
    [0x11, 0x11, 0x0a, 0x04, 0x04, 0x04, 0x04], // Y
    [0x1f, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1f], // Z
    [0x0e, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0e], // [
    [0x00, 0x10, 0x08, 0x04, 0x02, 0x01, 0x00], // backslash
    [0x0e, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0e], // ]
    [0x04, 0x0a, 0x11, 0x00, 0x00, 0x00, 0x00], // ^
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1f], // _
    [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00], // `
    [0x00, 0x00, 0x0e, 0x01, 0x0f, 0x11, 0x0f], // a
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1e], // b
    [0x00, 0x00, 0x0e, 0x10, 0x10, 0x11, 0x0e], // c
    [0x01, 0x01, 0x0d, 0x13, 0x11, 0x11, 0x0f], // d
    [0x00, 0x00, 0x0e, 0x11, 0x1f, 0x10, 0x0e], // e
    [0x06, 0x09, 0x08, 0x1c, 0x08, 0x08, 0x08], // f
    [0x00, 0x0f, 0x11, 0x11, 0x0f, 0x01, 0x0e], // g
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11], // h
    [0x04, 0x00, 0x0c, 0x04, 0x04, 0x04, 0x0e], // i
    [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0c], // j
    [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12], // k
    [0x0c, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e], // l
    [0x00, 0x00, 0x1a, 0x15, 0x15, 0x15, 0x15], // m
    [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11], // n
    [0x00, 0x00, 0x0e, 0x11, 0x11, 0x11, 0x0e], // o
    [0x00, 0x00, 0x1e, 0x11, 0x1e, 0x10, 0x10], // p
    [0x00, 0x00, 0x0f, 0x11, 0x0f, 0x01, 0x01], // q
    [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10], // r
    [0x00, 0x00, 0x0f, 0x10, 0x0e, 0x01, 0x1e], // s
    [0x08, 0x08, 0x1c, 0x08, 0x08, 0x09, 0x06], // t
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0d], // u
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x0a, 0x04], // v
    [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0a], // w
    [0x00, 0x00, 0x11, 0x0a, 0x04, 0x0a, 0x11], // x
    [0x00, 0x00, 0x11, 0x11, 0x0f, 0x01, 0x0e], // y
    [0x00, 0x00, 0x1f, 0x02, 0x04, 0x08, 0x1f], // z
    [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02], // {
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // |
    [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08], // }
    [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00], // ~
];

/// A text console over a framebuffer of 32 bit pixels.
pub struct TextScreen {
    pixels: *mut u32,
    stride: usize,
    columns: usize,
    rows: usize,
    column: usize,
    row: usize,
    /// The line has not been cleared since the cursor reached it.
    stale: bool,
    escape: Escape,
}

/// Where in a control sequence the writer is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Escape {
    No,
    /// After `ESC`.
    Started,
    /// After `ESC [`, until the byte that ends it.
    Sequence,
}

// SAFETY: the pointer is to video memory that only this value writes, and the
// methods that write take `&mut self`.
unsafe impl Send for TextScreen {}

impl TextScreen {
    /// A console over `height` lines of `width` visible pixels, `stride` pixels
    /// apart. `None` when not even one cell fits or the sizes disagree.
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
    ) -> Option<Self> {
        let (columns, rows) = (width / CELL_WIDTH, height / CELL_HEIGHT);
        if pixels.is_null() || columns == 0 || rows == 0 || stride < width {
            return None;
        }
        let mut screen = Self {
            pixels,
            stride,
            columns,
            rows,
            column: 0,
            row: 0,
            stale: false,
            escape: Escape::No,
        };
        for row in 0..rows {
            screen.clear_line(row);
        }
        Some(screen)
    }

    /// Characters that fit in a line, and lines.
    pub fn size(&self) -> (usize, usize) {
        (self.columns, self.rows)
    }

    /// Show `bytes`. A newline ends the line, a carriage return is ignored (the
    /// serial console sends both), a backspace goes one cell back and a byte
    /// with no glyph shows as `?`. Of the control sequences of a terminal only
    /// `ESC [ J` and `ESC [ K`, which erase from the cursor to the end of the
    /// line, do anything: the others are not shown.
    pub fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            match self.escape {
                Escape::Started => {
                    self.escape = if byte == b'[' {
                        Escape::Sequence
                    } else {
                        Escape::No
                    };
                    continue;
                }
                Escape::Sequence => {
                    if (0x40..=0x7e).contains(&byte) {
                        if byte == b'J' || byte == b'K' {
                            self.erase_rest();
                        }
                        self.escape = Escape::No;
                    }
                    continue;
                }
                Escape::No => {}
            }
            match byte {
                b'\n' => self.next_line(),
                b'\r' => {}
                0x08 => self.column = self.column.saturating_sub(1),
                0x07 => {}
                0x1b => self.escape = Escape::Started,
                b'\t' => {
                    for _ in 0..4 {
                        self.put(b' ');
                    }
                }
                _ => self.put(byte),
            }
        }
    }

    /// Blank the cells from the cursor to the end of its line.
    fn erase_rest(&mut self) {
        self.ensure_clear();
        for y in self.row * CELL_HEIGHT..(self.row + 1) * CELL_HEIGHT {
            for x in self.column * CELL_WIDTH..self.columns * CELL_WIDTH {
                self.pixel(x, y, PAPER);
            }
        }
    }

    fn next_line(&mut self) {
        // A line left empty is cleared too, or an old one would show in it.
        self.ensure_clear();
        self.column = 0;
        self.row = (self.row + 1) % self.rows;
        self.stale = true;
    }

    fn ensure_clear(&mut self) {
        if self.stale {
            self.clear_line(self.row);
            // The line after the cursor is blank too, which marks where the
            // newest text ends once the screen has wrapped.
            self.clear_line((self.row + 1) % self.rows);
            self.stale = false;
        }
    }

    fn put(&mut self, byte: u8) {
        if self.column == self.columns {
            self.next_line();
        }
        self.ensure_clear();
        let glyph = byte
            .checked_sub(FIRST)
            .and_then(|index| FONT.get(usize::from(index)))
            .unwrap_or(&FONT[usize::from(b'?' - FIRST)]);
        let (left, top) = (self.column * CELL_WIDTH, self.row * CELL_HEIGHT);
        for y in 0..CELL_HEIGHT {
            let bits = glyph.get(y / SCALE).copied().unwrap_or(0);
            for x in 0..CELL_WIDTH {
                let dot = x / SCALE;
                let ink = dot < 5 && bits & (0x10 >> dot) != 0;
                self.pixel(left + x, top + y, if ink { INK } else { PAPER });
            }
        }
        self.column += 1;
    }

    fn clear_line(&mut self, row: usize) {
        for y in row * CELL_HEIGHT..(row + 1) * CELL_HEIGHT {
            for x in 0..self.columns * CELL_WIDTH {
                self.pixel(x, y, PAPER);
            }
        }
    }

    fn pixel(&mut self, x: usize, y: usize, value: u32) {
        // SAFETY: `x` is below the visible width and `y` below the height, so
        // the word is inside what `new` was given.
        unsafe { self.pixels.add(y * self.stride + x).write_volatile(value) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::string::String;
    use std::vec;
    use std::vec::Vec;

    /// Read the text of a line back by matching each cell with the font.
    fn line(pixels: &[u32], stride: usize, columns: usize, row: usize) -> String {
        (0..columns)
            .map(|column| {
                let mut glyph = [0u8; GLYPH_ROWS];
                for (y, bits) in glyph.iter_mut().enumerate() {
                    for dot in 0..5 {
                        let at = (row * CELL_HEIGHT + y * SCALE) * stride
                            + column * CELL_WIDTH
                            + dot * SCALE;
                        if pixels[at] != PAPER {
                            *bits |= 0x10 >> dot;
                        }
                    }
                }
                let index = FONT.iter().position(|known| *known == glyph);
                index.map_or('#', |index| char::from(FIRST + index as u8))
            })
            .collect()
    }

    fn screen(columns: usize, rows: usize) -> (Vec<u32>, TextScreen, usize) {
        let (width, height) = (columns * CELL_WIDTH, rows * CELL_HEIGHT);
        // A stride wider than the picture, and dirt in the memory.
        let stride = width + 3;
        let mut pixels = vec![0x1234u32; stride * height];
        // SAFETY: the buffer holds `stride * height` words and outlives the screen.
        let screen = unsafe { TextScreen::new(pixels.as_mut_ptr(), width, height, stride) };
        (pixels, screen.expect("fits"), stride)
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
    fn writes_wraps_and_starts_again_at_the_top() {
        let (pixels, mut screen, stride) = screen(8, 4);
        screen.write(b"Rabbit\r\nboot OK");
        assert_eq!(line(&pixels, stride, 8, 0), "Rabbit  ");
        assert_eq!(line(&pixels, stride, 8, 1), "boot OK ");
        // A long line wraps, and after the last row the top one is reused.
        screen.write(b"\n0123456789\nlast");
        assert_eq!(line(&pixels, stride, 8, 2), "01234567");
        assert_eq!(line(&pixels, stride, 8, 3), "89      ");
        assert_eq!(line(&pixels, stride, 8, 0), "last    ");
        // The line after the newest one is blank.
        assert_eq!(line(&pixels, stride, 8, 1), "        ");
        // The pixels past the visible width are never written.
        assert!(pixels
            .chunks(stride)
            .all(|row| row[stride - 3..] == [0x1234; 3]));
    }

    #[test]
    fn refuses_what_does_not_fit_and_shows_unknown_bytes() {
        let mut small = [0u32; 4];
        // SAFETY: four words, and the call refuses before writing.
        assert!(unsafe { TextScreen::new(small.as_mut_ptr(), 2, 2, 2) }.is_none());
        let (pixels, mut screen, stride) = screen(3, 2);
        screen.write(&[0x80, b'a', 0x01]);
        assert_eq!(line(&pixels, stride, 3, 0), "?a?");
    }

    #[test]
    fn takes_back_and_erases_and_hides_control_sequences() {
        let (pixels, mut screen, stride) = screen(8, 2);
        screen.write(b"sumz\x08 \x08med\x1b[6n");
        assert_eq!(line(&pixels, stride, 8, 0), "summed  ");
        screen.write(b"\x08\x08\x08\x1b[J");
        assert_eq!(line(&pixels, stride, 8, 0), "sum     ");
        // A sequence cut in two writes is still one.
        screen.write(b"\x1b[1;");
        screen.write(b"32mok");
        assert_eq!(line(&pixels, stride, 8, 0), "sumok   ");
    }
}
