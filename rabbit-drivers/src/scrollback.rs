// SPDX-License-Identifier: GPL-2.0-only
//! The lines that left the top of the screen, in memory the caller gives.
//!
//! A line keeps the cells up to its last one that shows something, one after the
//! other in a ring, so short lines cost little. The oldest lines go when the
//! ring of cells or the list of lines is full.

use crate::text::Cell;

/// Where a line is in the ring of cells.
#[derive(Clone, Copy)]
pub struct Line {
    start: u32,
    length: u16,
}

impl Line {
    pub const EMPTY: Self = Self {
        start: 0,
        length: 0,
    };
}

pub struct Scrollback {
    cells: &'static mut [Cell],
    lines: &'static mut [Line],
    /// The oldest line in `lines`, and how many there are.
    first: usize,
    count: usize,
    /// Where the next line starts in `cells`.
    head: usize,
}

impl Scrollback {
    /// Keep at most `lines.len()` lines in `cells`.
    pub fn new(cells: &'static mut [Cell], lines: &'static mut [Line]) -> Self {
        Self {
            cells,
            lines,
            first: 0,
            count: 0,
            head: 0,
        }
    }

    /// The lines kept.
    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn clear(&mut self) {
        (self.first, self.count, self.head) = (0, 0, 0);
    }

    /// The cells of line `index`, the oldest being 0: none past the last.
    pub fn line(&self, index: usize) -> &[Cell] {
        if index >= self.count {
            return &[];
        }
        let line = self.lines[(self.first + index) % self.lines.len()];
        &self.cells[line.start as usize..][..usize::from(line.length)]
    }

    fn drop_oldest(&mut self) {
        self.first = (self.first + 1) % self.lines.len();
        self.count -= 1;
    }

    /// Keep `row` as the newest line.
    pub fn push(&mut self, row: &[Cell]) {
        if self.lines.is_empty() {
            return;
        }
        let length = row
            .iter()
            .rposition(|cell| !cell.is_empty())
            .map_or(0, |last| last + 1)
            .min(self.cells.len())
            .min(usize::from(u16::MAX));
        if self.head + length > self.cells.len() {
            // What lies past the head is the oldest, and goes with the end of
            // the ring that is left unused.
            while self.count > 0 && self.lines[self.first].start as usize >= self.head {
                self.drop_oldest();
            }
            self.head = 0;
        }
        let (start, end) = (self.head, self.head + length);
        while self.count > 0
            && (self.count == self.lines.len()
                || (start..end).contains(&(self.lines[self.first].start as usize)))
        {
            self.drop_oldest();
        }
        self.cells[start..end].copy_from_slice(&row[..length]);
        let at = (self.first + self.count) % self.lines.len();
        self.lines[at] = Line {
            start: start as u32,
            length: length as u16,
        };
        self.count += 1;
        self.head = end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;
    use std::vec::Vec;

    #[test]
    fn what_is_kept_is_the_newest_lines_unchanged() {
        for (cells, lines) in [(64, 100), (100, 7), (17, 5), (8, 3)] {
            let mut history = Scrollback::new(
                vec![Cell::BLANK; cells].leak(),
                vec![Line::EMPTY; lines].leak(),
            );
            let mut pushed: Vec<Vec<Cell>> = Vec::new();
            let mut seed = 7u32;
            for number in 0..2000u32 {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                // Empty lines too, and ones that fill the whole ring.
                let length = (seed >> 16) as usize % 9;
                let row: Vec<Cell> = (0..length)
                    .map(|at| Cell::of(number as u16 * 16 + at as u16 + 0x100))
                    .collect();
                history.push(&row);
                pushed.push(row);
                assert!(!history.is_empty() && history.len() <= lines);
                let skipped = pushed.len() - history.len();
                for (index, want) in pushed[skipped..].iter().enumerate() {
                    assert_eq!(history.line(index), &want[..], "{cells} {lines} {number}");
                }
            }
            assert!(history.line(history.len()).is_empty());
            history.clear();
            assert!(history.is_empty());
        }
    }
}
