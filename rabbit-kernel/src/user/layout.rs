// SPDX-License-Identifier: GPL-2.0-only
//! Where the parts of a program go: a new place for each program that starts.
//!
//! A flaw that lets an attacker redirect the program needs addresses to aim at.
//! The code of a position independent program, its interpreter and libraries,
//! its stack, its mappings and its break are each moved by a random number of
//! pages, as Linux does. A statically linked image with fixed addresses stays
//! where it was linked. `fork` keeps the places of the parent.

use rabbit_mm::paging::PAGE_SIZE;

/// Random bits of each part, in pages: how far it can move is `2^bits` pages.
/// Each is small enough to keep the part inside its share of the user half.
pub const PROGRAM_BITS: u32 = 14;
pub const INTERPRETER_BITS: u32 = 16;
pub const STACK_BITS: u32 = 16;
pub const BREAK_BITS: u32 = 13;
pub const MAPPINGS_BITS: u32 = 22;

/// A distance of up to `2^bits` pages, chosen at random.
pub fn slide(bits: u32) -> u64 {
    let mut bytes = [0u8; 8];
    crate::random::fill(&mut bytes);
    (u64::from_le_bytes(bytes) & ((1 << bits) - 1)) * PAGE_SIZE
}
