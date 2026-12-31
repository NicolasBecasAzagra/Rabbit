// SPDX-License-Identifier: GPL-2.0-only
//! Initial user stack: the System V argument block.
//!
//! The block is built from the top of the stack downwards, in the order the
//! program expects to read it: `argc`, `argv`, `envp`, then the auxiliary
//! vector terminated by `AT_NULL`. The strings and the sixteen random bytes
//! live at the high end and are referenced through pointers.
//!
//! The final stack pointer is 16 byte aligned, as the System V ABI requires at
//! the first instruction of a program. The block is written through the stack
//! virtual addresses: the pages are already mapped in the live page tables and
//! the kernel runs with CPL 0, so supervisor access to them is allowed.

use core::ptr::{copy_nonoverlapping, write_volatile};

use rabbit_arch::cpu;

use rabbit_mm::mapping::{Mapping, PROT_READ, PROT_WRITE};

use super::loader::Image;
use super::{mappings, paging};

/// Highest address one past the last byte of the user stack can be: each program
/// gets one a random distance below it.
pub const STACK_TOP: u64 = 0x0000_0000_8000_0000;

/// Pages reserved for the user stack, 256 KiB.
///
/// A standard library program builds its startup state and its `stdio`
/// buffers on this stack, so the four pages of the freestanding milestone are
/// not enough: the first `println!` would run off the bottom of the mapping.
pub const STACK_PAGES: u64 = 64;

/// Bytes the stack can grow to, the default of Linux. The pages below the ones
/// mapped at the start come when they are touched.
pub const STACK_LIMIT: u64 = 8 << 20;

/// Number of bytes of random data `AT_RANDOM` points at.
const RANDOM_SIZE: usize = 16;

/// Auxiliary vector entry: address of the program header table.
const AT_PHDR: u64 = 3;
/// Auxiliary vector entry: size of one program header.
const AT_PHENT: u64 = 4;
/// Auxiliary vector entry: number of program headers.
const AT_PHNUM: u64 = 5;
/// Auxiliary vector entry: page size.
const AT_PAGESZ: u64 = 6;
/// Auxiliary vector entry: program entry point.
const AT_ENTRY: u64 = 9;
/// Auxiliary vector entry: user id.
const AT_UID: u64 = 11;
/// Auxiliary vector entry: effective user id.
const AT_EUID: u64 = 12;
/// Auxiliary vector entry: group id.
const AT_GID: u64 = 13;
/// Auxiliary vector entry: effective group id.
const AT_EGID: u64 = 14;
/// Auxiliary vector entry: setuid state, zero for a normal program.
const AT_SECURE: u64 = 23;
/// Auxiliary vector entry: address of the random bytes.
const AT_RANDOM: u64 = 25;
/// Auxiliary vector entry: address of the base of the interpreter, zero here.
const AT_BASE: u64 = 7;
/// Auxiliary vector entry: clock ticks per second.
const AT_CLKTCK: u64 = 17;
/// Auxiliary vector entry: end of the vector.
const AT_NULL: u64 = 0;

/// Clock ticks per second reported to the program.
const CLOCK_TICKS_PER_SECOND: u64 = 100;

/// Name the first program sees as `argv[0]`.
pub const PROGRAM_NAME: &[u8] = b"rabbit-userland";

/// Most arguments, and most environment strings, a program can be given.
pub const MAX_ARGUMENTS: usize = 128;

/// Reason why the stack could not be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackError {
    /// A stack page or a page table page could not be mapped.
    OutOfMemory,
}

/// What the auxiliary vector says about the images of a program.
pub struct Loaded<'a> {
    /// The program.
    pub program: &'a Image,
    /// The base of its interpreter, zero for a static program.
    pub interpreter_base: u64,
}

/// Build the initial stack and return the stack pointer.
///
/// `arguments` is `argv`, the name included, and `environment` is `envp`; only
/// the first [`MAX_ARGUMENTS`] of each are passed.
pub fn build(
    loaded: &Loaded<'_>,
    random: [u8; RANDOM_SIZE],
    arguments: &[&[u8]],
    environment: &[&[u8]],
) -> Result<u64, StackError> {
    let top = STACK_TOP - super::layout::slide(super::layout::STACK_BITS);
    let arguments = &arguments[..arguments.len().min(MAX_ARGUMENTS)];
    let environment = &environment[..environment.len().min(MAX_ARGUMENTS)];
    // The whole block is mapped here: a fault while it is written would find the
    // kernel on a page of the program, and with no frame left nothing answers it.
    let strings: usize = arguments
        .iter()
        .chain(environment)
        .map(|s| s.len() + 1)
        .sum();
    // With room for the random bytes, the pointers, the auxiliary vector and
    // the alignment.
    let block = strings + (arguments.len() + environment.len()) * 8 + 512;
    let pages = STACK_PAGES + (block as u64).div_ceil(rabbit_mm::paging::PAGE_SIZE);
    paging::map_range(top, pages).ok_or(StackError::OutOfMemory)?;
    mappings::record(Mapping::anonymous(
        top - STACK_LIMIT,
        STACK_LIMIT,
        PROT_READ | PROT_WRITE,
    ))
    .map_err(|_| StackError::OutOfMemory)?;
    Ok(write_block(top, loaded, random, arguments, environment))
}

/// Fill the mapped stack pages with the argument block and return the pointer.
fn write_block(
    top: u64,
    loaded: &Loaded<'_>,
    random: [u8; RANDOM_SIZE],
    arguments: &[&[u8]],
    environment: &[&[u8]],
) -> u64 {
    let image = loaded.program;
    let mut cursor = top - RANDOM_SIZE as u64;

    // The random bytes first: they stay at a fixed, 16 byte aligned address.
    write_bytes(cursor, &random);
    let random_address = cursor;

    // The strings of argv and envp, NUL terminated.
    let mut pointers = [[0u64; MAX_ARGUMENTS]; 2];
    for (list, strings) in pointers.iter_mut().zip([arguments, environment]) {
        for (slot, string) in list.iter_mut().zip(strings) {
            *slot = push_string(&mut cursor, string);
        }
    }

    // The auxiliary vector starts on a 16 byte boundary.
    cursor &= !0xf;

    // Below it go the two lists, their terminators and argc. The vector is an
    // even number of words, so an odd rest needs one more word here for the
    // final pointer to stay 16 byte aligned.
    if (arguments.len() + environment.len() + 3) % 2 != 0 {
        push(&mut cursor, 0);
    }

    let auxiliary = [
        (AT_PHDR, image.program_headers()),
        (AT_PHENT, u64::from(image.program_header_size())),
        (AT_PHNUM, u64::from(image.program_header_entries())),
        (AT_ENTRY, image.entry()),
        (AT_BASE, loaded.interpreter_base),
        (AT_PAGESZ, rabbit_mm::paging::PAGE_SIZE),
        (AT_UID, 0),
        (AT_EUID, 0),
        (AT_GID, 0),
        (AT_EGID, 0),
        (AT_SECURE, 0),
        (AT_CLKTCK, CLOCK_TICKS_PER_SECOND),
        (AT_RANDOM, random_address),
        (AT_NULL, 0),
    ];
    for (kind, value) in auxiliary.iter().rev() {
        push(&mut cursor, *value);
        push(&mut cursor, *kind);
    }

    // Like the Linux layout: argc, argv, NULL, envp, NULL, auxv.
    for (list, strings) in pointers.iter().zip([arguments, environment]).rev() {
        push(&mut cursor, 0);
        for address in list[..strings.len()].iter().rev() {
            push(&mut cursor, *address);
        }
    }
    // argc.
    push(&mut cursor, arguments.len() as u64);

    cursor
}

/// Put a NUL terminated copy of `bytes` below the cursor and return it.
fn push_string(cursor: &mut u64, bytes: &[u8]) -> u64 {
    *cursor -= bytes.len() as u64 + 1;
    write_bytes(*cursor, bytes);
    write_bytes(*cursor + bytes.len() as u64, &[0]);
    *cursor
}

/// Push one word and move the cursor down.
fn push(cursor: &mut u64, value: u64) {
    *cursor -= 8;
    // SAFETY: the stack range was mapped just before the block was written,
    // and every cursor step stays inside those pages. The volatile store keeps
    // the compiler from reordering the writes.
    unsafe {
        cpu::user_access(|| write_volatile(*cursor as *mut u64, value));
    }
}

/// Copy bytes to a stack address.
fn write_bytes(address: u64, bytes: &[u8]) {
    // SAFETY: `address` is inside the mapped stack pages and `bytes` does not
    // overlap them, so the copy is valid and does not alias.
    unsafe {
        cpu::user_access(|| {
            copy_nonoverlapping(bytes.as_ptr(), address as *mut u8, bytes.len());
        });
    }
}
