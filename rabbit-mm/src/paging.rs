// SPDX-License-Identifier: GPL-2.0-only
//! Four-level paging layout: entry fields, index extraction and span sizes.
//!
//! The boot trampoline fills the tables in assembly, because it runs before the
//! kernel can execute Rust code at its virtual address. This module holds the
//! same arithmetic as pure functions so that the index and entry computation is
//! tested on the host, and it gives the memory manager the sizes it needs to
//! check the tables against the memory map.

/// Size of a 4 KiB page.
pub const PAGE_SIZE: u64 = 4096;

/// Size of a 2 MiB large page.
pub const LARGE_PAGE_SIZE: u64 = 2 * 1024 * 1024;

/// Number of entries in every page table.
pub const ENTRIES: usize = 512;

/// Physical span of one page directory: [`ENTRIES`] large pages, that is 1 GiB.
pub const DIRECTORY_SPAN: u64 = LARGE_PAGE_SIZE * ENTRIES as u64;

/// Entry flag: the entry is valid.
pub const PRESENT: u64 = 1 << 0;

/// Entry flag: the mapping is writable.
pub const WRITABLE: u64 = 1 << 1;

/// Entry flag: the mapping is reachable from ring 3.
pub const USER: u64 = 1 << 2;

/// Entry flag: the CPU has used the entry for a translation.
///
/// The CPU sets it with an atomic update of the entry the first time it walks
/// through it. An entry installed with the flag already set spares the CPU that
/// update, which a processor under hardware assisted virtualisation does through
/// the nested page tables, and which is the most expensive part of the first
/// access to a page.
pub const ACCESSED: u64 = 1 << 5;

/// Entry flag: the CPU has written through the entry.
///
/// Set at the first store, with the same atomic update as [`ACCESSED`]. The
/// kernel has no swap and no write back, so nothing reads it; it is installed
/// set on a writable page only so that the first store does not pay for it.
pub const DIRTY: u64 = 1 << 6;

/// Entry flag: a page directory entry maps a 2 MiB page instead of a table.
pub const LARGE_PAGE: u64 = 1 << 7;

/// Entry flag, ignored by the CPU: the 4 KiB page is a frame of a split 2 MiB
/// leaf, so the mapping owns it even when a file backs the range.
pub const SPLIT: u64 = 1 << 9;

/// Entry flag, ignored by the CPU: the page is a register region of a device, not memory. It is
/// never given back to the allocator, and it is never pinned.
pub const DEVICE: u64 = 1 << 10;

/// Entry flag, ignored by the CPU: the page is read only because another address
/// space maps the same frame, and a write gives the writer a copy.
pub const COPY_ON_WRITE: u64 = 1 << 11;
/// Software bit of a leaf of shared memory: `fork` gives the child the same
/// frame, writable in both. The processor ignores bits 52 to 58.
pub const SHARED: u64 = 1 << 52;

/// Entry flag: nothing is executed from the page. The processor honours it only
/// with `EFER.NXE`; without it the bit is reserved and must stay clear.
pub const NO_EXECUTE: u64 = 1 << 63;

/// Entry flags that make an access reach the device: write through and cache disable.
pub const UNCACHED: u64 = (1 << 3) | (1 << 4);

/// Entry of a page table that maps one page of a device for ring 3, uncached and writable.
pub const fn device_page_entry(physical: u64) -> u64 {
    user_page_entry(physical, true) | UNCACHED | DEVICE
}

/// Bits of an entry that hold the physical address it points at.
pub const ADDRESS_MASK: u64 = 0x000f_ffff_ffff_f000;

/// Position of `address` in each level of the four-level hierarchy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Indices {
    /// Index of the entry in the PML4.
    pub pml4: usize,
    /// Index of the entry in the page directory pointer table.
    pub pdpt: usize,
    /// Index of the entry in the page directory.
    pub directory: usize,
    /// Index of the entry in the page table.
    pub table: usize,
}

impl Indices {
    /// Extract the index of `address` at every level.
    pub const fn of(address: u64) -> Self {
        Self {
            pml4: ((address >> 39) & 0x1ff) as usize,
            pdpt: ((address >> 30) & 0x1ff) as usize,
            directory: ((address >> 21) & 0x1ff) as usize,
            table: ((address >> 12) & 0x1ff) as usize,
        }
    }
}

/// Entry that points at the next level with a 4 KiB granularity.
pub const fn entry(physical: u64) -> u64 {
    (physical & ADDRESS_MASK) | PRESENT | WRITABLE
}

/// Entry that points at the next level and is reachable from ring 3.
pub const fn user_table_entry(physical: u64) -> u64 {
    entry(physical) | USER | ACCESSED
}

/// Leaf entry that maps one 4 KiB page for ring 3.
///
/// The accessed flag is set, and the dirty flag too when the page is writable,
/// because the access that raised the fault is about to run again and would
/// otherwise make the CPU set them itself. `writable` clears the writable bit
/// for a read only range.
pub const fn user_page_entry(physical: u64, writable: bool) -> u64 {
    let entry = entry(physical) | USER | ACCESSED;
    if writable {
        entry | DIRTY
    } else {
        entry & !WRITABLE
    }
}

/// Entry of a page directory that maps one 2 MiB page.
///
/// Returns `None` when `physical` is not 2 MiB aligned, because a large page
/// entry ignores the low 21 bits of the address.
pub const fn large_page_entry(physical: u64) -> Option<u64> {
    if physical & (LARGE_PAGE_SIZE - 1) != 0 {
        return None;
    }
    Some(entry(physical) | LARGE_PAGE)
}

/// Entry of a page directory that maps one 2 MiB page for ring 3.
///
/// `writable` clears the writable bit for a read only user range. Returns
/// `None` when `physical` is not 2 MiB aligned.
pub const fn user_large_page_entry(physical: u64, writable: bool) -> Option<u64> {
    match large_page_entry(physical) {
        None => None,
        Some(entry) => {
            let entry = entry | USER | ACCESSED;
            if writable {
                Some(entry | DIRTY)
            } else {
                Some(entry & !WRITABLE)
            }
        }
    }
}

/// Number of 2 MiB pages needed to cover `[start, end)`.
pub const fn large_pages_for(start: u64, end: u64) -> u64 {
    if end <= start {
        return 0;
    }
    let size = end - start;
    let whole = size / LARGE_PAGE_SIZE;
    if size.is_multiple_of(LARGE_PAGE_SIZE) {
        whole
    } else {
        whole + 1
    }
}

/// Number of page directories needed to cover `size` bytes.
pub const fn directories_for(size: u64) -> u64 {
    let whole = size / DIRECTORY_SPAN;
    if size.is_multiple_of(DIRECTORY_SPAN) {
        whole
    } else {
        whole + 1
    }
}
