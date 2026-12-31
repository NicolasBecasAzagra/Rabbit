// SPDX-License-Identifier: GPL-2.0-only
//! User half page tables.
//!
//! The user program shares the kernel page tables: this module fills PML4
//! entry 0, which the boot code cleared when it removed the identity map, and
//! leaves the kernel and direct map entries untouched. Every level of a user
//! mapping carries the user bit, so ring 3 can reach the leaf page while the
//! kernel half stays supervisor only.
//!
//! Table pages come from the frame allocator and are written through the
//! direct map. There is one address space for the whole milestone: no PML4 is
//! cloned and no address space is destroyed when the program exits.
//!
//! [`map_page`] fills a 4 KiB leaf when the page fault handler takes the
//! frame, and [`map_large_page`] installs a 2 MiB leaf in the page directory
//! when the range was marked with `madvise(MADV_HUGEPAGE)`. The tables are
//! created on demand, so an `mmap` that is never touched takes no frame.

use core::sync::atomic::{fence, AtomicU64, Ordering};

use rabbit_mm::mapping::{PROT_EXEC, PROT_WRITE};
use rabbit_mm::paging;
use rabbit_mm::{phys_to_virt, FRAME_SIZE, LARGE_PAGE_ORDER};

use super::{pins, share, space};
use crate::memory;

/// [`paging::NO_EXECUTE`] once the processors honour it, zero until then.
static NO_EXECUTE: AtomicU64 = AtomicU64::new(0);

/// The processors have `EFER.NXE` set: entries forbid execution from here on.
pub fn use_no_execute() {
    NO_EXECUTE.store(paging::NO_EXECUTE, Ordering::Release);
}

/// `entry` with what `protection` (the `PROT_*` bits) takes away besides
/// writing: execution, and with no bit at all the access of ring 3. The page
/// stays in the table, so its frame is kept for when the access comes back.
fn restrict(entry: u64, protection: u64) -> u64 {
    let mut entry = entry & !(paging::NO_EXECUTE | paging::USER);
    if protection != 0 {
        entry |= paging::USER;
    }
    if protection & PROT_EXEC == 0 {
        entry |= NO_EXECUTE.load(Ordering::Acquire);
    }
    entry
}

/// The entry that maps `address`, a page or a 2 MiB leaf.
fn mapped_entry(address: u64) -> Option<u64> {
    let large = directory_entry(address)
        .map(|directory| read_entry(directory, 0))
        .filter(|entry| entry & paging::LARGE_PAGE != 0);
    large
        .or_else(|| leaf_entry(address).map(|table| read_entry(table, 0)))
        .filter(|entry| entry & paging::PRESENT != 0)
}

/// `true` when the page of `address` is there but the program may not touch it
/// (`PROT_NONE`). The kernel could, so it asks before it copies.
pub fn is_hidden(address: u64) -> bool {
    mapped_entry(address).is_some_and(|entry| entry & paging::USER == 0)
}

/// The `PROT_*` bits the page of `address` has now, when it is mapped.
pub fn protection_of(address: u64) -> Option<u64> {
    let entry = mapped_entry(address)?;
    if entry & paging::USER == 0 {
        return Some(0);
    }
    let mut protection = rabbit_mm::mapping::PROT_READ;
    if entry & (paging::WRITABLE | paging::COPY_ON_WRITE) != 0 {
        protection |= PROT_WRITE;
    }
    if entry & paging::NO_EXECUTE == 0 {
        protection |= PROT_EXEC;
    }
    Some(protection)
}

/// Physical address an entry points at.
fn entry_address(entry: u64) -> u64 {
    entry & paging::ADDRESS_MASK
}

/// Pointer to a page table page through the direct map.
fn table_pointer(physical: u64) -> *mut u64 {
    phys_to_virt(physical) as *mut u64
}

/// Allocate a zeroed page table page and return its physical address.
fn allocate_table() -> Option<u64> {
    let frame = memory::with(|manager| manager.alloc_user_frame())??;

    // SAFETY: `frame` is a 4 KiB frame the allocator just removed from its
    // free lists, the direct map translates it, and no other reference to it
    // exists, so the zeroing store is exclusive.
    unsafe {
        core::ptr::write_bytes(phys_to_virt(frame) as *mut u8, 0, FRAME_SIZE);
    }
    Some(frame)
}

/// Read one entry of a page table page.
fn read_entry(table: *mut u64, index: usize) -> u64 {
    // SAFETY: `table` points at a page table page owned by the kernel and
    // `index` is a valid entry index. The read is volatile because the CPU
    // updates the accessed and dirty bits in the same word.
    unsafe { table.add(index).read_volatile() }
}

/// Write one present entry of a page table page.
fn write_entry(table: *mut u64, index: usize, value: u64) {
    // SAFETY: `table` points at a page table page owned by the kernel and
    // `index` is a valid entry index; no other code writes this entry. The
    // fence keeps the zeroing of a new table ahead of the entry that publishes
    // it to the other processors.
    fence(Ordering::Release);
    unsafe { table.add(index).write_volatile(value) };
}

/// Follow, or create, one level of the page table walk.
///
/// A present 2 MiB leaf is not a table: the caller handles it before it reaches
/// this function, so a large page entry reports `None` instead of turning the
/// mapped physical block into a table.
fn next_table(table: *mut u64, index: usize) -> Option<*mut u64> {
    let entry = read_entry(table, index);
    if entry & paging::PRESENT != 0 {
        if entry & paging::LARGE_PAGE != 0 {
            return None;
        }
        return Some(table_pointer(entry_address(entry)));
    }
    let fresh = allocate_table()?;
    write_entry(table, index, paging::user_table_entry(fresh));
    Some(table_pointer(fresh))
}

/// Index and value of every present entry among the first `count` of a table.
fn present_entries(table: *mut u64, count: usize) -> impl Iterator<Item = (u64, u64)> {
    (0..count).filter_map(move |index| {
        let entry = read_entry(table, index);
        (entry & paging::PRESENT != 0).then_some((index as u64, entry))
    })
}

/// Call `visit` with the address and the size of every present user leaf, and
/// whether it is a 2 MiB leaf over allocated memory or a frame of one that was
/// split.
pub fn for_each_leaf(mut visit: impl FnMut(u64, u64, bool)) {
    walk_leaves(|address, size, split| {
        visit(address, size, split);
        true
    });
}

/// [`for_each_leaf`] that ends at the first leaf `visit` answers `false` for.
pub fn walk_leaves(mut visit: impl FnMut(u64, u64, bool) -> bool) {
    let root = space::current().root();
    // The lower half of the PML4 is the user half.
    for (first, entry) in present_entries(root, paging::ENTRIES / 2) {
        let pdpt = table_pointer(entry_address(entry));
        for (second, entry) in present_entries(pdpt, paging::ENTRIES) {
            let directory = table_pointer(entry_address(entry));
            for (third, entry) in present_entries(directory, paging::ENTRIES) {
                let span = (first << 39) | (second << 30) | (third << 21);
                if entry & paging::LARGE_PAGE != 0 {
                    let copied = !memory::is_archive(entry_address(entry));
                    if !visit(span, paging::LARGE_PAGE_SIZE, copied) {
                        return;
                    }
                    continue;
                }
                let table = table_pointer(entry_address(entry));
                for (fourth, entry) in present_entries(table, paging::ENTRIES) {
                    let split = entry & paging::SPLIT != 0;
                    if !visit(span | (fourth << 12), paging::PAGE_SIZE, split) {
                        return;
                    }
                }
            }
        }
    }
}

/// Give back every page table page below the user half of `root`, the
/// leaves excluded: the caller has unmapped them. The root itself stays.
///
/// # Safety
///
/// No processor runs under `root`, and no leaf is left that still needs its
/// memory given back.
pub unsafe fn release_tables(root: *mut u64) {
    let free = |physical: u64| {
        let _ = memory::with(|manager| manager.free_frame(physical));
    };
    for (first, entry) in present_entries(root, paging::ENTRIES / 2) {
        let pdpt = table_pointer(entry_address(entry));
        for (_, entry) in present_entries(pdpt, paging::ENTRIES) {
            let directory = table_pointer(entry_address(entry));
            for (_, entry) in present_entries(directory, paging::ENTRIES) {
                if entry & paging::LARGE_PAGE == 0 {
                    free(entry_address(entry));
                }
            }
            free(entry_address(entry));
        }
        free(entry_address(read_entry(root, first as usize)));
    }
}

/// Pointer to the page directory entry that maps the 2 MiB span of `address`.
fn directory_entry(address: u64) -> Option<*mut u64> {
    let indices = paging::Indices::of(address);
    // SAFETY: the root of the current address space is the page table page the kernel loads in CR3,
    // and every entry followed below was present in the previous level.
    let mut table = space::current().root();
    for index in [indices.pml4, indices.pdpt] {
        let entry = read_entry(table, index);
        if entry & paging::PRESENT == 0 {
            return None;
        }
        table = table_pointer(entry_address(entry));
    }
    Some(
        // SAFETY: `table` points at the page directory for this address and
        // `indices.directory` is a valid entry index within it.
        unsafe { table.add(indices.directory) },
    )
}

/// Unlink the table of 4 KiB pages of the 2 MiB at `address` when it has no
/// entry left, and return its frame. The caller invalidates before it frees it.
pub fn take_empty_table(address: u64) -> Option<u64> {
    let directory = directory_entry(address)?;
    let entry = read_entry(directory, 0);
    if entry & paging::PRESENT == 0 || entry & paging::LARGE_PAGE != 0 {
        return None;
    }
    let table = table_pointer(entry_address(entry));
    if (0..paging::ENTRIES).any(|index| read_entry(table, index) != 0) {
        return None;
    }
    write_entry(directory, 0, 0);
    Some(entry_address(entry))
}

/// Pointer to the leaf entry that maps `address`, if every level exists.
fn leaf_entry(address: u64) -> Option<*mut u64> {
    let indices = paging::Indices::of(address);
    let directory = directory_entry(address)?;
    let entry = read_entry(directory, 0);
    if entry & paging::PRESENT == 0 || entry & paging::LARGE_PAGE != 0 {
        return None;
    }
    let table = table_pointer(entry_address(entry));
    Some(
        // SAFETY: `table` points at the page table page for this address and
        // `indices.table` is a valid entry index within it.
        unsafe { table.add(indices.table) },
    )
}

/// Physical address backing `address`, if the user half maps it.
///
/// A 2 MiB leaf covers the whole span, so every address inside it resolves to
/// the matching offset of the physical block.
pub fn frame_at(address: u64) -> Option<u64> {
    if let Some(directory) = directory_entry(address) {
        let entry = read_entry(directory, 0);
        if entry & paging::PRESENT != 0 && entry & paging::LARGE_PAGE != 0 {
            let offset = address & (paging::LARGE_PAGE_SIZE - 1);
            return Some(entry_address(entry) + offset);
        }
    }
    let entry = read_entry(leaf_entry(address)?, 0);
    if entry & paging::PRESENT == 0 {
        return None;
    }
    Some(entry_address(entry))
}

/// Physical base of the 2 MiB leaf that maps `address`, if it is one.
///
/// A pin has to know whether a page belongs to a large leaf before it faults
/// the range in: the frames of a large leaf are one block at
/// [`rabbit_mm::LARGE_PAGE_ORDER`], while a 4 KiB leaf is one frame.
pub fn large_page_at(address: u64) -> Option<u64> {
    let directory = directory_entry(address)?;
    let entry = read_entry(directory, 0);
    if entry & paging::PRESENT == 0 || entry & paging::LARGE_PAGE == 0 {
        return None;
    }
    Some(entry_address(entry))
}

/// One leaf removed from the page tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unmapped {
    /// One 4 KiB frame; `split` when it came out of a 2 MiB leaf.
    Page { frame: u64, split: bool },
    /// One 2 MiB block, allocated at [`rabbit_mm::LARGE_PAGE_ORDER`].
    LargePage(u64),
    /// A page of a device: nothing to give back.
    Device,
}

/// Remove one user leaf and return the physical memory it held.
///
/// Returns `None` when the address is not mapped. The caller owns the result
/// and returns it to the allocator at the matching order.
pub fn unmap(address: u64) -> Option<Unmapped> {
    if let Some(directory) = directory_entry(address) {
        let entry = read_entry(directory, 0);
        if entry & paging::PRESENT != 0 && entry & paging::LARGE_PAGE != 0 {
            let base = address & !(paging::LARGE_PAGE_SIZE - 1);
            write_entry(directory, 0, 0);
            rabbit_arch::cpu::invalidate_page(base);
            return Some(Unmapped::LargePage(entry_address(entry)));
        }
    }
    let table = leaf_entry(address)?;
    let entry = read_entry(table, 0);
    if entry & paging::PRESENT == 0 {
        return None;
    }
    write_entry(table, 0, 0);
    rabbit_arch::cpu::invalidate_page(address);
    if entry & paging::DEVICE != 0 {
        return Some(Unmapped::Device);
    }
    Some(Unmapped::Page {
        frame: entry_address(entry),
        split: entry & paging::SPLIT != 0,
    })
}

/// Move the 4 KiB leaf of `from`, with all its bits, to `to`, where nothing is
/// mapped. `None` when there is no frame for a table, with nothing changed;
/// `Some(false)` when `from` has no page. The caller holds the user memory lock
/// and drops the old translation from the other processors.
pub fn move_page(from: u64, to: u64) -> Option<bool> {
    let Some(source) = leaf_entry(from) else {
        return Some(false);
    };
    let entry = read_entry(source, 0);
    if entry & paging::PRESENT == 0 {
        return Some(false);
    }
    let indices = paging::Indices::of(to);
    let mut table = space::current().root();
    for index in [indices.pml4, indices.pdpt, indices.directory] {
        table = next_table(table, index)?;
    }
    write_entry(table, indices.table, entry);
    write_entry(source, 0, 0);
    rabbit_arch::cpu::invalidate_page(from);
    Some(true)
}

/// Replace the 2 MiB leaf that maps `address` with 4 KiB leaves of the same
/// frames and protection, and return the physical base of the block.
///
/// The allocator block is split with it, so each frame can be freed on its own.
/// A leaf over the initramfs archive has no block: its pages are not marked as
/// split, so none of them is ever freed.
/// Returns `None`, with both untouched, when there is no large leaf, no frame
/// for the page table or, outside the archive, no allocated block behind the
/// leaf.
pub fn split_large_page(address: u64) -> Option<u64> {
    let block = large_page_at(address)?;
    let directory = directory_entry(address)?;
    let large = read_entry(directory, 0);
    let writable = large & paging::WRITABLE != 0;
    let kept = large & (paging::USER | paging::NO_EXECUTE);
    let fresh = allocate_table()?;
    let mark = if memory::is_archive(block) {
        0
    } else {
        let split = memory::with(|manager| manager.split_block(block, LARGE_PAGE_ORDER));
        if !matches!(split, Some(Ok(()))) {
            let _ = memory::with(|manager| manager.free_frame(fresh));
            return None;
        }
        paging::SPLIT
    };
    let table = table_pointer(fresh);
    for index in 0..paging::ENTRIES {
        let physical = block + index as u64 * paging::PAGE_SIZE;
        let entry = paging::user_page_entry(physical, writable) & !paging::USER | kept | mark;
        write_entry(table, index, entry);
    }
    write_entry(directory, 0, paging::user_table_entry(fresh));
    rabbit_arch::cpu::invalidate_page(address & !(paging::LARGE_PAGE_SIZE - 1));
    Some(block)
}

/// `true` when the leaf that maps `address` lets ring 3 make the access.
pub fn permits(address: u64, write: bool) -> bool {
    let Some(entry) = mapped_entry(address) else {
        return false;
    };
    let needed = paging::USER | if write { paging::WRITABLE } else { 0 };
    entry & needed == needed
}

/// `true` when ring 3 can execute from the page of `address`.
pub fn executes(address: u64) -> bool {
    mapped_entry(address)
        .is_some_and(|entry| entry & paging::USER != 0 && entry & paging::NO_EXECUTE == 0)
}

/// Give `child`, the root of an empty address space, the memory of the current
/// one. Both then map the same frames, read only where they were writable
/// ([`COPY_ON_WRITE`](paging::COPY_ON_WRITE)); a pinned frame is copied for the
/// child, because whoever pinned it keeps writing there. The pages of a device
/// are not passed on. `None` when memory runs out: the child then holds part of
/// the memory, and releasing its space gives that back.
///
/// The caller holds the user memory lock and drops the translations it narrowed
/// from every processor before it lets go of it.
pub fn share_into(child: *mut u64) -> Option<()> {
    // The 2 MiB leaves over memory are split first: frames are shared one by one.
    // These lists grow with the memory of the program: room is asked for first, so that a
    // machine with none left answers the `fork` with an error.
    let mut count = 0;
    for_each_leaf(|_, _, _| count += 1);
    let mut large = alloc::vec::Vec::new();
    large.try_reserve_exact(count).ok()?;
    for_each_leaf(|address, size, _| {
        if size == paging::LARGE_PAGE_SIZE
            && large_page_at(address).is_some_and(|block| !memory::is_archive(block))
        {
            large.push(address);
        }
    });
    for address in large {
        let block = split_large_page(address)?;
        pins::split_block(address, block);
    }

    // Splitting made more of them.
    let mut count = 0;
    for_each_leaf(|_, _, _| count += 1);
    let mut leaves = alloc::vec::Vec::new();
    leaves.try_reserve_exact(count).ok()?;
    for_each_leaf(|address, size, _| leaves.push((address, size)));
    for (address, size) in leaves {
        if size == paging::LARGE_PAGE_SIZE {
            // Over the archive, which nobody frees.
            let entry = read_entry(directory_entry(address)?, 0);
            let indices = paging::Indices::of(address);
            let mut table = child;
            for index in [indices.pml4, indices.pdpt] {
                table = next_table(table, index)?;
            }
            write_entry(table, indices.directory, entry);
            continue;
        }
        let source = leaf_entry(address)?;
        let mut entry = read_entry(source, 0);
        if entry & paging::DEVICE != 0 {
            continue;
        }
        let frame = entry_address(entry);
        let indices = paging::Indices::of(address);
        let mut table = child;
        for index in [indices.pml4, indices.pdpt, indices.directory] {
            table = next_table(table, index)?;
        }
        if entry & paging::SHARED != 0 {
            share::add(frame)?;
        } else if !memory::is_archive(frame) {
            if pins::holds_physical(frame, paging::PAGE_SIZE) {
                let copy = copy_frame(frame)?;
                write_entry(table, indices.table, (entry & !paging::ADDRESS_MASK) | copy);
                continue;
            }
            share::add(frame)?;
            if entry & paging::WRITABLE != 0 {
                entry = (entry & !paging::WRITABLE) | paging::COPY_ON_WRITE;
                write_entry(source, 0, entry);
            }
        }
        write_entry(table, indices.table, entry);
    }
    // The parent goes on with what it may no longer write in its TLB.
    // SAFETY: the tables are consistent and CR3 does not change.
    unsafe { rabbit_arch::cpu::flush_tlb() };
    Some(())
}

/// Mark the 4 KiB leaf that maps `address` as shared memory.
pub fn set_shared(address: u64) {
    if let Some(table) = leaf_entry(address) {
        let entry = read_entry(table, 0);
        if entry & paging::PRESENT != 0 {
            write_entry(table, 0, entry | paging::SHARED);
        }
    }
}

/// A new frame with the bytes of `frame`.
fn copy_frame(frame: u64) -> Option<u64> {
    let copy = memory::with(|manager| manager.alloc_user_frame())??;
    // SAFETY: both are frames the direct map translates, the new one has no other
    // reference, and they do not overlap.
    unsafe {
        core::ptr::copy_nonoverlapping(
            phys_to_virt(frame) as *const u8,
            phys_to_virt(copy) as *mut u8,
            FRAME_SIZE,
        );
    }
    Some(copy)
}

/// `true` when the page of `address` is read only until it is written.
pub fn is_copy_on_write(address: u64) -> bool {
    leaf_entry(address).is_some_and(|table| {
        let entry = read_entry(table, 0);
        entry & paging::PRESENT != 0 && entry & paging::COPY_ON_WRITE != 0
    })
}

/// What a write to a copy on write page did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Broken {
    /// The page is writable now, over the same frame.
    InPlace,
    /// The page is writable now over a frame of its own. Other processors may
    /// still read the old frame: the caller drops their translation, and then
    /// gives the frame to [`share::release`].
    Copied(u64),
    /// No frame for the copy.
    OutOfMemory,
}

/// Make the copy on write page of `address` writable. The caller holds the user
/// memory lock and saw [`is_copy_on_write`].
pub fn break_copy_on_write(address: u64) -> Broken {
    let Some(table) = leaf_entry(address) else {
        return Broken::OutOfMemory;
    };
    let entry = read_entry(table, 0);
    let frame = entry_address(entry);
    let flags = (entry & !paging::ADDRESS_MASK & !paging::COPY_ON_WRITE) | paging::WRITABLE;
    let (frame, broken) = if share::is_shared(frame) {
        let Some(copy) = copy_frame(frame) else {
            return Broken::OutOfMemory;
        };
        (copy, Broken::Copied(frame))
    } else {
        (frame, Broken::InPlace)
    };
    write_entry(table, 0, frame | flags);
    rabbit_arch::cpu::invalidate_page(address);
    broken
}

/// Give a mapped user page the protection `protection` asks for.
///
/// Returns `true` when the entry changed: `false` when the address is not
/// mapped or already had that protection.
pub fn set_protection(address: u64, protection: u64) -> bool {
    let writable = protection & PROT_WRITE != 0;
    if let Some(directory) = directory_entry(address) {
        let entry = read_entry(directory, 0);
        if entry & paging::PRESENT != 0 && entry & paging::LARGE_PAGE != 0 {
            let plain = restrict(entry, protection) & !paging::WRITABLE;
            let updated = if writable {
                plain | paging::WRITABLE
            } else {
                plain
            };
            write_entry(directory, 0, updated);
            rabbit_arch::cpu::invalidate_page(address & !(paging::LARGE_PAGE_SIZE - 1));
            return updated != entry;
        }
    }
    let Some(table) = leaf_entry(address) else {
        return false;
    };
    let entry = read_entry(table, 0);
    if entry & paging::PRESENT == 0 {
        return false;
    }
    let plain = restrict(entry, protection) & !(paging::WRITABLE | paging::COPY_ON_WRITE);
    let updated = if !writable {
        plain
    } else if entry & paging::SHARED == 0 && share::is_shared(entry_address(entry)) {
        // Another space maps the frame: the first write makes the copy.
        plain | paging::COPY_ON_WRITE
    } else {
        plain | paging::WRITABLE
    };
    write_entry(table, 0, updated);
    rabbit_arch::cpu::invalidate_page(address);
    updated != entry
}

/// Map one 4 KiB user page at `address`.
///
/// Intermediate tables are created on demand. Returns `None` when a frame for
/// a table page cannot be allocated or when `physical` is not page aligned.
pub fn map_page(address: u64, physical: u64, protection: u64) -> Option<()> {
    if !physical.is_multiple_of(paging::PAGE_SIZE) {
        return None;
    }
    let indices = paging::Indices::of(address);
    // SAFETY: the root of the current address space is the page table page the kernel loads in CR3.
    let mut table = space::current().root();
    for index in [indices.pml4, indices.pdpt, indices.directory] {
        table = next_table(table, index)?;
    }
    write_entry(
        table,
        indices.table,
        restrict(
            paging::user_page_entry(physical, protection & PROT_WRITE != 0),
            protection,
        ),
    );
    Some(())
}

/// [`map_page`] for a frame nothing else holds yet. One that cannot be mapped
/// goes back to the allocator: no table names it, so nothing else would free it.
pub fn map_new_page(address: u64, frame: u64, protection: u64) -> Option<()> {
    let mapped = map_page(address, frame, protection);
    if mapped.is_none() {
        let _ = memory::with(|manager| manager.free_frame(frame));
    }
    mapped
}

/// Map one page of a device at `address`, uncached, and marked so it is never freed or pinned.
pub fn map_device_page(address: u64, physical: u64) -> Option<()> {
    if !physical.is_multiple_of(paging::PAGE_SIZE) {
        return None;
    }
    let indices = paging::Indices::of(address);
    let mut table = space::current().root();
    for index in [indices.pml4, indices.pdpt, indices.directory] {
        table = next_table(table, index)?;
    }
    let entry = paging::device_page_entry(physical) | NO_EXECUTE.load(Ordering::Acquire);
    write_entry(table, indices.table, entry);
    Some(())
}

/// Whether the 4 KiB leaf that maps `address` is a page of a device.
pub fn is_device(address: u64) -> bool {
    leaf_entry(address).is_some_and(|table| {
        let entry = read_entry(table, 0);
        entry & paging::PRESENT != 0 && entry & paging::DEVICE != 0
    })
}

/// `true` when a 2 MiB leaf can still be installed at `address`.
///
/// The page directory entry must be empty: a present entry is either an
/// existing 2 MiB leaf or a page table that holds 4 KiB leaves, and neither can
/// be replaced by a large page without losing mappings.
pub fn large_page_slot_free(address: u64) -> bool {
    match directory_entry(address) {
        Some(directory) => read_entry(directory, 0) & paging::PRESENT == 0,
        None => true,
    }
}

/// Map one 2 MiB user page at `address`.
///
/// The page directory entry must still be empty, so a range that already
/// faulted 4 KiB pages is left alone and the caller falls back to the small
/// page path. Returns `None` when the address or the physical block is not
/// 2 MiB aligned, or when the tables cannot be created.
pub fn map_large_page(address: u64, physical: u64, protection: u64) -> Option<()> {
    if !address.is_multiple_of(paging::LARGE_PAGE_SIZE)
        || !physical.is_multiple_of(paging::LARGE_PAGE_SIZE)
    {
        return None;
    }
    let indices = paging::Indices::of(address);
    // SAFETY: the root of the current address space is the page table page the kernel loads in CR3.
    let mut table = space::current().root();
    for index in [indices.pml4, indices.pdpt] {
        table = next_table(table, index)?;
    }
    if read_entry(table, indices.directory) & paging::PRESENT != 0 {
        return None;
    }
    let writable = protection & PROT_WRITE != 0;
    let entry = restrict(
        paging::user_large_page_entry(physical, writable)?,
        protection,
    );
    write_entry(table, indices.directory, entry);
    rabbit_arch::cpu::invalidate_page(address);
    Some(())
}

/// Map `pages` fresh frames ending just below `top` and return the first
/// address of the range.
///
/// Used for the user stack: the pages are contiguous in the user half, not in
/// physical memory.
pub fn map_range(top: u64, pages: u64) -> Option<u64> {
    let base = top.checked_sub(pages.checked_mul(paging::PAGE_SIZE)?)?;
    for page in 0..pages {
        let address = base + page * paging::PAGE_SIZE;
        let frame = memory::with(|manager| manager.alloc_user_frame())??;
        // SAFETY: the frame just came out of the allocator and nothing else
        // references it, so the zero fill is exclusive.
        unsafe {
            core::ptr::write_bytes(phys_to_virt(frame) as *mut u8, 0, FRAME_SIZE);
        }
        map_new_page(address, frame, rabbit_mm::mapping::PROT_READ | PROT_WRITE)?;
    }
    Some(base)
}
