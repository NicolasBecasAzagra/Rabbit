// SPDX-License-Identifier: GPL-2.0-only
//! User virtual memory: the program break, anonymous mappings and file
//! mappings over the initramfs.
//!
//! The kernel owns the whole user half of the address space and there is one
//! user context, so the mapping bookkeeping is a pair of statics: the program
//! break grows the image upwards, and the mappings come from a bump allocator
//! that starts at 4 GiB.
//!
//! Mappings reserve address space, they do not allocate it. `mmap` records the
//! range in [`super::mappings`]; the page fault handler in
//! [`handle_page_fault`] installs a zeroed frame for an anonymous page, a
//! 2 MiB block when `madvise(MADV_HUGEPAGE)` marked the range and the fault is
//! aligned, or the physical page the initramfs already holds for a file page.
//! A file page in a large page range gets a 2 MiB leaf. Where the archive holds
//! the chunk on a 2 MiB boundary, the leaf names the archive itself, so the file
//! is in memory once. That takes an archive on such a boundary, which the boot
//! arranges, a file on one inside it, which `bench/mkinitramfs.sh` arranges, and
//! a mapping whose base minus offset is a multiple of 2 MiB, which `mmap`
//! arranges. Otherwise the fault copies the file data into a fresh 2 MiB block
//! and maps that block read only. The copy is taken only while 256 MiB stay free
//! after it; below that the fault maps the 4 KiB archive page instead.
//! `munmap` and a `MAP_FIXED` replacement walk the page table of the range and
//! return anonymous memory and copied file blocks to the allocator, so a
//! program that maps and unmaps in a loop does not leak physical memory. An
//! archive frame is unmapped without a free, at either page size: it belongs to
//! the initramfs, not to the mapping. A range that only partly covers a 2 MiB
//! leaf splits it into 4 KiB pages first, so the rest of the leaf stays.
//!
//! ## Resident ranges
//!
//! `mlock` faults the pages of a range in and records a pin in
//! [`super::pins`]. A pinned page is never written to swap, which is trivial
//! without a swap file, and, more importantly, [`unmap_region`] never returns
//! an owned frame that a pin still holds to the allocator. The frames stay with
//! the pin until `munlock`; a page that is still mapped when the pin ends stays
//! with its mapping, exactly like an ordinary page. A range that was faulted as
//! a 2 MiB block is pinned at [`LARGE_PAGE_ORDER`], so the last page of a
//! partial unlock gives the whole block back at that order.
//!
//! A range of a file mapping is not faulted at all: the pin maps the archive
//! pages where they are, in one pass, with large leaves where the mapping asked
//! for them and the archive is aligned, and records one pin for the run. It does
//! not copy them into 2 MiB blocks, which a fault does when the archive is not
//! aligned, because the copy is a pass over every byte of the file inside the
//! call.
//!
//! The program break keeps its eager behaviour: `brk` maps and unmaps its
//! frames directly, without a record in the mapping table. [`mremap`] resizes
//! mappings, not the break.
//!
//! ## Layout
//!
//! | Range | Use |
//! |-------|-----|
//! | `0x0000_0000_0040_0000` | loaded image, then the program break, below 256 MiB |
//! | `0x0000_0000_6000_0000` | copied program headers of an `ET_EXEC` image |
//! | `0x0000_0000_8000_0000` | top of the user stack; it grows downwards |
//! | `0x0000_0001_0000_0000..0x0000_0040_0000_0000` | mappings, 4 GiB to 256 GiB |
//!
//! The running program never sees an overlap: the loader maps the image, the
//! stack builder maps the stack, and the break and the mappings are handed out
//! by this module. All of it sits under PML4 entry 0, which covers 512 GiB.
//!
//! ## One lock and several processors
//!
//! The threads of a program share the user half, so the calls of this module
//! and the page fault handler run one at a time, under one lock. It may hold
//! the mapping table, the pin table and the memory manager inside it, and never
//! the descriptor table, the console, the network or the futex table. User
//! memory is not touched under it, so the descriptor or the futex table may be
//! held when a fault takes it.
//!
//! A translation that is removed or narrowed is dropped from the other
//! processors before the call returns, and a frame goes back to the allocator
//! only after that: [`Gather`] holds it until then.
//!
//! Page table pages are never given back, and the design depends on it: the
//! lookups that walk the tables without the lock never read a freed table, and
//! neither does a processor that walks a table a call has emptied. The bump
//! allocator never hands an address out twice. A mapping touched with 4 KiB
//! pages therefore keeps one frame per 2 MiB of it, and one per GiB, after it
//! is gone: 1/512 of the address space a program has used up. A range that only
//! holds 2 MiB leaves costs one frame per GiB.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU64, Ordering};

use rabbit_elf::USER_SPACE_END;
use rabbit_mm::ahead::Stream;
use rabbit_mm::mapping::{Mapping, MappingKind, PROT_EXEC, PROT_READ, PROT_WRITE};
use rabbit_mm::paging::{LARGE_PAGE_SIZE, PAGE_SIZE};
use rabbit_mm::pin::Pin;
use rabbit_mm::{phys_to_virt, LARGE_PAGE_ORDER};

use super::errno::{EACCES, EEXIST, EFAULT, EINVAL, ENODEV, ENOMEM, EROFS};
use super::{fd, mappings, paging, pins, ramfs, share, space};
use crate::memory;
use crate::percpu;
use crate::sync::IrqLockGuard;
use crate::tlb;

/// Take the lock of the user half of the current address space: its page
/// tables, its records and its frames.
pub(crate) fn lock() -> IrqLockGuard<'static> {
    space::current().lock_memory()
}

/// Frames a [`Gather`] holds before it has to flush.
const GATHER_FRAMES: usize = 256;

/// What an edit of the page tables still owes: the translations other
/// processors have to drop, and the frames that wait for that.
struct Gather {
    /// First address whose translation was removed.
    start: u64,
    /// One past the last one, zero when none was.
    end: u64,
    /// Physical base of each block, with its order in the low bits.
    blocks: [u64; GATHER_FRAMES],
    /// Entries of `blocks` in use.
    count: usize,
}

impl Gather {
    const fn new() -> Self {
        Self {
            start: u64::MAX,
            end: 0,
            blocks: [0; GATHER_FRAMES],
            count: 0,
        }
    }

    /// The translation of `size` bytes at `address` was removed.
    fn cleared(&mut self, address: u64, size: u64) {
        self.start = self.start.min(address);
        self.end = self.end.max(address + size);
    }

    /// Give a block back once no processor can reach it. Its translation was
    /// recorded with [`Gather::cleared`] before.
    fn free(&mut self, physical: u64, order: u8) {
        self.blocks[self.count] = physical | u64::from(order);
        self.count += 1;
        if self.count == GATHER_FRAMES {
            self.flush();
        }
    }

    /// Shoot down what was cleared, then free the blocks.
    fn flush(&mut self) {
        if self.end != 0 {
            tlb::shootdown(self.start, self.end);
            (self.start, self.end) = (u64::MAX, 0);
        }
        for block in &self.blocks[..self.count] {
            let (physical, order) = (block & !(PAGE_SIZE - 1), (block % PAGE_SIZE) as u8);
            // A frame another space still maps stays.
            if order != 0 || share::release(physical) {
                let _ = memory::with(|manager| manager.free_block(physical, order));
            }
        }
        self.count = 0;
    }
}

/// Where a page table walk learns whether a present page is file backed.
///
/// It matters because the frames of a file page belong to the initramfs
/// archive and must not go back to the allocator.
#[derive(Clone, Copy)]
enum Backing {
    /// No record covers the range, so every present page is anonymous. The
    /// program break and the eager mapping path use this.
    Anonymous,
    /// Ask the mapping table, which still holds the records of the range.
    Records,
}

/// One past the last address the program break may reach.
///
/// It stays below the copied program header page at 1.5 GiB and the stack at
/// 2 GiB, so the break can never reach either of them.
const BREAK_LIMIT: u64 = 0x0000_0000_1000_0000;

/// One past the last address `mmap` may hand out, 256 GiB.
pub(super) const MMAP_LIMIT: u64 = 0x0000_0040_0000_0000;

/// `MAP_PRIVATE`: what is written stays in the process.
const MAP_SHARED: u64 = 1 << 0;
const MAP_PRIVATE: u64 = 1 << 1;

/// `MAP_FIXED`: map exactly at the requested address, replacing what is there.
pub const MAP_FIXED: u64 = 1 << 4;

/// `MAP_ANONYMOUS`: the mapping has no file behind it.
pub const MAP_ANONYMOUS: u64 = 1 << 5;

/// `MAP_FIXED_NOREPLACE`: like `MAP_FIXED`, but fail when something is mapped.
pub const MAP_FIXED_NOREPLACE: u64 = 1 << 20;

/// `MADV_DONTNEED`: forget what the range holds.
const MADV_DONTNEED: u64 = 4;

/// `MADV_HUGEPAGE`: prefer 2 MiB pages in the range.
pub const MADV_HUGEPAGE: u64 = 14;

/// `MADV_NOHUGEPAGE`: go back to 4 KiB pages in the range.
const MADV_NOHUGEPAGE: u64 = 15;

/// Free frames a large page nobody depends on has to leave behind, 256 MiB.
///
/// A copied file block only buys a large page, the archive already holds the
/// bytes, and so does a transparent one of anonymous memory: the memory the
/// program still has to allocate comes first.
const SPARE_FRAMES: usize = (256 << 20) / PAGE_SIZE as usize;

/// Large pages the kernel mapped for anonymous memory since boot.
static LARGE_PAGES: AtomicU64 = AtomicU64::new(0);

/// Large pages the kernel mapped for file mappings since boot, on a page fault.
///
/// Each one is either the archive itself or a 2 MiB block that holds a copy of
/// the file data.
static FILE_LARGE_PAGES: AtomicU64 = AtomicU64::new(0);

/// Large pages that name the archive itself, with no copy, mapped by a page
/// fault or by `mlock` since boot.
static FILE_LARGE_IN_PLACE: AtomicU64 = AtomicU64::new(0);

/// Page faults the kernel resolved from a file mapping since boot.
///
/// A 4 KiB file page counts once, and a 2 MiB page counts once.
static FILE_PAGE_FAULTS: AtomicU64 = AtomicU64::new(0);

/// Pages an anonymous fault mapped beyond the one that faulted, because the
/// fault was the next one of a sequential run.
static ANON_PAGES_AHEAD: AtomicU64 = AtomicU64::new(0);

struct Streams([UnsafeCell<Stream>; percpu::MAX_CPUS]);

// SAFETY: each processor only touches its own entry, and the fault handler runs
// with interrupts disabled, so nothing else on that processor can hold a
// reference to it.
unsafe impl Sync for Streams {}

/// What each processor remembers about its last anonymous fault.
static STREAMS: Streams = Streams([const { UnsafeCell::new(Stream::new()) }; percpu::MAX_CPUS]);

/// 4 KiB pages of file mappings that `mlock` mapped in place, with no copy. A
/// large page counts as the pages it covers.
static FILE_PINNED_IN_PLACE: AtomicU64 = AtomicU64::new(0);

/// Page fault error code: the fault is a protection violation, not a missing
/// translation. The hardware sets this bit when the entry is present.
pub const PAGE_FAULT_PROTECTION: u64 = 1 << 0;

/// Page fault error code: the faulting access was a write.
pub const PAGE_FAULT_WRITE: u64 = 1 << 1;

/// Page fault error code: the faulting access was the fetch of an instruction.
pub const PAGE_FAULT_FETCH: u64 = 1 << 4;

/// What the page fault handler did with an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageFaultOutcome {
    /// A zeroed frame was installed; the instruction can be retried.
    Resolved,
    /// The address belongs to no anonymous mapping.
    Unmapped,
    /// The access violates the protection the mapping asked for.
    Protection,
    /// The frame allocator had no free frame.
    OutOfMemory,
    /// The address is in the kernel half, where a fault is a kernel bug.
    KernelAddress,
}

impl PageFaultOutcome {
    /// Human readable reason for the serial log.
    pub const fn describe(self) -> &'static str {
        match self {
            Self::Resolved => "resolved",
            Self::Unmapped => "the address is not mapped",
            Self::Protection => "the access violates the mapping protection",
            Self::OutOfMemory => "no free frame for the fault",
            Self::KernelAddress => "the address is in the kernel half",
        }
    }
}

/// Round `address` up to a page boundary.
const fn page_up(address: u64) -> u64 {
    (address + PAGE_SIZE - 1) & !(PAGE_SIZE - 1)
}

/// Remember the program break the loader handed over.
pub fn set_break(address: u64) {
    let space = space::current();
    space.break_start.store(address, Ordering::Release);
    space.program_break.store(address, Ordering::Release);
}

/// Current program break.
pub fn break_address() -> u64 {
    space::current().program_break.load(Ordering::Acquire)
}

/// `brk`: move the end of the image data segment.
///
/// The frames are allocated eagerly, exactly as before demand paging: the
/// program break belongs to the heap, and the heap self test and the static
/// runtime rely on the pages being present as soon as the break moves.
///
/// Returns the break that is in force after the call, which is the Linux
/// contract: a program detects a rejected request by comparing the result with
/// the value it asked for.
pub fn sys_brk(requested: u64) -> u64 {
    let guard = lock();
    let floor = break_address();
    if requested == 0 || requested < space::current().break_start.load(Ordering::Acquire) {
        return floor;
    }
    if requested == floor {
        return floor;
    }
    if requested >= BREAK_LIMIT {
        return floor;
    }

    let old_end = mapped_break_end(floor);
    let new_end = page_up(requested);
    if new_end > old_end {
        // `MAP_FIXED` can put a mapping above the break. Growing into it would
        // write fresh frames over its pages, so the request is refused.
        if mappings::overlaps(old_end, new_end - old_end) {
            return floor;
        }
        if let Err(error) = map_region_eager(old_end, new_end - old_end) {
            drop(guard);
            // The program asked for more memory and the kernel could not
            // give it: the reason is in the log, because the program only
            // sees that an allocation failed.
            crate::kprintln!(
                "heap: the break could not grow to {new_end:#x} ({} bytes): {error:?}",
                new_end - old_end
            );
            return floor;
        }
    } else if new_end < old_end {
        // A large page that a `MAP_FIXED` mapping brought can straddle the
        // new break: it is cut, so that what stays below keeps its pages.
        if !mappings::can_remove(new_end, old_end - new_end)
            || split_partial_leaves(new_end, old_end).is_err()
        {
            return floor;
        }
        // The break has no record of its own. A `MAP_FIXED` mapping inside
        // what is given back goes with it, as on Linux.
        let mut gather = Gather::new();
        unmap_region(new_end, old_end - new_end, Backing::Records, &mut gather);
        let removed = mappings::remove(new_end, old_end - new_end);
        gather.flush();
        if removed.is_err() {
            return floor;
        }
    }

    space::current()
        .program_break
        .store(requested, Ordering::Release);
    requested
}

/// First address above the program break that is not mapped yet.
///
/// The page that holds the initial break belongs to the image, so a break that
/// has never moved only maps from the next page boundary on.
fn mapped_break_end(floor: u64) -> u64 {
    let current = break_address();
    if current <= floor {
        return page_up(floor);
    }
    page_up(current)
}

/// Reject a length that cannot be a mapping of this address space.
fn checked_length(length: u64) -> Result<u64, i64> {
    if length > MMAP_LIMIT {
        return Err(ENOMEM);
    }
    Ok(page_up(length))
}

/// `mmap`: reserve an anonymous or file backed mapping and return its base.
///
/// The call records the range and its protection and takes no frame. An
/// anonymous page faults in a zeroed frame the first time it is touched. A
/// file page is mapped to the physical page the initramfs already holds, so
/// the mapping copies nothing and frees nothing.
///
/// A file mapping is read only: `PROT_WRITE` reports `EROFS` and the offset
/// must be page aligned. A range that reaches past the last page of the file
/// reports `EINVAL`. When the file ends inside that page, the page is a private
/// copy with zeros after the end, as on Linux: the bytes that follow a file in
/// the archive belong to other files.
pub fn mmap(
    hint: u64,
    length: u64,
    protection: u64,
    flags: u64,
    descriptor: i64,
    offset: u64,
) -> Result<u64, i64> {
    if length == 0 {
        return Err(EINVAL);
    }
    let length = checked_length(length)?;
    let anonymous = flags & MAP_ANONYMOUS != 0;
    // A private mapping of a file that is to be written, or that goes past the
    // end of the file as a loader reserves the span of a library, is a copy.
    if !anonymous && flags & MAP_PRIVATE != 0 {
        if let Ok(descriptor) = u64::try_from(descriptor) {
            // A file the program made has no frames that stay where they are:
            // the mapping holds a copy.
            if fd::is_own_file(descriptor)? {
                if !offset.is_multiple_of(PAGE_SIZE) {
                    return Err(EINVAL);
                }
                return copy_of_own_file(hint, length, protection, flags, descriptor, offset);
            }
            let (physical, size) = fd::file_backing(descriptor)?;
            let end = offset.checked_add(length).ok_or(EINVAL)?;
            if protection & PROT_WRITE != 0 || end > page_up(size) {
                if !offset.is_multiple_of(PAGE_SIZE) {
                    return Err(EINVAL);
                }
                let filled = size.saturating_sub(offset).min(length);
                return private_copy(hint, length, protection, flags, physical + offset, filled);
            }
        }
    }
    // A shared mapping of a file the program made shows the frames of the file.
    if !anonymous && flags & MAP_SHARED != 0 {
        if let Ok(descriptor) = u64::try_from(descriptor) {
            if let Some((slot, writable)) = fd::own_file(descriptor) {
                if !offset.is_multiple_of(PAGE_SIZE) {
                    return Err(EINVAL);
                }
                if protection & PROT_WRITE != 0 && !writable {
                    return Err(EACCES);
                }
                return map_own_file(hint, length, protection, flags, slot, offset, writable);
            }
        }
    }
    // Bytes of the file in its last page, when the mapping covers a page that
    // the file only fills in part.
    let mut tail = None;
    let file = if anonymous {
        if offset != 0 {
            return Err(EINVAL);
        }
        None
    } else {
        if !offset.is_multiple_of(PAGE_SIZE) {
            return Err(EINVAL);
        }
        if protection & PROT_WRITE != 0 {
            return Err(EROFS);
        }
        let Ok(descriptor) = u64::try_from(descriptor) else {
            return Err(ENODEV);
        };
        let (physical, size) = fd::file_backing(descriptor)?;
        let end = offset.checked_add(length).ok_or(EINVAL)?;
        if end > page_up(size) {
            return Err(EINVAL);
        }
        if end > size {
            let filled = size % PAGE_SIZE;
            tail = Some((physical.checked_add(size - filled).ok_or(EINVAL)?, filled));
        }
        let first = physical.checked_add(offset).ok_or(EINVAL)?;
        if !first.is_multiple_of(PAGE_SIZE) {
            return Err(EINVAL);
        }
        Some((physical, offset))
    };

    // The descriptor table was read above: it is never taken under this lock.
    let _guard = lock();
    let mapping = match file {
        Some((physical, offset)) => Mapping::file(0, length, protection, physical, offset),
        None => Mapping::anonymous(0, length, protection),
    };
    // `MAP_SHARED_VALIDATE` has both bits and is shared too. Shared memory takes
    // 4 KiB pages only: `fork` shares frames one by one.
    let shared = anonymous && flags & MAP_SHARED != 0;
    let base = reserve(
        hint,
        flags,
        Mapping {
            shared,
            small: shared,
            ..mapping
        },
    )?;
    if let Some((source, filled)) = tail {
        let page = base + length - PAGE_SIZE;
        if let Err(error) = map_file_tail(page, protection, source, filled) {
            let mut gather = Gather::new();
            unmap_region(base, length, Backing::Records, &mut gather);
            let removed = mappings::remove(base, length);
            gather.flush();
            removed.map_err(|_| ENOMEM)?;
            return Err(error);
        }
    }
    Ok(base)
}

/// Choose the addresses of a new mapping and record it there. The base of
/// `mapping` is ignored: the answer is the one it got.
///
/// The record carries its attributes from the start, because it joins its
/// neighbours at once. The caller holds the user memory lock.
fn reserve(hint: u64, flags: u64, mapping: Mapping) -> Result<u64, i64> {
    let length = mapping.length;
    let fixed = flags & (MAP_FIXED | MAP_FIXED_NOREPLACE) != 0;
    let base = if fixed {
        if hint == 0 || !hint.is_multiple_of(PAGE_SIZE) {
            return Err(EINVAL);
        }
        let end = hint.checked_add(length).ok_or(ENOMEM)?;
        if end > USER_SPACE_END {
            return Err(ENOMEM);
        }
        if flags & MAP_FIXED_NOREPLACE != 0 && !region_is_free(hint, length) {
            return Err(EEXIST);
        }
        hint
    } else {
        let offset = match mapping.kind {
            MappingKind::File { offset, .. } => Some(offset),
            MappingKind::Anonymous => None,
        };
        allocate_address(length, offset.filter(|_| length >= LARGE_PAGE_SIZE))?
    };
    let mapping = Mapping { base, ..mapping };

    if fixed {
        // MAP_FIXED replaces whatever the program had mapped there. The page
        // table walk runs first, while the records still name the old kind of
        // each page, because a file page is unmapped without freeing the
        // archive memory behind it.
        if !mappings::can_replace(mapping) {
            return Err(ENOMEM);
        }
        split_partial_leaves(base, base + length)?;
        let mut gather = Gather::new();
        unmap_region(base, length, Backing::Records, &mut gather);
        let replaced = mappings::replace(mapping);
        gather.flush();
        replaced.map_err(|_| ENOMEM)?;
    } else {
        mappings::record(mapping).map_err(|_| ENOMEM)?;
    }
    Ok(base)
}

/// Give every page of the shared memory of this program its frame, before
/// `fork`: a page that either side touched only afterwards would be its own.
/// The caller holds the user memory lock. `None` when memory runs out.
pub(super) fn settle_shared() -> Option<()> {
    let mut from = 0;
    while let Some(mapping) = mappings::next_shared(from) {
        let mut page = mapping.base;
        while page < mapping.end() {
            if let Some(block) = paging::large_page_at(page) {
                let start = page & !(LARGE_PAGE_SIZE - 1);
                paging::split_large_page(start)?;
                pins::split_block(start, block);
                tlb::shootdown(start, start + PAGE_SIZE);
            }
            if paging::frame_at(page).is_none() {
                let frame = memory::with(|manager| manager.alloc_user_zeroed_frame()).flatten()?;
                if paging::map_page(page, frame, mapping.protection).is_none() {
                    let _ = memory::with(|manager| manager.free_frame(frame));
                    return None;
                }
            }
            paging::set_shared(page);
            page += PAGE_SIZE;
        }
        from = mapping.end();
    }
    Some(())
}

/// The physical address of `address` when it is in shared memory, which is what
/// tells a futex there from another one.
pub(super) fn shared_physical(address: u64) -> Option<u64> {
    let _guard = lock();
    mappings::find(address).filter(|mapping| mapping.shared)?;
    let frame = paging::frame_at(address & !(PAGE_SIZE - 1))?;
    Some(frame + (address & (PAGE_SIZE - 1)))
}

/// Replace the page at `address` of a new file mapping with a copy of the
/// `filled` bytes at `source`, followed by zeros.
///
/// The record turns anonymous, so the frame is freed and pinned like any other
/// the program owns. The caller holds the user memory lock and `address` has no
/// translation.
fn map_file_tail(address: u64, protection: u64, source: u64, filled: u64) -> Result<(), i64> {
    let record = Mapping {
        copied: true,
        ..Mapping::anonymous(address, PAGE_SIZE, protection)
    };
    mappings::replace(record).map_err(|_| ENOMEM)?;
    let frame = memory::with(|manager| manager.alloc_user_zeroed_frame())
        .flatten()
        .ok_or(ENOMEM)?;
    // SAFETY: `source` starts the last `filled` bytes of the file inside the
    // reserved initramfs, `filled` is below the page size, and the frame was
    // just allocated, so nothing else refers to it. Both go through the direct
    // map.
    unsafe {
        core::ptr::copy_nonoverlapping(
            phys_to_virt(source) as *const u8,
            phys_to_virt(frame) as *mut u8,
            filled as usize,
        );
    }
    if paging::map_page(address, frame, protection & !PROT_WRITE).is_none() {
        let _ = memory::with(|manager| manager.free_frame(frame));
        return Err(ENOMEM);
    }
    Ok(())
}

/// Writable anonymous memory that is to hold the copy of a file, which is why
/// it cannot be thrown away.
fn reserve_copy(hint: u64, length: u64, flags: u64) -> Result<u64, i64> {
    let _guard = lock();
    let mapping = Mapping::anonymous(0, length, PROT_READ | PROT_WRITE);
    reserve(
        hint,
        flags,
        Mapping {
            copied: true,
            ..mapping
        },
    )
}

/// Give a new copy the protection the program asked for. The copy can have
/// joined a neighbour, and cutting it off again takes a slot of the table: an
/// `mmap` that fails leaves nothing behind.
fn protect_copy(base: u64, length: u64, protection: u64) -> Result<(), i64> {
    mprotect(base, length, protection).inspect_err(|_| {
        let _ = munmap(base, length);
    })
}

/// A private file mapping made as anonymous memory with the bytes of the file,
/// `filled` of them from `source`, and zeros after them.
fn private_copy(
    hint: u64,
    length: u64,
    protection: u64,
    flags: u64,
    source: u64,
    filled: u64,
) -> Result<u64, i64> {
    let writable = PROT_READ | PROT_WRITE;
    let base = reserve_copy(hint, length, flags)?;
    // SAFETY: the bytes are inside the file in the reserved initramfs, seen
    // through the direct map.
    let bytes =
        unsafe { core::slice::from_raw_parts(phys_to_virt(source) as *const u8, filled as usize) };
    if !super::syscall::write_user_bytes(base, bytes) {
        let _ = munmap(base, length);
        return Err(ENOMEM);
    }
    if protection != writable {
        protect_copy(base, length, protection)?;
    }
    Ok(base)
}

/// `MAP_SHARED` of the file in `slot` of the writable store. Every page is mapped
/// now, over the frame the file keeps its bytes in.
fn map_own_file(
    hint: u64,
    length: u64,
    protection: u64,
    flags: u64,
    slot: usize,
    offset: u64,
    writable: bool,
) -> Result<u64, i64> {
    let first = usize::try_from(offset / PAGE_SIZE).map_err(|_| EINVAL)?;
    let count = usize::try_from(page_up(length) / PAGE_SIZE).map_err(|_| ENOMEM)?;
    let frames = ramfs::share_frames(slot, first, count)?;
    let drop_from = |index: usize| {
        for &frame in &frames[index..] {
            if share::release(frame) {
                let _ = memory::with(|manager| manager.free_frame(frame));
            }
        }
    };
    let mapping = Mapping {
        shared: true,
        small: true,
        sealed: !writable,
        ..Mapping::anonymous(0, page_up(length), protection)
    };
    // The record and its frames go in under one lock: `fork` must not find the
    // one without the others.
    let (base, failed) = {
        let _guard = lock();
        let base = match reserve(hint, flags, mapping) {
            Ok(base) => base,
            Err(error) => {
                drop_from(0);
                return Err(error);
            }
        };
        let mut failed = None;
        for (index, &frame) in frames.iter().enumerate() {
            let page = base + index as u64 * PAGE_SIZE;
            if paging::map_page(page, frame, protection).is_none() {
                failed = Some(index);
                break;
            }
            paging::set_shared(page);
        }
        (base, failed)
    };
    if let Some(mapped) = failed {
        // `munmap` gives back the ones that were mapped.
        drop_from(mapped);
        let _ = munmap(base, length);
        return Err(ENOMEM);
    }
    Ok(base)
}

/// A private mapping of a file of the writable store: anonymous memory with the
/// bytes of the file from `offset`, and zeros past its end.
fn copy_of_own_file(
    hint: u64,
    length: u64,
    protection: u64,
    flags: u64,
    descriptor: u64,
    offset: u64,
) -> Result<u64, i64> {
    let writable = PROT_READ | PROT_WRITE;
    let base = reserve_copy(hint, length, flags)?;
    let mut bytes = [0u8; 1024];
    let mut done = 0;
    while done < length {
        let want = (length - done).min(bytes.len() as u64) as usize;
        let at = offset.checked_add(done).ok_or(EINVAL)?;
        let Ok(count) = usize::try_from(fd::read_at(descriptor, &mut bytes[..want], at)) else {
            break;
        };
        if count == 0 {
            break;
        }
        if !super::syscall::write_user_bytes(base + done, &bytes[..count]) {
            let _ = munmap(base, length);
            return Err(ENOMEM);
        }
        done += count as u64;
    }
    if protection != writable {
        protect_copy(base, length, protection)?;
    }
    Ok(base)
}

/// The lowest `length` free bytes of the area for mappings, so that what a
/// program gives back is given out again. The caller holds the user memory lock
/// and records the range before it lets go of it.
///
/// `file_offset` is set for a file mapping that can hold a large page. Its base
/// then makes `base - offset` a multiple of 2 MiB, so a 2 MiB step of the file
/// is a 2 MiB step of the addresses and an aligned archive can be mapped where
/// it is.
fn allocate_address(length: u64, file_offset: Option<u64>) -> Result<u64, i64> {
    // Where this program's mappings begin: its own for each, at random.
    let mut from = space::current().next_mapping.load(Ordering::Acquire);
    loop {
        let base = mappings::first_fit(from, length, |at| {
            at + file_offset.map_or(0, |offset| offset.wrapping_sub(at) & (LARGE_PAGE_SIZE - 1))
        });
        let end = base.checked_add(length).ok_or(ENOMEM)?;
        if end > MMAP_LIMIT {
            return Err(ENOMEM);
        }
        // The registers of a device have no record, only their pages.
        match first_present(base, end) {
            Some(page) => from = page + PAGE_SIZE,
            None => return Ok(base),
        }
    }
}

/// The first page of `[address, end)` that has a translation.
fn first_present(address: u64, end: u64) -> Option<u64> {
    let mut page = address;
    while page < end {
        if let Some(next) = skip_empty_span(page) {
            page = next;
            continue;
        }
        if paging::frame_at(page).is_some() {
            return Some(page);
        }
        page += PAGE_SIZE;
    }
    None
}

/// Map `length` bytes of the device region at `physical` at `address`, uncached.
///
/// Both are page aligned and the range is in the user half. It is refused when anything is mapped
/// there. The range has no record in the mapping table: it is not memory, nothing faults it in,
/// and `munmap` or the end of the program take it away without freeing a frame.
pub(super) fn map_device(address: u64, physical: u64, length: u64) -> Result<(), i64> {
    let _guard = lock();
    if !region_is_free(address, length) {
        return Err(EEXIST);
    }
    let mut done = 0;
    while done < length {
        if paging::map_device_page(address + done, physical + done).is_none() {
            let mut gather = Gather::new();
            unmap_region(address, done, Backing::Records, &mut gather);
            gather.flush();
            return Err(ENOMEM);
        }
        done += PAGE_SIZE;
    }
    Ok(())
}

/// `munmap`: remove a mapping and give the faulted frames back.
pub fn munmap(address: u64, length: u64) -> Result<(), i64> {
    if address == 0 || !address.is_multiple_of(PAGE_SIZE) {
        return Err(EINVAL);
    }
    if length == 0 {
        return Ok(());
    }
    let length = checked_length(length)?;
    let end = address.checked_add(length).ok_or(EINVAL)?;
    if end > USER_SPACE_END {
        return Err(EINVAL);
    }
    let _guard = lock();
    // A hole in the middle of a mapping takes a slot of the table. Without one
    // the call fails here, before any page is gone.
    if !mappings::can_remove(address, length) {
        return Err(ENOMEM);
    }
    // The walk runs before the table forgets the range: it has to know whether
    // a present page belongs to a file mapping, whose frames stay with the
    // archive instead of going back to the allocator.
    split_partial_leaves(address, end)?;
    let mut gather = Gather::new();
    unmap_region(address, length, Backing::Records, &mut gather);
    let removed = mappings::remove(address, length);
    gather.flush();
    removed.map_err(|_| ENOMEM)?;
    Ok(())
}

/// `mprotect`: change the protection of a range of mapped pages.
///
/// The record carries the protection used by the next fault, and the pages that
/// are already present are updated in place. A page without `PROT_EXEC` cannot
/// be executed from, and a `PROT_NONE` page keeps its frame but no longer
/// answers ring 3 nor the copies of the kernel.
pub fn mprotect(address: u64, length: u64, protection: u64) -> Result<(), i64> {
    if address == 0 || !address.is_multiple_of(PAGE_SIZE) {
        return Err(EINVAL);
    }
    if length == 0 {
        return Ok(());
    }
    if length > MMAP_LIMIT {
        return Err(EINVAL);
    }
    let end = address.checked_add(page_up(length)).ok_or(ENOMEM)?;
    if end > USER_SPACE_END {
        return Err(ENOMEM);
    }

    let _guard = lock();
    if !all_mapped(address, end) {
        return Err(ENOMEM);
    }
    if protection & PROT_WRITE != 0 && mappings::is_sealed(address, page_up(length)) {
        return Err(EACCES);
    }
    split_partial_leaves(address, end)?;

    // Ranges outside the table belong to the image or to the break; their
    // present pages still change, and a missing page needs no record.
    match mappings::protect(address, page_up(length), protection) {
        Ok(()) => {}
        Err(rabbit_mm::mapping::MappingError::ReadOnly) => return Err(EROFS),
        Err(_) => return Err(ENOMEM),
    }

    let mut page = address;
    let mut changed = false;
    while page < end {
        if let Some(next) = skip_empty_span(page) {
            page = next;
            continue;
        }
        // A page that was never faulted has no entry to update; the record now
        // carries the new protection and the fault handler will use it.
        changed |= paging::set_protection(page, protection);
        page += PAGE_SIZE;
    }
    if changed {
        tlb::shootdown(address, end);
    }
    Ok(())
}

/// `MREMAP_MAYMOVE`: the mapping may get another address.
const MREMAP_MAYMOVE: u64 = 1;

/// `mremap`: change the length of a mapping, or of part of one.
///
/// A shorter one gives its tail back. A longer one moves, when the program lets
/// it, to addresses of its own, and takes its pages with it: nothing is copied.
/// It never grows where it is, so without `MREMAP_MAYMOVE` it answers `ENOMEM`,
/// as Linux does when the addresses after it are taken. A file mapping does not
/// grow, a pinned range does not move and `MREMAP_FIXED` is not there.
pub fn mremap(
    address: u64,
    old_length: u64,
    new_length: u64,
    flags: u64,
    _new_address: u64,
) -> Result<u64, i64> {
    if !address.is_multiple_of(PAGE_SIZE)
        || address == 0
        || old_length == 0
        || new_length == 0
        || flags & !MREMAP_MAYMOVE != 0
    {
        return Err(EINVAL);
    }
    let old = checked_length(old_length)?;
    let new = checked_length(new_length)?;
    let end = address.checked_add(old).ok_or(EINVAL)?;
    if end > USER_SPACE_END {
        return Err(EINVAL);
    }
    let _guard = lock();
    let Some(mapping) = mappings::find(address).filter(|mapping| mapping.end() >= end) else {
        return Err(EFAULT);
    };
    if new == old {
        return Ok(address);
    }
    if new < old {
        if !mappings::can_remove(address + new, old - new) {
            return Err(ENOMEM);
        }
        split_partial_leaves(address + new, end)?;
        let mut gather = Gather::new();
        unmap_region(address + new, old - new, Backing::Records, &mut gather);
        let removed = mappings::remove(address + new, old - new);
        gather.flush();
        removed.map_err(|_| ENOMEM)?;
        return Ok(address);
    }
    if flags & MREMAP_MAYMOVE == 0 {
        return Err(ENOMEM);
    }
    // Shared memory does not grow: the pages a child has could not follow.
    if mapping.is_file() || mapping.shared || pins::overlaps(address, old) {
        return Err(EINVAL);
    }
    // Pages are moved one by one, so the large ones are cut first.
    let mut chunk = address & !(LARGE_PAGE_SIZE - 1);
    while chunk < end {
        if paging::large_page_at(chunk).is_some() {
            let block = paging::split_large_page(chunk).ok_or(ENOMEM)?;
            // A locked neighbour can share the leaf: its pin follows the block.
            pins::split_block(chunk, block);
            tlb::shootdown(chunk, chunk + PAGE_SIZE);
        }
        chunk += LARGE_PAGE_SIZE;
    }
    let base = allocate_address(new, None)?;
    mappings::record(Mapping {
        base,
        length: new,
        ..mapping
    })
    .map_err(|_| ENOMEM)?;
    if !mappings::can_remove(address, old) || !move_pages(address, base, old) {
        let _ = mappings::remove(base, new);
        return Err(ENOMEM);
    }
    let removed = mappings::remove(address, old);
    tlb::shootdown(address, end);
    removed.map_err(|_| ENOMEM)?;
    Ok(base)
}

/// Move every page of `[from, from + length)` to the same offset from `to`.
/// `false` when a table could not be made: the pages are back where they were.
fn move_pages(from: u64, to: u64, length: u64) -> bool {
    let mut offset = 0;
    while offset < length {
        if let Some(next) = skip_empty_span(from + offset) {
            offset = next - from;
            continue;
        }
        if paging::move_page(from + offset, to + offset).is_none() {
            let mut back = 0;
            while back < offset {
                // The tables of the old place are still there, so this cannot fail.
                let _ = paging::move_page(to + back, from + back);
                back += PAGE_SIZE;
            }
            tlb::shootdown(to, to + length);
            return false;
        }
        offset += PAGE_SIZE;
    }
    true
}

/// `madvise`: record or clear the large page hint of a range.
///
/// The hint is not an order. A fault inside a hinted range still falls back to
/// a 4 KiB page when the aligned chunk is not fully inside the mapping or when
/// the page directory entry is already in use. An anonymous chunk, and a file
/// chunk the archive does not hold on a 2 MiB boundary, also needs a free 2 MiB
/// block, and the copy of a file is refused when it would leave less than
/// [`SPARE_FRAMES`] free. Any other advice is accepted and ignored,
/// so a program that only asks for an optimisation is not broken by the refusal.
pub fn madvise(address: u64, length: u64, advice: u64) -> Result<(), i64> {
    if address == 0 || !address.is_multiple_of(PAGE_SIZE) {
        return Err(EINVAL);
    }
    if length == 0 {
        return Ok(());
    }
    let length = page_up_checked(length).ok_or(EINVAL)?;
    let end = address.checked_add(length).ok_or(EINVAL)?;
    if end > USER_SPACE_END {
        return Err(EINVAL);
    }
    if advice == MADV_DONTNEED {
        return discard(address, end);
    }
    let huge = match advice {
        MADV_HUGEPAGE => Some(true),
        MADV_NOHUGEPAGE => Some(false),
        _ => None,
    };
    if let Some(huge) = huge {
        let _guard = lock();
        mappings::advise(address, length, huge).map_err(|_| ENOMEM)?;
    }
    Ok(())
}

/// `MADV_DONTNEED`: the next touch of a private anonymous page finds zeros.
///
/// The pages of a mapping are given back and fault in again. Those of the program
/// break have no record to fault from, so each gets a zeroed frame at once. A
/// file mapping is read only and already holds what the file does. The private
/// copy of a file is refused: it could not be read again. A hole in the range
/// reports `ENOMEM` after the rest was done, as on Linux.
fn discard(address: u64, end: u64) -> Result<(), i64> {
    if end > MMAP_LIMIT {
        return Err(ENOMEM);
    }
    let _guard = lock();
    if pins::overlaps(address, end - address) {
        return Err(EINVAL);
    }
    split_partial_leaves(address, end)?;
    let space = space::current();
    let heap = space.break_start.load(Ordering::Acquire)..break_address();
    let mut gather = Gather::new();
    let mut result = Ok(());
    let mut page = address;
    while page < end {
        if let Some(mapping) = mappings::find(page) {
            let stop = mapping.end().min(end);
            if mapping.copied {
                result = Err(EINVAL);
                break;
            }
            // Shared memory keeps what it holds, as on Linux.
            if !mapping.is_file() && !mapping.shared {
                unmap_region(page, stop - page, Backing::Anonymous, &mut gather);
            }
            page = stop;
        } else if let Some(next) = skip_empty_span(page) {
            result = Err(ENOMEM);
            page = next;
        } else {
            if paging::frame_at(page).is_none() {
                result = Err(ENOMEM);
            } else if heap.contains(&page) {
                if let Err(error) = renew_page(page, &mut gather) {
                    result = Err(error);
                    break;
                }
            }
            page += PAGE_SIZE;
        }
    }
    gather.flush();
    result
}

/// Put a zeroed frame where the page of `address` is. The old one can be shared
/// with another process since a `fork`, so it is not written to.
fn renew_page(address: u64, gather: &mut Gather) -> Result<(), i64> {
    let protection = paging::protection_of(address).ok_or(ENOMEM)?;
    let frame = memory::with(|manager| manager.alloc_user_zeroed_frame())
        .flatten()
        .ok_or(ENOMEM)?;
    unmap_region(address, PAGE_SIZE, Backing::Anonymous, gather);
    if paging::map_page(address, frame, protection).is_none() {
        let _ = memory::with(|manager| manager.free_frame(frame));
        return Err(ENOMEM);
    }
    Ok(())
}

/// `true` when every page of `[address, end)` is in a mapping or present.
fn all_mapped(address: u64, end: u64) -> bool {
    let mut page = address;
    while page < end {
        if let Some(mapping) = mappings::find(page) {
            page = mapping.end();
        } else if paging::frame_at(page).is_some() {
            page += PAGE_SIZE;
        } else {
            return false;
        }
    }
    true
}

/// `mlock`: make a mapped range resident and pin its frames.
///
/// The call faults every page of the range in, then records a pin per page or
/// per 2 MiB block in [`super::pins`]. A pin is all or nothing: a failed call
/// removes the pins it added and reports [`ENOMEM`], so the pages it managed to
/// fault in stay mapped and ordinary instead of staying half pinned.
///
/// The address must be page aligned, like Linux, and the length is rounded up
/// to whole pages. A range that is not mapped and has no present page cannot be
/// made resident, so it reports [`ENOMEM`].
pub fn mlock(address: u64, length: u64) -> Result<(), i64> {
    let Some(end) = lock_range(address, length)? else {
        return Ok(());
    };
    let _guard = lock();
    let generation = pins::begin();
    let mut cursor = address;
    while cursor < end {
        // A pin keeps the frame the address has now, so it must be its own.
        if paging::is_copy_on_write(cursor)
            && resolve_copy_on_write(cursor) != PageFaultOutcome::Resolved
        {
            pins::discard(generation);
            return Err(ENOMEM);
        }
        // A device is not memory: a pin would later give its pages to the allocator.
        if paging::is_device(cursor) {
            pins::discard(generation);
            return Err(ENOMEM);
        }
        let Some(candidate) = lock_unit(cursor, end) else {
            pins::discard(generation);
            return Err(ENOMEM);
        };
        if pins::covers(cursor, candidate.size) {
            // A pin that outlived a `munmap` still owns its frames, but the
            // address is no longer mapped: the program cannot ask for it to be
            // resident again until it maps the range again.
            if paging::frame_at(cursor).is_none() {
                pins::discard(generation);
                return Err(ENOMEM);
            }
            cursor += candidate.size;
            continue;
        }
        // A unit that only partly overlaps an existing pin is taken page by
        // page: a pin is page aligned, so the pages are then either covered or
        // free and two records never cover the same page.
        let unit = if candidate.size > PAGE_SIZE && pins::overlaps(cursor, candidate.size) {
            let Some(page) = lock_page_unit(cursor) else {
                pins::discard(generation);
                return Err(ENOMEM);
            };
            page
        } else {
            candidate
        };
        if pins::covers(cursor, unit.size) {
            if paging::frame_at(cursor).is_none() {
                pins::discard(generation);
                return Err(ENOMEM);
            }
            cursor += unit.size;
            continue;
        }
        if pin_unit(cursor, &unit, generation).is_err() {
            pins::discard(generation);
            return Err(ENOMEM);
        }
        cursor += unit.size;
    }
    pins::commit(generation);
    Ok(())
}

/// `munlock`: release the pin of a range and give back what it no longer holds.
///
/// A partial unlock trims the pin, so the pages that stay inside the remaining
/// range keep the promise. An owned allocation goes back to the allocator only
/// when no pin holds it any more and the page table no longer maps it: a page
/// that is still mapped stays with its mapping and is freed by `munmap`.
pub fn munlock(address: u64, length: u64) -> Result<(), i64> {
    let Some(end) = lock_range(address, length)? else {
        return Ok(());
    };
    let _guard = lock();
    loop {
        let pin = match pins::claim(address, end) {
            Ok(Some(pin)) => pin,
            Ok(None) => return Ok(()),
            Err(_) => return Err(ENOMEM),
        };
        if !pin.owned {
            continue;
        }
        if pin.order != 0 {
            release_unused(&pin);
            continue;
        }
        // The frames of a split block are returned one by one: some of the
        // run can still be mapped.
        for offset in (0..pin.length).step_by(PAGE_SIZE as usize) {
            release_unused(&Pin {
                base: pin.base + offset,
                length: PAGE_SIZE,
                physical: pin.physical + offset,
                ..pin
            });
        }
    }
}

/// Free the allocation of `pin` when neither a pin nor the page table holds it.
fn release_unused(pin: &Pin) {
    if !pins::holds_physical(pin.physical, pin.allocation_size()) && !pin_is_mapped(pin) {
        release_pin(pin);
    }
}

/// Validate an `mlock` or `munlock` range and return its end.
///
/// Returns `Ok(None)` for an empty range, which both calls accept as a no-op.
/// The address must be page aligned and the rounded length must stay inside the
/// user half, like Linux.
fn lock_range(address: u64, length: u64) -> Result<Option<u64>, i64> {
    if address == 0 || !address.is_multiple_of(PAGE_SIZE) {
        return Err(EINVAL);
    }
    if length == 0 {
        return Ok(None);
    }
    let length = page_up_checked(length).ok_or(ENOMEM)?;
    let end = address.checked_add(length).ok_or(ENOMEM)?;
    if end > USER_SPACE_END {
        return Err(ENOMEM);
    }
    Ok(Some(end))
}

/// `length` rounded up to a page boundary, or `None` when it overflows.
fn page_up_checked(length: u64) -> Option<u64> {
    length
        .checked_add(PAGE_SIZE - 1)
        .map(|value| value & !(PAGE_SIZE - 1))
}

/// One piece of a locked range that maps to a single allocation.
struct LockUnit {
    /// Size of the piece in bytes.
    size: u64,
    /// Where the physical memory of the piece comes from.
    kind: LockKind,
}

/// How a [`LockUnit`] is backed.
enum LockKind {
    /// One 4 KiB frame.
    Page,
    /// A 2 MiB block the pin faults in now.
    FreshBlock,
    /// A page of an existing 2 MiB leaf; the value is the block base.
    LargeLeaf(u64),
    /// A run of read only file pages that the pin maps where the archive holds
    /// them, with no copy and with one record for the whole run.
    FileRun,
}

/// Classify the piece of a locked range that starts at `address`.
///
/// Returns `None` when `address` is neither inside a mapping nor present, which
/// is the unmapped case `mlock` reports as [`ENOMEM`]. The unit is a 2 MiB block
/// when the whole block fits in the requested range and either a large leaf
/// already maps it or the mapping asked for large pages and the page directory
/// entry is still free. Every other address is a 4 KiB pin, including a page of
/// an existing large leaf when the request starts or ends inside the block.
fn lock_unit(address: u64, end: u64) -> Option<LockUnit> {
    if let Some(block) = paging::large_page_at(address) {
        let chunk = address & !(LARGE_PAGE_SIZE - 1);
        let size = if address == chunk && chunk + LARGE_PAGE_SIZE <= end {
            LARGE_PAGE_SIZE
        } else {
            PAGE_SIZE
        };
        return Some(LockUnit {
            size,
            kind: LockKind::LargeLeaf(block),
        });
    }
    let Some(mapping) = mappings::find(address) else {
        return paging::frame_at(address).map(|_| LockUnit {
            size: PAGE_SIZE,
            kind: LockKind::Page,
        });
    };
    if let Some(size) = file_run_size(&mapping, address, end) {
        return Some(LockUnit {
            size,
            kind: LockKind::FileRun,
        });
    }
    let chunk = address & !(LARGE_PAGE_SIZE - 1);
    if mapping.huge
        && address == chunk
        && chunk + LARGE_PAGE_SIZE <= mapping.end()
        && chunk + LARGE_PAGE_SIZE <= end
        && paging::large_page_slot_free(chunk)
    {
        return Some(LockUnit {
            size: LARGE_PAGE_SIZE,
            kind: LockKind::FreshBlock,
        });
    }
    Some(LockUnit {
        size: PAGE_SIZE,
        kind: LockKind::Page,
    })
}

/// Length of the run of file pages that starts at `address` and that a pin can
/// map in place, or `None` when the range does not qualify.
///
/// A file page needs no frame: the archive already holds it, and the page table
/// only has to name it. The weights of a model are such a range, and copying
/// them into 2 MiB blocks to get large pages costs one pass over every byte of
/// them inside the call. The run covers the file mapping up to `end` and stops
/// at the first 2 MiB leaf, which an earlier fault made and which the pin takes
/// as a unit of its own. The archive address of the first page
/// has to be page aligned, because a page table entry cannot name anything else.
fn file_run_size(mapping: &Mapping, address: u64, end: u64) -> Option<u64> {
    if !mapping.is_file() {
        return None;
    }
    let first = mapping.file_physical(address)?;
    if !first.is_multiple_of(PAGE_SIZE) {
        return None;
    }
    let limit = end.min(mapping.end());
    if limit <= address {
        return None;
    }
    let mut chunk = (address & !(LARGE_PAGE_SIZE - 1)) + LARGE_PAGE_SIZE;
    while chunk < limit {
        if paging::large_page_at(chunk).is_some() {
            return Some(chunk - address);
        }
        chunk += LARGE_PAGE_SIZE;
    }
    Some(limit - address)
}

/// Classify `address` as one 4 KiB page.
///
/// Used when a larger unit only partly overlaps an existing pin. The page keeps
/// the block of an existing large leaf, so the pin still gives the block back
/// at the large order when its last page is unlocked.
fn lock_page_unit(address: u64) -> Option<LockUnit> {
    if let Some(block) = paging::large_page_at(address) {
        return Some(LockUnit {
            size: PAGE_SIZE,
            kind: LockKind::LargeLeaf(block),
        });
    }
    if paging::frame_at(address).is_some() || mappings::find(address).is_some() {
        return Some(LockUnit {
            size: PAGE_SIZE,
            kind: LockKind::Page,
        });
    }
    None
}

/// Fault one unit in and record its pin under `generation`.
fn pin_unit(address: u64, unit: &LockUnit, generation: u32) -> Result<(), i64> {
    let pin = match unit.kind {
        LockKind::Page => {
            if paging::frame_at(address).is_none()
                && handle_page_fault_locked(address, 0) != PageFaultOutcome::Resolved
            {
                return Err(ENOMEM);
            }
            // A fault at a 2 MiB boundary can install a block even for a page
            // sized unit. The pin then owns that block, so it must keep the
            // order the allocator used and give the whole block back. An
            // archive frame is nobody's to give back, so its pin names the
            // frames of its own range, whatever size the leaf is.
            let Some(frame) = paging::frame_at(address) else {
                return Err(ENOMEM);
            };
            let borrowed = memory::is_archive(frame);
            let (physical, order) = match paging::large_page_at(address) {
                Some(block) if !borrowed => (block, LARGE_PAGE_ORDER),
                _ => (frame, 0),
            };
            let file = mappings::find(address).is_some_and(|mapping| mapping.is_file());
            Pin {
                base: address,
                length: unit.size,
                physical,
                order,
                owned: !borrowed && (order > 0 || !file),
                generation,
            }
        }
        LockKind::FreshBlock => {
            if paging::frame_at(address).is_none()
                && handle_page_fault_locked(address, 0) != PageFaultOutcome::Resolved
            {
                return Err(ENOMEM);
            }
            let Some(block) = paging::large_page_at(address) else {
                return Err(ENOMEM);
            };
            Pin {
                base: address,
                length: unit.size,
                physical: block,
                order: LARGE_PAGE_ORDER,
                owned: true,
                generation,
            }
        }
        LockKind::FileRun => {
            let Some(mapping) = mappings::find(address) else {
                return Err(ENOMEM);
            };
            let Some(first) = mapping.file_physical(address) else {
                return Err(ENOMEM);
            };
            let end = address + unit.size;
            let mut page = address;
            let mut mapped = 0u64;
            while page < end {
                if mapping.huge
                    && page.is_multiple_of(LARGE_PAGE_SIZE)
                    && page + LARGE_PAGE_SIZE <= end
                    && paging::large_page_slot_free(page)
                    && map_file_in_place(&mapping, page).is_some()
                {
                    mapped += LARGE_PAGE_SIZE / PAGE_SIZE;
                    page += LARGE_PAGE_SIZE;
                    continue;
                }
                // A page that an earlier fault already mapped stays as it is:
                // it names the same archive page. Only a missing one is mapped,
                // and no TLB entry can name a page that was not present, so no
                // invalidation is needed.
                if paging::frame_at(page).is_none() {
                    let Some(physical) = mapping.file_physical(page) else {
                        return Err(ENOMEM);
                    };
                    if paging::map_page(page, physical, mapping.protection & !PROT_WRITE).is_none()
                    {
                        return Err(ENOMEM);
                    }
                    mapped += 1;
                }
                page += PAGE_SIZE;
            }
            FILE_PINNED_IN_PLACE.fetch_add(mapped, Ordering::Relaxed);
            Pin {
                base: address,
                length: unit.size,
                physical: first,
                order: 0,
                owned: false,
                generation,
            }
        }
        LockKind::LargeLeaf(block) if memory::is_archive(block) => {
            let Some(frame) = paging::frame_at(address) else {
                return Err(ENOMEM);
            };
            Pin {
                base: address,
                length: unit.size,
                physical: frame,
                order: 0,
                owned: false,
                generation,
            }
        }
        LockKind::LargeLeaf(block) => Pin {
            base: address,
            length: unit.size,
            physical: block,
            order: LARGE_PAGE_ORDER,
            owned: true,
            generation,
        },
    };
    pins::insert(pin).map_err(|_| ENOMEM)
}

/// `true` when the page table still maps the allocation of `pin`.
fn pin_is_mapped(pin: &Pin) -> bool {
    if pin.order == 0 {
        paging::frame_at(pin.base) == Some(pin.physical)
    } else {
        paging::large_page_at(pin.base) == Some(pin.physical)
    }
}

/// Return the allocation of `pin` to the allocator at the order it was taken.
fn release_pin(pin: &Pin) {
    if memory::is_archive(pin.physical) {
        return;
    }
    if pin.order == 0 {
        // The frames of a run are given back one by one.
        for offset in (0..pin.length).step_by(PAGE_SIZE as usize) {
            if share::release(pin.physical + offset) {
                let _ = memory::with(|manager| manager.free_frame(pin.physical + offset));
            }
        }
    } else {
        let _ = memory::with(|manager| manager.free_block(pin.physical, pin.order));
    }
}

/// Number of pages the program pinned.
pub fn locked_pages() -> u64 {
    pins::locked_pages()
}

/// Number of bytes the program pinned.
pub fn locked_bytes() -> u64 {
    pins::locked_bytes()
}

/// Map the 2 MiB of the file at `address` where the archive holds them.
///
/// Returns `None` when the archive does not hold them on a 2 MiB boundary, which
/// is what a large page entry can name, or when the page directory cannot take
/// the entry. The leaf is read only and no frame of it is ever freed.
fn map_file_in_place(mapping: &Mapping, address: u64) -> Option<()> {
    let source = mapping.file_physical(address)?;
    if !source.is_multiple_of(LARGE_PAGE_SIZE) {
        return None;
    }
    paging::map_large_page(address, source, mapping.protection & !PROT_WRITE)?;
    FILE_LARGE_IN_PLACE.fetch_add(1, Ordering::Relaxed);
    Some(())
}

/// Map one 2 MiB file page.
///
/// The archive is named where it is when [`map_file_in_place`] can do it.
/// Otherwise the file data is not aligned to 2 MiB, and the function takes a
/// fresh block, copies the 2 MiB of file data into it and maps the block read
/// only. The copy is the whole cost of the alignment, and the block is owned by
/// the mapping from then on: [`unmap_region`] returns it to the buddy allocator.
///
/// Returns `None` when the file range, the block or the page directory cannot
/// provide the large page; the caller then installs a 4 KiB archive page.
fn map_file_large_page(mapping: &Mapping, address: u64) -> Option<()> {
    if map_file_in_place(mapping, address).is_some() {
        return Some(());
    }
    let source = mapping.file_physical(address)?;
    let block = memory::with(|manager| {
        let spare = manager.free_frames() >= SPARE_FRAMES + (1 << LARGE_PAGE_ORDER);
        spare
            .then(|| manager.alloc_user_block(LARGE_PAGE_ORDER))
            .flatten()
    })
    .flatten()?;
    // SAFETY: the mapping guarantees `source` is the first byte of 2 MiB of
    // file data inside the reserved initramfs, and `block` is a 2 MiB block the
    // allocator just removed from its free lists. Both are translated by the
    // direct map, the two ranges do not overlap, and this is the only reference
    // to the block until it is installed in the page table.
    unsafe {
        core::ptr::copy_nonoverlapping(
            phys_to_virt(source) as *const u8,
            phys_to_virt(block) as *mut u8,
            LARGE_PAGE_SIZE as usize,
        );
    }
    if paging::map_large_page(address, block, mapping.protection & !PROT_WRITE).is_some() {
        return Some(());
    }
    let _ = memory::with(|manager| manager.free_block(block, LARGE_PAGE_ORDER));
    None
}

/// Fault one page in.
///
/// Called from the page fault handler with interrupts disabled. It takes the
/// user memory lock, so the lookup and the frame allocation cannot race a
/// system call or a fault of another processor.
///
/// A file page is mapped to the physical page the archive already holds and
/// takes no frame, unless a large page needs a copy of it. An anonymous page takes a zeroed frame, or a zeroed 2 MiB
/// block when the range asked for large pages and the fault lands on a 2 MiB
/// boundary. The faulting instruction then runs again and succeeds.
pub fn handle_page_fault(address: u64, error: u64) -> PageFaultOutcome {
    if address >= USER_SPACE_END {
        return PageFaultOutcome::KernelAddress;
    }
    let _guard = lock();
    handle_page_fault_locked(address, error)
}

/// [`handle_page_fault`] for a caller that holds the user memory lock.
pub(crate) fn handle_page_fault_locked(address: u64, error: u64) -> PageFaultOutcome {
    let mut lap = crate::profile::Lap::start();
    if address >= USER_SPACE_END {
        return PageFaultOutcome::KernelAddress;
    }
    // CR2 holds the address of the access, not the page. Every page table
    // operation below works on the page base, so an access in the middle of a
    // page does not turn the file's physical page into an unaligned address.
    let address = address & !(PAGE_SIZE - 1);
    // Another thread may have mapped the page, or widened its protection,
    // between the fault and the lock, and a processor may still hold the
    // narrower translation. The access then only has to run again.
    let fetch = error & PAGE_FAULT_FETCH != 0;
    if paging::permits(address, error & PAGE_FAULT_WRITE != 0)
        && (!fetch || paging::executes(address))
    {
        rabbit_arch::cpu::invalidate_page(address);
        return PageFaultOutcome::Resolved;
    }
    // A write to a page shared with another space since `fork`.
    if error & PAGE_FAULT_WRITE != 0 && paging::is_copy_on_write(address) {
        return resolve_copy_on_write(address);
    }
    // A protection violation means the entry is present: the page exists, the
    // access does not fit it. Never replace such an entry with a new frame.
    if error & PAGE_FAULT_PROTECTION != 0 {
        return PageFaultOutcome::Protection;
    }
    let Some(mapping) = mappings::find(address) else {
        return PageFaultOutcome::Unmapped;
    };
    if error & PAGE_FAULT_WRITE != 0 && !mapping.is_writable()
        || fetch && mapping.protection & PROT_EXEC == 0
        || mapping.protection == 0
    {
        return PageFaultOutcome::Protection;
    }
    lap.mark(crate::profile::Phase::Lookup);
    if mapping.is_file() {
        // A file page is served at the aligned 2 MiB chunk that contains the
        // fault, so the first touch of the chunk maps all of it. The chunk must
        // lie fully inside the mapping: a mapping that starts or ends in the
        // middle of a chunk keeps those edge pages on 4 KiB.
        let chunk = address & !(LARGE_PAGE_SIZE - 1);
        if mapping.huge
            && chunk >= mapping.base
            && chunk + LARGE_PAGE_SIZE <= mapping.end()
            && paging::large_page_slot_free(chunk)
            && map_file_large_page(&mapping, chunk).is_some()
        {
            FILE_LARGE_PAGES.fetch_add(1, Ordering::Relaxed);
            FILE_PAGE_FAULTS.fetch_add(1, Ordering::Relaxed);
            return PageFaultOutcome::Resolved;
        }
        let Some(physical) = mapping.file_physical(address) else {
            return PageFaultOutcome::Protection;
        };
        if paging::map_page(address, physical, mapping.protection & !PROT_WRITE).is_none() {
            return PageFaultOutcome::OutOfMemory;
        }
        // No invalidation: the fault was a not present entry, and a processor
        // never caches a translation for one, so no stale entry can name it.
        FILE_PAGE_FAULTS.fetch_add(1, Ordering::Relaxed);
        return PageFaultOutcome::Resolved;
    }
    // As Linux does with transparent large pages: the 2 MiB around the fault
    // are mapped at once when the mapping holds all of them and nothing there
    // is mapped yet. Without the advice of the program, only while memory is
    // left to spare.
    let chunk = address & !(LARGE_PAGE_SIZE - 1);
    if !mapping.small
        && chunk >= mapping.base
        && chunk + LARGE_PAGE_SIZE <= mapping.end()
        && paging::large_page_slot_free(chunk)
    {
        let block = memory::with(|manager| {
            let spare = manager.free_frames() >= SPARE_FRAMES + (1 << LARGE_PAGE_ORDER);
            (mapping.huge || spare)
                .then(|| manager.alloc_user_zeroed_block(LARGE_PAGE_ORDER))
                .flatten()
        })
        .flatten();
        if let Some(block) = block {
            if paging::map_large_page(chunk, block, mapping.protection).is_some() {
                LARGE_PAGES.fetch_add(1, Ordering::Relaxed);
                rabbit_arch::cpu::invalidate_page(address);
                return PageFaultOutcome::Resolved;
            }
            let _ = memory::with(|manager| manager.free_block(block, LARGE_PAGE_ORDER));
        }
    }
    map_anonymous_run(&mapping, address, &mut lap)
}

/// Give the current space its own copy of the page of `address`. The caller
/// holds the user memory lock.
fn resolve_copy_on_write(address: u64) -> PageFaultOutcome {
    match paging::break_copy_on_write(address) {
        paging::Broken::InPlace => PageFaultOutcome::Resolved,
        paging::Broken::Copied(old) => {
            tlb::shootdown(address, address + PAGE_SIZE);
            // The other owner can have gone meanwhile.
            if share::release(old) {
                let _ = memory::with(|manager| manager.free_frame(old));
            }
            PageFaultOutcome::Resolved
        }
        paging::Broken::OutOfMemory => PageFaultOutcome::OutOfMemory,
    }
}

/// Map the faulting anonymous page and, when the fault continues a sequential
/// run, the pages after it.
///
/// [`Stream`] decides how many. The first page has to succeed, because the
/// faulting instruction needs it; a page after it is a bonus, so the run stops
/// at the first one that is already present or that cannot get a frame, and the
/// fault still resolves. The extra pages are zero filled and writable exactly
/// like a page the program touched, so a program cannot tell them apart.
fn map_anonymous_run(
    mapping: &Mapping,
    address: u64,
    lap: &mut crate::profile::Lap,
) -> PageFaultOutcome {
    // SAFETY: the entry belongs to this processor and interrupts are disabled,
    // so no other reference to it exists.
    let stream = unsafe { &mut *STREAMS.0[percpu::this().index].get() };
    let wanted = stream.pages_for(address, mapping.end());

    let mut mapped = 0u32;
    while mapped < wanted {
        let page = address + u64::from(mapped) * PAGE_SIZE;
        if mapped > 0 && paging::frame_at(page).is_some() {
            break;
        }
        let Some(frame) = memory::alloc_zeroed_frame_cached() else {
            if mapped == 0 {
                return PageFaultOutcome::OutOfMemory;
            }
            break;
        };
        lap.mark(crate::profile::Phase::Alloc);
        if paging::map_page(page, frame, mapping.protection).is_none() {
            let _ = memory::with(|manager| manager.free_frame(frame));
            if mapped == 0 {
                return PageFaultOutcome::OutOfMemory;
            }
            break;
        }
        lap.mark(crate::profile::Phase::Map);
        mapped += 1;
    }
    stream.record(address, mapped);
    if mapped > 1 {
        ANON_PAGES_AHEAD.fetch_add(u64::from(mapped - 1), Ordering::Relaxed);
    }
    // No invalidation: this fault was a not present entry (a protection fault
    // returned above), and a processor never caches a translation for a not
    // present entry, so there is no stale one to drop. Linux does the same.
    lap.mark(crate::profile::Phase::Invalidate);
    PageFaultOutcome::Resolved
}

/// Bytes the user page tables map, by what holds them.
#[derive(Clone, Copy, Default)]
pub struct Resident {
    /// Memory of the program itself: image, break, stack and anonymous mappings.
    pub anonymous: u64,
    /// 2 MiB blocks that hold a copy of file data.
    pub file_blocks: u64,
    /// Pages of a file mapped where the initramfs holds them.
    pub archive_pages: u64,
}

impl Resident {
    /// All of it together.
    pub const fn total(&self) -> u64 {
        self.anonymous + self.file_blocks + self.archive_pages
    }
}

/// Count what is mapped now. A page that was unmapped is not in it, even when a
/// pin still holds its frame.
pub fn resident() -> Resident {
    let mut resident = Resident::default();
    paging::for_each_leaf(|address, size, copied| {
        let bytes = if !mappings::find(address).is_some_and(|mapping| mapping.is_file()) {
            &mut resident.anonymous
        } else if copied {
            &mut resident.file_blocks
        } else {
            &mut resident.archive_pages
        };
        *bytes += size;
    });
    resident
}

/// Number of 2 MiB pages the kernel mapped for anonymous memory since boot.
pub fn large_pages() -> u64 {
    LARGE_PAGES.load(Ordering::Relaxed)
}

/// Number of 2 MiB pages page faults mapped for file mappings since boot.
pub fn file_large_pages() -> u64 {
    FILE_LARGE_PAGES.load(Ordering::Relaxed)
}

/// Number of 2 MiB pages that name the archive itself since boot.
pub fn file_large_in_place() -> u64 {
    FILE_LARGE_IN_PLACE.load(Ordering::Relaxed)
}

/// Number of page faults the kernel resolved from a file mapping since boot.
pub fn file_page_faults() -> u64 {
    FILE_PAGE_FAULTS.load(Ordering::Relaxed)
}

/// Number of pages anonymous faults mapped ahead of the program since boot.
pub fn anonymous_pages_ahead() -> u64 {
    ANON_PAGES_AHEAD.load(Ordering::Relaxed)
}

/// Number of file pages `mlock` mapped in place since boot.
pub fn file_pinned_in_place() -> u64 {
    FILE_PINNED_IN_PLACE.load(Ordering::Relaxed)
}

/// Number of mapping slots in use and in the table.
pub fn mapping_usage() -> (usize, usize) {
    mappings::usage()
}

/// Where a walk over a range continues when the 2 MiB span of `page` has no page
/// directory entry, and therefore no present page.
///
/// A mapping can reserve many GiB it never touches, and a walk that visits each
/// of those pages runs with interrupts masked.
fn skip_empty_span(page: u64) -> Option<u64> {
    paging::large_page_slot_free(page).then(|| (page | (LARGE_PAGE_SIZE - 1)) + 1)
}

/// `true` when no page of `[address, address + length)` is mapped.
fn region_is_free(address: u64, length: u64) -> bool {
    if mappings::overlaps(address, length) {
        return false;
    }
    let mut page = address;
    while page < address + length {
        if let Some(next) = skip_empty_span(page) {
            page = next;
            continue;
        }
        if paging::frame_at(page).is_some() {
            return false;
        }
        page += PAGE_SIZE;
    }
    true
}

/// Allocate and map zeroed frames for every page of the range.
///
/// Used by the program break, which keeps the eager behaviour. A failure rolls
/// the whole range back, so a failed mapping never leaves a partial range
/// behind.
fn map_region_eager(address: u64, length: u64) -> Result<(), i64> {
    // The pages mapped so far are visible to the other threads, so undoing them
    // is an unmap like any other.
    let roll_back = |end: u64| {
        let mut gather = Gather::new();
        unmap_region(address, end - address, Backing::Anonymous, &mut gather);
        gather.flush();
    };
    let mut page = address;
    while page < address + length {
        let frame = memory::with(|manager| manager.alloc_user_zeroed_frame()).flatten();
        let Some(frame) = frame else {
            roll_back(page);
            return Err(ENOMEM);
        };
        if paging::map_page(page, frame, PROT_READ | PROT_WRITE).is_none() {
            let _ = memory::with(|manager| manager.free_frame(frame));
            roll_back(page);
            return Err(ENOMEM);
        }
        page += PAGE_SIZE;
    }
    Ok(())
}

/// Split the 2 MiB leaves that `[address, end)` covers only in part.
///
/// Only the two ends of a range can cut a leaf. It runs before the call changes
/// anything, so a failure for lack of a page table frame leaves the program as
/// it was.
fn split_partial_leaves(address: u64, end: u64) -> Result<(), i64> {
    for point in [address, end] {
        if point.is_multiple_of(LARGE_PAGE_SIZE) || paging::large_page_at(point).is_none() {
            continue;
        }
        let block = paging::split_large_page(point).ok_or(ENOMEM)?;
        let chunk = point & !(LARGE_PAGE_SIZE - 1);
        pins::split_block(chunk, block);
        // Dropping one page of the chunk drops the large translation.
        tlb::shootdown(chunk, chunk + PAGE_SIZE);
    }
    Ok(())
}

/// Remove every present leaf of `[address, address + length)` and hand the
/// memory to `gather`, at the order it was taken.
///
/// `backing` says where the walk learns whether a page is file backed. A frame
/// of the initramfs archive is unmapped without a free, at either page size: it
/// is reserved and was never allocated to this mapping. A page of a split block
/// is owned whatever backs the range. A 2 MiB block outside the archive under a
/// file mapping is the copy the fault handler built, so it goes back to the
/// buddy allocator like an anonymous block. A frame that
/// a pin still holds is unmapped but not freed: the pin owns it until `munlock`,
/// even though the program can no longer reach it through this mapping. Pages
/// that were never faulted have no entry, so they cost a table walk and nothing
/// else.
///
/// The callers pass [`Backing::Records`] before they edit the table, so the
/// records of the range are still there when the walk asks for them.
fn unmap_region(address: u64, length: u64, backing: Backing, gather: &mut Gather) {
    let mut page = address;
    while page < address + length {
        if let Some(next) = skip_empty_span(page) {
            page = next;
            continue;
        }
        let file_backed = matches!(backing, Backing::Records)
            && mappings::find(page).is_some_and(|mapping| mapping.is_file());
        let unmapped = paging::unmap(page);
        // One address of a large page is enough to drop its translation.
        if unmapped.is_some() {
            gather.cleared(page, PAGE_SIZE);
        }
        match unmapped {
            Some(paging::Unmapped::Page { frame, split }) if split || !file_backed => {
                if !memory::is_archive(frame) && !pins::holds_physical(frame, PAGE_SIZE) {
                    gather.free(frame, 0);
                }
            }
            Some(paging::Unmapped::LargePage(block)) => {
                if !memory::is_archive(block) && !pins::holds_physical(block, LARGE_PAGE_SIZE) {
                    gather.free(block, LARGE_PAGE_ORDER);
                }
            }
            Some(_) | None => {}
        }
        page += PAGE_SIZE;
    }
    // A table of pages left with nothing goes too: the addresses are given out
    // again, and a 2 MiB page cannot go where a table is.
    let mut chunk = address & !(LARGE_PAGE_SIZE - 1);
    while chunk < address + length {
        if let Some(next) = skip_empty_span(chunk) {
            chunk = next & !(LARGE_PAGE_SIZE - 1);
            continue;
        }
        if let Some(table) = paging::take_empty_table(chunk) {
            // A processor keeps the way to a table until an invalidation.
            gather.cleared(chunk, PAGE_SIZE);
            gather.free(table, 0);
        }
        chunk += LARGE_PAGE_SIZE;
    }
}
