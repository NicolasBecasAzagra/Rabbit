// SPDX-License-Identifier: GPL-2.0-only
//! Resident user ranges and the fixed-size table that holds them.
//!
//! `mlock` promises that a range stays in physical memory until the program
//! unlocks it. The kernel has no swap, so the promise reduces to ownership: the
//! frames of a pinned range must not go back to the buddy allocator while the
//! pin is held, even when the mapping that brought them in is removed. This
//! module keeps that bookkeeping pure: a pin records the virtual range, the
//! physical allocation behind it, the buddy order it was taken at and whether
//! the mapping owns that memory. The lookup and the range edits never allocate
//! and never touch hardware, so the host tests cover the logic the kernel runs
//! on the `mlock` and `munlock` paths.
//!
//! A pin is page granular. A pin taken from a 2 MiB leaf keeps the order of the
//! block, so a partial unlock of the block leaves the allocation intact and the
//! last page of the pin returns the whole block at that order. A read only file
//! page is backed by the reserved initramfs, so its pin is marked as not owned
//! and is never given back.

use crate::paging::PAGE_SIZE;

/// One pinned user range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pin {
    /// First virtual address of the range, always page aligned.
    pub base: u64,
    /// Length in bytes, always a multiple of the page size.
    pub length: u64,
    /// Physical base of the allocation behind the range.
    ///
    /// For an order 0 pin this is the first of the contiguous frames behind the
    /// range. For a pin taken from a large page it is the base of the 2 MiB block, even when the pin covers
    /// only a page of it.
    pub physical: u64,
    /// Buddy order the allocation was taken at.
    pub order: u8,
    /// `true` when the pin owns the physical memory and must return it.
    ///
    /// A 4 KiB page of a file mapping borrows the reserved initramfs, so it is
    /// not owned. An anonymous frame and a copied large file block are owned.
    pub owned: bool,
    /// Rollback token of the `mlock` call that inserted the pin, or zero when
    /// the call completed. It makes a failed lock remove only its own pins.
    pub generation: u32,
}

impl Pin {
    /// One past the last virtual address of the range.
    pub const fn end(&self) -> u64 {
        self.base.saturating_add(self.length)
    }

    /// `true` when `address` falls inside the range.
    pub fn contains(&self, address: u64) -> bool {
        address >= self.base && address < self.end()
    }

    /// Size in bytes of the physical allocation behind the pin.
    pub const fn allocation_size(&self) -> u64 {
        if self.order == 0 {
            self.length
        } else {
            PAGE_SIZE << self.order
        }
    }

    /// The part `[base, end)` of the pin. An order 0 pin names the frame of its
    /// first page, so the frame moves with the base; a block keeps its head.
    fn part(self, base: u64, end: u64) -> Self {
        let skipped = if self.order == 0 { base - self.base } else { 0 };
        Self {
            base,
            length: end - base,
            physical: self.physical + skipped,
            ..self
        }
    }

    /// `true` when the physical allocation of the pin overlaps `[base, base + size)`.
    pub const fn overlaps_physical(&self, base: u64, size: u64) -> bool {
        self.physical < base.saturating_add(size)
            && base < self.physical.saturating_add(self.allocation_size())
    }

    /// Number of pages the range covers.
    pub const fn pages(&self) -> u64 {
        self.length / PAGE_SIZE
    }
}

/// Why the table refused an edit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinError {
    /// The table has no free slot for a new record or a split.
    Full,
    /// The range is empty or wraps around the address space.
    InvalidRange,
}

/// Fixed-size table of pinned ranges.
///
/// The table keeps its records in insertion order and a lookup scans the slots.
/// The number of pins is bounded by [`PinTable`]'s capacity, which turns an
/// exhausted pin budget into a recoverable error instead of an allocation on
/// the `mlock` path.
pub struct PinTable<const CAPACITY: usize> {
    slots: [Option<Pin>; CAPACITY],
    next_generation: u32,
    /// One past the last slot in use. A scan stops there: `fork` and every
    /// unmap ask about each page, and most programs pin little or nothing.
    end: usize,
}

impl<const CAPACITY: usize> Default for PinTable<CAPACITY> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAPACITY: usize> PinTable<CAPACITY> {
    /// An empty table.
    pub const fn new() -> Self {
        Self {
            slots: [None; CAPACITY],
            next_generation: 0,
            end: 0,
        }
    }

    /// The slots up to the last one in use.
    fn used(&self) -> &[Option<Pin>] {
        &self.slots[..self.end]
    }

    /// Give up the empty slots at the end after a removal.
    fn trim(&mut self) {
        while self.end > 0 && self.slots[self.end - 1].is_none() {
            self.end -= 1;
        }
    }

    /// Number of slots in the table.
    pub const fn capacity(&self) -> usize {
        CAPACITY
    }

    /// Number of slots in use.
    pub fn count(&self) -> usize {
        self.used().iter().flatten().count()
    }

    /// Pin that contains `address`, if any.
    pub fn find(&self, address: u64) -> Option<Pin> {
        self.used()
            .iter()
            .flatten()
            .copied()
            .find(|pin| pin.contains(address))
    }

    /// `true` when one pin covers the whole `[base, base + length)` range.
    pub fn covers(&self, base: u64, length: u64) -> bool {
        let Some(end) = base.checked_add(length) else {
            return false;
        };
        self.used()
            .iter()
            .flatten()
            .any(|pin| pin.base <= base && end <= pin.end())
    }

    /// `true` when any pin overlaps `[base, base + length)`.
    pub fn overlaps(&self, base: u64, length: u64) -> bool {
        let end = base.saturating_add(length);
        self.used()
            .iter()
            .flatten()
            .any(|pin| pin.base < end && base < pin.end())
    }

    /// `true` when any pin holds a frame overlapping `[physical, physical + size)`.
    pub fn holds_physical(&self, physical: u64, size: u64) -> bool {
        self.used()
            .iter()
            .flatten()
            .any(|pin| pin.overlaps_physical(physical, size))
    }

    /// Add a pin.
    pub fn insert(&mut self, pin: Pin) -> Result<(), PinError> {
        if pin.length == 0 || pin.base.checked_add(pin.length).is_none() {
            return Err(PinError::InvalidRange);
        }
        let Some(index) = self.slots.iter().position(|slot| slot.is_none()) else {
            return Err(PinError::Full);
        };
        self.slots[index] = Some(pin);
        self.end = self.end.max(index + 1);
        Ok(())
    }

    /// Remove and return the first part of a pin that falls inside `[base, end)`.
    ///
    /// A pin that only partly overlaps is trimmed, and a pin that covers the
    /// range on both sides is split, so the caller can walk a partial unlock
    /// one record at a time. The returned record keeps the physical allocation
    /// and the order of the pin it came from, which is what the caller needs to
    /// decide whether the whole allocation is now free.
    pub fn claim(&mut self, base: u64, end: u64) -> Result<Option<Pin>, PinError> {
        if base >= end {
            return Ok(None);
        }
        let Some(index) = self
            .slots
            .iter()
            .position(|slot| slot.is_some_and(|pin| pin.base < end && base < pin.end()))
        else {
            return Ok(None);
        };
        let Some(pin) = self.slots[index] else {
            return Ok(None);
        };
        let pin_end = pin.end();

        if base <= pin.base && pin_end <= end {
            self.slots[index] = None;
            self.trim();
            return Ok(Some(pin));
        }
        if pin.base < base && end < pin_end {
            let Some(free) = self.slots.iter().position(|slot| slot.is_none()) else {
                return Err(PinError::Full);
            };
            self.slots[index] = Some(pin.part(pin.base, base));
            self.slots[free] = Some(pin.part(end, pin_end));
            self.end = self.end.max(free + 1);
            return Ok(Some(pin.part(base, end)));
        }
        if pin.base < base {
            self.slots[index] = Some(pin.part(pin.base, base));
            return Ok(Some(pin.part(base, pin_end)));
        }
        self.slots[index] = Some(pin.part(end, pin_end));
        Ok(Some(pin.part(pin.base, end)))
    }

    /// Follow the split of the `order` block at `physical`, mapped at `base`,
    /// into single frames: every pin of the block now holds only the frames
    /// behind its own pages.
    pub fn split_block(&mut self, base: u64, physical: u64, order: u8) {
        for pin in self.slots.iter_mut().flatten() {
            if pin.order == order && pin.physical == physical {
                pin.physical = physical + (pin.base - base);
                pin.order = 0;
            }
        }
    }

    /// Start a pin transaction and return its token.
    ///
    /// Zero is never a token, so a committed pin cannot match a later call.
    pub fn begin(&mut self) -> u32 {
        self.next_generation = self.next_generation.wrapping_add(1);
        if self.next_generation == 0 {
            self.next_generation = 1;
        }
        self.next_generation
    }

    /// Mark every pin of a completed transaction as permanent.
    pub fn commit(&mut self, generation: u32) {
        for slot in &mut self.slots {
            if let Some(pin) = *slot {
                if pin.generation == generation {
                    *slot = Some(Pin {
                        generation: 0,
                        ..pin
                    });
                }
            }
        }
    }

    /// Remove every pin of a failed transaction.
    pub fn discard(&mut self, generation: u32) {
        for slot in &mut self.slots {
            if slot.is_some_and(|pin| pin.generation == generation) {
                *slot = None;
            }
        }
        self.trim();
    }

    /// Number of pages every pin covers together.
    pub fn locked_pages(&self) -> u64 {
        self.used().iter().flatten().map(|pin| pin.pages()).sum()
    }

    /// Number of bytes every pin covers together.
    pub fn locked_bytes(&self) -> u64 {
        self.used().iter().flatten().map(|pin| pin.length).sum()
    }

    /// Drop every pin.
    pub fn clear(&mut self) {
        self.slots = [None; CAPACITY];
        self.end = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::{Pin, PinError, PinTable};
    use crate::paging::{LARGE_PAGE_SIZE, PAGE_SIZE};

    /// One 4 KiB anonymous page.
    fn page(base: u64, physical: u64) -> Pin {
        Pin {
            base,
            length: PAGE_SIZE,
            physical,
            order: 0,
            owned: true,
            generation: 0,
        }
    }

    /// One 2 MiB anonymous block.
    fn block(base: u64, physical: u64) -> Pin {
        Pin {
            base,
            length: LARGE_PAGE_SIZE,
            physical,
            order: crate::LARGE_PAGE_ORDER,
            owned: true,
            generation: 0,
        }
    }

    /// A run of read only file pages: one record, borrowed from the archive.
    fn file_run(base: u64, physical: u64, pages: u64) -> Pin {
        Pin {
            base,
            length: pages * PAGE_SIZE,
            physical,
            order: 0,
            owned: false,
            generation: 0,
        }
    }

    /// Scans stop at the last slot in use, so removals must not hide a pin
    /// that sits after a freed one.
    #[test]
    fn a_pin_past_a_freed_slot_is_still_found() {
        let mut table = PinTable::<4>::new();
        let first = table.begin();
        table
            .insert(Pin {
                generation: first,
                ..page(0x1000, 0x10_0000)
            })
            .expect("pin fits");
        table.insert(page(0x2000, 0x20_0000)).expect("pin fits");
        table.discard(first);
        assert_eq!(table.count(), 1);
        assert!(table.holds_physical(0x20_0000, PAGE_SIZE));
        table.claim(0x2000, 0x3000).expect("claim");
        assert!(!table.holds_physical(0x20_0000, PAGE_SIZE));
        table.insert(page(0x3000, 0x30_0000)).expect("pin fits");
        assert!(table.covers(0x3000, PAGE_SIZE));
    }

    #[test]
    fn a_file_run_is_one_record_for_every_page() {
        let mut table = PinTable::<4>::new();
        table
            .insert(file_run(0x4000_0000, 0x1000_0000, 65_536))
            .expect("one record covers the weights");
        assert_eq!(table.count(), 1);
        assert_eq!(table.locked_pages(), 65_536);
        assert!(table.covers(0x4000_0000, 65_536 * PAGE_SIZE));
    }

    #[test]
    fn a_partial_unlock_trims_a_file_run_and_it_stays_borrowed() {
        let mut table = PinTable::<4>::new();
        let base = 0x4000_0000;
        table
            .insert(file_run(base, 0x1000_0000, 100))
            .expect("pin fits");
        // Unlock pages 10 to 19: the run splits in two and both halves stay
        // pinned, borrowed, with no frame to give back.
        let released = table
            .claim(base + 10 * PAGE_SIZE, base + 20 * PAGE_SIZE)
            .expect("a free slot exists")
            .expect("the range is pinned");
        assert_eq!(released.pages(), 10);
        assert!(!released.owned);
        assert_eq!(table.count(), 2);
        assert_eq!(table.locked_pages(), 90);
        assert!(table.covers(base, 10 * PAGE_SIZE));
        assert!(table.covers(base + 20 * PAGE_SIZE, 80 * PAGE_SIZE));
        assert!(!table.overlaps(base + 10 * PAGE_SIZE, 10 * PAGE_SIZE));
    }

    #[test]
    fn a_file_run_never_claims_to_hold_an_anonymous_frame() {
        let mut table = PinTable::<4>::new();
        table
            .insert(file_run(0x4000_0000, 0x1000_0000, 100))
            .expect("pin fits");
        // An anonymous frame elsewhere in memory is not held by the run.
        assert!(!table.holds_physical(0x2000_0000, PAGE_SIZE));
    }

    #[test]
    fn finds_a_pin_inside_a_range() {
        let mut table = PinTable::<4>::new();
        table.insert(page(0x1000, 0x20_0000)).expect("pin fits");
        assert_eq!(table.find(0x1000).map(|pin| pin.physical), Some(0x20_0000));
        assert_eq!(table.find(0x1fff).map(|pin| pin.base), Some(0x1000));
        assert_eq!(table.find(0x2000), None);
    }

    #[test]
    fn covers_requires_the_whole_range() {
        let mut table = PinTable::<4>::new();
        table.insert(block(0x20_0000, 0x40_0000)).expect("pin fits");
        assert!(table.covers(0x20_0000, LARGE_PAGE_SIZE));
        assert!(table.covers(0x20_0000, PAGE_SIZE));
        assert!(!table.covers(0x21_0000, LARGE_PAGE_SIZE));
        assert!(!table.covers(0x1f_f000, PAGE_SIZE));
    }

    #[test]
    fn overlaps_reports_a_partial_cover() {
        let mut table = PinTable::<4>::new();
        table.insert(block(0x20_0000, 0x40_0000)).expect("pin fits");
        assert!(table.overlaps(0x20_0000, LARGE_PAGE_SIZE));
        assert!(table.overlaps(0x1f_f000, 2 * PAGE_SIZE));
        assert!(table.overlaps(0x3f_f000, 2 * PAGE_SIZE));
        assert!(!table.overlaps(0x1f_f000, PAGE_SIZE));
        assert!(!table.overlaps(0x40_0000, PAGE_SIZE));
    }

    #[test]
    fn reports_pages_and_bytes() {
        let mut table = PinTable::<4>::new();
        table.insert(page(0x1000, 0x20_0000)).expect("pin fits");
        table.insert(block(0x20_0000, 0x40_0000)).expect("pin fits");
        assert_eq!(table.locked_pages(), 1 + LARGE_PAGE_SIZE / PAGE_SIZE);
        assert_eq!(table.locked_bytes(), PAGE_SIZE + LARGE_PAGE_SIZE);
    }

    #[test]
    fn claim_removes_a_covered_pin() {
        let mut table = PinTable::<4>::new();
        table.insert(page(0x1000, 0x20_0000)).expect("pin fits");
        let removed = table.claim(0x1000, 0x2000).expect("range fits");
        assert_eq!(removed, Some(page(0x1000, 0x20_0000)));
        assert_eq!(table.count(), 0);
        assert_eq!(table.claim(0x1000, 0x2000).expect("range fits"), None);
    }

    #[test]
    fn claim_trims_a_pin_at_one_end() {
        let mut table = PinTable::<4>::new();
        table.insert(block(0x20_0000, 0x40_0000)).expect("pin fits");
        let removed = table
            .claim(0x20_0000, 0x20_0000 + PAGE_SIZE)
            .expect("range fits");
        assert_eq!(removed.map(|pin| pin.length), Some(PAGE_SIZE));
        assert_eq!(table.count(), 1);
        assert_eq!(
            table.find(0x20_0000 + PAGE_SIZE).map(|pin| pin.length),
            Some(LARGE_PAGE_SIZE - PAGE_SIZE)
        );
        assert_eq!(table.find(0x20_0000), None);
    }

    #[test]
    fn claim_splits_a_pin_in_the_middle() {
        let mut table = PinTable::<4>::new();
        table.insert(block(0x20_0000, 0x40_0000)).expect("pin fits");
        let removed = table
            .claim(0x20_0000 + PAGE_SIZE, 0x20_0000 + 2 * PAGE_SIZE)
            .expect("range fits");
        assert_eq!(removed.map(|pin| pin.length), Some(PAGE_SIZE));
        assert_eq!(table.count(), 2);
        assert_eq!(table.find(0x20_0000).map(|pin| pin.length), Some(PAGE_SIZE));
        assert_eq!(
            table
                .find(0x20_0000 + 2 * PAGE_SIZE)
                .map(|pin| pin.physical),
            Some(0x40_0000)
        );
    }

    #[test]
    fn a_hole_split_without_a_free_slot_reports_full() {
        let mut table = PinTable::<1>::new();
        table.insert(block(0x20_0000, 0x40_0000)).expect("pin fits");
        assert_eq!(
            table.claim(0x20_0000 + PAGE_SIZE, 0x20_0000 + 2 * PAGE_SIZE),
            Err(PinError::Full)
        );
        assert_eq!(table.count(), 1);
    }

    #[test]
    fn holds_physical_matches_the_allocation_of_a_large_pin() {
        let mut table = PinTable::<4>::new();
        table
            .insert(Pin {
                length: PAGE_SIZE,
                ..block(0x20_0000, 0x40_0000)
            })
            .expect("pin fits");
        assert!(table.holds_physical(0x40_0000, LARGE_PAGE_SIZE));
        assert!(table.holds_physical(0x41_0000, PAGE_SIZE));
        assert!(!table.holds_physical(0x60_0000, PAGE_SIZE));
        assert!(!table.holds_physical(0x40_0000, 0));
    }

    #[test]
    fn a_split_block_leaves_each_pin_with_its_own_frames() {
        let mut table = PinTable::<4>::new();
        table
            .insert(Pin {
                base: 0x20_0000 + 3 * PAGE_SIZE,
                length: 2 * PAGE_SIZE,
                ..block(0x20_0000, 0x40_0000)
            })
            .expect("pin fits");
        table.split_block(0x20_0000, 0x40_0000, crate::LARGE_PAGE_ORDER);
        assert!(!table.holds_physical(0x40_0000, 3 * PAGE_SIZE));
        assert!(table.holds_physical(0x40_0000 + 4 * PAGE_SIZE, PAGE_SIZE));
        assert!(!table.holds_physical(0x40_0000 + 5 * PAGE_SIZE, PAGE_SIZE));
        assert_eq!(table.locked_pages(), 2);

        let second = table
            .claim(0x20_0000 + 4 * PAGE_SIZE, 0x20_0000 + 5 * PAGE_SIZE)
            .expect("range fits")
            .expect("the page is pinned");
        assert_eq!(second.order, 0);
        assert_eq!(second.physical, 0x40_0000 + 4 * PAGE_SIZE);
    }

    #[test]
    fn a_failed_transaction_discards_only_its_own_pins() {
        let mut table = PinTable::<4>::new();
        let stable = table.begin();
        table
            .insert(Pin {
                generation: stable,
                ..page(0x1000, 0x20_0000)
            })
            .expect("pin fits");
        table.commit(stable);

        let failed = table.begin();
        table
            .insert(Pin {
                generation: failed,
                ..page(0x2000, 0x30_0000)
            })
            .expect("pin fits");
        table.discard(failed);

        assert_eq!(table.count(), 1);
        assert_eq!(table.find(0x1000).map(|pin| pin.generation), Some(0));
        assert_eq!(table.find(0x2000), None);
    }

    #[test]
    fn commit_clears_the_generation_of_the_kept_pins() {
        let mut table = PinTable::<4>::new();
        let generation = table.begin();
        table
            .insert(Pin {
                generation,
                ..page(0x1000, 0x20_0000)
            })
            .expect("pin fits");
        table.commit(generation);
        assert_eq!(table.find(0x1000).map(|pin| pin.generation), Some(0));
    }

    #[test]
    fn a_full_table_refuses_a_pin() {
        let mut table = PinTable::<1>::new();
        table.insert(page(0x1000, 0x20_0000)).expect("pin fits");
        assert_eq!(table.insert(page(0x2000, 0x30_0000)), Err(PinError::Full));
    }

    #[test]
    fn rejects_an_empty_or_wrapping_range() {
        let mut table = PinTable::<2>::new();
        assert_eq!(
            table.insert(Pin {
                length: 0,
                ..page(0x1000, 0x20_0000)
            }),
            Err(PinError::InvalidRange)
        );
        assert_eq!(
            table.insert(Pin {
                base: u64::MAX - PAGE_SIZE + 1,
                ..page(0x1000, 0x20_0000)
            }),
            Err(PinError::InvalidRange)
        );
    }
}
