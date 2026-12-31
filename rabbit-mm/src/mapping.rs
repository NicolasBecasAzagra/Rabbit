// SPDX-License-Identifier: GPL-2.0-only
//! User mapping records and the fixed-size table that holds them.
//!
//! The kernel runs the kernel half and the user half from one set of page
//! tables, so a page fault has to be classified against the ranges the program
//! asked for. This module keeps that classification pure: the record shape, the
//! lookup and the range edits never allocate and never touch hardware, so the
//! host unit tests cover the logic the kernel runs on the fault path.
//!
//! The kernel owns one [`MappingTable`] behind its own lock. The table is a
//! fixed array of records, which keeps the kernel state static and makes a full
//! table a recoverable error instead of an allocation. The records are sorted by
//! address, and two that touch and are alike are always one.

/// One past the last address of the user half.
///
/// It matches `USER_SPACE_END` in `rabbit-elf`, repeated here so this module
/// stays independent of the ELF loader and the address-space constant.
pub const USER_HALF_END: u64 = 0x0000_7fff_ffff_f000;

/// `PROT_READ`: the mapping can be read.
pub const PROT_READ: u64 = 1 << 0;

/// Protection bit that allows a write. It matches the Linux `PROT_WRITE`.
pub const PROT_WRITE: u64 = 1 << 1;

/// `PROT_EXEC`: the pages may be executed.
pub const PROT_EXEC: u64 = 1 << 2;

/// What backs a user mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MappingKind {
    /// Private anonymous memory, faulted in one page at a time.
    Anonymous,
    /// Read only memory backed by a file of the initramfs.
    ///
    /// `physical` is the physical address of the first byte of the file data
    /// and `offset` is the file offset the mapping starts at. Both are needed
    /// because the archive lives in reserved physical memory and a 4 KiB fault
    /// maps the page that already holds the bytes. A 2 MiB fault maps the
    /// archive too where it holds the range on a large page boundary, and
    /// otherwise copies the range into an aligned block.
    File { physical: u64, offset: u64 },
}

/// One reserved range of the user half.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapping {
    /// First address of the range.
    pub base: u64,
    /// Length in bytes, always a multiple of the page size.
    pub length: u64,
    /// Protection bits, the Linux `PROT_*` value the program asked for.
    pub protection: u64,
    /// What backs the range.
    pub kind: MappingKind,
    /// `true` when the range asked for 2 MiB pages with `madvise`.
    ///
    /// It is a hint: the fault handler still falls back to a 4 KiB page when
    /// the address is not aligned or when the block cannot be allocated. For a
    /// file mapping the large page is the archive itself where it is aligned to
    /// 2 MiB, and a block that holds a copy of the file data otherwise.
    pub huge: bool,
    /// `true` when the program asked for no large pages with `madvise`:
    /// without that advice an anonymous range gets them where it can.
    pub small: bool,
    /// `true` when the anonymous memory holds the private copy of a file, so it
    /// cannot be thrown away and faulted in as zeros.
    pub copied: bool,
    /// `true` for `MAP_SHARED` anonymous memory: a child made by `fork` sees
    /// the writes of its parent, and the other way round.
    pub shared: bool,
    /// `true` when `mprotect` may not make it writable: a shared mapping of a
    /// file that was not opened for writing.
    pub sealed: bool,
}

impl Mapping {
    /// Build an anonymous mapping record.
    pub const fn anonymous(base: u64, length: u64, protection: u64) -> Self {
        Self {
            base,
            length,
            protection,
            kind: MappingKind::Anonymous,
            huge: false,
            small: false,
            copied: false,
            shared: false,
            sealed: false,
        }
    }

    /// Build a read only file mapping record.
    pub const fn file(base: u64, length: u64, protection: u64, physical: u64, offset: u64) -> Self {
        Self {
            base,
            length,
            protection,
            kind: MappingKind::File { physical, offset },
            huge: false,
            small: false,
            copied: false,
            shared: false,
            sealed: false,
        }
    }

    /// One past the last address of the range.
    pub const fn end(&self) -> u64 {
        self.base.saturating_add(self.length)
    }

    /// `true` when `address` falls inside the range.
    pub fn contains(&self, address: u64) -> bool {
        address >= self.base && address < self.end()
    }

    /// `true` when a write to the range is allowed.
    pub const fn is_writable(&self) -> bool {
        self.protection & PROT_WRITE != 0
    }

    /// `true` when the range is backed by a file.
    pub const fn is_file(&self) -> bool {
        matches!(self.kind, MappingKind::File { .. })
    }

    /// Physical address that backs `address` of a file mapping.
    ///
    /// Returns `None` for an anonymous mapping and for an address outside the
    /// record. The caller checks that the result is page aligned before it
    /// installs it in a page table.
    pub fn file_physical(&self, address: u64) -> Option<u64> {
        let MappingKind::File { physical, offset } = self.kind else {
            return None;
        };
        if !self.contains(address) {
            return None;
        }
        physical
            .checked_add(offset)?
            .checked_add(address.checked_sub(self.base)?)
    }

    /// An unused slot of a table. All zeros, so a table costs no image space.
    const EMPTY: Self = Self::anonymous(0, 0, 0);

    /// The part of the record inside `[from, to)`, if any.
    fn clip(self, from: u64, to: u64) -> Option<Self> {
        let base = self.base.max(from);
        let end = self.end().min(to);
        (base < end).then(|| Self {
            length: end - base,
            ..self.tail(base)
        })
    }

    /// `true` when `next` starts where this record ends and nothing but the
    /// addresses tells the two apart.
    fn continues_into(&self, next: &Self) -> bool {
        let kinds = match (self.kind, next.kind) {
            (MappingKind::Anonymous, MappingKind::Anonymous) => true,
            (
                MappingKind::File { physical, offset },
                MappingKind::File {
                    physical: next_physical,
                    offset: next_offset,
                },
            ) => physical == next_physical && offset.checked_add(self.length) == Some(next_offset),
            _ => false,
        };
        kinds
            && self.end() == next.base
            && Self {
                base: next.base,
                length: next.length,
                kind: next.kind,
                ..*self
            } == *next
    }

    /// The part of the record from `base` on, which must lie inside it. A file
    /// record starts that much further into its file.
    fn tail(mut self, base: u64) -> Self {
        if let MappingKind::File { offset, .. } = &mut self.kind {
            *offset = offset.saturating_add(base - self.base);
        }
        self.length = self.end() - base;
        self.base = base;
        self
    }
}

/// Why the table refused an edit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MappingError {
    /// The table has no free slot for a new record.
    Full,
    /// The range is empty or wraps around the address space.
    InvalidRange,
    /// A write protection was requested for a file backed range.
    ReadOnly,
}

/// What an edit does to the part of a record inside its range.
#[derive(Clone, Copy)]
enum Change {
    /// Drop it.
    Remove,
    /// Give it this protection.
    Protect(u64),
    /// Set or clear its large page hint.
    Advise(bool),
}

impl Change {
    fn apply(self, mapping: Mapping) -> Option<Mapping> {
        match self {
            Self::Remove => None,
            Self::Protect(protection) => Some(Mapping {
                protection,
                ..mapping
            }),
            Self::Advise(huge) => Some(Mapping {
                huge,
                small: !huge,
                ..mapping
            }),
        }
    }
}

/// One edit of the records of `[base, end)`.
#[derive(Clone, Copy)]
struct Edit {
    base: u64,
    end: u64,
    change: Change,
    /// A record that takes the place of what was removed.
    add: Option<Mapping>,
}

impl Edit {
    /// What `record` turns into, in order of address. `add` is taken by the
    /// first record that reaches past the start of the range.
    fn pieces(&self, record: Mapping, add: &mut Option<Mapping>) -> [Option<Mapping>; 4] {
        [
            record.clip(0, self.base),
            (record.end() > self.base).then(|| add.take()).flatten(),
            record
                .clip(self.base, self.end)
                .and_then(|inside| self.change.apply(inside)),
            record.clip(self.end, u64::MAX),
        ]
    }
}

/// Joins the records that arrive in order of address.
#[derive(Default)]
struct Merger {
    held: Option<Mapping>,
}

impl Merger {
    /// Take the next record, and give back the one that can no longer grow.
    fn push(&mut self, next: Mapping) -> Option<Mapping> {
        match &mut self.held {
            Some(held) if held.continues_into(&next) => {
                held.length += next.length;
                None
            }
            held => held.replace(next),
        }
    }
}

/// Records an edit can have made and not yet written over the ones it reads.
const PENDING: usize = 4;

/// Fixed-size table of user mappings.
///
/// The records are the first `length` slots, sorted by address. They never
/// overlap, and no two neighbours are alike: a program that opens a reserved
/// span one page at a time, as an allocator does, costs two records and not one
/// for each page. A lookup is a binary search.
#[derive(Clone, Copy)]
pub struct MappingTable<const CAPACITY: usize> {
    slots: [Mapping; CAPACITY],
    length: usize,
}

impl<const CAPACITY: usize> Default for MappingTable<CAPACITY> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAPACITY: usize> MappingTable<CAPACITY> {
    /// An empty table.
    pub const fn new() -> Self {
        Self {
            slots: [Mapping::EMPTY; CAPACITY],
            length: 0,
        }
    }

    /// Number of slots in the table.
    pub const fn capacity(&self) -> usize {
        CAPACITY
    }

    /// Number of slots in use.
    pub const fn count(&self) -> usize {
        self.length
    }

    /// The records in use, in order of address.
    fn records(&self) -> &[Mapping] {
        &self.slots[..self.length]
    }

    /// Index of the first record that ends after `address`.
    fn ending_after(&self, address: u64) -> usize {
        self.records()
            .partition_point(|mapping| mapping.end() <= address)
    }

    /// The records that overlap `[base, end)`.
    fn within(&self, base: u64, end: u64) -> &[Mapping] {
        let records = &self.records()[self.ending_after(base)..];
        &records[..records.partition_point(|mapping| mapping.base < end)]
    }

    /// Record that contains `address`, if any.
    ///
    /// Addresses in the kernel half never match, even when a corrupt record
    /// would cover them: the fault handler must never install a user frame over
    /// a kernel address.
    pub fn find(&self, address: u64) -> Option<Mapping> {
        if address >= USER_HALF_END {
            return None;
        }
        self.records()
            .get(self.ending_after(address))
            .copied()
            .filter(|mapping| mapping.contains(address))
    }

    /// `true` when any record overlaps `[base, base + length)`.
    pub fn overlaps(&self, base: u64, length: u64) -> bool {
        !self.within(base, base.saturating_add(length)).is_empty()
    }

    /// The lowest address at or above `from` where `length` bytes overlap no
    /// record. `align` moves a candidate up to where the caller can use it.
    pub fn first_fit(&self, from: u64, length: u64, align: impl Fn(u64) -> u64) -> u64 {
        let mut candidate = align(from);
        for mapping in &self.records()[self.ending_after(from)..] {
            if mapping.base >= candidate.saturating_add(length) {
                break;
            }
            if mapping.end() > candidate {
                candidate = align(mapping.end());
            }
        }
        candidate
    }

    /// Add a record over addresses that no record holds. It joins a neighbour
    /// that is alike, and then takes no slot.
    pub fn insert(&mut self, mapping: Mapping) -> Result<(), MappingError> {
        if mapping.length == 0 || self.overlaps(mapping.base, mapping.length) {
            return Err(MappingError::InvalidRange);
        }
        self.replace(mapping)
    }

    /// Put `mapping` in the place of whatever its range held.
    ///
    /// A table without room for the result refuses before it changes anything.
    pub fn replace(&mut self, mapping: Mapping) -> Result<(), MappingError> {
        self.edit(Edit {
            base: mapping.base,
            end: mapping.end(),
            change: Change::Remove,
            add: Some(mapping),
        })
    }

    /// Remove every record of `[base, end)`.
    ///
    /// A record that covers the range on both sides is split in two, and a
    /// record that covers one side is trimmed. A table without a free slot for
    /// the split refuses the edit before it changes anything.
    pub fn remove_range(&mut self, base: u64, end: u64) -> Result<(), MappingError> {
        self.edit(Edit {
            base,
            end,
            change: Change::Remove,
            add: None,
        })
    }

    /// `false` when [`Self::remove_range`] would refuse for lack of a slot. A
    /// caller that gives pages back asks before it touches them.
    pub fn can_remove(&self, base: u64, end: u64) -> bool {
        self.length < CAPACITY
            || !self
                .within(base, end)
                .iter()
                .any(|mapping| mapping.base < base && end < mapping.end())
    }

    /// `false` when [`Self::replace`] would refuse for lack of a slot.
    pub fn can_replace(&self, mapping: Mapping) -> bool {
        let edit = Edit {
            base: mapping.base,
            end: mapping.end(),
            change: Change::Remove,
            add: Some(mapping),
        };
        self.length_after(edit) <= CAPACITY
    }

    /// Set the protection of every record of `[base, end)`.
    ///
    /// Records that straddle a boundary are split there, so the requested range
    /// carries the new protection exactly and its neighbours keep theirs.
    pub fn protect(&mut self, base: u64, end: u64, protection: u64) -> Result<(), MappingError> {
        // A file mapping borrows reserved memory and cannot take a write
        // protection, so refuse the edit before it changes any record.
        if protection & PROT_WRITE != 0 && self.within(base, end).iter().any(Mapping::is_file) {
            return Err(MappingError::ReadOnly);
        }
        self.edit(Edit {
            base,
            end,
            change: Change::Protect(protection),
            add: None,
        })
    }

    /// Set or clear the large page hint of every record of `[base, end)`.
    ///
    /// The range is split at both boundaries, so the hint covers exactly the
    /// records the program advised. The hint does not change the addresses.
    pub fn advise(&mut self, base: u64, end: u64, huge: bool) -> Result<(), MappingError> {
        self.edit(Edit {
            base,
            end,
            change: Change::Advise(huge),
            add: None,
        })
    }

    /// `true` when part of `[base, end)` may not be made writable.
    pub fn is_sealed(&self, base: u64, end: u64) -> bool {
        self.within(base, end).iter().any(|mapping| mapping.sealed)
    }

    /// The shared record with the lowest base at or above `from`.
    pub fn next_shared(&self, from: u64) -> Option<Mapping> {
        self.records()
            .iter()
            .copied()
            .find(|mapping| mapping.shared && mapping.base >= from)
    }

    /// Drop every record.
    pub fn clear(&mut self) {
        self.length = 0;
    }

    /// The records an edit can change: those it overlaps and the one on each
    /// side, which the result may join.
    fn window(&self, edit: Edit) -> (usize, usize) {
        let first = self.ending_after(edit.base);
        let last =
            first + self.records()[first..].partition_point(|mapping| mapping.base < edit.end);
        (first.saturating_sub(1), (last + 1).min(self.length))
    }

    /// Number of records the table would hold after `edit`.
    fn length_after(&self, edit: Edit) -> usize {
        let (low, high) = self.window(edit);
        let mut add = edit.add;
        let mut merger = Merger::default();
        let mut made = 0;
        for &record in &self.slots[low..high] {
            for piece in edit.pieces(record, &mut add).into_iter().flatten() {
                made += usize::from(merger.push(piece).is_some());
            }
        }
        if let Some(piece) = add {
            made += usize::from(merger.push(piece).is_some());
        }
        made += usize::from(merger.held.is_some());
        self.length - (high - low) + made
    }

    /// Apply `edit` in place.
    ///
    /// The records of the window are rewritten as they are read, with the few
    /// that have no room yet held aside, and the records after the window move
    /// once. A copy of the table would be larger than a kernel stack.
    fn edit(&mut self, edit: Edit) -> Result<(), MappingError> {
        if edit.base >= edit.end {
            return Err(MappingError::InvalidRange);
        }
        let length = self.length_after(edit);
        if length > CAPACITY {
            return Err(MappingError::Full);
        }
        let (low, high) = self.window(edit);
        let mut add = edit.add;
        let mut merger = Merger::default();
        let mut pending = [Mapping::EMPTY; PENDING];
        let mut held = 0;
        let mut write = low;
        for read in low..high {
            let record = self.slots[read];
            for piece in edit.pieces(record, &mut add).into_iter().flatten() {
                if let Some(done) = merger.push(piece) {
                    pending[held] = done;
                    held += 1;
                }
            }
            while held > 0 && write <= read {
                self.slots[write] = pending[0];
                pending.copy_within(1..held, 0);
                held -= 1;
                write += 1;
            }
        }
        let last = add.and_then(|piece| merger.push(piece));
        for done in [last, merger.held].into_iter().flatten() {
            pending[held] = done;
            held += 1;
        }
        self.slots.copy_within(high..self.length, write + held);
        self.slots[write..write + held].copy_from_slice(&pending[..held]);
        self.length = length;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Mapping, MappingError, MappingTable, PROT_WRITE, USER_HALF_END};

    /// One page.
    const PAGE: u64 = 0x1000;

    fn table() -> MappingTable<8> {
        let mut table = MappingTable::new();
        table
            .insert(Mapping::anonymous(0x1000, 2 * PAGE, 0x3))
            .expect("first mapping fits");
        table
            .insert(Mapping::anonymous(0x5000, PAGE, 0x1))
            .expect("second mapping fits");
        table
    }

    #[test]
    fn shared_records_are_found_in_order_and_take_small_pages() {
        let mut table = MappingTable::<8>::new();
        table
            .insert(Mapping::anonymous(0x20000, 0x2000, 3))
            .unwrap();
        table
            .insert(Mapping::anonymous(0x10000, 0x3000, 3))
            .unwrap();
        assert_eq!(table.next_shared(0), None);
        let shared = |base, length, sealed| Mapping {
            shared: true,
            small: true,
            sealed,
            ..Mapping::anonymous(base, length, 3)
        };
        table.replace(shared(0x20000, 0x1000, true)).unwrap();
        table.replace(shared(0x21000, 0x1000, false)).unwrap();
        table.replace(shared(0x11000, 0x1000, false)).unwrap();
        let first = table.next_shared(0).unwrap();
        assert_eq!((first.base, first.length), (0x11000, 0x1000));
        assert!(first.small);
        assert_eq!(table.next_shared(first.end()).unwrap().base, 0x20000);
        assert_eq!(table.next_shared(0x22000), None);
        assert!(!table.find(0x10000).unwrap().shared);

        assert!(table.is_sealed(0x1f000, 0x20001));
        assert!(!table.is_sealed(0x21000, 0x22000));
    }

    #[test]
    fn finds_an_address_inside_a_mapping() {
        let table = table();
        assert_eq!(
            table.find(0x1000).map(|mapping| mapping.length),
            Some(2 * PAGE)
        );
        assert_eq!(table.find(0x2fff).map(|mapping| mapping.base), Some(0x1000));
    }

    #[test]
    fn rejects_an_address_outside_every_mapping() {
        let table = table();
        assert_eq!(table.find(0x9000), None);
    }

    #[test]
    fn rejects_an_address_in_the_gap_between_two_mappings() {
        let table = table();
        assert_eq!(table.find(0x3000), None);
        assert_eq!(table.find(0x4fff), None);
    }

    #[test]
    fn rejects_an_address_in_the_kernel_half() {
        let mut table = MappingTable::<4>::new();
        // A corrupt record that covers the kernel half must not make the
        // lookup succeed.
        table
            .insert(Mapping::anonymous(USER_HALF_END, PAGE, 0x3))
            .expect("record fits");
        assert_eq!(table.find(USER_HALF_END + 0x10), None);
        assert_eq!(table.find(0xffff_8880_0000_0000), None);
    }

    #[test]
    fn remove_clears_a_covered_mapping() {
        let mut table = table();
        table.remove_range(0x1000, 0x3000).expect("range fits");
        assert_eq!(table.count(), 1);
        assert_eq!(table.find(0x1000), None);
        assert_eq!(table.find(0x5000).map(|mapping| mapping.length), Some(PAGE));
    }

    #[test]
    fn remove_splits_a_mapping_in_the_middle() {
        let mut table = MappingTable::<8>::new();
        table
            .insert(Mapping::anonymous(0x1000, 4 * PAGE, 0x3))
            .expect("record fits");
        table.remove_range(0x2000, 0x3000).expect("range fits");
        assert_eq!(table.count(), 2);
        assert_eq!(table.find(0x1000).map(|mapping| mapping.length), Some(PAGE));
        assert_eq!(
            table.find(0x3000).map(|mapping| mapping.length),
            Some(2 * PAGE)
        );
        assert_eq!(table.find(0x2000), None);
    }

    #[test]
    fn remove_trims_a_mapping_at_one_end() {
        let mut table = table();
        table.remove_range(0x1000, 0x1800).expect("range fits");
        assert_eq!(table.find(0x1000), None);
        assert_eq!(
            table.find(0x1800).map(|mapping| mapping.length),
            Some(PAGE + 0x800)
        );
    }

    #[test]
    fn a_full_table_refuses_a_new_mapping() {
        let mut table = MappingTable::<1>::new();
        table
            .insert(Mapping::anonymous(0x1000, PAGE, 0x3))
            .expect("the only slot fits");
        assert_eq!(
            table.insert(Mapping::anonymous(0x2000, PAGE, 0x1)),
            Err(MappingError::Full)
        );
    }

    #[test]
    fn protect_splits_at_both_boundaries() {
        let mut table = MappingTable::<8>::new();
        table
            .insert(Mapping::anonymous(0x1000, 4 * PAGE, 0x3))
            .expect("record fits");
        table.protect(2 * PAGE, 4 * PAGE, 0x1).expect("range fits");
        assert_eq!(table.count(), 3);
        assert_eq!(
            table.find(0x1000).map(|mapping| mapping.protection),
            Some(0x3)
        );
        assert_eq!(
            table.find(0x2000).map(|mapping| mapping.protection),
            Some(0x1)
        );
        assert_eq!(
            table.find(0x3000).map(|mapping| mapping.protection),
            Some(0x1)
        );
        assert_eq!(
            table.find(0x4000).map(|mapping| mapping.protection),
            Some(0x3)
        );
        assert_eq!(table.find(0x1000).map(|mapping| mapping.length), Some(PAGE));
        assert_eq!(
            table.find(0x2000).map(|mapping| mapping.length),
            Some(2 * PAGE)
        );
        assert_eq!(table.find(0x4000).map(|mapping| mapping.length), Some(PAGE));
    }

    #[test]
    fn a_file_mapping_resolves_the_physical_address_of_each_page() {
        let mapping = Mapping::file(0x4000, 2 * PAGE, 0x1, 0x20_0000, 0x3000);
        assert!(mapping.is_file());
        assert!(!mapping.is_writable());
        assert_eq!(mapping.file_physical(0x4000), Some(0x20_3000));
        assert_eq!(mapping.file_physical(0x5000), Some(0x20_4000));
        assert_eq!(mapping.file_physical(0x6000), None);
        assert_eq!(
            Mapping::anonymous(0x4000, PAGE, 0x1).file_physical(0x4000),
            None
        );
    }

    #[test]
    fn advise_marks_the_range_and_survives_a_split() {
        let mut table = MappingTable::<8>::new();
        table
            .insert(Mapping::anonymous(0x1000, 4 * PAGE, 0x3))
            .expect("record fits");
        table.advise(0x2000, 0x4000, true).expect("range fits");
        assert_eq!(table.find(0x1000).map(|mapping| mapping.huge), Some(false));
        assert_eq!(table.find(0x2000).map(|mapping| mapping.huge), Some(true));
        assert_eq!(table.find(0x3000).map(|mapping| mapping.huge), Some(true));
        assert_eq!(table.find(0x4000).map(|mapping| mapping.huge), Some(false));

        table.advise(0x3000, 0x4000, false).expect("range fits");
        assert_eq!(table.find(0x2000).map(|mapping| mapping.huge), Some(true));
        assert_eq!(table.find(0x3000).map(|mapping| mapping.huge), Some(false));
    }

    #[test]
    fn protect_refuses_to_make_a_file_mapping_writable() {
        let mut table = MappingTable::<4>::new();
        table
            .insert(Mapping::file(0x1000, PAGE, 0x1, 0x20_0000, 0))
            .expect("record fits");
        assert_eq!(
            table.protect(0x1000, 0x2000, PROT_WRITE),
            Err(MappingError::ReadOnly)
        );
        assert_eq!(
            table.find(0x1000).map(|mapping| mapping.protection),
            Some(0x1)
        );
        table
            .protect(0x1000, 0x2000, 0x1)
            .expect("read stays valid");
    }

    #[test]
    fn a_cut_file_mapping_keeps_the_file_offset_of_each_page() {
        let file = Mapping::file(0x4000, 6 * PAGE, 0x1, 0x20_0000, 0x3000);
        type Cut = fn(&mut MappingTable<8>) -> Result<(), MappingError>;
        let cuts: [(Cut, u64); 4] = [
            (|table| table.remove_range(0x4000, 0x6000), 0x6000),
            (|table| table.remove_range(0x5000, 0x6000), 0x7000),
            (|table| table.protect(0x6000, 0x8000, 0x1), 0x8000),
            (|table| table.advise(0x6000, 0x8000, true), 0x6000),
        ];
        for (cut, address) in cuts {
            let mut table = MappingTable::<8>::new();
            table.insert(file).expect("record fits");
            cut(&mut table).expect("range fits");
            assert_eq!(
                table
                    .find(address)
                    .and_then(|mapping| mapping.file_physical(address)),
                file.file_physical(address),
                "{address:#x}"
            );
        }
    }

    #[test]
    fn overlaps_reports_records_that_touch_the_range() {
        let table = table();
        assert!(table.overlaps(0x2000, PAGE));
        assert!(table.overlaps(0x5000, PAGE));
        assert!(!table.overlaps(0x3000, PAGE));
        assert!(!table.overlaps(0x7000, PAGE));
    }

    #[test]
    fn a_span_opened_page_by_page_stays_two_records() {
        let mut table = MappingTable::<4>::new();
        table
            .insert(Mapping::anonymous(0x10000, 64 * PAGE, 0))
            .expect("record fits");
        for page in 0..64 {
            let base = 0x10000 + page * PAGE;
            table.protect(base, base + PAGE, 0x3).expect("merges");
        }
        assert_eq!(table.count(), 1);
    }

    #[test]
    fn file_records_merge_only_where_the_file_goes_on() {
        let mut table = MappingTable::<8>::new();
        let file = |base, offset| Mapping::file(base, PAGE, 0x1, 0x20_0000, offset);
        table.insert(file(0x2000, PAGE)).unwrap();
        table.insert(file(0x1000, 0)).unwrap();
        assert_eq!(table.count(), 1);
        // The same page of the file again, and memory: neither goes on from it.
        table.insert(file(0x3000, PAGE)).unwrap();
        table.insert(Mapping::anonymous(0x4000, PAGE, 0x1)).unwrap();
        assert_eq!(table.count(), 3);
    }

    #[test]
    fn a_full_table_takes_what_joins_and_refuses_a_split() {
        let mut table = MappingTable::<2>::new();
        table
            .insert(Mapping::anonymous(0x1000, 3 * PAGE, 0x3))
            .unwrap();
        table.insert(Mapping::anonymous(0x8000, PAGE, 0x1)).unwrap();
        assert!(!table.can_remove(0x2000, 0x3000));
        assert_eq!(table.remove_range(0x2000, 0x3000), Err(MappingError::Full));
        assert_eq!(table.protect(0x2000, 0x3000, 0x1), Err(MappingError::Full));
        assert!(!table.can_replace(Mapping::anonymous(0x2000, PAGE, 0x1)));
        assert_eq!(table.count(), 2);
        assert_eq!(
            table.find(0x2000).map(|mapping| mapping.length),
            Some(3 * PAGE)
        );
        // These need no slot.
        assert!(table.can_remove(0x1000, 0x2000));
        table.insert(Mapping::anonymous(0x4000, PAGE, 0x3)).unwrap();
        assert_eq!(
            table.insert(Mapping::anonymous(0x6000, PAGE, 0x3)),
            Err(MappingError::Full)
        );
        assert_eq!(
            table.insert(Mapping::anonymous(0x4000, PAGE, 0x3)),
            Err(MappingError::InvalidRange)
        );
    }

    /// Small pages of the model: a record for each, or none.
    const PAGES: usize = 24;

    /// The records a table has to hold for `model`: a new one wherever a page
    /// does not go on from the one before.
    fn expected(model: &[Option<Mapping>; PAGES]) -> usize {
        let mut count = 0;
        for (index, page) in model.iter().enumerate() {
            let Some(page) = page else { continue };
            let joins = index
                .checked_sub(1)
                .and_then(|before| model[before])
                .is_some_and(|before| before.continues_into(page));
            count += usize::from(!joins);
        }
        count
    }

    #[test]
    fn random_edits_match_a_model_of_pages() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random = |limit: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % limit
        };
        let address = |index: usize| 0x10000 + index as u64 * PAGE;
        let mut refused = 0;
        for _ in 0..400 {
            // A small table, so that it fills.
            let mut table = MappingTable::<6>::new();
            let mut model = [None::<Mapping>; PAGES];
            for _ in 0..200 {
                let first = random(PAGES as u64) as usize;
                let last = first + 1 + random((PAGES - first).min(6) as u64) as usize;
                let (base, end) = (address(first), address(last));
                let protection = random(3);
                let mut next = model;
                let record = match random(3) {
                    0 => Mapping::file(base, end - base, 0x1, 0x20_0000, base - 0x10000),
                    _ => Mapping::anonymous(base, end - base, protection),
                };
                let huge = random(2) == 0;
                let operation = random(4);
                for (index, page) in next.iter_mut().enumerate().take(last).skip(first) {
                    *page = match operation {
                        0 => None,
                        1 => record.clip(address(index), address(index + 1)),
                        2 => page.map(|page| Mapping { protection, ..page }),
                        _ => page.map(|page| Mapping {
                            huge,
                            small: !huge,
                            ..page
                        }),
                    };
                }
                let writes_file = operation == 2
                    && protection & PROT_WRITE != 0
                    && model[first..last].iter().flatten().any(Mapping::is_file);
                let fits = expected(&next) <= table.capacity();
                if operation == 0 {
                    assert_eq!(table.can_remove(base, end), fits);
                } else if operation == 1 {
                    assert_eq!(table.can_replace(record), fits);
                }
                let result = match operation {
                    0 => table.remove_range(base, end),
                    1 => table.replace(record),
                    2 => table.protect(base, end, protection),
                    _ => table.advise(base, end, huge),
                };
                if writes_file {
                    assert_eq!(result, Err(MappingError::ReadOnly));
                } else if fits {
                    assert_eq!(result, Ok(()));
                    model = next;
                } else {
                    assert_eq!(result, Err(MappingError::Full));
                    refused += 1;
                }
                assert_eq!(table.count(), expected(&model));
                for (index, page) in model.iter().enumerate() {
                    let found = table
                        .find(address(index))
                        .and_then(|found| found.clip(address(index), address(index + 1)));
                    assert_eq!(found, *page, "page {index}");
                }
            }
        }
        assert!(refused > 100, "the table rarely filled: {refused}");
    }
}
