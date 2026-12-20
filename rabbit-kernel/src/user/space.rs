// SPDX-License-Identifier: GPL-2.0-only
//! The state of one user address space, held as a value.
//!
//! Issue 16, step P0.1 of `docs/PROCESSES.md`. Until now the mapping table, the
//! pin table, the program break and the next free mapping address were four
//! separate statics, so the kernel could only have one address space. They are
//! one [`AddressSpace`] now, and [`current`] says which one the running program
//! uses. There is still exactly one, [`INITIAL`], so nothing a program can see
//! has changed: the later steps give each process its own value, its own
//! lock and its own page table root, and switch [`current`] with `CR3`.
//!
//! The locks are not part of the value yet. The mapping table and the pin table
//! keep the locks they had, and the order stays as `vm.rs` documents it.

use core::cell::UnsafeCell;
use core::sync::atomic::AtomicU64;

use rabbit_mm::mapping::MappingTable;
use rabbit_mm::pin::PinTable;

use super::{mappings, pins};

/// First address handed out by `mmap`, 4 GiB.
///
/// It is above the image, the break, the program header page and the stack.
pub const MMAP_BASE: u64 = 0x0000_0001_0000_0000;

/// Everything the kernel keeps for the memory of one user program.
pub struct AddressSpace {
    /// Records of the mappings, guarded by the lock of [`mappings`].
    mappings: UnsafeCell<MappingTable<{ mappings::CAPACITY }>>,
    /// Pins of `mlock`, guarded by the lock of [`pins`].
    pins: UnsafeCell<PinTable<{ pins::CAPACITY }>>,
    /// Next address the bump allocator of anonymous mappings hands out.
    pub next_mapping: AtomicU64,
    /// Current program break, set by the loader before the program starts.
    pub program_break: AtomicU64,
}

// SAFETY: the two tables are only reached through [`mappings`] and [`pins`],
// which hold their locks for the whole access; the other fields are atomic.
unsafe impl Sync for AddressSpace {}

impl AddressSpace {
    const fn new() -> Self {
        Self {
            mappings: UnsafeCell::new(MappingTable::new()),
            pins: UnsafeCell::new(PinTable::new()),
            next_mapping: AtomicU64::new(MMAP_BASE),
            program_break: AtomicU64::new(0),
        }
    }

    /// The mapping table. The caller holds the lock of [`mappings`].
    pub(super) fn mappings(&self) -> *mut MappingTable<{ mappings::CAPACITY }> {
        self.mappings.get()
    }

    /// The pin table. The caller holds the lock of [`pins`].
    pub(super) fn pins(&self) -> *mut PinTable<{ pins::CAPACITY }> {
        self.pins.get()
    }
}

/// The only address space there is for now.
static INITIAL: AddressSpace = AddressSpace::new();

/// The address space of the program that is running.
pub fn current() -> &'static AddressSpace {
    &INITIAL
}
