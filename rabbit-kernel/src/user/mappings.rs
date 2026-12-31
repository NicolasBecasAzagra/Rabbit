// SPDX-License-Identifier: GPL-2.0-only
//! The static table of user mappings and the lock that guards it.
//!
//! The record, the lookup and the range edits live in [`rabbit_mm::mapping`],
//! where host unit tests cover them without hardware. This module adds the
//! storage the kernel needs: one fixed table and an interrupt safe lock shared
//! by the mapping system calls and the page fault handler.
//!
//! The page fault handler runs with interrupts already disabled; taking the
//! lock there only saves and restores the interrupt flag and then spins, which
//! cannot deadlock because no other path takes the lock with interrupts on and
//! then blocks. Every edit is a short, allocation-free walk of the table.
//!
//! The table never travels through the stack: a copy of it is larger than the
//! sixteen kilobyte kernel stack of a thread, and these paths run on that stack
//! when the program enters the kernel from ring 3. Callers therefore look at
//! the records through [`find`] instead of taking a copy, and the edits work in
//! place.

use rabbit_mm::mapping::{Mapping, MappingError, MappingTable};

use super::space;

/// Slots in the table.
///
/// The workload needs one mapping and the runtime a handful of stack mappings,
/// but a program that uses the standard library asks the kernel for one
/// mapping per allocation: the allocator of Rust reserves every block with
/// its own `mmap`, and a hundred small allocations are a hundred mappings. A
/// table of thirty two slots was full before the program had read a file, so
/// the table has room for a thousand. Neighbours that are alike share one.
pub const CAPACITY: usize = 1024;

/// The lowest address at or above `from` where `length` bytes overlap no
/// record; see [`MappingTable::first_fit`].
pub fn first_fit(from: u64, length: u64, align: impl Fn(u64) -> u64) -> u64 {
    with(|table| table.first_fit(from, length, align))
}

/// Run `f` with the mapping table.
fn with<R>(f: impl FnOnce(&mut MappingTable<CAPACITY>) -> R) -> R {
    let _guard = space::current().lock_mappings();
    // SAFETY: every access goes through this function, which holds the lock, so
    // the mutable borrow cannot overlap another one.
    let table = unsafe { &mut *space::current().mappings() };
    f(table)
}

/// Record a new mapping.
pub fn record(mapping: Mapping) -> Result<(), MappingError> {
    with(|table| table.insert(mapping))
}

/// Put `mapping` in the place of whatever its range held. A failure leaves the
/// old records untouched.
pub fn replace(mapping: Mapping) -> Result<(), MappingError> {
    with(|table| table.replace(mapping))
}

/// `false` when [`replace`] would find the table full.
pub fn can_replace(mapping: Mapping) -> bool {
    with(|table| table.can_replace(mapping))
}

/// `false` when [`remove`] would find the table full.
pub fn can_remove(base: u64, length: u64) -> bool {
    with(|table| table.can_remove(base, base.saturating_add(length)))
}

/// Remove every record of `[base, base + length)`.
pub fn remove(base: u64, length: u64) -> Result<(), MappingError> {
    with(|table| table.remove_range(base, base.saturating_add(length)))
}

/// Change the protection of `[base, base + length)`.
pub fn protect(base: u64, length: u64, protection: u64) -> Result<(), MappingError> {
    with(|table| table.protect(base, base.saturating_add(length), protection))
}

/// Set or clear the large page hint of `[base, base + length)`.
pub fn advise(base: u64, length: u64, huge: bool) -> Result<(), MappingError> {
    with(|table| table.advise(base, base.saturating_add(length), huge))
}

/// `true` when part of `[base, base + length)` may not be made writable.
pub fn is_sealed(base: u64, length: u64) -> bool {
    with(|table| table.is_sealed(base, base.saturating_add(length)))
}

/// The shared record with the lowest base at or above `from`.
pub fn next_shared(from: u64) -> Option<Mapping> {
    with(|table| table.next_shared(from))
}

/// Record that contains `address`, if any.
pub fn find(address: u64) -> Option<Mapping> {
    with(|table| table.find(address))
}

/// `true` when any record overlaps `[base, base + length)`.
pub fn overlaps(base: u64, length: u64) -> bool {
    with(|table| table.overlaps(base, length))
}

/// Drop every record.
pub fn clear() {
    with(MappingTable::clear);
}

/// Number of slots in use and in the table.
pub fn usage() -> (usize, usize) {
    with(|table| (table.count(), table.capacity()))
}
