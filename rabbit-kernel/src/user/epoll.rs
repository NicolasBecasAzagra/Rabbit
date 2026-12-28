// SPDX-License-Identifier: GPL-2.0-only
//! `epoll`: a set of descriptors to wait on, kept by the kernel. It reports by
//! level, as long as there is something to report, and `EPOLLONESHOT` once.
//! `EPOLLET` is refused: reporting by level in its place would leave a program
//! that registers for writing spinning.
//!
//! An entry names the open file and not only the number, so a child that
//! shares the set by `fork` sees the same files, and an entry goes when its
//! file is closed by everyone.

use core::cell::UnsafeCell;

use crate::sync::{IrqLockGuard, IrqSpinLock};

/// Sets at once, and descriptors in each.
const INSTANCES: usize = 16;
pub const ENTRIES: usize = 64;

/// One watched descriptor.
#[derive(Clone, Copy)]
pub struct Entry {
    pub descriptor: u64,
    /// The open file the number named when it was added.
    pub file: usize,
    pub events: u32,
    pub data: u64,
    /// An `EPOLLONESHOT` entry that has reported.
    pub spent: bool,
}

#[derive(Clone, Copy)]
struct Instance {
    used: bool,
    entries: [Option<Entry>; ENTRIES],
}

const UNUSED: Instance = Instance {
    used: false,
    entries: [None; ENTRIES],
};

struct Table(UnsafeCell<[Instance; INSTANCES]>);

// SAFETY: only reached through `table`, which holds `LOCK`.
unsafe impl Sync for Table {}

static TABLE: Table = Table(UnsafeCell::new([UNUSED; INSTANCES]));
static LOCK: IrqSpinLock = IrqSpinLock::new("epoll");

struct Held {
    instances: &'static mut [Instance; INSTANCES],
    _guard: IrqLockGuard<'static>,
}

fn table() -> Held {
    let guard = LOCK.lock();
    // SAFETY: the lock is held for as long as the borrow lives.
    let instances = unsafe { &mut *TABLE.0.get() };
    Held {
        instances,
        _guard: guard,
    }
}

/// An empty set, or `None` when all are in use.
pub fn create() -> Option<usize> {
    let held = table();
    let index = held.instances.iter().position(|instance| !instance.used)?;
    held.instances[index] = UNUSED;
    held.instances[index].used = true;
    Some(index)
}

/// The last descriptor of a set closed.
pub fn destroy(index: usize) {
    if let Some(instance) = table().instances.get_mut(index) {
        instance.used = false;
    }
}

/// Why a change to a set was not made.
pub enum Refused {
    Exists,
    Missing,
    Full,
}

pub fn add(index: usize, entry: Entry) -> Result<(), Refused> {
    let held = table();
    let entries = &mut held.instances[index].entries;
    if entries
        .iter()
        .flatten()
        .any(|held| held.descriptor == entry.descriptor && held.file == entry.file)
    {
        return Err(Refused::Exists);
    }
    let free = entries.iter_mut().find(|slot| slot.is_none());
    *free.ok_or(Refused::Full)? = Some(entry);
    Ok(())
}

/// Replace the entry of the same number and file, or with `keep` false drop it.
pub fn change(index: usize, entry: Entry, keep: bool) -> Result<(), Refused> {
    let held = table();
    let slot = held.instances[index].entries.iter_mut().find(|slot| {
        slot.is_some_and(|held| held.descriptor == entry.descriptor && held.file == entry.file)
    });
    *slot.ok_or(Refused::Missing)? = keep.then_some(entry);
    Ok(())
}

/// The entry at `position` of a set.
pub fn entry(index: usize, position: usize) -> Option<Entry> {
    table().instances[index].entries[position]
}

/// An `EPOLLONESHOT` entry has reported.
pub fn spend(index: usize, position: usize) {
    if let Some(entry) = &mut table().instances[index].entries[position] {
        entry.spent = true;
    }
}

/// The open file `file` is gone: no set watches it any more.
pub fn forget(file: usize) {
    for instance in table().instances.iter_mut() {
        for slot in &mut instance.entries {
            if slot.is_some_and(|entry| entry.file == file) {
                *slot = None;
            }
        }
    }
}
