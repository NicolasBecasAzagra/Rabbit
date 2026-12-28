// SPDX-License-Identifier: GPL-2.0-only
//! The record locks of `fcntl`: a process locks a range of a file for reading,
//! which others may share, or for writing, which none may. They are advisory:
//! they stop other locks and nothing else. A process drops every lock it has on
//! a file when it closes any descriptor of it, as POSIX says.

use core::cell::UnsafeCell;

use crate::sync::{IrqLockGuard, IrqSpinLock};

/// Locks held at once, by all the processes.
const CAPACITY: usize = 128;

/// One locked range `[start, end)` of a file.
#[derive(Clone, Copy)]
pub struct Lock {
    pub file: u64,
    pub process: usize,
    pub start: u64,
    pub end: u64,
    pub write: bool,
}

impl Lock {
    fn overlaps(&self, file: u64, start: u64, end: u64) -> bool {
        self.file == file && self.start < end && start < self.end
    }
}

struct Table(UnsafeCell<[Option<Lock>; CAPACITY]>);

// SAFETY: only reached through `table`, which holds `LOCK`.
unsafe impl Sync for Table {}

static TABLE: Table = Table(UnsafeCell::new([None; CAPACITY]));
static LOCK: IrqSpinLock = IrqSpinLock::new("record locks");

struct Held {
    table: &'static mut [Option<Lock>; CAPACITY],
    _guard: IrqLockGuard<'static>,
}

fn table() -> Held {
    let guard = LOCK.lock();
    // SAFETY: the lock is held for as long as the borrow lives.
    let table = unsafe { &mut *TABLE.0.get() };
    Held {
        table,
        _guard: guard,
    }
}

fn conflict_in(table: &[Option<Lock>], wanted: &Lock) -> Option<Lock> {
    table.iter().flatten().copied().find(|held| {
        held.process != wanted.process
            && (held.write || wanted.write)
            && held.overlaps(wanted.file, wanted.start, wanted.end)
    })
}

/// A lock of another process that keeps `wanted` from being taken.
pub fn conflict(wanted: &Lock) -> Option<Lock> {
    conflict_in(table().table, wanted)
}

/// Why [`set`] did not change anything.
pub enum Refused {
    /// Another process holds a lock in the way.
    Conflict,
    /// The table is full.
    NoRoom,
}

/// Give the process of `wanted` the lock it describes over its range, or with
/// `take` false, none there. What it held of that range before is replaced.
pub fn set(wanted: Lock, take: bool) -> Result<(), Refused> {
    let held = table();
    if take && conflict_in(held.table, &wanted).is_some() {
        return Err(Refused::Conflict);
    }
    let own = |lock: &Lock| {
        lock.process == wanted.process && lock.overlaps(wanted.file, wanted.start, wanted.end)
    };
    // Each lock cut leaves at most a piece before the range and one after it:
    // make sure they all have a place before any is touched.
    let free = held.table.iter().filter(|slot| slot.is_none()).count();
    let (mut removed, mut added) = (0, usize::from(take));
    for lock in held.table.iter().flatten().filter(|lock| own(lock)) {
        removed += 1;
        added += usize::from(lock.start < wanted.start) + usize::from(lock.end > wanted.end);
    }
    if added > free + removed {
        return Err(Refused::NoRoom);
    }
    let mut pieces = [None; 3];
    let mut count = 0;
    for slot in held.table.iter_mut() {
        let Some(lock) = *slot else { continue };
        if !own(&lock) {
            continue;
        }
        *slot = None;
        if lock.start < wanted.start {
            pieces[count] = Some(Lock {
                end: wanted.start,
                ..lock
            });
            count += 1;
        }
        if lock.end > wanted.end {
            pieces[count] = Some(Lock {
                start: wanted.end,
                ..lock
            });
            count += 1;
        }
    }
    // The locks of one process never overlap, so only the two at the ends of the
    // range can leave a piece.
    pieces[2] = take.then_some(wanted);
    for piece in pieces.into_iter().flatten() {
        if let Some(slot) = held.table.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some(piece);
        }
    }
    Ok(())
}

/// Drop every lock `process` has on `file`.
pub fn release(file: u64, process: usize) {
    for slot in table().table.iter_mut() {
        if slot.is_some_and(|lock| lock.file == file && lock.process == process) {
            *slot = None;
        }
    }
}
