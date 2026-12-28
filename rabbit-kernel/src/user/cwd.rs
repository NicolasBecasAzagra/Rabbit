// SPDX-License-Identifier: GPL-2.0-only
//! What each process keeps about the files it names: its working directory, an
//! absolute path without `..` which is the root for the first one, and its
//! `umask`.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU32, Ordering};

use alloc::vec::Vec;

use super::process::{self, MAX_PROCESSES};
use crate::sync::IrqSpinLock;

struct Table(UnsafeCell<[Vec<u8>; MAX_PROCESSES]>);

// SAFETY: only reached through `with`, which holds `LOCK`.
unsafe impl Sync for Table {}

static TABLE: Table = Table(UnsafeCell::new([const { Vec::new() }; MAX_PROCESSES]));
static LOCK: IrqSpinLock = IrqSpinLock::new("working directories");

/// The permissions a new file of each process does not get.
static MASKS: [AtomicU32; MAX_PROCESSES] = [const { AtomicU32::new(0o22) }; MAX_PROCESSES];

/// The `umask` of the running process.
pub fn mask() -> u32 {
    MASKS[process::current_slot()].load(Ordering::Relaxed)
}

/// Set the `umask` of the running process and return the one it had.
pub fn set_mask(mask: u32) -> u32 {
    MASKS[process::current_slot()].swap(mask & 0o777, Ordering::Relaxed)
}

fn with<R>(body: impl FnOnce(&mut [Vec<u8>; MAX_PROCESSES]) -> R) -> R {
    let _guard = LOCK.lock();
    // SAFETY: the lock is held for as long as the borrow lives.
    body(unsafe { &mut *TABLE.0.get() })
}

/// The directory of the running process, as a key: no leading slash, empty for
/// the root.
pub fn get() -> Vec<u8> {
    with(|table| table[process::current_slot()].clone())
}

/// Move the running process to the directory `key`.
pub fn set(key: Vec<u8>) {
    with(|table| table[process::current_slot()] = key);
}

/// A new process starts in the directory of its parent, with its `umask`.
pub fn inherit(parent: usize, child: usize) {
    MASKS[child].store(MASKS[parent].load(Ordering::Relaxed), Ordering::Relaxed);
    with(|table| table[child] = table[parent].clone());
}
