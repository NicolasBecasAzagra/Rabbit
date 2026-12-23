// SPDX-License-Identifier: GPL-2.0-only
//! The working directory of each process: an absolute path without `..`, the
//! root for the first one.

use core::cell::UnsafeCell;

use alloc::vec::Vec;

use super::process::{self, MAX_PROCESSES};
use crate::sync::IrqSpinLock;

struct Table(UnsafeCell<[Vec<u8>; MAX_PROCESSES]>);

// SAFETY: only reached through `with`, which holds `LOCK`.
unsafe impl Sync for Table {}

static TABLE: Table = Table(UnsafeCell::new([const { Vec::new() }; MAX_PROCESSES]));
static LOCK: IrqSpinLock = IrqSpinLock::new("working directories");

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

/// A new process starts in the directory of its parent.
pub fn inherit(parent: usize, child: usize) {
    with(|table| table[child] = table[parent].clone());
}
