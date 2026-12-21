// SPDX-License-Identifier: GPL-2.0-only
//! The table of processes.
//!
//! Issue 16, step P0.5 of `docs/PROCESSES.md`. Until now the kernel knew one
//! program: `getpid` said 1 and the state of `exit_group` was one static. A
//! process is a slot of this table with a number, the number of its parent and
//! the state `exit_group` sets, and each thread records the slot it belongs to
//! (inherited from its creator, copied to the processor block by the switch, as
//! the address space is). There is still only the first process, so nothing a
//! program can see has changed.

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Number of processes the table holds, the first one included.
pub const MAX_PROCESSES: usize = 32;

/// Set in the state of a process by its first `exit_group`, with the status of
/// the process in the low byte.
pub const GROUP_EXITING: u64 = 1 << 8;

/// One slot. A pid is the slot index plus one; zero in `parent` means the slot
/// is free or is the first process.
struct Slot {
    /// Pid of the parent, zero for the first process.
    parent: AtomicUsize,
    /// [`GROUP_EXITING`] and the status once the process is exiting, else zero.
    group_exit: AtomicU64,
}

impl Slot {
    const fn new() -> Self {
        Self {
            parent: AtomicUsize::new(0),
            group_exit: AtomicU64::new(0),
        }
    }
}

static TABLE: [Slot; MAX_PROCESSES] = [const { Slot::new() }; MAX_PROCESSES];

/// Slot of the process the running thread belongs to.
pub fn current_slot() -> usize {
    crate::percpu::this().process.load(Ordering::Acquire)
}

/// Process number of the running thread, one based like Linux.
pub fn current_pid() -> usize {
    current_slot() + 1
}

/// Process number of the parent of the running process, zero for the first.
pub fn current_ppid() -> usize {
    TABLE
        .get(current_slot())
        .map_or(0, |slot| slot.parent.load(Ordering::Acquire))
}

/// The first `exit_group` of the running process decides its status.
pub fn request_exit(status: u64) {
    if let Some(slot) = TABLE.get(current_slot()) {
        let _ = slot.group_exit.compare_exchange(
            0,
            GROUP_EXITING | (status & 0xff),
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
}

/// State `exit_group` left in the running process, zero while it runs.
pub fn group_exit() -> u64 {
    TABLE
        .get(current_slot())
        .map_or(0, |slot| slot.group_exit.load(Ordering::Acquire))
}
