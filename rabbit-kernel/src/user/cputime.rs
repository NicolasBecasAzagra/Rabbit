// SPDX-License-Identifier: GPL-2.0-only
//! Where the time of the processors goes.
//!
//! The timer of a processor ticks every millisecond while it has something to
//! run, and each tick is counted for the processor and for the process that was
//! interrupted. A tick that ends a `hlt` found nothing to do, so it counts for
//! neither: the idle time is what is left of the time since boot.

use core::sync::atomic::{AtomicU64, Ordering};

use crate::percpu::{self, MAX_CPUS};

use super::process::{self, MAX_PROCESSES};

/// Milliseconds in one tick of `/proc`, which counts hundredths of a second.
pub const PER_HUNDREDTH: u64 = 10;

/// The one byte of `hlt`.
const HLT: u8 = 0xf4;

/// Ticks in a program and in the kernel.
struct Time {
    user: AtomicU64,
    system: AtomicU64,
}

impl Time {
    const NONE: Self = Self {
        user: AtomicU64::new(0),
        system: AtomicU64::new(0),
    };

    fn add(&self, user: bool) {
        let counter = if user { &self.user } else { &self.system };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    fn read(&self) -> (u64, u64) {
        (
            self.user.load(Ordering::Relaxed),
            self.system.load(Ordering::Relaxed),
        )
    }
}

static PROCESSORS: [Time; MAX_CPUS] = [const { Time::NONE }; MAX_CPUS];
static PROCESSES: [Time; MAX_PROCESSES] = [const { Time::NONE }; MAX_PROCESSES];

/// Count a tick of the timer that interrupted the code at `rip`, in a program or
/// in the kernel.
pub fn tick(rip: u64, user: bool) {
    // A processor that was halted has the instruction after the `hlt` as the one
    // to go on with.
    // SAFETY: in the kernel `rip` is in its code, which is mapped and readable,
    // and the byte before it is part of it.
    if !user && unsafe { core::ptr::read_volatile((rip - 1) as *const u8) } == HLT {
        return;
    }
    if let Some(time) = PROCESSORS.get(percpu::this().index) {
        time.add(user);
    }
    if let Some(time) = PROCESSES.get(process::current_slot()) {
        time.add(user);
    }
}

/// Milliseconds the processor `index` spent in programs and in the kernel.
pub fn processor(index: usize) -> (u64, u64) {
    PROCESSORS.get(index).map_or((0, 0), Time::read)
}

/// The same of the process in `slot`.
pub fn process(slot: usize) -> (u64, u64) {
    PROCESSES.get(slot).map_or((0, 0), Time::read)
}

/// A new process in `slot` has spent nothing.
pub fn reset(slot: usize) {
    if let Some(time) = PROCESSES.get(slot) {
        time.user.store(0, Ordering::Relaxed);
        time.system.store(0, Ordering::Relaxed);
    }
}
