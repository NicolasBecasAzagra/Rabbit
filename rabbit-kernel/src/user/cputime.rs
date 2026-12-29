// SPDX-License-Identifier: GPL-2.0-only
//! Where the time of the processors goes.
//!
//! The timer of a processor ticks while it has something to run, and the time
//! since the tick before goes to the processor and to the process that was
//! interrupted. It is read from the clock: a tick is meant to be a millisecond
//! and under an emulator was measured at one and a half. A tick that ends a `hlt`
//! found nothing to do, so its time counts for neither: the idle time is what is
//! left of the time since boot.

use core::sync::atomic::{AtomicU64, Ordering};

use crate::percpu::{self, MAX_CPUS};

use super::process::{self, MAX_PROCESSES};

/// Nanoseconds in one tick of `/proc`, which counts hundredths of a second.
pub const PER_HUNDREDTH: u64 = 10_000_000;

/// The most one tick accounts for, should one come very late.
const LONGEST: u64 = 100_000_000;

/// The one byte of `hlt`.
const HLT: u8 = 0xf4;

/// Nanoseconds in a program and in the kernel.
struct Time {
    user: AtomicU64,
    system: AtomicU64,
}

impl Time {
    const fn none() -> Self {
        Self {
            user: AtomicU64::new(0),
            system: AtomicU64::new(0),
        }
    }

    fn add(&self, user: bool, nanoseconds: u64) {
        let counter = if user { &self.user } else { &self.system };
        counter.fetch_add(nanoseconds, Ordering::Relaxed);
    }

    fn read(&self) -> (u64, u64) {
        (
            self.user.load(Ordering::Relaxed),
            self.system.load(Ordering::Relaxed),
        )
    }
}

static PROCESSORS: [Time; MAX_CPUS] = [const { Time::none() }; MAX_CPUS];
/// When each processor was last accounted for.
static SINCE: [AtomicU64; MAX_CPUS] = [const { AtomicU64::new(0) }; MAX_CPUS];
/// The idle time last reported for each processor.
static IDLE: [AtomicU64; MAX_CPUS] = [const { AtomicU64::new(0) }; MAX_CPUS];
static PROCESSES: [Time; MAX_PROCESSES] = [const { Time::none() }; MAX_PROCESSES];

/// The timer of this processor starts again after it was stopped: what passed
/// meanwhile was idle.
pub fn resumed() {
    if let Some(since) = SINCE.get(percpu::this().index) {
        since.store(crate::clock::uptime_nanoseconds(), Ordering::Relaxed);
    }
}

/// Account for a tick of the timer that interrupted the code at `rip`, in a
/// program or in the kernel.
pub fn tick(rip: u64, user: bool) {
    let index = percpu::this().index;
    let now = crate::clock::uptime_nanoseconds();
    let Some(since) = SINCE.get(index) else {
        return;
    };
    let passed = now
        .saturating_sub(since.swap(now, Ordering::Relaxed))
        .min(LONGEST);
    // A processor that was halted has the instruction after the `hlt` as the one
    // to go on with.
    // SAFETY: in the kernel `rip` is in its code, which is mapped and readable,
    // and the byte before it is part of it.
    if !user && unsafe { core::ptr::read_volatile((rip - 1) as *const u8) } == HLT {
        return;
    }
    if let Some(time) = PROCESSORS.get(index) {
        time.add(user, passed);
    }
    if let Some(time) = PROCESSES.get(process::current_slot()) {
        time.add(user, passed);
    }
}

/// Nanoseconds the processor `index` spent in programs and in the kernel.
pub fn processor(index: usize) -> (u64, u64) {
    PROCESSORS.get(index).map_or((0, 0), Time::read)
}

/// The idle time to report for the processor `index`, from what is left of the
/// time since boot. That remainder includes what no tick has accounted for yet,
/// which the next one takes away: a reader subtracts one reading from another and
/// is not to see the count go back.
pub fn idle(index: usize, remainder: u64) -> u64 {
    IDLE.get(index).map_or(remainder, |idle| {
        idle.fetch_max(remainder, Ordering::Relaxed).max(remainder)
    })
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
