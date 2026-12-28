// SPDX-License-Identifier: GPL-2.0-only
//! The real time timer of each process: `alarm` and `setitimer`. When it runs
//! out the process gets `SIGALRM`, and again after each interval if it has one.
//! The tick of the boot processor looks, so it is as fine as that tick. The
//! timers that count processor time are not there.

use core::sync::atomic::{AtomicU64, Ordering};

use super::process::{self, MAX_PROCESSES};

const SIGALRM: u64 = 14;

/// When each timer runs out, in nanoseconds of uptime; zero when it is off.
static DEADLINES: [AtomicU64; MAX_PROCESSES] = [const { AtomicU64::new(0) }; MAX_PROCESSES];
/// What each timer starts again with, zero for one shot.
static INTERVALS: [AtomicU64; MAX_PROCESSES] = [const { AtomicU64::new(0) }; MAX_PROCESSES];

/// What is left of the timer of `slot`, and its interval, in nanoseconds.
pub fn read(slot: usize) -> (u64, u64) {
    let deadline = DEADLINES[slot].load(Ordering::Acquire);
    let left = match deadline {
        0 => 0,
        // Armed and due: the signal is on its way, and it is not off yet.
        deadline => deadline
            .saturating_sub(crate::clock::uptime_nanoseconds())
            .max(1),
    };
    (left, INTERVALS[slot].load(Ordering::Acquire))
}

/// Arm the timer of `slot` to run out after `value` nanoseconds, or turn it off
/// with zero. Returns what [`read`] said before.
pub fn set(slot: usize, value: u64, interval: u64) -> (u64, u64) {
    let before = read(slot);
    let deadline = match value {
        0 => 0,
        value => crate::clock::uptime_nanoseconds().saturating_add(value),
    };
    INTERVALS[slot].store(interval, Ordering::Release);
    DEADLINES[slot].store(deadline, Ordering::Release);
    before
}

/// Signal the processes whose timer ran out.
pub fn on_tick() {
    let now = crate::clock::uptime_nanoseconds();
    for slot in 0..MAX_PROCESSES {
        let deadline = DEADLINES[slot].load(Ordering::Acquire);
        if deadline == 0 || now < deadline {
            continue;
        }
        let next = match INTERVALS[slot].load(Ordering::Acquire) {
            0 => 0,
            interval => now.saturating_add(interval),
        };
        // The program may have set it again since it was read.
        if DEADLINES[slot]
            .compare_exchange(deadline, next, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            process::raise(slot, SIGALRM);
        }
    }
}
