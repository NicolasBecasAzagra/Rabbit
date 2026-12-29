// SPDX-License-Identifier: GPL-2.0-only
//! The load averages: how many threads run or wait for a processor, smoothed
//! over one, five and fifteen minutes as Linux does it, from a look every five
//! seconds.

use core::sync::atomic::{AtomicU64, Ordering};

/// One, in the fixed point of the averages.
pub const ONE: u64 = 1 << 11;
/// What is left of an average after five seconds, for each of the three.
const KEPT: [u64; 3] = [1884, 2014, 2037];
/// Nanoseconds from one look to the next.
const PERIOD: u64 = 5_000_000_000;

static AVERAGES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static NEXT: AtomicU64 = AtomicU64::new(PERIOD);

/// Called by the tick of the boot processor, the only writer.
pub fn on_tick() {
    let now = crate::clock::uptime_nanoseconds();
    let next = NEXT.load(Ordering::Relaxed);
    if now < next {
        return;
    }
    NEXT.store(now + PERIOD, Ordering::Relaxed);
    let active = crate::sched::busy_threads() as u64 * ONE;
    for (average, kept) in AVERAGES.iter().zip(KEPT) {
        let old = average.load(Ordering::Relaxed);
        let mut new = old * kept + active * (ONE - kept);
        // Rounded up while it rises, so that it gets there.
        if active >= old {
            new += ONE - 1;
        }
        average.store(new / ONE, Ordering::Relaxed);
    }
}

pub fn averages() -> [u64; 3] {
    core::array::from_fn(|index| AVERAGES[index].load(Ordering::Relaxed))
}
