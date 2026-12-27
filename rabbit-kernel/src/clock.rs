// SPDX-License-Identifier: GPL-2.0-only
//! High resolution wall clock.
//!
//! The PIT only interrupts at 100 Hz, so a clock built from it quantises every
//! measurement to 10 ms. `clock_gettime` would then make the benchmark useless.
//! The time stamp counter ticks at the CPU frequency and is readable at any
//! moment, so the kernel calibrates it against channel 2 of the PIT once during
//! boot and reports seconds and nanoseconds from it afterwards.
//!
//! The PIT is still the authority for scheduling and futex timeouts: those work
//! in whole ticks. Only the clock the program reads uses the finer counter.

use core::sync::atomic::{AtomicU64, Ordering};

use rabbit_arch::cpu;

use crate::pit;

/// Polled waits of the calibration. The shortest one is kept: anything that
/// stops the processor in the middle only makes a wait look longer.
const CALIBRATION_WAITS: u32 = 3;

/// Number of nanoseconds in one second, as a `u128` for the division.
const NANOS_PER_SECOND: u128 = 1_000_000_000;

/// Calibrated time stamp counter rate, zero when the counter is unusable.
static TSC_HZ: AtomicU64 = AtomicU64::new(0);

/// Seconds since 1970 at the instant the clock reports zero, from the RTC; zero
/// when there is none, and then `CLOCK_REALTIME` is the time since boot.
static WALL_AT_ZERO: AtomicU64 = AtomicU64::new(0);

/// Counter value at which the clock reports zero.
static BASE_TSC: AtomicU64 = AtomicU64::new(0);

/// Calibrate the counter against the PIT.
///
/// Called once after [`pit::init`] and before any program runs. It needs no
/// interrupt. Returns zero when channel 2 does not answer, and the clock then
/// counts in ticks.
pub fn init() -> u64 {
    let mut shortest: Option<(u64, u64)> = None;
    for _ in 0..CALIBRATION_WAITS {
        let Some((start, end)) = pit::timed(cpu::read_tsc) else {
            continue;
        };
        let cycles = end.wrapping_sub(start);
        if shortest.is_none_or(|(_, best)| cycles < best) {
            shortest = Some((start, cycles));
        }
    }
    let Some((start, cycles)) = shortest else {
        return 0;
    };

    let hertz = u128::from(cycles) * u128::from(pit::INPUT_HZ) / u128::from(pit::WAIT_COUNT);
    let Ok(hertz) = u64::try_from(hertz) else {
        return 0;
    };
    BASE_TSC.store(start, Ordering::Release);
    TSC_HZ.store(hertz, Ordering::Release);
    hertz
}

/// Calibrated time stamp counter rate in hertz, zero when unusable.
pub fn tsc_hz() -> u64 {
    TSC_HZ.load(Ordering::Acquire)
}

/// Convert a distance in time stamp counter cycles to microseconds.
///
/// The scheduler self test measures its own latency with this, so it shares the
/// calibration the clock system calls use. Cycles from a counter that was not
/// calibrated read as zero.
pub fn microseconds(cycles: u64) -> u64 {
    let hertz = tsc_hz();
    if hertz == 0 {
        return 0;
    }
    let microseconds = u128::from(cycles) * 1_000_000 / u128::from(hertz);
    u64::try_from(microseconds).unwrap_or(u64::MAX)
}

/// Seconds and nanoseconds since the clock base.
///
/// Falls back to the PIT tick count when the counter was not calibrated, so
/// the call always answers even on a CPU without a usable TSC.
pub fn now() -> (u64, u64) {
    let hertz = TSC_HZ.load(Ordering::Acquire);
    if hertz == 0 {
        let ticks = pit::ticks();
        let seconds = ticks / pit::TICK_HZ;
        let nanoseconds = (ticks % pit::TICK_HZ) * (1_000_000_000 / pit::TICK_HZ);
        return (seconds, nanoseconds);
    }

    let cycles = cpu::read_tsc().wrapping_sub(BASE_TSC.load(Ordering::Acquire));
    let nanoseconds = u128::from(cycles) * NANOS_PER_SECOND / u128::from(hertz);
    let seconds = u64::try_from(nanoseconds / NANOS_PER_SECOND).unwrap_or(u64::MAX);
    let nanoseconds = u64::try_from(nanoseconds % NANOS_PER_SECOND).unwrap_or(0);
    (seconds, nanoseconds)
}

/// [`now`] as one count of nanoseconds, for deadlines.
pub fn uptime_nanoseconds() -> u64 {
    let (seconds, nanoseconds) = now();
    seconds
        .saturating_mul(NANOS_PER_SECOND as u64)
        .saturating_add(nanoseconds)
}

/// Remember that the wall clock read `unix_seconds` just now.
pub fn set_wall(unix_seconds: u64) {
    let (uptime, _) = now();
    WALL_AT_ZERO.store(unix_seconds.saturating_sub(uptime), Ordering::Release);
}

/// Seconds and nanoseconds since 1970 when the RTC gave a date, since boot
/// otherwise (as [`now`]).
pub fn wall_now() -> (u64, u64) {
    let (seconds, nanoseconds) = now();
    (seconds + WALL_AT_ZERO.load(Ordering::Acquire), nanoseconds)
}
