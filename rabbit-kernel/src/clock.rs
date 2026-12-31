// SPDX-License-Identifier: GPL-2.0-only
//! High resolution wall clock.
//!
//! The PIT only interrupts at 100 Hz, so a clock built from it quantises every
//! measurement to 10 ms. `clock_gettime` would then make the benchmark useless.
//! The time stamp counter ticks at the CPU frequency and is readable at any
//! moment, so the kernel finds its rate once during boot and reports seconds and
//! nanoseconds from it afterwards. It asks, in this order: channel 2 of the PIT;
//! CPUID leaf 15H, when it names the crystal; the rate the UEFI loader measured
//! with `Stall`; the base frequency of CPUID leaf 16H. Recent PCs can have the
//! clock of the 8254 gated, so the PIT alone is not enough.
//!
//! The PIT is still the authority for scheduling and futex timeouts: those work
//! in whole ticks. Only the clock the program reads uses the finer counter.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rabbit_arch::cpu;

use crate::pit;

/// Polled waits of the calibration. The shortest one is kept: anything that
/// stops the processor in the middle only makes a wait look longer.
const CALIBRATION_WAITS: u32 = 3;

/// Number of nanoseconds in one second, as a `u128` for the division.
const NANOS_PER_SECOND: u128 = 1_000_000_000;

/// Time stamp counter rate, zero when the counter is unusable.
static TSC_HZ: AtomicU64 = AtomicU64::new(0);

/// `true` when channel 2 of the PIT measured a wait.
static PIT_ANSWERS: AtomicBool = AtomicBool::new(false);

/// Seconds since 1970 at the instant the clock reports zero, from the RTC; zero
/// when there is none, and then `CLOCK_REALTIME` is the time since boot.
static WALL_AT_ZERO: AtomicU64 = AtomicU64::new(0);

/// Counter value at which the clock reports zero.
static BASE_TSC: AtomicU64 = AtomicU64::new(0);

/// Find the rate of the counter and start the clock at zero.
///
/// Called once after [`pit::init`] and before any program runs. It needs no
/// interrupt. `loader_hz` is what the loader measured, when it did. Returns the
/// rate and where it came from; the rate is zero when nothing answered, and the
/// clock then counts in ticks.
pub fn init(loader_hz: Option<u64>) -> (u64, &'static str) {
    let measured = measure_with_pit();
    let (start, hertz, source) = match measured {
        Some((start, hertz)) => (start, hertz, "PIT"),
        None => {
            let (hertz, source) = cpuid_crystal_hz()
                .map(|hertz| (hertz, "CPUID 15H"))
                .or_else(|| loader_hz.map(|hertz| (hertz, "UEFI Stall")))
                .or_else(|| cpuid_base_hz().map(|hertz| (hertz, "CPUID 16H")))
                .unwrap_or((0, "none"));
            (cpu::read_tsc(), hertz, source)
        }
    };
    PIT_ANSWERS.store(measured.is_some(), Ordering::Release);
    BASE_TSC.store(start, Ordering::Release);
    TSC_HZ.store(hertz, Ordering::Release);
    (hertz, source)
}

/// The counter value at the start of a wait of channel 2, and the rate.
fn measure_with_pit() -> Option<(u64, u64)> {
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
    let (start, cycles) = shortest?;
    let hertz = u128::from(cycles) * u128::from(pit::INPUT_HZ) / u128::from(pit::WAIT_COUNT);
    let hertz = u64::try_from(hertz).ok().filter(|hertz| *hertz != 0)?;
    Some((start, hertz))
}

/// Leaf 15H: the counter runs at `ECX * EBX / EAX` hertz. Any of the three may
/// be zero, which says the processor does not tell.
fn cpuid_crystal_hz() -> Option<u64> {
    if cpu::cpuid(0).eax < 0x15 {
        return None;
    }
    let leaf = cpu::cpuid(0x15);
    if leaf.eax == 0 || leaf.ebx == 0 || leaf.ecx == 0 {
        return None;
    }
    Some(u64::from(leaf.ecx) * u64::from(leaf.ebx) / u64::from(leaf.eax))
}

/// Leaf 16H: the base frequency in MHz, which is the rate of an invariant
/// counter to within the rounding of that figure.
fn cpuid_base_hz() -> Option<u64> {
    if cpu::cpuid(0).eax < 0x16 {
        return None;
    }
    let megahertz = cpu::cpuid(0x16).eax & 0xffff;
    (megahertz != 0).then_some(u64::from(megahertz) * 1_000_000)
}

/// `true` when channel 2 of the PIT measured a wait in [`init`].
pub fn pit_answers() -> bool {
    PIT_ANSWERS.load(Ordering::Acquire)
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
