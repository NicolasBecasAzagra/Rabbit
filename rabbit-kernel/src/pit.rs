// SPDX-License-Identifier: GPL-2.0-only
//! 8253/8254 programmable interval timer.
//!
//! The timer serves two periods. The accounting tick is the 10 ms unit every
//! existing user sees through [`ticks`]: futex timeouts, the clock fallback and
//! the boot checks count in it. The interrupt itself runs ten times faster, so
//! the scheduler can slice a tick into 1 ms quanta and a time slice can be
//! shorter than a whole tick.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rabbit_arch::{cpu, port};

/// Accounting tick rate in hertz.
pub const TICK_HZ: u64 = 100;
/// Timer interrupts per second, the quantum the scheduler counts slices in.
pub const IRQ_HZ: u64 = 1_000;
/// Timer interrupts that make up one accounting tick.
const QUANTA_PER_TICK: u64 = IRQ_HZ / TICK_HZ;
/// Input clock of the PIT.
const PIT_INPUT_HZ: u32 = 1_193_182;
/// Channel 0, lo/hi byte access, mode 3 (square wave), binary.
const CHANNEL0_MODE3: u8 = 0x34;
const CHANNEL0_COMMAND: u16 = 0x43;
const CHANNEL0_DATA: u16 = 0x40;
/// Divisor for [`IRQ_HZ`]: 1193182 / 1000 = 1193.
const DIVISOR: u16 = (PIT_INPUT_HZ / IRQ_HZ as u32) as u16;

/// Length of one polled wait in cycles of the input clock, 50 ms.
pub const WAIT_COUNT: u16 = (PIT_INPUT_HZ / 20) as u16;
/// Input clock of the PIT, for a caller that converts [`WAIT_COUNT`] to time.
pub const INPUT_HZ: u64 = PIT_INPUT_HZ as u64;
/// Channel 2, lo/hi byte access, mode 0 (interrupt on terminal count), binary.
const CHANNEL2_MODE0: u8 = 0xb0;
const CHANNEL2_DATA: u16 = 0x42;
/// Port that gates channel 2 and reads its output.
const PORT_B: u16 = 0x61;
const PORT_B_GATE2: u8 = 0x01;
const PORT_B_SPEAKER: u8 = 0x02;
const PORT_B_OUT2: u8 = 0x20;
/// Reads of the port after which the channel is taken to be absent. A read
/// costs about a microsecond on a machine, so this is far above 50 ms.
const WAIT_POLLS: u32 = 10_000_000;
/// Time stamp counter cycles after which a wait is given up: longer than 50 ms
/// at any rate a processor has, and at most a few seconds. A timer whose clock
/// is gated answers its ports and never ends a count.
const WAIT_CYCLES: u64 = 2_000_000_000;
/// Reads of channel 0 in [`counts`], far more than one period of it.
const COUNT_POLLS: u32 = 100_000;
/// Latches the count of channel 0 so both of its bytes can be read.
const CHANNEL0_LATCH: u8 = 0x00;

static TICKS: AtomicU64 = AtomicU64::new(0);
static QUANTA: AtomicU64 = AtomicU64::new(0);
/// `true` when the local APIC timer of the boot processor counts the ticks.
static APIC_COUNTS: AtomicBool = AtomicBool::new(false);

/// Take the ticks from the local APIC timer, which runs at [`IRQ_HZ`] too.
pub fn count_on_apic_timer() {
    APIC_COUNTS.store(true, Ordering::Release);
}

/// `true` after [`count_on_apic_timer`].
pub fn apic_timer_counts() -> bool {
    APIC_COUNTS.load(Ordering::Acquire)
}

/// Program channel 0 to raise IRQ0 at [`IRQ_HZ`].
pub fn init() {
    port::outb(CHANNEL0_COMMAND, CHANNEL0_MODE3);
    port::outb(CHANNEL0_DATA, DIVISOR as u8);
    port::outb(CHANNEL0_DATA, (DIVISOR >> 8) as u8);
}

/// Run channel 2 down from [`WAIT_COUNT`] and call `read` when it starts and
/// when it ends, returning both values.
///
/// The end is polled and not taken from an interrupt: an interrupt that was
/// held while they were masked arrives at once and shortens the interval it
/// is counted in. `read` runs before the count starts, so a processor that is
/// stopped in between only makes the wait look longer. Returns `None` when the
/// output is high as soon as the count starts or never rises.
pub fn timed<T>(read: impl Fn() -> T) -> Option<(T, T)> {
    let gate = (port::inb(PORT_B) & !PORT_B_SPEAKER) | PORT_B_GATE2;
    port::outb(PORT_B, gate);
    port::outb(CHANNEL0_COMMAND, CHANNEL2_MODE0);
    port::outb(CHANNEL2_DATA, WAIT_COUNT as u8);
    let start = read();
    // The count starts with the high byte.
    port::outb(CHANNEL2_DATA, (WAIT_COUNT >> 8) as u8);
    // Mode 0 holds the output low until the count ends. A high one this early
    // means the port does not answer, which reads as all ones, or the processor
    // was stopped for the whole wait. It is not checked before the count starts
    // because QEMU keeps the output of the previous count until then.
    if port::inb(PORT_B) & PORT_B_OUT2 != 0 {
        return None;
    }
    let begin = cpu::read_tsc();
    for _ in 0..WAIT_POLLS {
        if port::inb(PORT_B) & PORT_B_OUT2 != 0 {
            return Some((start, read()));
        }
        if cpu::read_tsc().wrapping_sub(begin) > WAIT_CYCLES {
            break;
        }
    }
    None
}

/// Whether channel 0 counts at all, after [`init`]. A missing or gated timer
/// reads the same value for ever.
pub fn counts() -> bool {
    let read = || {
        port::outb(CHANNEL0_COMMAND, CHANNEL0_LATCH);
        u16::from_le_bytes([port::inb(CHANNEL0_DATA), port::inb(CHANNEL0_DATA)])
    };
    let first = read();
    (0..COUNT_POLLS).any(|_| read() != first)
}

/// Count one timer interrupt and advance the accounting tick with it.
pub fn record_tick() {
    let quanta = QUANTA.fetch_add(1, Ordering::Relaxed) + 1;
    if quanta.is_multiple_of(QUANTA_PER_TICK) {
        TICKS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Number of 10 ms accounting ticks observed since boot.
pub fn ticks() -> u64 {
    TICKS.load(Ordering::Relaxed)
}
