// SPDX-License-Identifier: GPL-2.0-only
//! TLB shootdown between the processors that run the user program.
//!
//! The processors share one set of user page tables. A processor that removes
//! or narrows a translation drops it from its own TLB, and every other one
//! keeps the copy it cached until it is told to drop it too.
//!
//! ## One request at a time
//!
//! Only the holder of the user memory lock starts a shootdown, so there is one
//! request slot: the range, and one generation per processor that says which
//! request that processor has to answer and which one it answered. The
//! initiator does not write the slot again before every target answered.
//!
//! ## Processors that keep interrupts off
//!
//! System calls and page faults run with interrupts masked, so the interrupt of
//! a request can be held off for ever by a processor that waits for a lock the
//! initiator holds. [`service_pending`] answers the request without the
//! interrupt, and every wait with interrupts off calls it.
//!
//! ## Who is interrupted
//!
//! Only processors that have run user code. While that is one processor,
//! nothing is sent and nothing is waited for.

use core::fmt::Write as _;
use core::sync::atomic::{fence, AtomicU64, Ordering};

use rabbit_arch::cpu;
use rabbit_mm::paging::PAGE_SIZE;

use crate::clock;
use crate::console::console;
use crate::lapic;
use crate::percpu::{self, MAX_CPUS};
use crate::vectors::IPI_TLB_VECTOR;

/// Pages a processor drops one by one. A longer range reloads CR3.
const INVALIDATE_LIMIT: u64 = 32;

/// Counter rate assumed when the time stamp counter was not calibrated, so the
/// wait for an acknowledgement still has a bound.
const FALLBACK_HZ: u64 = 1_000_000_000;

/// Processors that have run user code, one bit each.
static USERS: AtomicU64 = AtomicU64::new(0);
/// First address of the request.
static START: AtomicU64 = AtomicU64::new(0);
/// One past the last address of the request.
static END: AtomicU64 = AtomicU64::new(0);
/// Number of requests made.
static GENERATION: AtomicU64 = AtomicU64::new(0);
/// Last request each processor was asked to answer.
static REQUESTED: [AtomicU64; MAX_CPUS] = [const { AtomicU64::new(0) }; MAX_CPUS];
/// Last request each processor answered.
static ACKNOWLEDGED: [AtomicU64; MAX_CPUS] = [const { AtomicU64::new(0) }; MAX_CPUS];

/// The calling processor is about to use user addresses.
///
/// What it may have cached of the user half before it counted is dropped here.
pub fn enter_user() {
    let bit = 1 << percpu::this().index;
    if USERS.fetch_or(bit, Ordering::SeqCst) & bit == 0 {
        // SAFETY: the page tables are consistent and CR3 does not change.
        unsafe { cpu::flush_tlb() };
    }
}

/// The calling processor will not use a user address again before its next
/// [`enter_user`].
pub fn leave_user() {
    USERS.fetch_and(!(1 << percpu::this().index), Ordering::SeqCst);
}

/// Answer the request that waits for this processor, if there is one.
///
/// Called with interrupts disabled. Returns `false` when there was none.
pub fn service_pending() -> bool {
    let index = percpu::this().index;
    let requested = REQUESTED[index].load(Ordering::Acquire);
    if requested == ACKNOWLEDGED[index].load(Ordering::Relaxed) {
        return false;
    }
    let start = START.load(Ordering::Relaxed);
    let end = END.load(Ordering::Relaxed);
    if (end - start).div_ceil(PAGE_SIZE) > INVALIDATE_LIMIT {
        // SAFETY: the initiator finished its page table edits before it made
        // the request, and CR3 does not change.
        unsafe { cpu::flush_tlb() };
    } else {
        for page in (start..end).step_by(PAGE_SIZE as usize) {
            cpu::invalidate_page(page);
        }
    }
    ACKNOWLEDGED[index].store(requested, Ordering::Release);
    true
}

/// Seconds a processor has to acknowledge. An emulator can leave a virtual
/// processor without host time for longer than a second.
const ACKNOWLEDGE_SECONDS: u64 = 5;

/// Drop `[start, end)` from the TLB of every other processor that has run user
/// code, and return once each of them has.
///
/// The caller holds the user memory lock and has already edited the page tables
/// and dropped its own translations.
pub fn shootdown(start: u64, end: u64) {
    // The page table stores have to be visible before the mask is read, or a
    // processor that joins now could be left with what it cached before them.
    fence(Ordering::SeqCst);
    let targets = USERS.load(Ordering::SeqCst) & !(1 << percpu::this().index);
    if targets == 0 {
        return;
    }
    START.store(start, Ordering::Relaxed);
    END.store(end, Ordering::Relaxed);
    let generation = GENERATION.fetch_add(1, Ordering::Relaxed) + 1;
    let targeted = || (0..MAX_CPUS).filter(move |index| targets & (1 << index) != 0);
    for index in targeted() {
        REQUESTED[index].store(generation, Ordering::Release);
    }
    fence(Ordering::SeqCst);
    for processor in targeted().filter_map(percpu::get) {
        lapic::send_ipi(processor.apic_id.load(Ordering::Acquire), IPI_TLB_VECTOR);
    }

    let hertz = match clock::tsc_hz() {
        0 => FALLBACK_HZ,
        hertz => hertz,
    };
    let begin = cpu::read_tsc();
    for index in targeted() {
        while ACKNOWLEDGED[index].load(Ordering::Acquire) != generation {
            service_pending();
            if cpu::read_tsc().wrapping_sub(begin) > hertz.saturating_mul(ACKNOWLEDGE_SECONDS) {
                unanswered(index);
            }
            core::hint::spin_loop();
        }
    }
}

/// Report a processor that did not answer in time and leave QEMU.
///
/// The console lock is not taken: the silent processor could hold it.
#[cold]
fn unanswered(index: usize) -> ! {
    let mut uart = console();
    let _ = write!(
        uart,
        "\r\nRabbit: TLB shootdown FAILED: cpu {index} did not acknowledge\r\n"
    );
    uart.flush();
    crate::debug_exit::exit(crate::debug_exit::EXIT_SCHEDULER_FAILED)
}
