// SPDX-License-Identifier: GPL-2.0-only
//! TLB shootdown between the processors that run the user program.
//!
//! The processors share one set of user page tables. A processor that removes
//! or narrows a translation drops it from its own TLB, and every other one
//! keeps the copy it cached until it is told to drop it too.
//!
//! ## One request at a time
//!
//! A shootdown is started by the holder of a user memory lock, and there is one
//! request slot, taken for the time of a request: the range, and one generation per processor that says which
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
//! Only processors that have run user code and have the edited page table
//! loaded. A program that runs on one processor therefore sends nothing when
//! its memory changes: another processor flushes when it loads the table.

use core::fmt::Write as _;
use core::sync::atomic::{fence, AtomicBool, AtomicU64, Ordering};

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

/// One request at a time: two address spaces have two memory locks.
static BUSY: AtomicBool = AtomicBool::new(false);
/// A root that is about to be freed, and the one to load in its place.
static RETIRED: AtomicU64 = AtomicU64::new(0);
static REPLACEMENT: AtomicU64 = AtomicU64::new(0);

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
    let retired = RETIRED.load(Ordering::Relaxed);
    if retired != 0 && cpu::read_cr3() == retired {
        let replacement = REPLACEMENT.load(Ordering::Relaxed);
        percpu::this().root.store(replacement, Ordering::SeqCst);
        // SAFETY: the replacement maps the kernel as every root does.
        unsafe { cpu::write_cr3(replacement) };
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
    // The table that was edited. A zero means there is only the one of the
    // boot, which every processor shares.
    request(start, end, crate::user::space::cr3(), 0, 0);
}

/// A shootdown that can also take a root away, see [`retire_root`].
fn request(start: u64, end: u64, root: u64, retired: u64, replacement: u64) {
    // The page table stores have to be visible before the mask is read, or a
    // processor that joins now could be left with what it cached before them.
    fence(Ordering::SeqCst);
    let mut targets = USERS.load(Ordering::SeqCst) & !(1 << percpu::this().index);
    for index in 0..MAX_CPUS {
        let loaded = percpu::get(index).map_or(0, |cpu| cpu.root.load(Ordering::SeqCst));
        if root != 0 && loaded != 0 && loaded != root {
            targets &= !(1 << index);
        }
    }
    if targets == 0 {
        return;
    }
    // The waiter answers whoever holds the slot.
    while BUSY
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        service_pending();
        core::hint::spin_loop();
    }
    RETIRED.store(retired, Ordering::Relaxed);
    REPLACEMENT.store(replacement, Ordering::Relaxed);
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
    BUSY.store(false, Ordering::Release);
}

/// Make every other processor that has `root` loaded load `replacement`, before
/// the pages of `root` are freed. The caller does not run under it.
pub fn retire_root(root: u64, replacement: u64) {
    if root == 0 || replacement == 0 {
        return;
    }
    request(0, rabbit_elf::USER_SPACE_END, root, root, replacement);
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
