// SPDX-License-Identifier: GPL-2.0-only
//! Boot self test of the user half on two processors.
//!
//! The boot thread edits the user page tables while a kernel thread on the
//! second processor reads and writes user addresses of its own. The addresses
//! are far above what the program uses.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use rabbit_arch::cpu;
use rabbit_mm::paging::PAGE_SIZE;
use rabbit_mm::phys_to_virt;
use rabbit_sched::Priority;

use super::paging;
use crate::memory;
use crate::percpu;
use crate::pit;
use crate::sched;
use crate::sync::{self, IrqSpinLock};
use crate::tlb;

/// First address of the range the tests map, 192 GiB.
const BASE: u64 = 0x0000_0030_0000_0000;

/// The processor the second thread of each test runs on.
const PARTNER: usize = 1;

/// Upper bound on one step of a test, in timer ticks (five seconds).
const STEP_TICKS: u64 = 5 * pit::TICK_HZ;

/// Value of the first frame of the stale translation test, and of the second.
const FIRST: u64 = 0xAAAA_AAAA_AAAA_AAAA;
const SECOND: u64 = 0xBBBB_BBBB_BBBB_BBBB;

/// Progress of the two threads of the running test.
static STEP: AtomicU32 = AtomicU32::new(0);
/// What the partner read, before and after the change.
static SEEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The lock of [`lock_wait_test`].
static HELD: IrqSpinLock = IrqSpinLock::new("shootdown test");

/// Run the tests. Returns `false` when one of them fails.
pub fn run() -> bool {
    if !percpu::get(PARTNER).is_some_and(|processor| processor.online.load(Ordering::Acquire)) {
        crate::kprintln!("SMP TLB SKIP one-processor");
        return true;
    }
    stale_translation_test() && lock_wait_test()
}

/// Start the partner thread of a test on the second processor.
fn start(entry: fn(&'static str)) -> bool {
    STEP.store(0, Ordering::Release);
    sched::spawn_on_cpu(PARTNER, "partner", entry, Priority::DEFAULT).is_ok()
}

/// Wait with interrupts enabled until the step counter reaches `step`.
fn reached(step: u32) -> bool {
    let deadline = pit::ticks() + STEP_TICKS;
    while STEP.load(Ordering::Acquire) < step {
        if pit::ticks() >= deadline {
            return false;
        }
        cpu::hlt();
    }
    true
}

/// Spin until the step counter reaches `step`.
fn spin_until(step: u32) {
    while STEP.load(Ordering::Acquire) < step {
        core::hint::spin_loop();
    }
}

fn read(address: u64) -> u64 {
    // SAFETY: the tests only read user addresses they have mapped, and SMAP is
    // off.
    unsafe { (address as *const u64).read_volatile() }
}

/// A frame that holds `value`.
fn frame_holding(value: u64) -> Option<u64> {
    let frame = memory::with(|manager| manager.alloc_zeroed_frame()).flatten()?;
    // SAFETY: the frame came out of the allocator and nothing else refers to it.
    unsafe { (phys_to_virt(frame) as *mut u64).write(value) };
    Some(frame)
}

/// A shootdown makes the other processor see the new frame of a page whose
/// old translation it has cached.
fn stale_translation_test() -> bool {
    let (Some(first), Some(second)) = (frame_holding(FIRST), frame_holding(SECOND)) else {
        return false;
    };
    if paging::map_page(BASE, first, true).is_none() || !start(reader) || !reached(1) {
        crate::kprintln!("SMP TLB shootdown FAILED: setup");
        return false;
    }
    let _ = paging::unmap(BASE);
    let repointed = paging::map_page(BASE, second, true).is_some();
    tlb::shootdown(BASE, BASE + PAGE_SIZE);
    STEP.store(2, Ordering::Release);
    let finished = reached(3);
    let _ = paging::unmap(BASE);
    tlb::shootdown(BASE, BASE + PAGE_SIZE);
    for frame in [first, second] {
        let _ = memory::with(|manager| manager.free_frame(frame));
    }
    let before = SEEN[0].load(Ordering::Acquire);
    let after = SEEN[1].load(Ordering::Acquire);
    if !(repointed && finished && before == FIRST && after == SECOND) {
        crate::kprintln!("SMP TLB shootdown FAILED: before={before:#x} after={after:#x}");
        return false;
    }
    crate::kprintln!("SMP TLB shootdown OK cpu={}", PARTNER);
    true
}

fn reader(_name: &'static str) {
    tlb::enter_user();
    SEEN[0].store(read(BASE), Ordering::Release);
    STEP.store(1, Ordering::Release);
    spin_until(2);
    SEEN[1].store(read(BASE), Ordering::Release);
    tlb::leave_user();
    STEP.store(3, Ordering::Release);
}

/// A processor that spins for a lock with interrupts off still answers the
/// shootdown of the processor that holds the lock.
fn lock_wait_test() -> bool {
    let guard = HELD.lock();
    let started = start(contender);
    let deadline = pit::ticks() + STEP_TICKS;
    // Interrupts are off under the lock, so the tick count stands still when
    // this processor takes it, and only the step ends the wait.
    while started && STEP.load(Ordering::Acquire) < 1 && pit::ticks() < deadline {
        core::hint::spin_loop();
    }
    tlb::shootdown(BASE, BASE + PAGE_SIZE);
    drop(guard);
    if !started || !reached(2) {
        crate::kprintln!("SMP TLB lock wait FAILED");
        return false;
    }
    crate::kprintln!("SMP TLB lock wait OK cpu={}", PARTNER);
    true
}

fn contender(_name: &'static str) {
    tlb::enter_user();
    // Interrupts are off before the step is published, so the request can
    // only be answered from the spin loop of the lock.
    let flags = sync::interrupt_save_disable();
    STEP.store(1, Ordering::Release);
    drop(HELD.lock());
    tlb::leave_user();
    sync::interrupt_restore(flags);
    STEP.store(2, Ordering::Release);
}
