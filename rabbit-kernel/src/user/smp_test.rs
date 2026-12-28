// SPDX-License-Identifier: GPL-2.0-only
//! Boot self test of the user half on two processors.
//!
//! The boot thread edits the user page tables while a kernel thread on the
//! second processor reads and writes user addresses of its own. The addresses
//! are far above what the program uses.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use rabbit_arch::cpu;
use rabbit_mm::mapping::PROT_WRITE;
use rabbit_mm::paging::{LARGE_PAGE_SIZE, PAGE_SIZE};
use rabbit_mm::phys_to_virt;
use rabbit_sched::Priority;

use super::{paging, vm};
use crate::clock;
use crate::memory;
use crate::percpu;
use crate::pit;
use crate::sched;
use crate::sync;
use crate::thread;
use crate::tlb;

/// First address of the range the tests map, 192 GiB.
const BASE: u64 = 0x0000_0030_0000_0000;
/// Each test has a range of its own, on a large page boundary.
const REMAPPED: u64 = BASE + 2 * LARGE_PAGE_SIZE;
const TOUCHED: u64 = BASE + 4 * LARGE_PAGE_SIZE;
const TOUCHED_LARGE: u64 = BASE + 6 * LARGE_PAGE_SIZE;
const PROTECTED: u64 = BASE + 8 * LARGE_PAGE_SIZE;
const RACED: u64 = BASE + 10 * LARGE_PAGE_SIZE;

/// The processor the second thread of each test runs on.
const PARTNER: usize = 1;

/// `PROT_READ`, as `mmap` and `mprotect` take it.
const PROT_READ: u64 = 1;

/// Upper bound on one step of a test, in timer ticks (five seconds).
const STEP_TICKS: u64 = 5 * pit::TICK_HZ;

/// Value of the first frame of the stale translation test, and of the second.
const FIRST: u64 = 0xAAAA_AAAA_AAAA_AAAA;
const SECOND: u64 = 0xBBBB_BBBB_BBBB_BBBB;

/// Progress of the two threads of the running test.
static STEP: AtomicU32 = AtomicU32::new(0);
/// What the partner read, before and after the change.
static SEEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Address the partner of the running test uses.
static TARGET: AtomicU64 = AtomicU64::new(0);
/// Thread table slot of the last partner.
static PARTNER_THREAD: AtomicU64 = AtomicU64::new(0);

/// Time the partner is given to reach the user memory lock, in milliseconds. An
/// emulator that runs the processors in turns switches ten times a second.
const ARRIVAL_MS: u64 = 250;

/// Rounds of the unforced race of two first touches.
const RACE_ROUNDS: u32 = 200;

/// Run the tests. Returns `false` when one of them fails.
pub fn run() -> bool {
    if !percpu::get(PARTNER).is_some_and(|processor| processor.online.load(Ordering::Acquire)) {
        crate::kprintln!("SMP TLB SKIP one-processor");
        return true;
    }
    if !(stale_translation_test() && lock_wait_test()) {
        return false;
    }
    // The page table pages of the ranges stay for good, so they are built
    // before the free memory is counted. The range of the large page keeps its
    // directory entry empty: the others build the directory it is in.
    for base in [REMAPPED, TOUCHED, PROTECTED, RACED] {
        if !(map_fixed(base, PAGE_SIZE) && store_and_unmap(base)) {
            crate::kprintln!("SMP VM FAILED: warm up");
            return false;
        }
    }
    let before = free_memory();
    let passed = remap_test()
        && first_touch_test("4k", TOUCHED, PAGE_SIZE)
        && first_touch_test("2m", TOUCHED_LARGE, LARGE_PAGE_SIZE)
        && race_test()
        && protect_test();
    if !passed {
        return false;
    }
    let after = free_memory();
    if after != before {
        crate::kprintln!("SMP VM FAILED: free frames {before} before and {after} after");
        return false;
    }
    crate::kprintln!("SMP VM memory OK");
    separate_spaces_test()
}

/// An address of the isolation test, in no range of the other tests.
const ISOLATED: u64 = 0x0000_0050_0000_0000;

/// The space the partner of the isolation test runs in.
static OTHER_SPACE: AtomicU64 = AtomicU64::new(0);

/// Two spaces map the same address to different memory, each sees only its own
/// write, and the second one gives all its memory back when it is destroyed.
fn separate_spaces_test() -> bool {
    // The first round builds what stays (heap blocks, the table pages of the
    // initial space); the second one is the one whose memory is counted.
    if !super::space::use_private_root() {
        crate::kprintln!("SMP SPACE FAILED: no memory for a root");
        return false;
    }
    let mut counts = [0u64; 2];
    for count in &mut counts {
        let before = free_memory();
        if !separate_spaces_round() {
            return false;
        }
        *count = before.wrapping_sub(free_memory());
    }
    if counts[1] != 0 {
        crate::kprintln!("SMP SPACE FAILED: the round kept {} frames", counts[1]);
        return false;
    }
    crate::kprintln!("SMP SPACE OK");
    released_spaces_test()
}

/// A space that holds a loaded program, its stack and what it touched gives
/// every frame back when it is released, and the second round shows no loss.
fn released_spaces_test() -> bool {
    let mut counts = [0u64; 2];
    for count in &mut counts {
        let before = free_memory();
        let Some(space) = super::space::AddressSpace::create() else {
            return false;
        };
        OTHER_SPACE.store(space as *const _ as u64, Ordering::Release);
        let started = start(loaded);
        let finished = started && reached(1) && retired();
        let ran = SEEN[0].load(Ordering::Acquire) == 1;
        // SAFETY: the partner left the space and retired.
        unsafe { super::space::release(space) };
        if !(finished && ran) {
            crate::kprintln!("SMP SPACE FAILED: load finished={finished} ran={ran}");
            return false;
        }
        *count = before.wrapping_sub(free_memory());
    }
    if counts[1] != 0 {
        crate::kprintln!(
            "SMP SPACE FAILED: a loaded program kept {} frames",
            counts[1]
        );
        return false;
    }
    crate::kprintln!("SMP SPACE RELEASE OK");
    true
}

/// Load the embedded program into the space, as `execve` does, and touch its
/// stack and a mapping of its own.
fn loaded(_name: &'static str) {
    // SAFETY: set by `released_spaces_test` before the thread starts.
    let space =
        unsafe { &*(OTHER_SPACE.load(Ordering::Acquire) as *const super::space::AddressSpace) };
    space.enter();
    tlb::enter_user();
    let arguments: [&[u8]; 1] = [b"x"];
    let ok = super::exec_into(super::embedded_bytes(), &arguments, &[]).is_ok()
        && map_fixed(ISOLATED, PAGE_SIZE)
        && {
            write(ISOLATED, FIRST);
            read(ISOLATED) == FIRST
        };
    tlb::leave_user();
    super::space::leave();
    SEEN[0].store(u64::from(ok), Ordering::Release);
    STEP.store(1, Ordering::Release);
}

fn separate_spaces_round() -> bool {
    let Some(space) = super::space::AddressSpace::create() else {
        crate::kprintln!("SMP SPACE FAILED: no memory for a space");
        return false;
    };
    OTHER_SPACE.store(space as *const _ as u64, Ordering::Release);
    let mapped = map_fixed(ISOLATED, PAGE_SIZE);
    write(ISOLATED, FIRST);
    let started = mapped && start(isolated);
    let met = started && reached(1);
    let mine = read(ISOLATED);
    STEP.store(2, Ordering::Release);
    let finished = met && reached(3) && retired();
    let mine_after = read(ISOLATED);
    let unmapped = vm::munmap(ISOLATED, PAGE_SIZE).is_ok();
    let kept = SEEN[0].load(Ordering::Acquire) == 1;
    if !(finished && unmapped && kept && mine == FIRST && mine_after == FIRST) {
        crate::kprintln!(
            "SMP SPACE FAILED: met={met} mine={mine:#x} after={mine_after:#x} unmapped={unmapped}"
        );
        return false;
    }
    // SAFETY: the partner left the space and retired, and unmapped what it
    // mapped.
    unsafe { super::space::destroy(space) };
    true
}

/// Run in a space of its own, map the same address as the first one and write
/// something else there.
fn isolated(_name: &'static str) {
    // SAFETY: set by `separate_spaces_round` before the thread starts.
    let space =
        unsafe { &*(OTHER_SPACE.load(Ordering::Acquire) as *const super::space::AddressSpace) };
    space.enter();
    tlb::enter_user();
    let fresh = map_fixed(ISOLATED, PAGE_SIZE) && read(ISOLATED) == 0;
    write(ISOLATED, SECOND);
    STEP.store(1, Ordering::Release);
    spin_until(2);
    let kept = fresh && read(ISOLATED) == SECOND && vm::munmap(ISOLATED, PAGE_SIZE).is_ok();
    tlb::leave_user();
    super::space::leave();
    SEEN[0].store(u64::from(kept), Ordering::Release);
    STEP.store(3, Ordering::Release);
}

/// Free frames, with the ones the processors hold in their caches.
fn free_memory() -> u64 {
    let free = memory::with(|manager| manager.free_frames()).unwrap_or(0) as u64;
    free + memory::cached_frames()
}

/// An anonymous writable mapping of `length` bytes at `base`.
fn map_fixed(base: u64, length: u64) -> bool {
    let flags = vm::MAP_ANONYMOUS | vm::MAP_FIXED;
    vm::mmap(base, length, PROT_READ | PROT_WRITE, flags, -1, 0) == Ok(base)
}

fn store_and_unmap(address: u64) -> bool {
    write(address, 1);
    vm::munmap(address, PAGE_SIZE).is_ok()
}

/// Start the partner thread of a test on the second processor.
fn start(entry: fn(&'static str)) -> bool {
    STEP.store(0, Ordering::Release);
    let spawned = sched::spawn_on_cpu(PARTNER, "partner", entry, Priority::DEFAULT);
    if let Ok(id) = spawned {
        PARTNER_THREAD.store(id as u64, Ordering::Release);
    }
    spawned.is_ok()
}

/// Wait until the stack of the last partner is back, so it does not count as
/// memory a test lost.
fn retired() -> bool {
    let id = PARTNER_THREAD.load(Ordering::Acquire) as usize;
    let deadline = pit::ticks() + STEP_TICKS;
    loop {
        thread::reclaim_finished();
        if thread::state(id).is_none() {
            return true;
        }
        if pit::ticks() >= deadline {
            return false;
        }
        cpu::hlt();
    }
}

/// Wait with interrupts enabled until the step counter reaches `step`.
///
/// It spins: the other processor only stores, so a `hlt` would last until the
/// next tick, a millisecond for each of hundreds of steps.
fn reached(step: u32) -> bool {
    let deadline = pit::ticks() + STEP_TICKS;
    while STEP.load(Ordering::Acquire) < step {
        if pit::ticks() >= deadline {
            return false;
        }
        core::hint::spin_loop();
    }
    true
}

/// Spin until the step counter reaches `step`.
fn spin_until(step: u32) {
    while STEP.load(Ordering::Acquire) < step {
        core::hint::spin_loop();
    }
}

fn write(address: u64, value: u64) {
    // SAFETY: the tests only write user addresses of mappings of their own.
    rabbit_arch::cpu::user_access(|| unsafe { (address as *mut u64).write_volatile(value) });
}

fn read(address: u64) -> u64 {
    // SAFETY: the tests only read user addresses they have mapped.
    rabbit_arch::cpu::user_access(|| unsafe { (address as *const u64).read_volatile() })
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
    if paging::map_page(BASE, first, PROT_READ | PROT_WRITE).is_none()
        || !start(reader)
        || !reached(1)
    {
        crate::kprintln!("SMP TLB shootdown FAILED: setup");
        return false;
    }
    let guard = vm::lock();
    let _ = paging::unmap(BASE);
    let repointed = paging::map_page(BASE, second, PROT_READ | PROT_WRITE).is_some();
    tlb::shootdown(BASE, BASE + PAGE_SIZE);
    drop(guard);
    STEP.store(2, Ordering::Release);
    let finished = reached(3) && retired();
    let guard = vm::lock();
    let _ = paging::unmap(BASE);
    tlb::shootdown(BASE, BASE + PAGE_SIZE);
    drop(guard);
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

/// Wait for the first step of the partner with interrupts off, bounded by the
/// time stamp counter.
fn wait_locked(started: bool) {
    let begin = cpu::read_tsc();
    let limit = clock::tsc_hz().saturating_mul(STEP_TICKS) / pit::TICK_HZ;
    while started && STEP.load(Ordering::Acquire) < 1 && cpu::read_tsc().wrapping_sub(begin) < limit
    {
        core::hint::spin_loop();
    }
}

/// A processor that spins for a lock with interrupts off still answers the
/// shootdown of the processor that holds the lock.
fn lock_wait_test() -> bool {
    let guard = vm::lock();
    let started = start(contender);
    // Interrupts are off under the lock, so the tick count can stand still.
    wait_locked(started);
    tlb::shootdown(BASE, BASE + PAGE_SIZE);
    drop(guard);
    if !started || !reached(2) || !retired() {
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
    drop(vm::lock());
    tlb::leave_user();
    sync::interrupt_restore(flags);
    STEP.store(2, Ordering::Release);
}

/// `MAP_FIXED` over a page whose translation the other processor has cached
/// makes it see the new, zeroed page.
fn remap_test() -> bool {
    TARGET.store(REMAPPED, Ordering::Release);
    if !map_fixed(REMAPPED, PAGE_SIZE) {
        return false;
    }
    write(REMAPPED, FIRST);
    if !start(reader_of_target) || !reached(1) {
        crate::kprintln!("SMP VM remap FAILED: setup");
        return false;
    }
    let replaced = map_fixed(REMAPPED, PAGE_SIZE);
    STEP.store(2, Ordering::Release);
    let finished = reached(3) && retired();
    let unmapped = vm::munmap(REMAPPED, PAGE_SIZE).is_ok();
    let before = SEEN[0].load(Ordering::Acquire);
    let after = SEEN[1].load(Ordering::Acquire);
    if !(replaced && finished && unmapped && before == FIRST && after == 0) {
        crate::kprintln!("SMP VM remap FAILED: before={before:#x} after={after:#x}");
        return false;
    }
    crate::kprintln!("SMP VM remap OK");
    true
}

/// [`reader`] of the address in [`TARGET`].
fn reader_of_target(_name: &'static str) {
    let address = TARGET.load(Ordering::Acquire);
    tlb::enter_user();
    SEEN[0].store(read(address), Ordering::Release);
    STEP.store(1, Ordering::Release);
    spin_until(2);
    SEEN[1].store(read(address), Ordering::Release);
    tlb::leave_user();
    STEP.store(3, Ordering::Release);
}

/// Two processors fault on one page of `size` bytes: the second to get the lock
/// finds the page there and keeps it.
///
/// The boot thread holds the lock while the partner faults, and maps the page
/// itself before it lets the partner go on.
fn first_touch_test(name: &str, base: u64, size: u64) -> bool {
    let large = size == LARGE_PAGE_SIZE;
    if !map_fixed(base, size) || (large && vm::madvise(base, size, vm::MADV_HUGEPAGE).is_err()) {
        return false;
    }
    TARGET.store(base + PAGE_SIZE.min(size - 8), Ordering::Release);
    let guard = vm::lock();
    let started = start(toucher);
    wait_locked(started);
    let begin = cpu::read_tsc();
    while cpu::read_tsc().wrapping_sub(begin) < clock::tsc_hz() / 1000 * ARRIVAL_MS {
        core::hint::spin_loop();
    }
    let faulted = vm::handle_page_fault_locked(base, vm::PAGE_FAULT_WRITE);
    let frame = paging::frame_at(base);
    if let Some(frame) = frame {
        // SAFETY: the frame was just mapped for this range, and the direct map
        // translates it.
        unsafe { (phys_to_virt(frame) as *mut u64).write_volatile(FIRST) };
    }
    drop(guard);
    let finished = started && reached(2) && retired();
    let other = TARGET.load(Ordering::Acquire);
    let kept = read(base) == FIRST && read(other) == SECOND;
    let one_leaf = paging::large_page_at(base).is_some() == large;
    let unmapped = vm::munmap(base, size).is_ok();
    if !(faulted == vm::PageFaultOutcome::Resolved && finished && kept && one_leaf && unmapped) {
        crate::kprintln!("SMP VM first touch {name} FAILED: {faulted:?} kept={kept}");
        return false;
    }
    crate::kprintln!("SMP VM first touch {name} OK");
    true
}

/// Write [`SECOND`] to [`TARGET`], which is not mapped yet.
fn toucher(_name: &'static str) {
    tlb::enter_user();
    STEP.store(1, Ordering::Release);
    write(TARGET.load(Ordering::Acquire), SECOND);
    tlb::leave_user();
    STEP.store(2, Ordering::Release);
}

/// Both processors write one fresh page at the same time, again and again.
fn race_test() -> bool {
    TARGET.store(RACED, Ordering::Release);
    if !start(racer) {
        return false;
    }
    let mut lost = 0;
    for round in 1..=RACE_ROUNDS {
        if !map_fixed(RACED, PAGE_SIZE) {
            return false;
        }
        // The partner takes the odd steps as its turn and answers with the next.
        STEP.store(2 * round - 1, Ordering::Release);
        write(RACED, u64::from(round));
        if !reached(2 * round) {
            crate::kprintln!("SMP VM race FAILED: round {round} did not end");
            return false;
        }
        if read(RACED) != u64::from(round) || read(RACED + 8) != u64::from(round) {
            lost += 1;
        }
    }
    if !retired() || vm::munmap(RACED, PAGE_SIZE).is_err() || lost != 0 {
        crate::kprintln!("SMP VM race FAILED: {lost} rounds lost a write");
        return false;
    }
    crate::kprintln!("SMP VM race OK rounds={RACE_ROUNDS}");
    true
}

fn racer(_name: &'static str) {
    tlb::enter_user();
    for round in 1..=RACE_ROUNDS {
        spin_until(2 * round - 1);
        write(RACED + 8, u64::from(round));
        if round == RACE_ROUNDS {
            tlb::leave_user();
        }
        STEP.store(2 * round, Ordering::Release);
    }
}

/// A page made read only and writable again takes a write from a processor
/// that cached the read only translation, and a fault on a page that already
/// allows the access is resolved.
fn protect_test() -> bool {
    TARGET.store(PROTECTED, Ordering::Release);
    if !map_fixed(PROTECTED, PAGE_SIZE) {
        return false;
    }
    write(PROTECTED, FIRST);
    // What a processor with a stale translation reports: a protection fault.
    let stale = vm::PAGE_FAULT_PROTECTION | vm::PAGE_FAULT_WRITE;
    let spurious = vm::handle_page_fault(PROTECTED, stale);
    let narrowed = vm::mprotect(PROTECTED, PAGE_SIZE, PROT_READ).is_ok();
    let refused = vm::handle_page_fault(PROTECTED, stale);
    if !start(protected_writer) || !reached(1) {
        crate::kprintln!("SMP VM protect FAILED: setup");
        return false;
    }
    let widened = vm::mprotect(PROTECTED, PAGE_SIZE, PROT_READ | PROT_WRITE).is_ok();
    STEP.store(2, Ordering::Release);
    let finished = reached(3) && retired();
    let written = read(PROTECTED);
    let unmapped = vm::munmap(PROTECTED, PAGE_SIZE).is_ok();
    if !(narrowed
        && widened
        && finished
        && unmapped
        && written == SECOND
        && spurious == vm::PageFaultOutcome::Resolved
        && refused == vm::PageFaultOutcome::Protection)
    {
        crate::kprintln!(
            "SMP VM protect FAILED: written={written:#x} spurious={spurious:?} refused={refused:?}"
        );
        return false;
    }
    crate::kprintln!("SMP VM protect OK");
    true
}

/// Cache the read only translation of [`TARGET`], then write once it has been
/// made writable.
fn protected_writer(_name: &'static str) {
    let address = TARGET.load(Ordering::Acquire);
    tlb::enter_user();
    // `CR0.WP` is set on every processor at boot (issue 66); setting it here
    // too keeps the test meaningful if that ever changes. The write is held to
    // the protection.
    let cr0 = read_cr0();
    write_cr0(cr0 | CR0_WRITE_PROTECT);
    SEEN[0].store(read(address), Ordering::Release);
    STEP.store(1, Ordering::Release);
    spin_until(2);
    write(address, SECOND);
    write_cr0(cr0);
    tlb::leave_user();
    STEP.store(3, Ordering::Release);
}

/// `CR0.WP`: ring 0 is held to the writable bit of a page.
const CR0_WRITE_PROTECT: u64 = 1 << 16;

fn read_cr0() -> u64 {
    let value;
    // SAFETY: reading CR0 has no side effect.
    unsafe {
        core::arch::asm!("mov {}, cr0", out(reg) value, options(nomem, nostack, preserves_flags));
    }
    value
}

fn write_cr0(value: u64) {
    // SAFETY: the callers only change the write protect bit, on their own
    // processor, and put it back.
    unsafe {
        core::arch::asm!("mov cr0, {}", in(reg) value, options(nostack, preserves_flags));
    }
}
