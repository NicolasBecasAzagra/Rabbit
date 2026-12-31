// SPDX-License-Identifier: GPL-2.0-only
//! Scheduler self test: wakeup latency and slice tail (milestone E3a).
//!
//! The test runs on the target, the way the allocator self test does, and
//! reports the numbers in the boot log. Both measurements use the calibrated
//! time stamp counter, so they are not quantised by the 10 ms timer tick.
//!
//! ## Wakeup latency
//!
//! A waiter blocks on a futex word. A waker waits until the waiter is really
//! blocked, stores the next value, takes the time stamp and calls
//! `FUTEX_WAKE`. The wakeup path preempts the waker, so the waiter resumes
//! inside the wake and records the time since that stamp. One iteration per
//! block/wake pair, so the two threads ping pong.
//!
//! ## Slice tail
//!
//! A runner takes the time stamp and burns the rest of its slice in a loop.
//! An observer of the same priority is already runnable, so it runs when the
//! runner's slice expires. The difference is the tail a runnable thread sees
//! when it has to wait for the slice of the thread in front of it.
//!
//! Both pairs run at [`Priority::HIGHEST`] so the boot thread parks out of the
//! rotation: the numbers then describe the policy, not the test harness.
//!
//! ## Burst
//!
//! Threads that start one after another on an application processor, more of
//! them than its departure ring holds. Every slot has to be reclaimed.

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use rabbit_arch::cpu;
use rabbit_sched::{Priority, ThreadState};

use crate::clock;
use crate::percpu;
use crate::pit;
use crate::sched;
use crate::sync;
use crate::thread;
use crate::user::futex;
use crate::user::tty;

/// Ping-pong iterations of the wakeup measurement.
const WAKE_ITERATIONS: usize = 32;

/// Wakeups that warm the path before the measurement starts.
///
/// The first pass through the wake path is cold: its code and data are not in
/// the caches yet. Two warmups keep that one time cost out of the tail.
const WAKE_WARMUP: usize = 2;

/// Total warmup and measured wakeup pairs.
const WAKE_TOTAL: usize = WAKE_WARMUP + WAKE_ITERATIONS;

/// Slice waits measured for the tail.
const SLICE_ITERATIONS: usize = 8;

/// Upper bound on one test, in timer ticks (two seconds).
const TEST_TIMEOUT_TICKS: u64 = 2 * pit::TICK_HZ;

/// A tenth of one timer tick: the wakeup latency must stay below this.
const WAKE_LIMIT_US: u64 = 1_000_000 / pit::TICK_HZ / 10;

static WAITER_ID: AtomicUsize = AtomicUsize::new(usize::MAX);
static WAKE_WORD: AtomicU32 = AtomicU32::new(0);
static WAKE_START: [AtomicU64; WAKE_TOTAL] = [const { AtomicU64::new(0) }; WAKE_TOTAL];
static WAKE_LATENCY: [AtomicU64; WAKE_ITERATIONS] = [const { AtomicU64::new(0) }; WAKE_ITERATIONS];
static WAKE_STAMP: AtomicU64 = AtomicU64::new(0);
static WAKE_DONE: AtomicBool = AtomicBool::new(false);
static WAKE_FAILED: AtomicBool = AtomicBool::new(false);

static SLICE_START: [AtomicU64; SLICE_ITERATIONS] = [const { AtomicU64::new(0) }; SLICE_ITERATIONS];
static SLICE_LATENCY: [AtomicU64; SLICE_ITERATIONS] =
    [const { AtomicU64::new(0) }; SLICE_ITERATIONS];
static SLICE_SEEN: [AtomicBool; SLICE_ITERATIONS] =
    [const { AtomicBool::new(false) }; SLICE_ITERATIONS];
static SLICE_DONE: AtomicBool = AtomicBool::new(false);
static SLICE_FAILED: AtomicBool = AtomicBool::new(false);

/// Run both measurements and the checks. Returns `false` when an assertion fails.
pub fn run() -> bool {
    wakeup_test() && slice_test() && vector_test() && burst_test() && futex_smp_test()
}

/// Round trips of the futex ping-pong between two processors.
const PINGPONG_ROUNDS: u32 = 10_000;

/// Waiters of the broadcast, half on each processor.
const BROADCAST_WAITERS: usize = 16;

/// Upper bound on one of the two futex checks, in timer ticks (20 seconds). A
/// lost wakeup leaves a thread asleep for ever and ends here.
const FUTEX_TIMEOUT_TICKS: u64 = 20 * pit::TICK_HZ;

static PINGPONG_WORD: AtomicU32 = AtomicU32::new(0);
static BROADCAST_WORD: AtomicU32 = AtomicU32::new(0);

/// Exercise the futex table from two application processors at once.
fn futex_smp_test() -> bool {
    if !online(1) || !online(2) {
        crate::kprintln!("SCHED futex-smp SKIP fewer-than-three-processors");
        return true;
    }
    pingpong_test() && broadcast_test()
}

/// Two threads on two processors take turns through one futex word.
fn pingpong_test() -> bool {
    let finished_before = sched::finished_threads();
    if sched::spawn_on_cpu(1, "ping", ping_thread, Priority::DEFAULT).is_err()
        || sched::spawn_on_cpu(2, "pong", pong_thread, Priority::DEFAULT).is_err()
    {
        crate::kprintln!("SCHED futex pingpong FAILED: cannot create the threads");
        return false;
    }
    if !wait_until_finished(finished_before + 2, FUTEX_TIMEOUT_TICKS) {
        crate::kprintln!(
            "SCHED futex pingpong FAILED: stopped at step {} of {}",
            PINGPONG_WORD.load(Ordering::Acquire),
            2 * PINGPONG_ROUNDS
        );
        return false;
    }
    crate::kprintln!(
        "SCHED futex pingpong OK cpus=1,2 rounds={}",
        PINGPONG_ROUNDS
    );
    true
}

/// Sleep until the ping-pong word reaches `value`.
fn wait_for_step(value: u32) {
    let address = &PINGPONG_WORD as *const AtomicU32 as u64;
    loop {
        let seen = PINGPONG_WORD.load(Ordering::Acquire);
        if seen == value {
            break;
        }
        futex::wait(address, seen, None);
    }
}

/// Store `value` in the ping-pong word and wake the other thread.
fn take_step(value: u32) {
    PINGPONG_WORD.store(value, Ordering::Release);
    futex::wake(&PINGPONG_WORD as *const AtomicU32 as u64, 1);
}

fn ping_thread(_name: &'static str) {
    for round in 0..PINGPONG_ROUNDS {
        take_step(2 * round + 1);
        wait_for_step(2 * round + 2);
    }
}

fn pong_thread(_name: &'static str) {
    for round in 0..PINGPONG_ROUNDS {
        wait_for_step(2 * round + 1);
        take_step(2 * round + 2);
    }
}

/// One wake reaches every waiter of a word, on two processors.
fn broadcast_test() -> bool {
    let finished_before = sched::finished_threads();
    let mut ids = [usize::MAX; BROADCAST_WAITERS];
    for (position, slot) in ids.iter_mut().enumerate() {
        let target = 1 + position % 2;
        let Ok(id) = sched::spawn_on_cpu(target, "waiter", broadcast_waiter, Priority::DEFAULT)
        else {
            crate::kprintln!("SCHED futex broadcast FAILED: cannot create the waiters");
            return false;
        };
        *slot = id;
    }
    // A waiter is blocked before it is in the table, and it is in the table
    // before the lock the wake takes is free.
    let deadline = pit::ticks() + FUTEX_TIMEOUT_TICKS;
    while !ids.iter().all(|id| thread_blocked(*id)) {
        if pit::ticks() >= deadline {
            crate::kprintln!("SCHED futex broadcast FAILED: the waiters did not block");
            return false;
        }
        cpu::hlt();
    }
    BROADCAST_WORD.store(1, Ordering::Release);
    let woken = futex::wake(&BROADCAST_WORD as *const AtomicU32 as u64, u64::MAX);
    if woken != BROADCAST_WAITERS as i64
        || !wait_until_finished(finished_before + BROADCAST_WAITERS, FUTEX_TIMEOUT_TICKS)
    {
        crate::kprintln!("SCHED futex broadcast FAILED: woken={}", woken);
        return false;
    }
    crate::kprintln!("SCHED futex broadcast OK woken={}", woken);
    true
}

fn broadcast_waiter(_name: &'static str) {
    let address = &BROADCAST_WORD as *const AtomicU32 as u64;
    while BROADCAST_WORD.load(Ordering::Acquire) == 0 {
        futex::wait(address, 0, None);
    }
}

/// Threads of the burst.
const BURST_THREADS: usize = 24;

static BURST_RELEASE: AtomicBool = AtomicBool::new(false);

/// Start a burst of short threads on an application processor and check that
/// every slot of the thread table comes back.
///
/// The first thread holds the processor until the others are queued, so they
/// all start one after another and no thread that was switched out runs between
/// them.
fn burst_test() -> bool {
    let Some(target) = (1..percpu::MAX_CPUS).find(|index| online(*index)) else {
        crate::kprintln!("SCHED burst SKIP one-processor");
        return true;
    };
    let finished_before = sched::finished_threads();
    let mut ids = [usize::MAX; BURST_THREADS];
    for (position, slot) in ids.iter_mut().enumerate() {
        let spawned = if position == 0 {
            sched::spawn_on_cpu(target, "gate", burst_gate, Priority::HIGHEST)
        } else {
            sched::spawn_on_cpu(target, "burst", burst_thread, Priority::DEFAULT)
        };
        let Ok(id) = spawned else {
            crate::kprintln!("SCHED burst FAILED: cannot create thread {}", position);
            return false;
        };
        *slot = id;
    }
    BURST_RELEASE.store(true, Ordering::Release);
    if !wait_for_threads(finished_before, BURST_THREADS) {
        crate::kprintln!("SCHED burst FAILED: the threads did not finish");
        return false;
    }

    // A slot comes back once its processor has switched away from the thread.
    let deadline = pit::ticks() + TEST_TIMEOUT_TICKS;
    loop {
        thread::reclaim_finished();
        let left = ids
            .iter()
            .filter(|id| thread::state(**id).is_some())
            .count();
        if left == 0 {
            break;
        }
        if pit::ticks() >= deadline {
            crate::kprintln!("SCHED burst FAILED: {} slots were not reclaimed", left);
            return false;
        }
        cpu::hlt();
    }
    crate::kprintln!("SCHED burst OK threads={} cpu={}", BURST_THREADS, target);
    true
}

fn burst_gate(_name: &'static str) {
    while !BURST_RELEASE.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }
}

fn burst_thread(_name: &'static str) {}

/// `true` when processor `index` takes threads.
fn online(index: usize) -> bool {
    percpu::get(index).is_some_and(|processor| processor.online.load(Ordering::Acquire))
}

/// Vector register rounds each thread of the isolation test runs.
const VECTOR_ROUNDS: usize = 40;

/// Spin iterations between loading a pattern and reading it back. Long enough
/// that the timer preempts the thread inside the window, many times over.
const VECTOR_SPIN: usize = 300_000;

static VECTOR_FAILED: AtomicBool = AtomicBool::new(false);
static VECTOR_CORRUPTED: AtomicUsize = AtomicUsize::new(0);

/// Check that a thread keeps its own vector registers across a context switch.
///
/// The kernel is built without SSE, so it never touches the vector registers
/// itself, and the registers of the thread that was running stay in the CPU
/// while the kernel switches to another thread. Unless the switch saves and
/// restores them, the second thread reads the pattern of the first. Two threads
/// of one priority load different patterns, spin long enough to be preempted
/// many times, and read the pattern back.
fn vector_test() -> bool {
    let finished_before = sched::finished_threads();
    let (Ok(first), Ok(second)) = (
        sched::spawn_with_priority("A", vector_thread_a, Priority::HIGHEST),
        sched::spawn_with_priority("B", vector_thread_b, Priority::HIGHEST),
    ) else {
        crate::kprintln!("SCHED vector FAILED: cannot create the threads");
        return false;
    };
    let finished = wait_for_threads(finished_before, 2);
    let corrupted = VECTOR_CORRUPTED.load(Ordering::Acquire);
    if !finished || VECTOR_FAILED.load(Ordering::Acquire) || corrupted != 0 {
        crate::kprintln!(
            "SCHED vector FAILED: finished={} corrupted_rounds={} of {}",
            finished,
            corrupted,
            2 * VECTOR_ROUNDS
        );
        for id in [first, second] {
            crate::kprintln!(
                "SCHED vector thread {} state {:?} cpu {:?} queue {:?}",
                id,
                thread::state(id),
                thread::cpu(id),
                sched::queue_of(id)
            );
        }
        return false;
    }
    crate::kprintln!("SCHED vector OK rounds={}", 2 * VECTOR_ROUNDS);
    true
}

fn vector_thread_a(_name: &'static str) {
    vector_rounds(0xA1A1_A1A1_A1A1_A1A1);
}

fn vector_thread_b(_name: &'static str) {
    vector_rounds(0xB2B2_B2B2_B2B2_B2B2);
}

/// Load `pattern` into `xmm0` and `xmm15`, and into `ymm1` when AVX is enabled,
/// spin, and count the rounds in which a register no longer holds it.
fn vector_rounds(pattern: u64) {
    let lanes = [pattern, !pattern];
    let wide = [
        pattern,
        !pattern,
        pattern ^ 0x00FF_00FF_00FF_00FF,
        !pattern ^ 1,
    ];
    let avx = rabbit_arch::vector::xcr0() & 0b100 != 0;
    // `zmm16` and `k1` are state that only AVX-512 has.
    let avx512 = rabbit_arch::vector::xcr0() & 0b1110_0000 == 0b1110_0000;
    let huge = [
        pattern,
        !pattern,
        pattern.rotate_left(8),
        pattern.rotate_left(16),
        pattern.rotate_left(24),
        pattern.rotate_left(32),
        pattern.rotate_left(40),
        pattern.rotate_left(48),
    ];
    let mask = pattern as u16;
    for _ in 0..VECTOR_ROUNDS {
        let mut back0 = [0u64; 2];
        let mut back15 = [0u64; 2];
        let mut back_wide = [0u64; 4];
        let mut back_huge = [0u64; 8];
        let mut back_mask = 0u32;
        if avx512 {
            // SAFETY: reads 64 bytes of `huge`. AVX-512 is enabled, as `xcr0`
            // says; the kernel never uses these registers, and the target has no
            // AVX-512, which is why they are not named as clobbers.
            unsafe {
                core::arch::asm!(
                    "vmovdqu64 zmm16, [{huge}]",
                    "kmovw k1, {mask:e}",
                    huge = in(reg) huge.as_ptr(),
                    mask = in(reg) u32::from(mask),
                    options(nostack, readonly),
                );
            }
        }
        if avx {
            // SAFETY: reads 32 bytes of `wide`. AVX is enabled, as `xcr0`
            // says; the kernel never uses `ymm1`, and the target has no AVX,
            // which is why the register is not named as a clobber.
            unsafe {
                core::arch::asm!(
                    "vmovups ymm1, [{wide}]",
                    wide = in(reg) wide.as_ptr(),
                    options(nostack, readonly),
                );
            }
        }
        // SAFETY: the instructions only read `lanes` and write the two output
        // arrays, each 16 bytes. The kernel never uses `xmm0` or `xmm15`, so no
        // register the compiler relies on is changed; the target has no SSE,
        // which is why the registers are not named as clobbers.
        unsafe {
            core::arch::asm!(
                "movups xmm0, [{lanes}]",
                "movups xmm15, [{lanes}]",
                lanes = in(reg) lanes.as_ptr(),
                options(nostack, readonly),
            );
        }
        for _ in 0..VECTOR_SPIN {
            core::hint::spin_loop();
        }
        // SAFETY: as above; the outputs are 16 byte arrays.
        unsafe {
            core::arch::asm!(
                "movups [{b0}], xmm0",
                "movups [{b15}], xmm15",
                b0 = in(reg) back0.as_mut_ptr(),
                b15 = in(reg) back15.as_mut_ptr(),
                options(nostack),
            );
        }
        if avx {
            // SAFETY: writes 32 bytes into `back_wide`; AVX is enabled.
            unsafe {
                core::arch::asm!(
                    "vmovups [{out}], ymm1",
                    out = in(reg) back_wide.as_mut_ptr(),
                    options(nostack),
                );
            }
        }
        if avx512 {
            // SAFETY: writes 64 bytes into `back_huge`; AVX-512 is enabled.
            unsafe {
                core::arch::asm!(
                    "vmovdqu64 [{out}], zmm16",
                    "kmovw {mask:e}, k1",
                    out = in(reg) back_huge.as_mut_ptr(),
                    mask = out(reg) back_mask,
                    options(nostack),
                );
            }
        }
        let wide_ok = !avx || back_wide == wide;
        let huge_ok = !avx512 || (back_huge == huge && back_mask == u32::from(mask));
        if back0 != lanes || back15 != lanes || !wide_ok || !huge_ok {
            VECTOR_CORRUPTED.fetch_add(1, Ordering::AcqRel);
        }
    }
}

/// Measure the delay between a futex wake and the woken thread running.
fn wakeup_test() -> bool {
    let finished_before = sched::finished_threads();
    let Ok(waiter) = sched::spawn_with_priority("W", wake_waiter, Priority::HIGHEST) else {
        crate::kprintln!("SCHED wakeup FAILED: cannot create the waiter");
        return false;
    };
    WAITER_ID.store(waiter, Ordering::Release);
    if sched::spawn_with_priority("K", wake_waker, Priority::HIGHEST).is_err() {
        crate::kprintln!("SCHED wakeup FAILED: cannot create the waker");
        return false;
    }

    let finished = wait_for_threads(finished_before, 2);
    if !finished || WAKE_FAILED.load(Ordering::Acquire) {
        crate::kprintln!("SCHED wakeup FAILED: the test did not complete");
        return false;
    }
    WAKE_DONE.load(Ordering::Acquire)
}

/// Measure how long a runnable thread waits for the slice in front of it.
fn slice_test() -> bool {
    let finished_before = sched::finished_threads();
    // Both before either runs: the runner outranks this thread, so a timer tick
    // between the two would leave the observer unborn while the runner waits
    // for it until the test gives up.
    let flags = sync::interrupt_save_disable();
    let runner = sched::spawn_with_priority("R", slice_runner, Priority::HIGHEST);
    let observer = sched::spawn_with_priority("O", slice_observer, Priority::HIGHEST);
    sync::interrupt_restore(flags);
    if runner.is_err() {
        crate::kprintln!("SCHED slice FAILED: cannot create the runner");
        return false;
    }
    if observer.is_err() {
        crate::kprintln!("SCHED slice FAILED: cannot create the observer");
        return false;
    }

    let finished = wait_for_threads(finished_before, 2);
    if !finished || SLICE_FAILED.load(Ordering::Acquire) {
        crate::kprintln!("SCHED slice FAILED: the test did not complete");
        return false;
    }
    SLICE_DONE.load(Ordering::Acquire)
}

/// Entry function of the thread that waits on the futex.
fn wake_waiter(_name: &'static str) {
    let address = &WAKE_WORD as *const AtomicU32 as u64;
    for iteration in 0..WAKE_TOTAL {
        // The waker stores `iteration + 1` before it wakes us, so the word
        // already holds the value of this iteration when the loop starts.
        let value = WAKE_WORD.load(Ordering::Acquire);
        let expected = iteration as u32;
        if iteration < WAKE_WARMUP {
            if futex::wait(address, expected, None) != 0 {
                WAKE_FAILED.store(true, Ordering::Release);
                return;
            }
            continue;
        }
        let result = futex::wait_stamped(address, expected, None, &WAKE_STAMP);
        let now = WAKE_STAMP.load(Ordering::Acquire);
        if result != 0 || value != expected || now == 0 {
            WAKE_FAILED.store(true, Ordering::Release);
            return;
        }
        let start = WAKE_START[iteration].load(Ordering::Acquire);
        WAKE_LATENCY[iteration - WAKE_WARMUP].store(
            clock::microseconds(now.wrapping_sub(start)),
            Ordering::Release,
        );
    }
}

/// Entry function of the thread that produces the wakeups.
fn wake_waker(_name: &'static str) {
    let address = &WAKE_WORD as *const AtomicU32 as u64;
    let waiter = WAITER_ID.load(Ordering::Acquire);
    let deadline = pit::ticks() + TEST_TIMEOUT_TICKS;

    for (iteration, start) in WAKE_START.iter().enumerate() {
        // A wakeup that lands before the waiter is registered would be lost,
        // so wait for the thread state the wait path sets last.
        while !thread_blocked(waiter) {
            if pit::ticks() >= deadline {
                WAKE_FAILED.store(true, Ordering::Release);
                return;
            }
            sched::yield_now();
        }

        // The stamp and the wake share one interrupt free section, so a
        // timer tick cannot land between them and charge the wake with the
        // rest of a slice.
        let flags = sync::interrupt_save_disable();
        WAKE_WORD.store(iteration as u32 + 1, Ordering::Release);
        start.store(cpu::read_tsc(), Ordering::Release);
        let woken = futex::wake(address, 1);
        sync::interrupt_restore(flags);
        if woken != 1 {
            WAKE_FAILED.store(true, Ordering::Release);
            return;
        }
    }

    report("wakeup", &WAKE_LATENCY, true);
    WAKE_DONE.store(true, Ordering::Release);
}

/// Entry function of the thread that burns a slice while the observer waits.
fn slice_runner(_name: &'static str) {
    let deadline = pit::ticks() + TEST_TIMEOUT_TICKS;
    for (start, seen) in SLICE_START.iter().zip(SLICE_SEEN.iter()) {
        start.store(cpu::read_tsc(), Ordering::Release);
        while !seen.load(Ordering::Acquire) {
            if pit::ticks() >= deadline {
                SLICE_FAILED.store(true, Ordering::Release);
                return;
            }
            core::hint::spin_loop();
        }
    }
}

/// Entry function of the already runnable thread that records its wait.
fn slice_observer(_name: &'static str) {
    let deadline = pit::ticks() + TEST_TIMEOUT_TICKS;
    for (start_slot, (latency_slot, seen)) in SLICE_START
        .iter()
        .zip(SLICE_LATENCY.iter().zip(SLICE_SEEN.iter()))
    {
        let start = loop {
            let start = start_slot.load(Ordering::Acquire);
            if start != 0 {
                break start;
            }
            if pit::ticks() >= deadline {
                SLICE_FAILED.store(true, Ordering::Release);
                SLICE_DONE.store(true, Ordering::Release);
                return;
            }
            sched::yield_now();
        };
        let now = cpu::read_tsc();
        latency_slot.store(
            clock::microseconds(now.wrapping_sub(start)),
            Ordering::Release,
        );
        seen.store(true, Ordering::Release);
        // Go back behind the runner: it then takes the CPU for its next slice.
        sched::yield_now();
    }

    report("slice", &SLICE_LATENCY, false);
    SLICE_DONE.store(true, Ordering::Release);
}

/// Print the minimum, median and maximum and check the wakeup limit.
///
/// `enforce` turns the limit into an assertion; the slice tail has no fixed
/// bound because it is bounded by the slice itself.
fn report(name: &str, samples: &[AtomicU64], enforce: bool) {
    let mut values = [0u64; WAKE_ITERATIONS];
    let count = samples.len();
    for (slot, sample) in values.iter_mut().zip(samples.iter()) {
        *slot = sample.load(Ordering::Acquire);
    }
    sort(&mut values[..count]);
    let min = values[0];
    let median = if count.is_multiple_of(2) {
        (values[count / 2 - 1] + values[count / 2]) / 2
    } else {
        values[count / 2]
    };
    let max = values[count - 1];
    crate::kprintln!(
        "SCHED {} us min={} median={} max={}",
        name,
        min,
        median,
        max
    );
    if enforce && max >= WAKE_LIMIT_US {
        // Firmware stops the processor when it wants to (an SMI), so on a PC
        // one late sample is no reason to leave someone without a shell.
        let strict = !tty::enabled();
        crate::kprintln!(
            "SCHED {} {}: max {} us is not below {} us",
            name,
            if strict { "FAILED" } else { "late" },
            max,
            WAKE_LIMIT_US
        );
        if strict {
            WAKE_FAILED.store(true, Ordering::Release);
        }
    }
}

/// Insertion sort of a small sample array, so the median needs no allocator.
fn sort(values: &mut [u64]) {
    for index in 1..values.len() {
        let mut position = index;
        while position > 0 && values[position - 1] > values[position] {
            values.swap(position - 1, position);
            position -= 1;
        }
    }
}

/// `true` while `id` is blocked in the futex wait path.
fn thread_blocked(id: usize) -> bool {
    let flags = sync::interrupt_save_disable();
    let blocked = thread::state(id) == Some(ThreadState::Blocked);
    sync::interrupt_restore(flags);
    blocked
}

/// Wait until `count` more threads retired, without spinning on the CPU.
///
/// The boot thread runs at the default priority, so the timer parks it here
/// while the high priority test threads run.
fn wait_for_threads(finished_before: usize, count: usize) -> bool {
    wait_until_finished(finished_before + count, TEST_TIMEOUT_TICKS)
}

/// Wait up to `ticks` until `total` threads have retired.
fn wait_until_finished(total: usize, ticks: u64) -> bool {
    let deadline = pit::ticks() + ticks;
    while sched::finished_threads() < total {
        if pit::ticks() >= deadline {
            // The threads can run, and finish, between the check of the loop
            // and this one, so the count is read again.
            return sched::finished_threads() >= total;
        }
        cpu::hlt();
    }
    true
}
