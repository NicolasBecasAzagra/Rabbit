// SPDX-License-Identifier: GPL-2.0-only
//! Tests of threads that run on several processors: how the work spreads, the
//! futex under contention and the memory calls while other threads use the same
//! address space.
//!
//! The threads share the thread local storage of their parent, so they do not
//! print, allocate or panic: they count what went wrong and the first thread
//! reports it.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::{
    exit_thread, futex_wait, map, memory, nanosleep, rabbit_clone, syscall, FUTEX_WAKE, MAP_FIXED,
    PAGE, PROT_READ, PROT_READ_WRITE, SYS_FUTEX, SYS_GETCPU, SYS_MPROTECT, SYS_MUNMAP,
    THREAD_FLAGS, THREAD_STACK,
};

const SYS_SCHED_GETAFFINITY: i64 = 204;
const SYS_SYSINFO: i64 = 99;
/// `ETIMEDOUT`, negated as the kernel returns it.
const ETIMEDOUT: i64 = -110;

/// Most threads one test runs at a time.
const WORKERS: usize = 16;
/// How long the first thread waits for the others before a test failed. A
/// wakeup that is lost ends here instead of hanging the boot.
const PATIENCE: Duration = Duration::from_secs(30);

/// The stacks of the workers, mapped once at a fixed address and reused. The
/// other ranges follow, each on a large page boundary.
const STACKS: usize = 0x20_0000_0000;
const REMAPPED: usize = STACKS + (16 << 20);
const PROTECTED: usize = REMAPPED + (4 << 20);
const SHARED: usize = PROTECTED + (4 << 20);
const CHURNED: usize = SHARED + (4 << 20);
const COMPUTED: usize = CHURNED + (4 << 20);

const CHURN_PAGES: usize = 16;
const COMPUTE_PAGES: usize = 4;
/// Threads that compute while another one maps and unmaps.
const COMPUTERS: usize = 3;

/// The word of each worker, which the kernel clears when the thread exits.
static DONE: [AtomicU32; WORKERS] = [const { AtomicU32::new(0) }; WORKERS];
/// Checks of the running test that did not hold.
static ERRORS: AtomicU32 = AtomicU32::new(0);

fn futex_wake(word: &AtomicU32) {
    let address = word.as_ptr() as usize;
    // SAFETY: the call reads no memory but the word, which is valid.
    unsafe { syscall(SYS_FUTEX, [address, FUTEX_WAKE, i32::MAX as usize, 0, 0, 0]) };
}

/// Sleep while `word` holds `expected`, for `timeout` at most.
fn futex_wait_for(word: &AtomicU32, expected: u32, timeout: Duration) -> i64 {
    let address = word.as_ptr() as usize;
    let request = [timeout.as_secs(), u64::from(timeout.subsec_nanos())];
    // SAFETY: the call reads the word and the sixteen bytes of `request`, which
    // are valid.
    unsafe {
        syscall(
            SYS_FUTEX,
            [
                address,
                0,
                expected as usize,
                request.as_ptr() as usize,
                0,
                0,
            ],
        )
    }
}

/// Sleep, without a timeout, until `word` reaches `value`.
fn wait_for(word: &AtomicU32, value: u32) {
    loop {
        let seen = word.load(Ordering::Acquire);
        if seen >= value {
            break;
        }
        futex_wait(word, seen);
    }
}

fn publish(word: &AtomicU32, value: u32) {
    word.store(value, Ordering::Release);
    futex_wake(word);
}

/// Count one thread in `word` and wake who waits for it.
fn arrive(word: &AtomicU32) {
    word.fetch_add(1, Ordering::AcqRel);
    futex_wake(word);
}

/// [`wait_for`] of the first thread, which gives up after [`PATIENCE`].
fn await_value(word: &AtomicU32, value: u32) -> bool {
    let start = Instant::now();
    loop {
        let seen = word.load(Ordering::Acquire);
        if seen >= value {
            return true;
        }
        if start.elapsed() > PATIENCE {
            return false;
        }
        futex_wait_for(word, seen, Duration::from_millis(100));
    }
}

/// Start worker `slot`, which gets the slot as its argument.
fn start(slot: usize, entry: extern "C" fn(usize) -> !) -> bool {
    let done = &DONE[slot];
    done.store(1, Ordering::Release);
    let top = (STACKS + (slot + 1) * THREAD_STACK) as u64;
    // SAFETY: the stack of the slot is mapped and its last thread has exited,
    // and the word lives as long as the program.
    unsafe { rabbit_clone(THREAD_FLAGS, top, entry, slot, done.as_ptr()) > 0 }
}

fn start_all(count: usize, entry: extern "C" fn(usize) -> !) -> bool {
    (0..count).all(|slot| start(slot, entry))
}

/// Wait for the first `count` workers to exit.
fn join_all(count: usize) -> bool {
    let start = Instant::now();
    DONE[..count].iter().all(|done| {
        while done.load(Ordering::Acquire) != 0 {
            if start.elapsed() > PATIENCE {
                return false;
            }
            futex_wait_for(done, 1, Duration::from_millis(100));
        }
        true
    })
}

fn current_processor() -> u32 {
    let mut cpu = u32::MAX;
    let address = &mut cpu as *mut u32 as usize;
    // SAFETY: the call writes the four bytes of `cpu`, which is valid.
    if unsafe { syscall(SYS_GETCPU, [address, 0, 0, 0, 0, 0]) } != 0 {
        return u32::MAX;
    }
    cpu
}

/// Processors the kernel places the threads of the program on.
pub fn processors() -> Option<usize> {
    let mut set = 0u64;
    let address = &mut set as *mut u64 as usize;
    // SAFETY: the call writes the eight bytes of `set`, which is valid.
    let size = unsafe { syscall(SYS_SCHED_GETAFFINITY, [0, 8, address, 0, 0, 0]) };
    (size == 8 && set != 0).then_some(set.count_ones() as usize)
}

/// What runs the program, from the signature of the hypervisor.
fn machine() -> String {
    // The leaf is read only and every x86-64 processor answers `cpuid`.
    #[allow(unused_unsafe)]
    // SAFETY: `cpuid` has no side effect.
    let leaf = unsafe { std::arch::x86_64::__cpuid(0x4000_0000) };
    let mut signature = Vec::new();
    for register in [leaf.ebx, leaf.ecx, leaf.edx] {
        signature.extend_from_slice(&register.to_le_bytes());
    }
    match signature.as_slice() {
        b"TCGTCGTCGTCG" => "QEMU TCG, an emulator".into(),
        other => String::from_utf8_lossy(other).trim_end_matches('\0').into(),
    }
}

/// Steps each thread of the scaling test computes.
const STEPS: u64 = 30_000_000;

static READY: AtomicU32 = AtomicU32::new(0);
static GO: AtomicU32 = AtomicU32::new(0);
static SUMS: [AtomicU64; WORKERS] = [const { AtomicU64::new(0) }; WORKERS];
static RAN_ON: [AtomicU32; WORKERS] = [const { AtomicU32::new(0) }; WORKERS];

fn checksum(seed: u64) -> u64 {
    let mut value = std::hint::black_box(seed);
    let mut sum = 0u64;
    for _ in 0..STEPS {
        value = value
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        sum = sum.wrapping_add(value >> 17);
    }
    sum
}

extern "C" fn scale_worker(slot: usize) -> ! {
    arrive(&READY);
    wait_for(&GO, 1);
    SUMS[slot].store(checksum(slot as u64), Ordering::Release);
    RAN_ON[slot].store(current_processor(), Ordering::Release);
    exit_thread()
}

/// Run `count` threads that all exist before the first one starts to work, and
/// time them from the start to the last exit.
fn timed(count: usize) -> Option<Duration> {
    READY.store(0, Ordering::Release);
    GO.store(0, Ordering::Release);
    (start_all(count, scale_worker) && await_value(&READY, count as u32)).then_some(())?;
    let begin = Instant::now();
    publish(&GO, 1);
    join_all(count).then_some(())?;
    Some(begin.elapsed())
}

/// Weak scaling: every thread does the work of the single one. The threads have
/// to be spread over the processors and get the sums one thread gets.
fn scale(processors: usize) -> Result<(), String> {
    let expected: Vec<u64> = (0..8).map(checksum).collect();
    let one = timed(1).ok_or("t1 did not end")?;
    for count in [2, 4, 8] {
        let all = timed(count).ok_or("tN did not end")?;
        let distinct = RAN_ON[..count]
            .iter()
            .fold(0u64, |set, cpu| {
                set | 1 << cpu.load(Ordering::Acquire).min(63)
            })
            .count_ones() as usize;
        let sums: Vec<u64> = SUMS[..count]
            .iter()
            .map(|sum| sum.load(Ordering::Acquire))
            .collect();
        if distinct != count.min(processors) || sums != expected[..count] {
            return Err(format!("n={count} distinct={distinct} sums={sums:x?}"));
        }
        let total = sums
            .iter()
            .fold(0u64, |total, sum| total.wrapping_add(*sum));
        println!(
            "SMP SCALE OK n={count} cpus={processors} distinct={distinct} checksum={total:#018x}"
        );
        println!(
            "SMP SCALE time n={count} t1_us={} tn_us={} t1/tn={:.2} on {}",
            one.as_micros(),
            all.as_micros(),
            one.as_secs_f64() / all.as_secs_f64(),
            machine()
        );
    }
    Ok(())
}

const COUNTERS: usize = 4;
const INCREMENTS: u64 = 20_000;
const TURNS: u32 = 2_000;
const BARRIER_THREADS: usize = WORKERS;
const GENERATIONS: u32 = 50;
const TIMERS: usize = 4;
const TIMEOUTS: u32 = 25;

/// A futex mutex: 0 is free, 1 is held and 2 is held with waiters.
static MUTEX: AtomicU32 = AtomicU32::new(0);
/// Read and written in two steps, so only the mutex keeps the count.
static COUNTER: AtomicU64 = AtomicU64::new(0);
static TURN: AtomicU32 = AtomicU32::new(0);
/// The word of the condition variable of [`turn_worker`].
static SIGNAL: AtomicU32 = AtomicU32::new(0);
static ARRIVED: AtomicU32 = AtomicU32::new(0);
static WAITING: AtomicU32 = AtomicU32::new(0);
static GENERATION: AtomicU32 = AtomicU32::new(0);
static UNTOUCHED: AtomicU32 = AtomicU32::new(0);
static EXPIRED: AtomicU32 = AtomicU32::new(0);

fn lock() {
    if MUTEX
        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
    {
        return;
    }
    while MUTEX.swap(2, Ordering::Acquire) != 0 {
        futex_wait(&MUTEX, 2);
    }
}

fn unlock() {
    if MUTEX.swap(0, Ordering::Release) == 2 {
        futex_wake(&MUTEX);
    }
}

extern "C" fn count_worker(_slot: usize) -> ! {
    for _ in 0..INCREMENTS {
        lock();
        let count = COUNTER.load(Ordering::Relaxed);
        std::hint::spin_loop();
        COUNTER.store(count + 1, Ordering::Relaxed);
        unlock();
    }
    exit_thread()
}

/// Two of these take turns through a condition variable.
extern "C" fn turn_worker(slot: usize) -> ! {
    for _ in 0..TURNS {
        lock();
        while TURN.load(Ordering::Relaxed) % 2 != slot as u32 {
            let seen = SIGNAL.load(Ordering::Acquire);
            unlock();
            futex_wait(&SIGNAL, seen);
            lock();
        }
        TURN.fetch_add(1, Ordering::Relaxed);
        SIGNAL.fetch_add(1, Ordering::Release);
        futex_wake(&SIGNAL);
        unlock();
    }
    exit_thread()
}

/// Nobody leaves a generation of the barrier before every thread reached it.
extern "C" fn barrier_worker(_slot: usize) -> ! {
    for round in 0..GENERATIONS {
        ARRIVED.fetch_add(1, Ordering::AcqRel);
        let generation = GENERATION.load(Ordering::Acquire);
        if WAITING.fetch_add(1, Ordering::AcqRel) == BARRIER_THREADS as u32 - 1 {
            WAITING.store(0, Ordering::Release);
            publish(&GENERATION, generation + 1);
        } else {
            wait_for(&GENERATION, generation + 1);
        }
        if ARRIVED.load(Ordering::Acquire) < (round + 1) * BARRIER_THREADS as u32 {
            ERRORS.fetch_add(1, Ordering::AcqRel);
        }
    }
    exit_thread()
}

extern "C" fn timeout_worker(_slot: usize) -> ! {
    for _ in 0..TIMEOUTS {
        if futex_wait_for(&UNTOUCHED, 0, Duration::from_millis(1)) == ETIMEDOUT {
            EXPIRED.fetch_add(1, Ordering::AcqRel);
        }
    }
    exit_thread()
}

/// A mutex, a condition variable, a barrier and timeouts over the futex calls.
fn futex_stress() -> Result<(), String> {
    ERRORS.store(0, Ordering::Release);
    let run = |count, entry, name: &str| {
        (start_all(count, entry) && join_all(count))
            .then_some(())
            .ok_or_else(|| format!("{name} did not end"))
    };
    run(COUNTERS, count_worker, "counter")?;
    run(2, turn_worker, "pingpong")?;
    run(BARRIER_THREADS, barrier_worker, "barrier")?;
    run(TIMERS, timeout_worker, "timeouts")?;
    let counter = COUNTER.load(Ordering::Acquire);
    let turns = TURN.load(Ordering::Acquire);
    let generations = GENERATION.load(Ordering::Acquire);
    let expired = EXPIRED.load(Ordering::Acquire);
    let errors = ERRORS.load(Ordering::Acquire);
    let line = format!(
        "counter={counter} pingpong={turns} barrier={generations} timeouts={expired} errors={errors}"
    );
    let held = counter == COUNTERS as u64 * INCREMENTS
        && turns == 2 * TURNS
        && generations == GENERATIONS
        && expired == TIMERS as u32 * TIMEOUTS
        && errors == 0;
    if !held {
        return Err(line);
    }
    println!("SMP FUTEX STRESS OK {line}");
    Ok(())
}

const REMAPS: u32 = 500;
const PROTECTS: u32 = 200;
const SHARED_ROUNDS: u32 = 100;
const SHARERS: usize = 8;
const CHURNS: usize = 200;

static PING: AtomicU32 = AtomicU32::new(0);
static PONG: AtomicU32 = AtomicU32::new(0);
static STOP: AtomicU32 = AtomicU32::new(0);

fn check(held: bool) {
    if !held {
        ERRORS.fetch_add(1, Ordering::AcqRel);
    }
}

fn load(address: usize) -> u64 {
    // SAFETY: the callers only read pages they have mapped.
    unsafe { std::ptr::read_volatile(address as *const u64) }
}

fn store(address: usize, value: u64) {
    // SAFETY: the callers only write pages they have mapped writable.
    unsafe { std::ptr::write_volatile(address as *mut u64, value) }
}

fn map_at(address: usize, length: usize) -> bool {
    map(address, length, MAP_FIXED) == address as i64
}

fn unmap(address: usize, length: usize) -> bool {
    memory(SYS_MUNMAP, address, length, 0) == 0
}

fn protect(address: usize, protection: usize) -> bool {
    memory(SYS_MPROTECT, address, PAGE, protection) == 0
}

/// Replace the page under the eyes of [`remap_reader`].
extern "C" fn remapper(_slot: usize) -> ! {
    for round in 1..=REMAPS {
        check(map_at(REMAPPED, PAGE));
        store(REMAPPED, u64::from(round));
        publish(&PING, round);
        wait_for(&PONG, round);
    }
    exit_thread()
}

/// Each round reads the page whose translation the last one cached.
extern "C" fn remap_reader(_slot: usize) -> ! {
    for round in 1..=REMAPS {
        wait_for(&PING, round);
        check(load(REMAPPED) == u64::from(round));
        publish(&PONG, round);
    }
    exit_thread()
}

extern "C" fn protector(_slot: usize) -> ! {
    for round in 1..=PROTECTS {
        check(protect(PROTECTED, PROT_READ));
        publish(&PING, 2 * round - 1);
        wait_for(&PONG, 2 * round - 1);
        check(protect(PROTECTED, PROT_READ_WRITE));
        publish(&PING, 2 * round);
        wait_for(&PONG, 2 * round);
        check(load(PROTECTED) == u64::from(round));
    }
    exit_thread()
}

/// Read the page while it is read only, and write it once it is not.
extern "C" fn protected_writer(_slot: usize) -> ! {
    for round in 1..=PROTECTS {
        wait_for(&PING, 2 * round - 1);
        check(load(PROTECTED) == u64::from(round - 1));
        publish(&PONG, 2 * round - 1);
        wait_for(&PING, 2 * round);
        store(PROTECTED, u64::from(round));
        publish(&PONG, 2 * round);
    }
    exit_thread()
}

/// Every thread writes its word of a page none of them has touched.
extern "C" fn sharer(slot: usize) -> ! {
    for round in 1..=SHARED_ROUNDS {
        wait_for(&PING, round);
        store(SHARED + 8 * slot, u64::from(round) << 8 | slot as u64);
        arrive(&PONG);
    }
    exit_thread()
}

fn churn_once() {
    let length = CHURN_PAGES * PAGE;
    check(map_at(CHURNED, length));
    for page in 0..CHURN_PAGES {
        let address = CHURNED + page * PAGE;
        check(load(address) == 0);
        store(address, address as u64);
        check(load(address) == address as u64);
    }
    check(unmap(CHURNED, length));
}

/// Fill the range of `slot` and read it back, `round` making the values new.
fn compute_once(slot: usize, round: u64) {
    let base = COMPUTED + slot * COMPUTE_PAGES * PAGE;
    let words = COMPUTE_PAGES * PAGE / 8;
    for word in 0..words {
        store(base + 8 * word, round.wrapping_add(word as u64));
    }
    let sum = (0..words).fold(0u64, |sum, word| sum.wrapping_add(load(base + 8 * word)));
    let count = words as u64;
    check(
        sum == round
            .wrapping_mul(count)
            .wrapping_add(count * (count - 1) / 2),
    );
}

/// Slot zero maps and unmaps while the others compute.
extern "C" fn churn_worker(slot: usize) -> ! {
    if slot == 0 {
        for _ in 0..CHURNS {
            churn_once();
        }
        STOP.store(1, Ordering::Release);
    } else {
        let mut round = 0;
        loop {
            compute_once(slot - 1, round);
            round += 1;
            if STOP.load(Ordering::Acquire) != 0 {
                break;
            }
        }
    }
    exit_thread()
}

/// Every mapping the stress test makes, made and used by one thread. It leaves
/// behind what never goes back: the page tables of the ranges.
fn alone() -> bool {
    let computed = COMPUTERS * COMPUTE_PAGES * PAGE;
    let pages = [REMAPPED, PROTECTED, SHARED].into_iter().all(|address| {
        let mapped = map_at(address, PAGE);
        if mapped {
            store(address, 1);
        }
        mapped && protect(address, PROT_READ) && unmap(address, PAGE)
    });
    churn_once();
    let mapped = map_at(COMPUTED, computed);
    if mapped {
        (0..COMPUTERS).for_each(|slot| compute_once(slot, 0));
    }
    pages && mapped && unmap(COMPUTED, computed)
}

/// Free physical memory in bytes.
fn free_memory() -> Option<u64> {
    let mut block = [0u64; 14];
    // SAFETY: the call writes the 112 bytes of a `struct sysinfo` into `block`,
    // which are valid.
    let result = unsafe { syscall(SYS_SYSINFO, [block.as_mut_ptr() as usize, 0, 0, 0, 0, 0]) };
    (result == 0).then_some(block[5])
}

/// The memory calls of one thread while others hold translations of the same
/// pages. Free memory afterwards is what one thread alone leaves.
fn shootdown_stress() -> Result<(), String> {
    ERRORS.store(0, Ordering::Release);
    let fail = |step: &str| format!("{step} errors={}", ERRORS.load(Ordering::Acquire));
    let end = |held: bool, step: &str| held.then_some(()).ok_or_else(|| fail(step));
    end(alone(), "single thread")?;
    // The threads of the earlier tests finish retiring.
    nanosleep(Duration::from_millis(50));
    let baseline = free_memory().ok_or("sysinfo")?;

    PING.store(0, Ordering::Release);
    PONG.store(0, Ordering::Release);
    end(
        start(0, remapper) && start(1, remap_reader) && join_all(2),
        "remap",
    )?;
    end(unmap(REMAPPED, PAGE), "remap unmap")?;

    PING.store(0, Ordering::Release);
    PONG.store(0, Ordering::Release);
    end(map_at(PROTECTED, PAGE), "protect map")?;
    end(
        start(0, protector) && start(1, protected_writer) && join_all(2),
        "protect",
    )?;
    end(unmap(PROTECTED, PAGE), "protect unmap")?;

    PING.store(0, Ordering::Release);
    PONG.store(0, Ordering::Release);
    end(start_all(SHARERS, sharer), "shared threads")?;
    for round in 1..=SHARED_ROUNDS {
        end(map_at(SHARED, PAGE), "shared map")?;
        publish(&PING, round);
        end(await_value(&PONG, round * SHARERS as u32), "shared")?;
        for slot in 0..SHARERS {
            check(load(SHARED + 8 * slot) == u64::from(round) << 8 | slot as u64);
        }
    }
    end(join_all(SHARERS) && unmap(SHARED, PAGE), "shared unmap")?;

    let computed = COMPUTERS * COMPUTE_PAGES * PAGE;
    STOP.store(0, Ordering::Release);
    end(map_at(COMPUTED, computed), "churn map")?;
    end(
        start_all(1 + COMPUTERS, churn_worker) && join_all(1 + COMPUTERS),
        "churn",
    )?;
    end(unmap(COMPUTED, computed), "churn unmap")?;
    end(ERRORS.load(Ordering::Acquire) == 0, "checks")?;

    // The last thread may still be on its way out.
    let start = Instant::now();
    let mut free = free_memory().ok_or("sysinfo")?;
    while free != baseline && start.elapsed() < Duration::from_secs(2) {
        nanosleep(Duration::from_millis(10));
        free = free_memory().ok_or("sysinfo")?;
    }
    if free != baseline {
        return Err(format!("free memory {baseline} before and {free} after"));
    }
    println!(
        "SMP SHOOTDOWN STRESS OK remap={REMAPS} protect={PROTECTS} shared={SHARED_ROUNDS}x{SHARERS} churn={CHURNS} memory=equal"
    );
    Ok(())
}

/// Run the three tests, and exit the program when one fails.
pub fn run() {
    let fail = |test: &str, why: String| -> ! {
        println!("SMP {test} FAIL {why}");
        std::process::exit(1)
    };
    let Some(processors) = processors() else {
        fail("SCALE", "sched_getaffinity".into());
    };
    let stacks = WORKERS * THREAD_STACK;
    if !map_at(STACKS, stacks) {
        fail("SCALE", "stacks".into());
    }
    // Every page of them is there before the free memory is measured.
    for page in (0..stacks).step_by(PAGE) {
        store(STACKS + page, 0);
    }
    if let Err(why) = scale(processors) {
        fail("SCALE", why);
    }
    if let Err(why) = futex_stress() {
        fail("FUTEX STRESS", why);
    }
    if let Err(why) = shootdown_stress() {
        fail("SHOOTDOWN STRESS", why);
    }
}
