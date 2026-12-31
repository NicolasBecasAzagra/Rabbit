// SPDX-License-Identifier: GPL-2.0-only
//! Preemptive priority scheduler with one run queue per processor (E3b).
//!
//! One address space, several processors: threads differ only in their kernel
//! stack, so a switch is a register exchange and a stack pointer change. Each
//! processor owns its run queue, its current thread, its slice counter and its
//! finished counter in [`crate::percpu::PerCpu`]. The timer handler of a
//! processor only touches that block, so the scheduling path needs no global
//! lock. The only cross processor operation is a wakeup that pushes a thread
//! into another processor's queue; it takes that queue's own lock and sends a
//! reschedule interrupt.
//!
//! ## Placement
//!
//! A thread of the user program is placed when it is created, on the processor
//! that holds the fewest of them, and it never moves: a wakeup goes back to the
//! processor it ran on.
//!
//! ## Policy
//!
//! Every thread carries a [`Priority`]. The scheduler runs the highest
//! priority that is runnable, and a lower priority never displaces a higher
//! one. All threads start at [`Priority::DEFAULT`], so the existing workloads
//! keep the round-robin behaviour they had. Two threads of the same priority
//! take turns: a switch pushes the thread that leaves the processor to the back
//! of its priority group, and the queue keeps arrival order inside the group.
//!
//! A thread keeps the processor for at most [`SLICE_TICKS`] timer interrupts.
//! The local APIC timer raises an interrupt every millisecond on every
//! processor, so a slice of two interrupts is two milliseconds.
//!
//! ## Wakeups
//!
//! A thread that makes another thread runnable preempts itself when the woken
//! thread has at least the priority of the running one and the thread belongs
//! to the same processor. When the woken thread belongs to another processor,
//! the thread is queued there and that processor receives a reschedule
//! interrupt, which also wakes it from its idle `hlt`.
//!
//! Preemption reuses the interrupt frame instead of copying it. When the timer
//! handler calls [`schedule`] it is running on the stack of the thread it
//! interrupted, above that thread's [`InterruptFrame`](crate::idt::InterruptFrame).
//! The switch saves the handler stack pointer into the thread context, so the
//! frame stays exactly where the CPU and the stubs put it. When the thread is
//! picked again, `rabbit_context_resume` returns to `schedule`, the handler
//! returns, and `iretq` restores the interrupted registers.

use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use rabbit_arch::cpu;
use rabbit_sched::{Context, Priority, RunQueue, Slice, ThreadState, MAX_THREADS};

use crate::percpu::{self, NO_THREAD};
use crate::sync;
use crate::thread;
use crate::thread::Start;

/// Length of one time slice in timer interrupts.
///
/// The local APIC timer raises an interrupt every millisecond, so two
/// interrupts are two milliseconds. A thread that never blocks keeps the
/// processor for at most this long; a shorter slice bounds the tail of a thread
/// that becomes runnable behind it.
pub const SLICE_TICKS: u64 = 2;

/// The turn of a thread whose program has `nice`: half a plain one when it gives
/// way, longer the more it is favoured. Coarser than the weights of Linux.
fn slice_for(nice: isize) -> u64 {
    match nice {
        1.. => SLICE_TICKS / 2,
        _ => SLICE_TICKS + nice.unsigned_abs() as u64 / 2,
    }
}

extern "C" {
    /// Save the first context into RDI and load the second from RSI.
    fn rabbit_context_switch(current: *mut Context, next: *const Context);
    /// One `ret` that resumes a switched-out thread on its own stack.
    fn rabbit_context_resume();
}

/// Slot of the boot thread in the thread table.
///
/// It is the thread that enters the user program. It never sits in the run
/// queue for long, because it serves the program until it exits.
const BOOT_THREAD: usize = 0;

/// Threads made by `clone` that each processor holds and that have not exited.
/// The boot thread runs the program too and counts on the first processor.
static ASSIGNED: [AtomicUsize; percpu::MAX_CPUS] =
    [const { AtomicUsize::new(0) }; percpu::MAX_CPUS];

/// Run the current processor's scheduler.
///
/// Called once on the boot processor, before interrupts are enabled. The
/// application processors reach their state through [`ap_start`].
pub fn init() {
    let processor = percpu::this();
    thread::install_boot();
    match thread::kernel_stack_top(BOOT_THREAD) {
        Some(top) if top != 0 => crate::gdt::set_kernel_stack(top),
        _ => thread::set_kernel_stack_top(
            BOOT_THREAD,
            crate::gdt::interrupt_stack_top(processor.index),
        ),
    }
    thread::set_cpu(BOOT_THREAD, processor.index);
    thread::set_on_cpu(BOOT_THREAD, Some(processor.index));
    processor.current.store(BOOT_THREAD, Ordering::Release);
    processor.idle_thread.store(BOOT_THREAD, Ordering::Release);
    processor.online.store(true, Ordering::Release);
}

/// Enter the idle loop of an application processor.
///
/// The thread table slot and its stack were installed by the boot processor
/// before the start up interrupt. The idle thread is never queued: it is the
/// context the processor runs when it has nothing else to do, and a switch to
/// real work pushes it back into the run queue like any other thread.
pub fn ap_start(index: usize) -> ! {
    let Some(processor) = percpu::get(index) else {
        cpu::halt_loop();
    };
    let idle = processor.idle_thread.load(Ordering::Acquire);
    if idle == NO_THREAD {
        cpu::halt_loop();
    }
    thread::set_on_cpu(idle, Some(index));
    if let Some(top) = thread::kernel_stack_top(idle) {
        crate::gdt::set_kernel_stack(top);
    }
    processor.current.store(idle, Ordering::Release);
    processor.online.store(true, Ordering::Release);

    cpu::enable_interrupts();
    // The boot processor waits for a first tick as the proof of life.
    while processor.heartbeat.load(Ordering::Acquire) == 0 {
        cpu::hlt();
    }
    // An idle processor has nothing to count: work arrives with an interrupt
    // from the processor that queued it, and [`schedule`] starts the timer
    // again. A tick a millisecond would wake a virtual processor for nothing,
    // and take the time of the other thread of its core.
    loop {
        cpu::disable_interrupts();
        if !processor.tick_stopped.swap(true, Ordering::Relaxed) {
            crate::lapic::stop_timer();
        }
        cpu::enable_interrupts_and_hlt();
    }
}

/// Create a thread at [`Priority::DEFAULT`] on the calling processor.
pub fn spawn(name: &'static str, entry: thread::EntryFn) -> Result<usize, thread::SpawnError> {
    spawn_with_priority(name, entry, Priority::DEFAULT)
}

/// Create a thread at an explicit priority on the calling processor.
pub fn spawn_with_priority(
    name: &'static str,
    entry: thread::EntryFn,
    priority: Priority,
) -> Result<usize, thread::SpawnError> {
    let flags = sync::interrupt_save_disable();
    let result = spawn_locked(name, entry, priority, percpu::this().index);
    sync::interrupt_restore(flags);
    result
}

/// Create a thread on a named processor.
///
/// A thread placed on another processor is queued there and the processor
/// receives a reschedule interrupt, so it does not wait for its next timer
/// tick when it is idle.
pub fn spawn_on_cpu(
    index: usize,
    name: &'static str,
    entry: thread::EntryFn,
    priority: Priority,
) -> Result<usize, thread::SpawnError> {
    let flags = sync::interrupt_save_disable();
    let target = if percpu::get(index).is_some_and(|cpu| cpu.online.load(Ordering::Acquire)) {
        index
    } else {
        percpu::this().index
    };
    let result = spawn_locked(name, entry, priority, target);
    sync::interrupt_restore(flags);
    result
}

fn spawn_locked(
    name: &'static str,
    entry: thread::EntryFn,
    priority: Priority,
    target: usize,
) -> Result<usize, thread::SpawnError> {
    // A finished thread owns no stack that is still in use once its processor
    // has switched away from it, so its slot can be recycled.
    thread::reclaim_finished();
    let id = thread::spawn(name, entry, priority)?;
    thread::set_cpu(id, target);
    if !push_to(target, id, priority) {
        thread::remove(id);
        return Err(thread::SpawnError::NoFreeSlot);
    }
    if target != percpu::this().index {
        reschedule(target);
    }
    Ok(id)
}

/// Processors the threads of the program are placed on, one bit each: the
/// online ones, or with the feature `single-cpu-user` the calling one alone,
/// which keeps every thread on the processor of the first.
pub fn user_processors() -> u64 {
    if cfg!(feature = "single-cpu-user") {
        return 1 << percpu::this().index;
    }
    (0..percpu::MAX_CPUS)
        .filter(|index| percpu::get(*index).is_some_and(|cpu| cpu.online.load(Ordering::Acquire)))
        .fold(0, |set, index| set | 1 << index)
}

/// Count one more user thread on the processor that holds the fewest, the
/// first of them when several do, and return it.
fn claim_processor() -> usize {
    let processors = user_processors();
    loop {
        let least = (0..percpu::MAX_CPUS)
            .filter(|index| processors & (1 << index) != 0)
            .map(|index| (index, ASSIGNED[index].load(Ordering::Acquire)))
            .min_by_key(|&(index, count)| count + usize::from(index == 0));
        let Some((target, count)) = least else {
            return percpu::this().index;
        };
        if ASSIGNED[target]
            .compare_exchange(count, count + 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return target;
        }
    }
}

/// The running user thread is exiting: it no longer counts for placement.
pub fn release_user_thread() {
    ASSIGNED[percpu::this().index].fetch_sub(1, Ordering::AcqRel);
}

/// Create a user thread from the `clone` system call.
///
/// The caller runs inside the system call with interrupts masked, which is the
/// critical section `spawn` needs. The child is queued on the processor with
/// the fewest threads of the program, and that processor is interrupted when it
/// is not the calling one.
pub fn spawn_user(
    name: &'static str,
    start: thread::UserStart,
    fs_base: u64,
    clear_child_tid: u64,
    kernel_gs_base: u64,
    publish: impl FnOnce(usize),
) -> Result<usize, thread::SpawnError> {
    thread::reclaim_finished();
    let id = thread::spawn_user(name, start, fs_base, clear_child_tid, kernel_gs_base)?;
    // Before the thread is in a queue, so it cannot run yet.
    publish(id);
    let target = claim_processor();
    thread::set_cpu(id, target);
    if !push_to(target, id, Priority::DEFAULT) {
        ASSIGNED[target].fetch_sub(1, Ordering::AcqRel);
        thread::remove(id);
        return Err(thread::SpawnError::NoFreeSlot);
    }
    if target != percpu::this().index {
        reschedule(target);
    }
    Ok(id)
}

/// Push `id` into the run queue of `target`.
fn push_to(target: usize, id: usize, priority: Priority) -> bool {
    let Some(processor) = percpu::get(target) else {
        return false;
    };
    let _guard = processor.lock_queue();
    // SAFETY: the guard owns the queue lock, and no borrow survives a switch.
    let queue = unsafe { processor.queue_mut() };
    queue.push(id, priority).is_ok()
}

/// Remove `id` from the run queue of `target`.
fn remove_from(target: usize, id: usize) -> bool {
    let Some(processor) = percpu::get(target) else {
        return false;
    };
    let _guard = processor.lock_queue();
    // SAFETY: the guard owns the queue lock.
    unsafe { processor.queue_mut() }.remove(id)
}

/// Run queue that currently holds `id`, for diagnostics.
pub fn queue_of(id: usize) -> Option<usize> {
    for index in 0..percpu::MAX_CPUS {
        let Some(processor) = percpu::get(index) else {
            continue;
        };
        let _guard = processor.lock_queue();
        // SAFETY: the guard owns the queue lock and the borrow ends before the
        // guard is dropped.
        if unsafe { processor.queue_mut() }.contains(id) {
            return Some(index);
        }
    }
    None
}

/// Send the reschedule interrupt to `target`.
fn reschedule(target: usize) {
    // The queue push must be visible to the target before the interrupt lands,
    // so the fence orders it ahead of the ICR write.
    core::sync::atomic::fence(Ordering::SeqCst);
    let Some(processor) = percpu::get(target) else {
        return;
    };
    let destination = processor.apic_id.load(Ordering::Acquire);
    crate::lapic::send_ipi(destination, crate::vectors::IPI_RESCHEDULE_VECTOR);
}

/// Identifier of the running thread on this processor, or `None`.
pub fn current_id() -> Option<usize> {
    let current = percpu::this().current.load(Ordering::Acquire);
    if current == NO_THREAD {
        None
    } else {
        Some(current)
    }
}

/// Stable token of the running execution context.
///
/// The token is unique across processors: the high half names the processor,
/// the low half the thread identifier plus one. Zero is the "lock is free"
/// value of [`crate::sync::IrqSpinLock`].
pub fn current_token() -> u64 {
    let processor = percpu::this().index as u64;
    match current_id() {
        Some(id) => (processor << 32) | (id as u64 + 1),
        None => (processor << 32) | 1,
    }
}

/// Number of threads that have returned from their entry function.
pub fn finished_threads() -> usize {
    let mut total = 0;
    for index in 0..percpu::MAX_CPUS {
        if let Some(processor) = percpu::get(index) {
            total += processor.finished.load(Ordering::Acquire);
        }
    }
    total
}

/// Give up the processor if another thread is runnable.
pub fn yield_now() {
    let flags = sync::interrupt_save_disable();
    schedule();
    sync::interrupt_restore(flags);
}

/// The threads that are only waiting for something: they hold the processor to
/// look again, not to work.
static WAITING: [AtomicBool; MAX_THREADS] = [const { AtomicBool::new(false) }; MAX_THREADS];

/// One turn of a wait that looks again instead of blocking: the other threads of
/// this processor run, and then it halts until an interrupt, but not while one of
/// them has work to do. A thread that halted in every turn of its wait took that
/// much from whoever was working.
///
/// `still_waiting` is asked again after the other threads ran. Called with
/// interrupts masked, which they are again on return: they open with the `hlt`,
/// so that the one awaited cannot slip in before it.
pub fn wait_turn(still_waiting: impl FnOnce() -> bool) {
    let Some(current) = current_id() else {
        return;
    };
    WAITING[current].store(true, Ordering::Relaxed);
    yield_now();
    if still_waiting() {
        let others_work = {
            let processor = percpu::this();
            // The idle loop of another processor than the first waits in the
            // queue, never picked: it has nothing to do. The one of the first is
            // the thread the kernel started, which runs the program.
            let idle = match processor.index {
                0 => NO_THREAD,
                _ => processor.idle_thread.load(Ordering::Acquire),
            };
            let _guard = processor.lock_queue();
            // SAFETY: the guard owns the queue lock.
            unsafe { processor.queue_mut() }
                .any(|id| id != idle && !WAITING[id].load(Ordering::Relaxed))
        };
        if others_work {
            // No halt, but what is pending is still taken: a processor that
            // only went round with interrupts masked would not answer a TLB
            // shootdown.
            cpu::enable_interrupts();
            core::hint::spin_loop();
        } else {
            cpu::enable_interrupts_and_hlt();
        }
        cpu::disable_interrupts();
    }
    WAITING[current].store(false, Ordering::Relaxed);
}

/// The threads that run or would if there were a processor for each: neither
/// blocked, nor in a turn of a wait, nor the idle loop of a processor.
pub fn busy_threads() -> usize {
    let idles = |id| {
        (1..percpu::MAX_CPUS).any(|index| {
            percpu::get(index).is_some_and(|cpu| {
                cpu.online.load(Ordering::Acquire) && cpu.idle_thread.load(Ordering::Acquire) == id
            })
        })
    };
    (0..MAX_THREADS)
        .filter(|&id| thread::state(id).is_some_and(ThreadState::is_runnable))
        .filter(|&id| !WAITING[id].load(Ordering::Relaxed) && !idles(id))
        .count()
}

/// Remove the running thread from the run queue and mark it blocked.
///
/// The thread keeps its stack and its processor identifier, so the wakeup
/// lands on the processor where it went to sleep.
pub fn block_current() {
    let flags = sync::interrupt_save_disable();
    if let Some(current) = current_id() {
        thread::set_cpu(current, percpu::this().index);
        remove_from(percpu::this().index, current);
        if thread::state(current).is_some_and(ThreadState::is_runnable) {
            thread::set_state(current, ThreadState::Blocked);
        }
    }
    sync::interrupt_restore(flags);
}

/// Put the calling thread back in the running state after a wait.
///
/// A thread that stops waiting on its own is still marked blocked, and one that
/// was woken before it left the processor is still queued. A running thread is
/// neither.
pub fn resume_current() {
    let flags = sync::interrupt_save_disable();
    if let Some(current) = current_id() {
        let processor = percpu::this();
        let _guard = processor.lock_queue();
        // SAFETY: the guard owns the queue lock.
        unsafe { processor.queue_mut() }.remove(current);
        thread::set_state(current, ThreadState::Running);
    }
    sync::interrupt_restore(flags);
}

/// Make a blocked thread runnable again.
///
/// `token` is the value [`current_token`] returned to the waiter. The thread is
/// queued on the processor where it blocked. When that is the calling
/// processor and the woken thread is at least as important, the caller gives up
/// the processor immediately instead of waiting for the next tick: that is the
/// short wakeup tail this milestone measures. A different processor receives a
/// reschedule interrupt instead.
pub fn wake_thread(token: u64) {
    let Some(id) = token.checked_sub(1) else {
        return;
    };
    let Ok(id) = usize::try_from(id & 0xffff_ffff) else {
        return;
    };
    let here = percpu::this().index;
    let flags = sync::interrupt_save_disable();
    let mut woken = None;
    let mut remote = None;
    let target = thread::cpu(id).unwrap_or(here);
    let target =
        if percpu::get(target).is_some_and(|processor| processor.online.load(Ordering::Acquire)) {
            target
        } else {
            here
        };
    // The claim is atomic: the state check and the transition to `Runnable`
    // happen under the thread table lock. A second processor that wakes the
    // same thread sees `Runnable` and leaves the queue alone. The queue of the
    // target is locked around the claim and the push, so the thread cannot put
    // itself back to running between the two and end up queued.
    if let Some(processor) = percpu::get(target) {
        let _guard = processor.lock_queue();
        if let Some(priority) = thread::claim_runnable(id) {
            // SAFETY: the guard owns the queue lock.
            if unsafe { processor.queue_mut() }.push(id, priority).is_ok() {
                thread::set_cpu(id, target);
                woken = Some(priority);
                if target != here {
                    remote = Some(target);
                }
            } else {
                thread::set_state(id, ThreadState::Blocked);
            }
        }
    }
    if let Some(target) = remote {
        reschedule(target);
    }
    if remote.is_none() && woken.is_some_and(preempts_current) {
        schedule();
    }
    sync::interrupt_restore(flags);
}

/// `true` when a woken thread at `priority` must displace the running thread.
fn preempts_current(priority: Priority) -> bool {
    let Some(current) = current_id() else {
        return false;
    };
    if !thread::state(current).is_some_and(ThreadState::is_runnable) {
        return false;
    }
    priority >= thread::priority(current).unwrap_or(Priority::DEFAULT)
}

/// Timer hook: count the tick and preempt the running thread when its slice
/// has expired.
///
/// Runs inside the local APIC timer handler, after the end of interrupt, with
/// interrupts disabled. The user subsystem keeps its timer driven wait
/// queue on the boot processor; only that processor scans it.
pub fn on_tick() {
    let processor = percpu::this();
    percpu::record_heartbeat();
    // SAFETY: the timer handler runs with interrupts disabled on this
    // processor, so this is the only access to its slice counter.
    let expired = unsafe { processor.slice_mut().tick() };
    if processor.index == 0 {
        if crate::pit::apic_timer_counts() {
            crate::pit::record_tick();
        }
        crate::user::on_tick();
    }
    if expired {
        schedule();
    }
}

/// Inter processor interrupt: run the scheduler on this processor.
///
/// Reached from the reschedule vector with interrupts disabled, after the end
/// of interrupt. A thread was placed in this processor's queue by another one.
pub fn on_ipi() {
    schedule();
}

/// Pick the next thread and switch to it.
///
/// Must run with interrupts disabled. If no thread can displace the running
/// one, it keeps the processor; a finished thread with nobody left to run stops
/// the processor instead of spinning in a stale context.
pub fn schedule() {
    let Some(current) = current_id() else {
        return;
    };
    // A stack that overflowed has already written over its neighbours: stop
    // here, with a name for it, and not at whatever breaks later.
    assert!(
        thread::stack_intact(current),
        "kernel stack overflow in thread {current}"
    );
    let processor = percpu::this();
    let current_state = thread::state(current);
    // A thread that can run again is only displaced by an entry of at least its
    // own priority. A blocked or finished thread lets any priority run.
    let current_slot = if current_state.is_some_and(ThreadState::is_runnable) {
        Some((
            current,
            thread::priority(current).unwrap_or(Priority::DEFAULT),
        ))
    } else {
        None
    };

    let next = {
        let _guard = processor.lock_queue();
        // SAFETY: the guard owns this processor's queue lock, and no borrow
        // survives a switch.
        let queue: &mut RunQueue = unsafe { processor.queue_mut() };
        match queue.pick_next(current_slot) {
            Some(next) if next != current => {
                // The thread that leaves the processor goes to the back of its
                // priority group unless it cannot run again.
                if let Some((_, priority)) = current_slot {
                    let _ = queue.push(current, priority);
                }
                queue.remove(next);
                Some(next)
            }
            _ => None,
        }
    };

    if let Some(next) = next {
        if processor.tick_stopped.swap(false, Ordering::Relaxed) {
            crate::lapic::resume_timer();
            crate::user::cputime::resumed();
        }
        if current_slot.is_some() {
            thread::set_state(current, ThreadState::Runnable);
        }
        thread::set_state(next, ThreadState::Running);
        thread::set_on_cpu(next, Some(processor.index));
        // Said before the switch loads it, so that a shootdown that does not
        // see it yet edited the tables before this processor reads them.
        if let Some(root) = thread::root(next).filter(|root| *root != 0) {
            processor.root.store(root, Ordering::SeqCst);
        }
        processor.current.store(next, Ordering::Release);
        processor
            .space
            .store(thread::space(next).unwrap_or(0), Ordering::Release);
        processor
            .process
            .store(thread::process(next).unwrap_or(0), Ordering::Release);
        // How long it may keep the processor goes by the `nice` of its program.
        let ticks = slice_for(crate::user::nice_of(thread::process(next).unwrap_or(0)));
        // SAFETY: interrupts are disabled and the counter is not borrowed
        // anywhere, so this is the only access.
        unsafe { *processor.slice_mut() = Slice::new(ticks) };

        let (Some(old_context), Some(new_context)) = (
            thread::context_mut_ptr(current),
            thread::context_mut_ptr(next),
        ) else {
            lost_thread(current, next);
        };
        let (Some(old_vector), Some(new_vector)) = (
            thread::vector_mut_ptr(current),
            thread::vector_mut_ptr(next),
        ) else {
            lost_thread(current, next);
        };

        // The kernel never uses the vector registers, so the registers of the
        // thread that leaves are still in the CPU and the next thread would
        // read them. Save them into the area of the thread that leaves, and
        // load the area of the one that runs. Both happen here, before the
        // switch, because the thread that resumes after it is a different one.
        // SAFETY: both pointers refer to areas in the static thread table,
        // interrupts are disabled, and the mode was enabled on every processor
        // before its first thread ran.
        unsafe {
            rabbit_arch::vector::save(old_vector);
            rabbit_arch::vector::restore(new_vector);
        }

        // The CPU installs `rsp0` on the next interrupt from ring 3 and the
        // system call stub loads the same field, so it must name the stack of
        // the thread that is about to run. `IA32_FS_BASE` is per thread too,
        // because each user thread has its own thread local storage block.
        if let Some(top) = thread::kernel_stack_top(next) {
            crate::gdt::set_kernel_stack(top);
        }
        if let Some(base) = thread::fs_base(next) {
            crate::user::load_fs_base(base);
        }
        // The user stack slot is per processor, but a thread that blocked
        // inside a system call must return to its own stack; give it its saved
        // value.
        crate::user::install_user_stack(thread::user_stack(next));

        // Both `GS` bases name the block of the processor the thread runs on.
        // A migrating thread must not resume with the block of its previous
        // processor, so the values are rewritten before every switch.
        // SAFETY: the context belongs to `next`, which is not running on any
        // other processor, and interrupts are disabled here.
        unsafe {
            (*new_context).gs_base = processor.base();
            (*new_context).kernel_gs_base = processor.base();
        }

        // SAFETY: both pointers refer to contexts in the static thread table,
        // interrupts are disabled, and the switch restores the callee saved
        // registers it overwrites. The resume address is written first because
        // the assembly does not save RIP: `rabbit_context_resume` pops the
        // return address of this call and continues in this function.
        unsafe {
            (*old_context).rip = rabbit_context_resume as *const () as usize as u64;
            processor.record_departure(current);
            rabbit_context_switch(old_context, new_context);
        }

        // Control returns here only when another thread switches back to this
        // one. Every thread that left this processor while it was away is no
        // longer on it, so its slot may be reclaimed. There can be more than
        // one, which is why the departures are kept in a ring.
        processor.take_departures(|out| thread::set_on_cpu(out, None));
    }
}

/// Stop with a clear report when the table and the current identifier disagree.
#[cold]
fn lost_thread(current: usize, next: usize) -> ! {
    crate::kprintln!(
        "Rabbit: scheduler FAILED: context missing for thread {} -> {} (current cpu {:?} on_cpu {:?} queue {:?}; next cpu {:?} on_cpu {:?} queue {:?})",
        current,
        next,
        thread::cpu(current),
        thread::on_cpu(current),
        queue_of(current),
        thread::cpu(next),
        thread::on_cpu(next),
        queue_of(next)
    );
    crate::console::console().flush();
    crate::debug_exit::exit(crate::debug_exit::EXIT_SCHEDULER_FAILED)
}

/// Entry point a new thread reaches through the assembly trampoline.
///
/// `id` arrives in R12 and names the thread table slot. A kernel thread calls
/// its entry function and retires when it returns; a user thread enters ring 3
/// and never comes back through this path.
#[no_mangle]
pub extern "C" fn rabbit_thread_start(id: usize) {
    // The first run of a thread does not return into `schedule`, so it takes
    // the departures here, with interrupts still disabled by the switch.
    percpu::this().take_departures(|out| thread::set_on_cpu(out, None));
    cpu::enable_interrupts();
    match thread::entry(id) {
        Some(entry) if entry.id == id => match entry.start {
            Start::Kernel { function, name } => function(name),
            Start::User(start) => crate::user::enter_thread(start),
        },
        _ => {
            crate::kprintln!("Rabbit: scheduler FAILED: thread {} does not exist", id);
            crate::console::console().flush();
            cpu::halt_loop();
        }
    }
}

/// Give up the processor for a thread that is finished. It can be the only one
/// that could run, with the others waiting for a time or for another processor:
/// it halts here, with interrupts open, until one of them is queued. The halt is
/// not inside [`schedule`], which the timer calls: each tick would halt again on
/// top of the last one until the stack overflowed.
fn leave_for_good() -> ! {
    loop {
        schedule();
        cpu::enable_interrupts_and_hlt();
        cpu::disable_interrupts();
    }
}

/// Retirement path the assembly trampoline returns into.
///
/// Marks the thread finished, counts it on this processor and schedules; the
/// finished thread is never selected again, so this never returns.
#[no_mangle]
pub extern "C" fn rabbit_thread_completed() -> ! {
    let _flags = sync::interrupt_save_disable();
    if let Some(current) = current_id() {
        thread::set_state(current, ThreadState::Finished);
        percpu::this().finished.fetch_add(1, Ordering::Release);
    }
    leave_for_good()
}

/// Retire the calling thread after its exit system call.
pub fn retire_current() -> ! {
    let _flags = sync::interrupt_save_disable();
    if let Some(current) = current_id() {
        thread::set_state(current, ThreadState::Finished);
        percpu::this().finished.fetch_add(1, Ordering::Release);
    }
    leave_for_good()
}
