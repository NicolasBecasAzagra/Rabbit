// SPDX-License-Identifier: GPL-2.0-only
//! Futex wait queue.
//!
//! A `FUTEX_WAIT` blocks the calling thread until another thread stores a new
//! value at the futex word and calls `FUTEX_WAKE`, or until the timeout
//! expires. The queue is a fixed size array, because the wait path must not
//! allocate: a thread that is going to sleep cannot be holding the heap lock.
//!
//! Every entry is keyed by the address of the futex word and by the identifier
//! of the waiting thread. The producer only needs the address: `FUTEX_WAKE`
//! wakes up to the requested number of threads that wait on that word.
//!
//! ## Locking
//!
//! The table is behind one spinlock, shared by every processor. The check of
//! the futex word, the change of the thread state and the insertion of the
//! waiter happen while it is held, in that order: a waiter a `FUTEX_WAKE` can
//! see is already blocked and out of its run queue, so the wakeup is not lost.
//! The lock is dropped before a thread is woken. The sleeping loop runs with
//! interrupts enabled again, so the timer keeps ticking and the timeout can
//! expire.

use core::cell::UnsafeCell;
use core::sync::atomic::Ordering;

use rabbit_arch::cpu;
use rabbit_sched::MAX_THREADS;

use crate::clock;
use crate::sched;
use crate::sync::{self, IrqSpinLock};

use super::errno::{EAGAIN, EFAULT, EINTR, ETIMEDOUT};
use super::syscall;

/// Maximum number of threads that can wait on a futex at the same time.
const MAX_WAITERS: usize = MAX_THREADS;

/// One blocked thread.
#[derive(Clone, Copy)]
struct Waiter {
    /// Address of the futex word.
    address: u64,
    /// Address space the word is in: two processes have the same addresses.
    space: usize,
    /// Slot of the process the thread belongs to.
    process: usize,
    /// Thread token reported by [`crate::sched::current_token`].
    thread: u64,
    /// Uptime in nanoseconds at which the wait gives up, zero for no timeout.
    deadline: u64,
    /// The clock reached `deadline` and the waiter must report `ETIMEDOUT`.
    expired: bool,
    /// A slot that is in use.
    active: bool,
}

const EMPTY: Waiter = Waiter {
    address: 0,
    space: 0,
    process: 0,
    thread: 0,
    deadline: 0,
    expired: false,
    active: false,
};

struct Table(UnsafeCell<[Waiter; MAX_WAITERS]>);

// SAFETY: the table is only reached while [`TABLE_LOCK`] is held.
unsafe impl Sync for Table {}

static TABLE: Table = Table(UnsafeCell::new([EMPTY; MAX_WAITERS]));

/// Serialises the waiter table between processors. The thread table and the run
/// queue locks are taken inside it, never the other way round.
static TABLE_LOCK: IrqSpinLock = IrqSpinLock::new("futex table");

/// Exclusive view of the table.
///
/// # Safety
///
/// The caller must hold [`TABLE_LOCK`] and must not keep the borrow after it
/// drops it.
unsafe fn table() -> &'static mut [Waiter; MAX_WAITERS] {
    // SAFETY: the caller upholds the exclusivity rule stated above.
    unsafe { &mut *TABLE.0.get() }
}

/// `FUTEX_WAIT`: block until the futex word changes or the timeout expires.
///
/// The word at `address` is read with the table locked; the wait fails with
/// `EAGAIN` when it does not match `expected`, which is what makes the
/// operation race free.
///
/// `timeout` is an optional duration in nanoseconds, already converted from
/// the `struct timespec` the program passed.
pub fn wait(address: u64, expected: u32, timeout: Option<u64>) -> i64 {
    wait_inner(address, expected, timeout, None)
}

/// [`wait`] that records the time stamp of the successful wake.
///
/// The scheduler self test needs the time at which the waiter noticed the
/// wakeup, before a pending timer interrupt can run, so the measured tail is
/// the wakeup and not the interrupt that happened to arrive after it.
pub fn wait_stamped(
    address: u64,
    expected: u32,
    timeout: Option<u64>,
    stamp: &core::sync::atomic::AtomicU64,
) -> i64 {
    wait_inner(address, expected, timeout, Some(stamp))
}

fn wait_inner(
    address: u64,
    expected: u32,
    timeout: Option<u64>,
    stamp: Option<&core::sync::atomic::AtomicU64>,
) -> i64 {
    let caller_flags = sync::interrupt_save_disable();

    let thread = sched::current_token();
    let deadline = match timeout {
        // Read from the clock: a count of 10 ms ticks would round a short
        // wait up to the next one.
        Some(nanoseconds) => clock::uptime_nanoseconds()
            .saturating_add(nanoseconds)
            .max(1),
        None => 0,
    };

    // Before the table lock: it takes the one of the mappings.
    read_word(address);
    let key = key_of(address);
    let refused = {
        let _guard = TABLE_LOCK.lock();
        // SAFETY: the guard owns the table lock and the borrow ends with it.
        let waiters = unsafe { table() };
        // A thread of a program that is exiting does not go to sleep.
        if syscall::exit_requested() {
            Some(0)
        } else if super::signal::deliverable() {
            Some(EINTR)
        } else if read_word(address).is_none() {
            Some(EFAULT)
        } else if read_word(address) != Some(expected) {
            Some(EAGAIN)
        } else if let Some(index) = waiters.iter().position(|waiter| !waiter.active) {
            sched::block_current();
            waiters[index] = Waiter {
                address: key.1,
                space: key.0,
                process: super::process::current_slot(),
                thread,
                deadline,
                expired: false,
                active: true,
            };
            None
        } else {
            Some(EAGAIN)
        }
    };
    if let Some(result) = refused {
        sync::interrupt_restore(caller_flags);
        return result;
    }

    // Let a runnable thread take the CPU immediately instead of waiting for
    // the next timer tick: a wakeup that arrived before the block is already
    // queued, and a waker that blocks right after its `FUTEX_WAKE` should hand
    // the CPU to the waiter without a full time slice of delay.
    sched::yield_now();

    // `yield_now` returns with interrupts disabled, so the first check after a
    // wakeup runs before a pending timer interrupt. The stamp the self test
    // asks for is taken here, then the caller's own flag state is restored.
    loop {
        // Interrupts stay disabled from the block path through this check, so a
        // pending timer cannot postpone the wakeup stamp or the return.
        let _flags = sync::interrupt_save_disable();
        let finished = {
            let _guard = TABLE_LOCK.lock();
            // SAFETY: the guard owns the table lock and the borrow ends with it.
            let waiters = unsafe { table() };
            let index = waiters
                .iter()
                .position(|waiter| waiter.active && waiter.thread == thread);
            match index {
                // `FUTEX_WAKE` removed the entry: the wakeup succeeded.
                None => Some(0),
                Some(index) => {
                    let expired = waiters[index].expired;
                    // A store to the futex word without a wake is not supposed
                    // to end the wait on Linux, but treating it as a wakeup is
                    // harmless: the futex contract already allows a spurious
                    // return, and it lets a program that never calls
                    // `FUTEX_WAKE` make progress.
                    let word = read_word(address);
                    let changed = word != Some(expected);
                    let signalled = super::signal::deliverable();
                    if word.is_none() || expired || changed || syscall::interrupted() {
                        waiters[index] = EMPTY;
                        // The page went away under the wait (another thread
                        // unmapped it): the call fails, and the kernel lives.
                        Some(if word.is_none() {
                            EFAULT
                        } else if expired {
                            ETIMEDOUT
                        } else if signalled && !changed && !syscall::exit_requested() {
                            EINTR
                        } else {
                            0
                        })
                    } else {
                        // A wakeup meant for an earlier wait made the thread
                        // runnable.
                        sched::block_current();
                        None
                    }
                }
            }
        };
        if let Some(result) = finished {
            if let Some(slot) = stamp {
                slot.store(cpu::read_tsc(), Ordering::Release);
            }
            sched::resume_current();
            sync::interrupt_restore(caller_flags);
            return result;
        }

        // Sleep until the next timer tick or a wakeup; the loop rechecks.
        cpu::enable_interrupts();
        cpu::hlt();
    }
}

/// Timer hook: wake the waiters whose timeout has expired.
///
/// Runs from the timer interrupt with interrupts masked. The waiter only
/// marks the entry, because a thread that is off the CPU cannot notice its own
/// deadline: the tick has to make it runnable, and the wait loop reports
/// `ETIMEDOUT` when it runs again.
pub fn on_tick() {
    let flags = sync::interrupt_save_disable();
    let mut tokens = [0u64; MAX_WAITERS];
    let mut expired = 0;
    {
        let _guard = TABLE_LOCK.lock();
        // SAFETY: the guard owns the table lock and the borrow ends before a
        // woken thread runs.
        let waiters = unsafe { table() };
        let now = clock::uptime_nanoseconds();
        for waiter in waiters.iter_mut() {
            if waiter.active && !waiter.expired && waiter.deadline != 0 && now >= waiter.deadline {
                waiter.expired = true;
                tokens[expired] = waiter.thread;
                expired += 1;
            }
        }
    }
    for token in tokens[..expired].iter().copied() {
        sched::wake_thread(token);
    }
    sync::interrupt_restore(flags);
}

/// `FUTEX_WAKE`: make up to `count` waiters on `address` runnable.
///
/// Returns the number of threads that were woken.
pub fn wake(address: u64, count: u64) -> i64 {
    wake_matching(Some(address), count)
}

/// Wake every waiter, so the threads of an exiting program see that it exits.
pub(super) fn wake_all() {
    wake_matching(None, u64::MAX);
}

/// Let the waiters of the process in `slot` look again: a signal or the end of
/// the process is theirs to see. Their entries stay, so one with nothing to do
/// goes back to sleep.
pub(super) fn wake_process(slot: usize) {
    let flags = sync::interrupt_save_disable();
    let mut tokens = [0u64; MAX_WAITERS];
    let mut found = 0;
    {
        let _guard = TABLE_LOCK.lock();
        // SAFETY: the guard owns the table lock and the borrow ends with it.
        let waiters = unsafe { table() };
        for waiter in waiters.iter() {
            if waiter.active && waiter.process == slot {
                tokens[found] = waiter.thread;
                found += 1;
            }
        }
    }
    for token in tokens[..found].iter().copied() {
        sched::wake_thread(token);
    }
    sync::interrupt_restore(flags);
}

fn wake_matching(address: Option<u64>, count: u64) -> i64 {
    let key = address.map(key_of);
    let flags = sync::interrupt_save_disable();
    let mut tokens = [0u64; MAX_WAITERS];
    let mut woken = 0usize;
    {
        let _guard = TABLE_LOCK.lock();
        // SAFETY: the guard owns the table lock. The lock is dropped before a
        // thread is woken: `wake_thread` may preempt the caller, and the woken
        // thread may enter this table on its own wait path.
        let waiters = unsafe { table() };
        for waiter in waiters.iter_mut() {
            if woken >= MAX_WAITERS {
                break;
            }
            if woken as u64 >= count {
                break;
            }
            if !waiter.active || key.is_some_and(|key| (waiter.space, waiter.address) != key) {
                continue;
            }
            tokens[woken] = waiter.thread;
            woken += 1;
            *waiter = EMPTY;
        }
    }
    for token in tokens[..woken].iter().copied() {
        sched::wake_thread(token);
    }

    sync::interrupt_restore(flags);
    i64::try_from(woken).unwrap_or(i64::MAX)
}

/// What tells one futex word from another: the address space and the address,
/// since two processes have the same addresses, or the physical address for
/// shared memory, which processes meet on.
fn key_of(address: u64) -> (usize, u64) {
    /// No address space is at this address.
    const SHARED_MEMORY: usize = 1;
    if address >= rabbit_elf::USER_SPACE_END {
        return (0, address);
    }
    match super::vm::shared_physical(address) {
        Some(physical) => (SHARED_MEMORY, physical),
        None => (super::space::current() as *const _ as usize, address),
    }
}

/// Read the futex word, or `None` when its page is not there: another thread can
/// unmap it while this one sleeps.
fn read_word(address: u64) -> Option<u32> {
    if address >= rabbit_elf::USER_SPACE_END {
        // The self tests of the scheduler wait on a word of the kernel.
        // SAFETY: only kernel code passes such an address, with a live word.
        return Some(unsafe { (address as *const u32).read_volatile() });
    }
    syscall::read_user_u32(address)
}
