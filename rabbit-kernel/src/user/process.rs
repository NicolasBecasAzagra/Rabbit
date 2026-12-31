// SPDX-License-Identifier: GPL-2.0-only
//! The table of processes.
//!
//! Issue 16, step P0.5 of `docs/PROCESSES.md`. Until now the kernel knew one
//! program: `getpid` said 1 and the state of `exit_group` was one static. A
//! process is a slot of this table with a number, the number of its parent and
//! the state `exit_group` sets, and each thread records the slot it belongs to
//! (inherited from its creator, copied to the processor block by the switch, as
//! the address space is). There is still only the first process, so nothing a
//! program can see has changed.

use core::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, AtomicU8, AtomicUsize, Ordering};

/// Number of processes the table holds, the first one included.
pub const MAX_PROCESSES: usize = 64;
// The processes that hold a device are kept as the bits of one word.
const _: () = assert!(MAX_PROCESSES <= 64);

/// Set in the state of a process by its first `exit_group`, with the status of
/// the process in the low byte.
pub const GROUP_EXITING: u64 = 1 << 8;

/// The slot belongs to nobody.
const FREE: u8 = 0;
/// The process has threads that run.
const RUNNING: u8 = 1;
/// All its threads ended and its parent has not collected the status.
const ZOMBIE: u8 = 2;
/// One `wait4` took the zombie and is reading its status.
const REAPING: u8 = 3;

/// Set with [`GROUP_EXITING`] when a signal ended the process: the low byte is
/// the signal, not an exit code.
pub const KILLED: u64 = 1 << 9;

/// One slot. A pid is the slot index plus one; zero in `parent` means the slot
/// is free or is the first process.
struct Slot {
    /// [`FREE`], [`RUNNING`] or [`ZOMBIE`]. The first slot is never made or
    /// reaped: it is the program the kernel started.
    state: AtomicU8,
    /// Pid of the parent, zero for the first process.
    parent: AtomicUsize,
    /// Process group and session, as pids. Zero in the first slot means its
    /// own: nothing made it.
    group: AtomicUsize,
    session: AtomicUsize,
    /// How many processes the slot has held, so that one that waits for a
    /// child does not take the next one in the slot for it.
    generation: AtomicU64,
    /// Set when the process started another program: a parent that waits for a
    /// `CLONE_VFORK` child goes on from here.
    released: AtomicBool,
    /// Threads of the process that have not ended.
    threads: AtomicUsize,
    /// `nice`, from -20, the most favoured, to 19.
    nice: AtomicIsize,
    /// The signal that stopped the process, zero while it may run.
    stopped: AtomicU64,
    /// A stop or a continuation that `wait4` has not told the parent, as a
    /// wait status, zero when there is none.
    news: AtomicU64,
    /// Wait status of a zombie, as `wait4` reports it: the exit code shifted
    /// left by eight bits.
    status: AtomicU64,
    /// [`GROUP_EXITING`] and the status once the process is exiting, else zero.
    group_exit: AtomicU64,
}

impl Slot {
    const fn new() -> Self {
        Self {
            state: AtomicU8::new(FREE),
            parent: AtomicUsize::new(0),
            group: AtomicUsize::new(0),
            session: AtomicUsize::new(0),
            generation: AtomicU64::new(0),
            released: AtomicBool::new(false),
            // The first process has its boot thread; the others start with the
            // one `create` counts.
            threads: AtomicUsize::new(1),
            nice: AtomicIsize::new(0),
            stopped: AtomicU64::new(0),
            news: AtomicU64::new(0),
            status: AtomicU64::new(0),
            group_exit: AtomicU64::new(0),
        }
    }
}

static TABLE: [Slot; MAX_PROCESSES] = [const { Slot::new() }; MAX_PROCESSES];

/// Slot of the process the running thread belongs to.
pub fn current_slot() -> usize {
    crate::percpu::this().process.load(Ordering::Acquire)
}

/// Process number of the running thread, one based like Linux.
pub fn current_pid() -> usize {
    current_slot() + 1
}

/// Process number of the parent of the running process, zero for the first.
pub fn current_ppid() -> usize {
    let index = current_slot();
    let parent = TABLE
        .get(index)
        .map_or(0, |slot| slot.parent.load(Ordering::Acquire));
    // An orphan answers the first process, as on Linux.
    if parent == 0 && index != 0 {
        1
    } else {
        parent
    }
}

fn group_of(slot: usize) -> usize {
    match TABLE[slot].group.load(Ordering::Acquire) {
        0 => 1,
        group => group,
    }
}

fn session_of(slot: usize) -> usize {
    match TABLE[slot].session.load(Ordering::Acquire) {
        0 => 1,
        session => session,
    }
}

/// The slot of the live or zombie process `pid`, zero meaning the caller.
fn slot_of(pid: usize) -> Option<usize> {
    let slot = match pid {
        0 => current_slot(),
        pid => pid - 1,
    };
    exists(slot).then_some(slot)
}

fn exists(slot: usize) -> bool {
    // The first slot is never made: it is the program the kernel started.
    slot == 0
        || TABLE
            .get(slot)
            .is_some_and(|slot| slot.state.load(Ordering::Acquire) != FREE)
}

/// The slots of the processes in `group`, ended and not collected ones too.
fn members(group: usize) -> impl Iterator<Item = usize> {
    (0..MAX_PROCESSES).filter(move |&slot| exists(slot) && group_of(slot) == group)
}

/// The process group of `pid`, zero meaning the caller.
pub fn group_id(pid: usize) -> Option<usize> {
    slot_of(pid).map(group_of)
}

/// The session of `pid`, zero meaning the caller.
pub fn session_id(pid: usize) -> Option<usize> {
    slot_of(pid).map(session_of)
}

/// Why a process group or a session could not be changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupError {
    /// No such process among the caller and its children.
    NoProcess,
    /// The child has started another program.
    Executed,
    NotAllowed,
}

/// `setpgid`: move the caller or one of its children to `group`, zero meaning
/// the caller and its own pid.
pub fn set_group(pid: usize, group: usize) -> Result<(), GroupError> {
    let me = current_slot();
    let index = slot_of(pid).ok_or(GroupError::NoProcess)?;
    let slot = &TABLE[index];
    if index != me {
        if slot.parent.load(Ordering::Acquire) != me + 1 {
            return Err(GroupError::NoProcess);
        }
        if slot.released.load(Ordering::Acquire) {
            return Err(GroupError::Executed);
        }
    }
    let pid = index + 1;
    let group = if group == 0 { pid } else { group };
    // A session leader stays where it is, and a group is joined only within one
    // session.
    let session = session_of(me);
    if session_of(index) != session
        || session == pid
        || (group != pid && !members(group).any(|member| session_of(member) == session))
    {
        return Err(GroupError::NotAllowed);
    }
    slot.group.store(group, Ordering::Release);
    Ok(())
}

/// `setsid`: the caller leads a new session and a new group. Returns its pid,
/// or `None` when a group with that number already exists.
pub fn new_session() -> Option<usize> {
    let me = current_slot();
    let pid = me + 1;
    if members(pid).next().is_some() {
        return None;
    }
    TABLE[me].session.store(pid, Ordering::Release);
    TABLE[me].group.store(pid, Ordering::Release);
    Some(pid)
}

/// The first `exit_group` of the running process decides its status.
pub fn request_exit(status: u64) {
    if let Some(slot) = TABLE.get(current_slot()) {
        let _ = slot.group_exit.compare_exchange(
            0,
            GROUP_EXITING | (status & 0xff),
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
}

/// State `exit_group` left in the running process, zero while it runs.
pub fn group_exit() -> u64 {
    TABLE
        .get(current_slot())
        .map_or(0, |slot| slot.group_exit.load(Ordering::Acquire))
}

/// The `nice` of the process in `slot`.
pub fn nice_of(slot: usize) -> isize {
    TABLE
        .get(slot)
        .map_or(0, |slot| slot.nice.load(Ordering::Relaxed))
}

/// Give `nice` to the processes `who` names: one (`0` for the caller), or with
/// `group` those of a group. `false` when there is none.
pub fn set_nice(who: usize, group: bool, nice: isize) -> bool {
    let mut any = false;
    for slot in nice_targets(who, group) {
        TABLE[slot]
            .nice
            .store(nice.clamp(-20, 19), Ordering::Relaxed);
        any = true;
    }
    any
}

/// The most favoured `nice` of the processes `who` names, as [`set_nice`] does.
pub fn lowest_nice(who: usize, group: bool) -> Option<isize> {
    nice_targets(who, group).map(nice_of).min()
}

fn nice_targets(who: usize, group: bool) -> impl Iterator<Item = usize> {
    let wanted = match (who, group) {
        (0, false) => current_pid(),
        (0, true) => group_of(current_slot()),
        _ => who,
    };
    (0..MAX_PROCESSES).filter(move |&slot| {
        exists(slot)
            && if group {
                group_of(slot) == wanted
            } else {
                slot + 1 == wanted
            }
    })
}

/// The wait status of a child that went on after a stop.
const CONTINUED: u64 = 0xffff;

/// Tell the parent of the process in `slot` that it stopped or went on.
fn report(slot: usize, news: u64) {
    TABLE[slot].news.store(news, Ordering::Release);
    let parent = TABLE[slot].parent.load(Ordering::Acquire);
    if parent != 0 && !super::signal::silent_about_stops(parent - 1) {
        let _ = super::signal::send(parent - 1, SIGCHLD);
    }
    if crate::lapic::timer_active() {
        crate::lapic::broadcast_ipi(crate::vectors::IPI_RESCHEDULE_VECTOR);
    }
}

/// Stop the process in `slot`: its threads stay in the kernel from their next
/// way back to the program. The first process is not stopped, since nothing
/// would be left to make it go on.
fn stop(slot: usize, signal: u64) {
    if slot != 0 && TABLE[slot].stopped.swap(signal, Ordering::AcqRel) == 0 {
        report(slot, signal << 8 | 0x7f);
    }
}

/// `SIGCONT`: let the process in `slot` go on.
fn resume(slot: usize) {
    super::signal::forget_stops(slot);
    if TABLE[slot].stopped.swap(0, Ordering::AcqRel) != 0 {
        report(slot, CONTINUED);
    }
}

/// Whether the running process is stopped and is not ending.
pub fn is_stopped() -> bool {
    TABLE.get(current_slot()).is_some_and(|slot| {
        slot.stopped.load(Ordering::Acquire) != 0 && slot.group_exit.load(Ordering::Acquire) == 0
    })
}

/// Hold the calling thread while its process is stopped. Called with interrupts
/// masked, at a place where it holds no lock.
pub fn park_while_stopped() {
    while is_stopped() {
        crate::sched::wait_turn(is_stopped);
    }
}

/// End every process but the first: what the end of the first one does when it
/// is a shell someone closes.
pub fn end_all() {
    for (index, slot) in TABLE.iter().enumerate().skip(1) {
        if slot.state.load(Ordering::Acquire) == RUNNING {
            end_slot(index, 9);
        }
    }
}

/// What `/proc` says of the process in `slot`.
pub struct Summary {
    pub parent: usize,
    pub group: usize,
    pub session: usize,
    pub threads: usize,
    /// It ended and its parent has not collected the status.
    pub zombie: bool,
    pub stopped: bool,
}

/// The process in `slot`, if there is one.
pub fn summary(slot: usize) -> Option<Summary> {
    let entry = TABLE.get(slot)?;
    let state = entry.state.load(Ordering::Acquire);
    // The first slot is never made: it is the program the kernel started.
    if slot != 0 && state == FREE {
        return None;
    }
    let parent = entry.parent.load(Ordering::Acquire);
    Some(Summary {
        parent: if parent == 0 && slot != 0 { 1 } else { parent },
        group: group_of(slot),
        session: session_of(slot),
        threads: entry.threads.load(Ordering::Acquire),
        zombie: state == ZOMBIE,
        stopped: entry.stopped.load(Ordering::Acquire) != 0,
    })
}

/// Make a process whose parent is the running one, with one thread to come.
/// Returns its slot, or `None` when the table is full.
pub fn create() -> Option<usize> {
    let parent = current_pid();
    for (index, slot) in TABLE.iter().enumerate().skip(1) {
        if slot
            .state
            .compare_exchange(FREE, RUNNING, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            slot.group
                .store(group_of(current_slot()), Ordering::Release);
            slot.session
                .store(session_of(current_slot()), Ordering::Release);
            slot.group_exit.store(0, Ordering::Release);
            slot.status.store(0, Ordering::Release);
            slot.nice.store(nice_of(current_slot()), Ordering::Release);
            slot.stopped.store(0, Ordering::Release);
            slot.news.store(0, Ordering::Release);
            slot.threads.store(1, Ordering::Release);
            slot.released.store(false, Ordering::Release);
            slot.generation.fetch_add(1, Ordering::AcqRel);
            super::signal::inherit(current_slot(), index);
            super::fd::inherit(current_slot(), index);
            super::cwd::inherit(current_slot(), index);
            super::procfs::inherit(current_slot(), index);
            super::cputime::reset(index);
            // A new process has no timer of its own yet.
            super::alarm::set(index, 0, 0);
            slot.parent.store(parent, Ordering::Release);
            return Some(index);
        }
    }
    None
}

/// Undo [`create`] for a process whose thread could not be made.
pub fn abandon(slot: usize) {
    super::fd::close_all(slot, false);
    if let Some(slot) = TABLE.get(slot) {
        slot.parent.store(0, Ordering::Release);
        slot.state.store(FREE, Ordering::Release);
    }
}

/// A thread was added to the running process.
pub fn thread_started() {
    if let Some(slot) = TABLE.get(current_slot()) {
        slot.threads.fetch_add(1, Ordering::AcqRel);
    }
}

/// `SIGCHLD`, and the handler value that ignores a signal.
const SIGCHLD: u64 = 17;

/// A thread of the running process ended with `status`. The last one ends the
/// process, with the status `exit_group` chose if it was called.
pub fn thread_ended(status: u64) {
    let index = current_slot();
    let Some(slot) = TABLE.get(index) else {
        return;
    };
    if slot.threads.fetch_sub(1, Ordering::AcqRel) != 1 || index == 0 {
        return;
    }
    let wait_status = match slot.group_exit.load(Ordering::Acquire) {
        0 => (status & 0xff) << 8,
        // A signal: the status is the signal number, as `WIFSIGNALED` reads it.
        group if group & KILLED != 0 => group & 0x7f,
        group => (group & 0xff) << 8,
    };
    // Its descriptors first, so that whoever reads a pipe it wrote sees the end.
    super::fd::close_all(index, false);
    // The devices the process had open go with it.
    super::devices::release_all(index + 1);
    super::alarm::set(index, 0, 0);
    orphan_children(index + 1);
    let parent = slot.parent.load(Ordering::Acquire);
    // Nobody collects an orphan, nor the child of a process that ignores
    // `SIGCHLD`.
    if parent == 0 || super::signal::ignores(parent - 1, SIGCHLD) {
        slot.parent.store(0, Ordering::Release);
        slot.state.store(FREE, Ordering::Release);
    } else {
        slot.status.store(wait_status, Ordering::Release);
        slot.state.store(ZOMBIE, Ordering::SeqCst);
        // The parent can have ended on another processor since it was read, and
        // passed over this child while it still ran. One of the two sees what
        // the other stored, and frees the slot.
        if slot.parent.load(Ordering::SeqCst) == 0 {
            let _ = slot
                .state
                .compare_exchange(ZOMBIE, FREE, Ordering::SeqCst, Ordering::SeqCst);
            return;
        }
        let _ = super::signal::send(parent - 1, SIGCHLD);
        // A parent that waits on another processor stops in `hlt`: the
        // interrupt ends it, and it looks again.
        if crate::lapic::timer_active() {
            crate::lapic::broadcast_ipi(crate::vectors::IPI_RESCHEDULE_VECTOR);
        }
    }
}

/// The children of a process that ends have no parent any more: the ones that
/// ended already are forgotten, the others are when they do.
fn orphan_children(parent: usize) {
    for slot in TABLE.iter().skip(1) {
        // The slot can have been freed and made again for another parent.
        if slot
            .parent
            .compare_exchange(parent, 0, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            continue;
        }
        let _ = slot
            .state
            .compare_exchange(ZOMBIE, FREE, Ordering::SeqCst, Ordering::SeqCst);
    }
}

/// Which of the processes the slot has held is the one in it now.
pub fn generation(slot: usize) -> u64 {
    TABLE
        .get(slot)
        .map_or(0, |slot| slot.generation.load(Ordering::Acquire))
}

/// `true` while the process [`generation`] named in `slot` has neither ended nor
/// started another program: what a parent made with `CLONE_VFORK` waits for.
pub fn holds_parent(slot: usize, generation: u64) -> bool {
    TABLE.get(slot).is_some_and(|slot| {
        slot.generation.load(Ordering::Acquire) == generation
            && slot.state.load(Ordering::Acquire) == RUNNING
            && !slot.released.load(Ordering::Acquire)
    })
}

/// The running process started another program: its parent may go on.
pub fn release_parent() {
    if let Some(slot) = TABLE.get(current_slot()) {
        slot.released.store(true, Ordering::Release);
    }
}

/// `true` when the running process has exactly one thread.
pub fn is_single_thread() -> bool {
    TABLE
        .get(current_slot())
        .is_some_and(|slot| slot.threads.load(Ordering::Acquire) == 1)
}

/// What a `wait4` found among the children of the running process.
pub enum Reaped {
    /// A zombie was collected: its pid and its wait status.
    Child(usize, u64),
    /// Children exist and none has ended.
    Running,
    /// No child matches.
    None,
}

/// Whether the `pid` argument of `wait4` names the child in `slot`: a pid, any
/// child (`-1`), one of the caller's group (`0`) or one of the group `-pid`.
fn selects(pid: i64, slot: usize) -> bool {
    match pid {
        -1 => true,
        0 => group_of(slot) == group_of(current_slot()),
        1.. => slot + 1 == pid as usize,
        _ => group_of(slot) == pid.unsigned_abs() as usize,
    }
}

/// `WUNTRACED` and `WCONTINUED` of `wait4`.
const WUNTRACED: u64 = 2;
const WCONTINUED: u64 = 8;

/// Whether `options` of `wait4` ask for the news of a child.
fn wanted(news: u64, options: u64) -> bool {
    match news {
        0 => false,
        CONTINUED => options & WCONTINUED != 0,
        _ => options & WUNTRACED != 0,
    }
}

/// `true` when a child that [`reap`] would answer for has something to say.
pub fn has_news(pid: i64, options: u64) -> bool {
    let me = current_pid();
    TABLE.iter().enumerate().skip(1).any(|(index, slot)| {
        slot.parent.load(Ordering::Acquire) == me
            && (slot.state.load(Ordering::Acquire) == ZOMBIE
                || wanted(slot.news.load(Ordering::Acquire), options))
            && selects(pid, index)
    })
}

/// Collect a zombie child that `pid` names, as [`selects`] reads it, or what
/// `options` ask of one that stopped or went on.
pub fn reap(pid: i64, options: u64) -> Reaped {
    let me = current_pid();
    let mut running = false;
    for (index, slot) in TABLE.iter().enumerate().skip(1) {
        if slot.parent.load(Ordering::Acquire) != me || !selects(pid, index) {
            continue;
        }
        match slot.state.load(Ordering::Acquire) {
            ZOMBIE => {
                // Another thread of this process can be waiting too: one of
                // them collects it.
                if slot
                    .state
                    .compare_exchange(ZOMBIE, REAPING, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    continue;
                }
                let status = slot.status.load(Ordering::Acquire);
                slot.parent.store(0, Ordering::Release);
                slot.state.store(FREE, Ordering::Release);
                return Reaped::Child(index + 1, status);
            }
            RUNNING => {
                let news = slot.news.load(Ordering::Acquire);
                if wanted(news, options)
                    && slot
                        .news
                        .compare_exchange(news, 0, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                {
                    return Reaped::Child(index + 1, news);
                }
                running = true;
            }
            _ => {}
        }
    }
    if running {
        Reaped::Running
    } else {
        Reaped::None
    }
}

/// Why a signal could not be sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignalError {
    /// No such process.
    NoProcess,
    /// A policy is installed and the target is not the caller or its child.
    NotAllowed,
}

/// A signal the kernel itself sends to the process in `slot`, if it is running.
///
/// It can switch threads before it returns (see [`super::signal::send`]), so no
/// spinlock may be held.
pub fn raise(slot: usize, signal: u64) {
    let Some(entry) = TABLE.get(slot) else {
        return;
    };
    if slot != 0 && entry.state.load(Ordering::Acquire) != RUNNING {
        return;
    }
    // The first process is ended by no signal.
    if signal == super::signal::SIGCONT {
        resume(slot);
    }
    match super::signal::send(slot, signal) {
        super::signal::Fate::Ends if slot != 0 => end_slot(slot, signal),
        super::signal::Fate::Stops => stop(slot, signal),
        _ => {}
    }
}

/// `kill` of several processes: the ones of a group, or with `None` all but
/// the first and the caller. Those the caller may not signal are passed over;
/// it fails when that leaves none.
pub fn kill_many(group: Option<usize>, signal: u64) -> Result<(), SignalError> {
    let me = current_slot();
    let mut result = Err(SignalError::NoProcess);
    let wanted = |slot: usize| match group {
        Some(group) => group_of(slot) == group,
        None => slot != 0 && slot != me,
    };
    // The caller last, so that its own end does not come before the others'.
    for slot in (0..MAX_PROCESSES).filter(|&slot| slot != me).chain([me]) {
        if !exists(slot) || !wanted(slot) {
            continue;
        }
        let sent = if TABLE[slot].state.load(Ordering::Acquire) == ZOMBIE {
            // Signalling one that ended does nothing and is no error.
            (TABLE[slot].parent.load(Ordering::Acquire) == me + 1)
                .then_some(())
                .ok_or(SignalError::NotAllowed)
        } else {
            kill(slot + 1, signal)
        };
        if result.is_err() {
            result = sent;
        }
    }
    result
}

/// A signal of the terminal to the processes of `group`.
pub fn raise_group(group: usize, signal: u64) {
    for slot in members(group) {
        raise(slot, signal);
    }
}

/// Send `signal` to the process `pid`. With a handler it waits for it; else it
/// ends the process, whose threads stop at their next system call or interrupt.
/// Every program runs as root, so with no policy it may signal any process, as
/// root may on Linux. Under a policy only itself and its children: a confined
/// program must not end the one that watches it. The first process cannot be
/// ended by a signal.
pub fn kill(pid: usize, signal: u64) -> Result<(), SignalError> {
    let me = current_pid();
    let index = pid.checked_sub(1).ok_or(SignalError::NoProcess)?;
    let slot = TABLE.get(index).ok_or(SignalError::NoProcess)?;
    let is_first = index == 0;
    if !is_first && slot.state.load(Ordering::Acquire) != RUNNING {
        return Err(SignalError::NoProcess);
    }
    if super::policy::is_installed() && pid != me && slot.parent.load(Ordering::Acquire) != me {
        return Err(SignalError::NotAllowed);
    }
    if signal == 0 {
        return Ok(());
    }
    // A handler makes the signal pending; the others end the process, except
    // the first one, which no signal ends.
    // It goes on whatever it does with the signal, and first: a handler runs.
    if signal == super::signal::SIGCONT {
        resume(index);
    }
    match super::signal::send(index, signal) {
        super::signal::Fate::Ends if !is_first => end_slot(index, signal),
        super::signal::Fate::Stops => stop(index, signal),
        _ => {}
    }
    Ok(())
}

/// Have the process in `slot` end with `signal`: its threads leave at their next
/// way out of the kernel, and the ones that sleep on a futex are woken for it.
/// Waking one can switch to it at once, so no spinlock may be held.
fn end_slot(slot: usize, signal: u64) {
    let _ = TABLE[slot].group_exit.compare_exchange(
        0,
        GROUP_EXITING | KILLED | (signal & 0x7f),
        Ordering::AcqRel,
        Ordering::Acquire,
    );
    super::futex::wake_process(slot);
}

/// End the running process with `signal` whatever its handlers say: what
/// happens to a program whose signal frame cannot be written.
pub fn end_with(signal: u64) {
    if current_slot() != 0 {
        end_slot(current_slot(), signal);
    }
}
