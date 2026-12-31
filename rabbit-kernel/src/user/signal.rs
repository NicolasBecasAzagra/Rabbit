// SPDX-License-Identifier: GPL-2.0-only
//! Signals: actions, a mask and a pending set for each process, and their
//! delivery to a handler of the program.
//!
//! Issue 16, step P4b of `docs/PROCESSES.md`. A signal that has a handler is
//! delivered where a thread of the process goes back to ring 3: at the end of a
//! system call, or when a timer interrupt found it in ring 3. The delivery
//! builds the `rt_sigframe` of x86-64 Linux on the user stack, below the red
//! zone: the address of the restorer the program gave, the `ucontext` with
//! every register and the mask to come back to, the `siginfo`, and after them
//! the saved vector registers. The handler returns into the restorer, which
//! calls `rt_sigreturn`, and the registers come back whole, `RCX` and `R11`
//! included, because the return is an `iretq`.
//!
//! What is simpler than Linux, on purpose: the pending set belongs to the
//! process, so a signal is taken by the first thread of the process that does not
//! block it and returns to ring 3; the mask belongs to the thread, as in Linux;
//! there is no
//! queue of real time signals (a signal is pending or it is not), and a system
//! call that a handler interrupts fails with `EINTR` and is not restarted.

use core::sync::atomic::{AtomicU64, Ordering};

use rabbit_arch::vector;

use super::process::MAX_PROCESSES;

/// Number of signals.
const SIGNALS: usize = 64;

/// `SIGKILL` and `SIGSTOP`, which no program can catch, block or ignore.
const UNCATCHABLE: u64 = (1 << 8) | (1 << 18);
/// `SIGSTOP`, `SIGTSTP`, `SIGTTIN` and `SIGTTOU`, which stop by default.
const STOPPING: u64 = (1 << 18) | (1 << 19) | (1 << 20) | (1 << 21);

/// `SIGSEGV`, what a program gets when its signal frame cannot be written.
pub const SIGSEGV: u64 = 11;
pub const SIGCONT: u64 = 18;
const SIGSTOP: u64 = 19;

/// `SIG_DFL` and `SIG_IGN`, the two handler values that are not addresses.
const SIG_DFL: u64 = 0;
const SIG_IGN: u64 = 1;

/// `SA_NODEFER` and `SA_RESETHAND`; `SA_RESTORER` needs no test, because the
/// restorer is used whenever the program gave one.
const SA_ONSTACK: u64 = 0x0800_0000;
const SA_NODEFER: u64 = 0x4000_0000;
const SA_RESTART: u64 = 0x1000_0000;
/// Bytes of the `syscall` instruction, which a restarted call runs again.
const SYSCALL_LENGTH: u64 = 2;
const SA_RESETHAND: u64 = 0x8000_0000;

/// `SS_ONSTACK` and `SS_DISABLE` of `stack_t`.
const SS_ONSTACK: u32 = 1;
const SS_DISABLE: u32 = 2;
/// Smallest alternate stack Linux accepts on x86-64.
const MINSIGSTKSZ: u64 = 2048;

/// `SIGCHLD`, `SIGCONT`, `SIGURG` and `SIGWINCH`: ignored unless caught.
const IGNORED_BY_DEFAULT: u64 = (1 << 16) | (1 << 17) | (1 << 22) | (1 << 27);

/// Words of one action: the handler, the flags, the restorer and the mask, as
/// `struct sigaction` of the kernel holds them.
const ACTION_WORDS: usize = 4;

#[allow(clippy::declare_interior_mutable_const)]
const WORD: AtomicU64 = AtomicU64::new(0);
#[allow(clippy::declare_interior_mutable_const)]
const ACTION: [AtomicU64; ACTION_WORDS] = [WORD; ACTION_WORDS];
#[allow(clippy::declare_interior_mutable_const)]
const ACTIONS: [[AtomicU64; ACTION_WORDS]; SIGNALS] = [ACTION; SIGNALS];

/// The actions of every process, the signal `n` at index `n - 1`.
static TABLE: [[[AtomicU64; ACTION_WORDS]; SIGNALS]; MAX_PROCESSES] = [ACTIONS; MAX_PROCESSES];
/// The pid that sent each signal last, for the `si_pid` of its `siginfo`.
static SENDER: [[AtomicU64; SIGNALS]; MAX_PROCESSES] = [const { [WORD; SIGNALS] }; MAX_PROCESSES];
/// The signals sent to each process and not yet delivered.
static PENDING: [AtomicU64; MAX_PROCESSES] = [WORD; MAX_PROCESSES];

const fn bit(signal: u64) -> u64 {
    1 << (signal - 1)
}

/// The alternate signal stack of the running thread.
fn altstack() -> (u64, u64) {
    crate::sched::current_id().map_or((0, 0), crate::thread::altstack)
}

/// `true` when `rsp` is inside the stack `(base, size)`.
fn on_stack(rsp: u64, (base, size): (u64, u64)) -> bool {
    size != 0 && rsp > base && rsp - base <= size
}

/// `stack_t` as a program reads it when its stack pointer is `rsp`.
fn stack_block(rsp: u64) -> [u8; 24] {
    let (base, size) = altstack();
    let flags = if size == 0 {
        SS_DISABLE
    } else if on_stack(rsp, (base, size)) {
        SS_ONSTACK
    } else {
        0
    };
    let mut block = [0u8; 24];
    block[..8].copy_from_slice(&base.to_le_bytes());
    block[8..12].copy_from_slice(&flags.to_le_bytes());
    block[16..].copy_from_slice(&size.to_le_bytes());
    block
}

/// `sigaltstack`: report the alternate stack of the thread at `old` and take
/// the one at `new`, either of them zero for not asked. `rsp` is the user stack
/// pointer of the caller: a thread that runs on the stack cannot change it.
pub fn sigaltstack(new: u64, old: u64, rsp: u64) -> i64 {
    use super::errno::{EFAULT, EINVAL, ENOMEM, EPERM};
    let mut block = [0u8; 24];
    if new != 0 && !super::syscall::copy_in(new, &mut block) {
        return EFAULT;
    }
    let before = stack_block(rsp);
    if new != 0 {
        if on_stack(rsp, altstack()) {
            return EPERM;
        }
        let base = word_at(&block, 0);
        let flags = word_at(&block, 8) as u32;
        let size = word_at(&block, 16);
        let stack = match flags {
            SS_DISABLE => (0, 0),
            0 | SS_ONSTACK => {
                if size < MINSIGSTKSZ {
                    return ENOMEM;
                }
                if base.checked_add(size).is_none() {
                    return EINVAL;
                }
                (base, size)
            }
            _ => return EINVAL,
        };
        if let Some(id) = crate::sched::current_id() {
            crate::thread::set_altstack(id, stack);
        }
    }
    if old != 0 && !super::syscall::write_user_bytes(old, &before) {
        return EFAULT;
    }
    0
}

/// What the program asked for a signal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Action {
    pub handler: u64,
    pub flags: u64,
    pub restorer: u64,
    pub mask: u64,
}

fn action_of(slot: usize, signal: u64) -> Action {
    let words = &TABLE[slot][signal as usize - 1];
    Action {
        handler: words[0].load(Ordering::Acquire),
        flags: words[1].load(Ordering::Acquire),
        restorer: words[2].load(Ordering::Acquire),
        mask: words[3].load(Ordering::Acquire),
    }
}

fn set_action(slot: usize, signal: u64, action: Action) {
    let words = &TABLE[slot][signal as usize - 1];
    words[0].store(action.handler, Ordering::Release);
    words[1].store(action.flags, Ordering::Release);
    words[2].store(action.restorer, Ordering::Release);
    words[3].store(action.mask, Ordering::Release);
}

/// The action of `signal` in the running process, or `None` for a number that
/// is not a signal.
pub fn get(signal: u64) -> Option<Action> {
    (1..=SIGNALS as u64)
        .contains(&signal)
        .then(|| action_of(super::process::current_slot(), signal))
}

/// Set the action of `signal` in the running process. `SIGKILL` and `SIGSTOP`
/// keep the default whatever is asked.
pub fn set(signal: u64, action: Action) -> Result<(), i64> {
    if !(1..=SIGNALS as u64).contains(&signal) || bit(signal) & UNCATCHABLE != 0 {
        return Err(super::errno::EINVAL);
    }
    set_action(super::process::current_slot(), signal, action);
    Ok(())
}

/// The signals the running thread blocks.
pub fn mask() -> u64 {
    crate::sched::current_id().map_or(0, crate::thread::sigmask)
}

/// Replace the mask of the running thread; the signals no program can block
/// stay unblocked.
pub fn set_mask(mask: u64) {
    if let Some(id) = crate::sched::current_id() {
        crate::thread::set_sigmask(id, mask & !UNCATCHABLE);
    }
}

/// A process made by `clone` starts with the actions and the mask of its
/// parent and nothing pending.
pub fn inherit(parent: usize, child: usize) {
    for (to, from) in TABLE[child].iter().zip(&TABLE[parent]) {
        for (to, from) in to.iter().zip(from) {
            to.store(from.load(Ordering::Acquire), Ordering::Release);
        }
    }
    PENDING[child].store(0, Ordering::Release);
}

/// A new program has the default action for every signal it caught, and keeps
/// the ones that were ignored.
pub fn reset_on_exec(slot: usize) {
    for action in &TABLE[slot] {
        if action[0].load(Ordering::Acquire) > SIG_IGN {
            for word in action {
                word.store(0, Ordering::Release);
            }
        }
    }
    PENDING[slot].store(0, Ordering::Release);
}

/// `true` when the process in `slot` asked for `signal` to be ignored.
/// Drop what is pending of the signals that stop, when the process goes on.
pub fn forget_stops(slot: usize) {
    PENDING[slot].fetch_and(!STOPPING, Ordering::AcqRel);
}

/// Whether `signal` is ignored or blocked, so that it does nothing now.
pub fn held_off(signal: u64) -> bool {
    ignores(super::process::current_slot(), signal) || mask() & bit(signal) != 0
}

/// Whether the process in `slot` is not to be told that a child stopped.
pub fn silent_about_stops(slot: usize) -> bool {
    const SA_NOCLDSTOP: u64 = 1;
    action_of(slot, 17).flags & SA_NOCLDSTOP != 0
}

pub fn ignores(slot: usize, signal: u64) -> bool {
    action_of(slot, signal).handler == SIG_IGN
}

/// The mask `rt_sigsuspend` of each thread has to come back to, with bit 8
/// (`SIGKILL`, which no mask holds) set while there is one.
static SUSPENDED: [AtomicU64; rabbit_sched::MAX_THREADS] = [WORD; rabbit_sched::MAX_THREADS];
const HAS_MASK: u64 = 1 << 8;

/// `rt_sigsuspend`: the running thread blocks `mask` until a handler has run, and
/// then has the mask it had.
pub fn suspend(mask: u64) {
    if let Some(id) = crate::sched::current_id() {
        SUSPENDED[id].store(self::mask() | HAS_MASK, Ordering::Release);
        set_mask(mask);
    }
}

/// The mask to come back to after the handler that is about to run.
fn mask_after() -> u64 {
    let saved = crate::sched::current_id().map_or(0, |id| SUSPENDED[id].swap(0, Ordering::AcqRel));
    if saved & HAS_MASK != 0 {
        saved & !HAS_MASK
    } else {
        mask()
    }
}

/// What sending a signal to a process does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fate {
    /// Nothing: ignored.
    Nothing,
    /// The process ends with the signal.
    Ends,
    /// The process stops until `SIGCONT`.
    Stops,
    /// A handler of the program will run.
    Handled,
}

/// Decide what `signal` does to the process in `slot`, and make it pending
/// when a handler is to run.
///
/// It wakes the futex waiters of the process, and waking a thread can switch to
/// it before this returns: no caller may hold a spinlock. The same goes for
/// whatever calls this, [`super::process::raise`] and `kill` among them.
pub fn send(slot: usize, signal: u64) -> Fate {
    if signal == SIGSTOP {
        return Fate::Stops;
    }
    if bit(signal) & UNCATCHABLE != 0 {
        return Fate::Ends;
    }
    let action = action_of(slot, signal);
    match action.handler {
        SIG_IGN => Fate::Nothing,
        SIG_DFL if bit(signal) & IGNORED_BY_DEFAULT != 0 => Fate::Nothing,
        SIG_DFL if bit(signal) & STOPPING != 0 => Fate::Stops,
        SIG_DFL => Fate::Ends,
        _ => {
            SENDER[slot][signal as usize - 1]
                .store(super::process::current_pid() as u64, Ordering::Release);
            PENDING[slot].fetch_or(bit(signal), Ordering::AcqRel);
            super::futex::wake_process(slot);
            Fate::Handled
        }
    }
}

/// `true` when a signal waits that the running thread does not block.
pub fn deliverable() -> bool {
    let pending = PENDING[super::process::current_slot()].load(Ordering::Acquire);
    pending != 0 && pending & !mask() != 0
}

/// Take the lowest pending signal that is not blocked.
fn take() -> Option<u64> {
    let slot = super::process::current_slot();
    loop {
        let pending = PENDING[slot].load(Ordering::Acquire);
        let ready = pending & !mask();
        if ready == 0 {
            return None;
        }
        let signal = u64::from(ready.trailing_zeros()) + 1;
        if PENDING[slot]
            .compare_exchange(
                pending,
                pending & !bit(signal),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            return Some(signal);
        }
    }
}

/// The registers of a thread that goes back to ring 3, in the order
/// `rabbit_signal_return` reads them.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Regs {
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rbp: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rbx: u64,
    pub rax: u64,
    pub rip: u64,
    pub rflags: u64,
    pub rsp: u64,
}

extern "C" {
    /// Return to ring 3 with these registers. Never returns.
    fn rabbit_signal_return(regs: *const Regs) -> !;
}

/// Bytes of the frame before the vector registers: the restorer address, the
/// `ucontext` and the `siginfo`.
const FRAME_LEN: usize = 8 + 304 + 128;
/// Offsets inside the frame.
const UCONTEXT: usize = 8;
const MCONTEXT: usize = UCONTEXT + 40;
const SIGMASK: usize = UCONTEXT + 40 + 256;
const SIGINFO: usize = 8 + 304;
/// Order of the registers in `struct sigcontext`: the index of each in [`Regs`]
/// terms is given by [`context_words`].
const CONTEXT_WORDS: usize = 18;
/// Where `fpstate` sits in `struct sigcontext`.
const FPSTATE: usize = MCONTEXT + 8 * 18 + 8 + 4 * 8;
/// The user instruction segments.
const USER_CS: u64 = 0x1b;
const USER_SS: u64 = 0x23;
/// The flags a program may change: the arithmetic ones, the direction flag.
const USER_FLAGS: u64 = 0x0cd5;
const FLAG_INTERRUPT: u64 = 0x200;
const FLAG_DIRECTION_AND_TRAP: u64 = 0x500;

fn context_words(regs: &Regs) -> [u64; CONTEXT_WORDS] {
    [
        regs.r8,
        regs.r9,
        regs.r10,
        regs.r11,
        regs.r12,
        regs.r13,
        regs.r14,
        regs.r15,
        regs.rdi,
        regs.rsi,
        regs.rbp,
        regs.rbx,
        regs.rdx,
        regs.rax,
        regs.rcx,
        regs.rsp,
        regs.rip,
        regs.rflags,
    ]
}

fn from_context_words(words: &[u64; CONTEXT_WORDS]) -> Regs {
    Regs {
        r8: words[0],
        r9: words[1],
        r10: words[2],
        r11: words[3],
        r12: words[4],
        r13: words[5],
        r14: words[6],
        r15: words[7],
        rdi: words[8],
        rsi: words[9],
        rbp: words[10],
        rbx: words[11],
        rdx: words[12],
        rax: words[13],
        rcx: words[14],
        rsp: words[15],
        rip: words[16],
        rflags: words[17],
    }
}

fn word_at(bytes: &[u8], offset: usize) -> u64 {
    let mut word = [0u8; 8];
    word.copy_from_slice(&bytes[offset..offset + 8]);
    u64::from_le_bytes(word)
}

fn put(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

/// What the `siginfo` of a delivery says after the signal number.
#[derive(Clone, Copy)]
enum Cause {
    /// Sent by a process: `SI_USER`, and the pid that sent it.
    Sent(u32),
    /// Raised by the processor for something the program did.
    Fault(Fault),
}

/// A fault of a program, as its handler sees it.
#[derive(Clone, Copy)]
pub struct Fault {
    /// The signal: `SIGSEGV`, `SIGFPE`, `SIGILL`, `SIGTRAP` or `SIGBUS`.
    pub signal: u64,
    /// `si_code`.
    pub code: i32,
    /// `si_addr`: the address the access was for, or the instruction.
    pub address: u64,
    /// `trapno`, `err` and `cr2` of the `sigcontext`.
    pub vector: u64,
    pub error: u64,
    pub cr2: u64,
}

/// Run the handler of a pending signal, if there is one: build the frame on the
/// user stack and point `regs` at the handler. Returns `true` when `regs` was
/// changed.
///
/// A frame that cannot be written ends the process with `SIGSEGV`, as Linux does.
pub fn deliver(regs: &mut Regs, restart: Option<u64>) -> bool {
    let Some(signal) = take() else {
        return false;
    };
    let slot = super::process::current_slot();
    let action = action_of(slot, signal);
    if action.handler <= SIG_IGN {
        // Changed to the default or ignored between the send and now.
        return false;
    }
    let sender = SENDER[slot][signal as usize - 1].load(Ordering::Acquire) as u32;
    // The call was interrupted and the handler asked for it to go on: what the
    // handler returns to is the call again, with its number. Its arguments are
    // in the registers still.
    if let Some(number) = restart.filter(|_| action.flags & SA_RESTART != 0) {
        regs.rip -= SYSCALL_LENGTH;
        regs.rax = number;
    }
    if !push_frame(regs, signal, action, Cause::Sent(sender)) {
        super::process::end_with(SIGSEGV);
        return false;
    }
    true
}

/// Build the frame of `signal` on the user stack and point `regs` at the handler
/// of `action`. `false`, with `regs` as it was, when the handler is not an address
/// of the program or the frame cannot be written.
fn push_frame(regs: &mut Regs, signal: u64, action: Action, cause: Cause) -> bool {
    // A return to an address outside the user half faults in the kernel.
    if action.handler >= rabbit_elf::USER_SPACE_END {
        return false;
    }
    let slot = super::process::current_slot();
    let current = mask();
    let old_mask = mask_after();
    // The layout below the red zone, from the top: the vector registers, the
    // frame, at an address that is 8 modulo 16 so the handler sees the stack as
    // after a `call`.
    // With `SA_ONSTACK` the frame starts at the top of the alternate stack,
    // unless the thread runs on it already.
    let stack = altstack();
    let switch = action.flags & SA_ONSTACK != 0 && stack.1 != 0 && !on_stack(regs.rsp, stack);
    let top = if switch {
        stack.0.wrapping_add(stack.1)
    } else {
        regs.rsp.wrapping_sub(128)
    };
    // Only what the processor saves goes on the stack of the program: a small
    // alternate stack is not to pay for registers the machine does not have.
    let saved = vector::saved_len();
    let area_at = top.wrapping_sub(saved as u64) & !63;
    let frame_at = (area_at.wrapping_sub(FRAME_LEN as u64) & !15).wrapping_sub(8);
    let mut frame = [0u8; FRAME_LEN];
    put(&mut frame, 0, action.restorer);
    // A frame that would run off the alternate stack is not written.
    if (switch || on_stack(regs.rsp, stack)) && frame_at <= stack.0 {
        return false;
    }
    // `uc_stack`: the alternate stack as it was when the signal came.
    frame[UCONTEXT + 16..UCONTEXT + 40].copy_from_slice(&stack_block(regs.rsp));
    for (index, word) in context_words(regs).iter().enumerate() {
        put(&mut frame, MCONTEXT + 8 * index, *word);
    }
    // `cs`, `gs`, `fs` and `ss` as four halfwords.
    put(&mut frame, MCONTEXT + 8 * 18, USER_CS | (USER_SS << 48));
    put(&mut frame, FPSTATE, area_at);
    put(&mut frame, SIGMASK, old_mask);
    // `siginfo`: the number, no error, the code, and then either the pid of the
    // sender and its user (root) or the address of the fault.
    frame[SIGINFO..SIGINFO + 4].copy_from_slice(&(signal as u32).to_le_bytes());
    match cause {
        // `SI_USER` is zero.
        Cause::Sent(sender) => {
            frame[SIGINFO + 16..SIGINFO + 20].copy_from_slice(&sender.to_le_bytes());
        }
        Cause::Fault(fault) => {
            frame[SIGINFO + 8..SIGINFO + 12].copy_from_slice(&fault.code.to_le_bytes());
            put(&mut frame, SIGINFO + 16, fault.address);
            put(&mut frame, MCONTEXT + 8 * 19, fault.error);
            put(&mut frame, MCONTEXT + 8 * 20, fault.vector);
            put(&mut frame, MCONTEXT + 8 * 21, old_mask);
            put(&mut frame, MCONTEXT + 8 * 22, fault.cr2);
        }
    }
    let mut area = vector::Area::clean();
    // SAFETY: the vector registers hold the state of the program that goes to
    // ring 3 and nothing else has used them since.
    unsafe { vector::save(&mut area) };
    if !super::syscall::write_user_bytes(frame_at, &frame)
        || !super::syscall::write_user_bytes(area_at, &area.bytes()[..saved])
    {
        return false;
    }

    let mut blocked = current | action.mask;
    if action.flags & SA_NODEFER == 0 {
        blocked |= bit(signal);
    }
    set_mask(blocked);
    if action.flags & SA_RESETHAND != 0 {
        set_action(
            slot,
            signal,
            Action {
                handler: SIG_DFL,
                flags: 0,
                restorer: 0,
                mask: 0,
            },
        );
    }
    regs.rsp = frame_at;
    regs.rip = action.handler;
    regs.rdi = signal;
    regs.rsi = frame_at + SIGINFO as u64;
    regs.rdx = frame_at + UCONTEXT as u64;
    regs.rax = 0;
    regs.rflags = (regs.rflags | FLAG_INTERRUPT) & !FLAG_DIRECTION_AND_TRAP;
    true
}

/// `rt_sigreturn`: read the frame the handler returned from, restore the mask,
/// the vector registers and every register, and go back to where the program
/// was. The user stack pointer is the one after the restorer address was
/// popped by the handler's `ret`.
///
/// Returns only for a frame that is not readable, which ends the process.
pub fn sigreturn(user_rsp: u64) -> i64 {
    let frame_at = user_rsp.wrapping_sub(8);
    let mut frame = [0u8; FRAME_LEN];
    let mut words = [0u64; CONTEXT_WORDS];
    if !super::syscall::copy_in(frame_at, &mut frame) {
        super::process::end_with(SIGSEGV);
        return super::errno::EFAULT;
    }
    for (index, word) in words.iter_mut().enumerate() {
        *word = word_at(&frame, MCONTEXT + 8 * index);
    }
    let mut regs = from_context_words(&words);
    set_mask(word_at(&frame, SIGMASK));
    let area_at = word_at(&frame, FPSTATE);
    if area_at != 0 && area_at % 64 == 0 {
        let mut area = vector::Area::clean();
        if super::syscall::copy_in(area_at, &mut area.bytes_mut()[..vector::saved_len()]) {
            // The handler may have written anything there, and a reserved value
            // would fault the restore in the kernel. Linux ends the program.
            if !area.is_restorable(vector::mode(), vector::xcr0()) {
                super::process::end_with(SIGSEGV);
                return super::errno::EFAULT;
            }
            // SAFETY: the processor accepts the area, checked above, and the
            // vector registers are the program's.
            unsafe { vector::restore(&area) };
        }
    }
    if regs.rip >= rabbit_elf::USER_SPACE_END || regs.rsp >= rabbit_elf::USER_SPACE_END {
        super::process::end_with(SIGSEGV);
        return super::errno::EFAULT;
    }
    regs.rflags = (regs.rflags & USER_FLAGS) | FLAG_INTERRUPT;
    // SAFETY: the registers describe a user context with user addresses; the
    // call leaves the kernel for good and the frame of the system call is not
    // used again.
    unsafe { rabbit_signal_return(&regs) }
}

/// Deliver a pending signal to the thread that is returning to ring 3 from an
/// interrupt, through the frame the interrupt saved.
///
/// # Safety
///
/// `frame` is the frame the interrupt stubs built for an interrupt that came from
/// ring 3, so the stack pointer and the segment follow the flags.
pub unsafe fn deliver_in_interrupt(frame: &mut crate::idt::InterruptFrame) {
    if !deliverable() {
        return;
    }
    // SAFETY: the caller's frame came from ring 3.
    let mut regs = unsafe { regs_of(frame) };
    if !deliver(&mut regs, None) {
        return;
    }
    // SAFETY: as above.
    unsafe { resume_at(frame, &regs) };
}

/// The registers of the thread that was interrupted in ring 3.
///
/// # Safety
///
/// `frame` came from ring 3, so the stack pointer and the segment follow the flags.
unsafe fn regs_of(frame: &mut crate::idt::InterruptFrame) -> Regs {
    let tail = (frame as *mut crate::idt::InterruptFrame)
        .wrapping_add(1)
        .cast::<u64>();
    // SAFETY: the CPU pushed the stack pointer and the segment above the flags.
    let rsp = unsafe { tail.read() };
    Regs {
        r15: frame.r15,
        r14: frame.r14,
        r13: frame.r13,
        r12: frame.r12,
        r11: frame.r11,
        r10: frame.r10,
        r9: frame.r9,
        r8: frame.r8,
        rbp: frame.rbp,
        rdi: frame.rdi,
        rsi: frame.rsi,
        rdx: frame.rdx,
        rcx: frame.rcx,
        rbx: frame.rbx,
        rax: frame.rax,
        rip: frame.rip,
        rflags: frame.rflags,
        rsp,
    }
}

/// Make the return of the interrupt go to the handler: the registers `deliver`
/// changes.
///
/// # Safety
///
/// As [`regs_of`].
unsafe fn resume_at(frame: &mut crate::idt::InterruptFrame, regs: &Regs) {
    frame.rdi = regs.rdi;
    frame.rsi = regs.rsi;
    frame.rdx = regs.rdx;
    frame.rax = regs.rax;
    frame.rip = regs.rip;
    frame.rflags = regs.rflags;
    let tail = (frame as *mut crate::idt::InterruptFrame)
        .wrapping_add(1)
        .cast::<u64>();
    // SAFETY: the word above the flags is the stack pointer the CPU returns to.
    unsafe { tail.write(regs.rsp) };
}

/// Run the handler for a fault of the running thread in ring 3. `false` when there
/// is none to run: no handler, the signal ignored or blocked, or no stack for the
/// frame. The program then has to end, because the instruction would fault again.
///
/// # Safety
///
/// `frame` came from ring 3.
pub unsafe fn deliver_fault(frame: &mut crate::idt::InterruptFrame, fault: Fault) -> bool {
    let slot = super::process::current_slot();
    let action = action_of(slot, fault.signal);
    if action.handler <= SIG_IGN || mask() & bit(fault.signal) != 0 {
        return false;
    }
    // SAFETY: the caller's frame came from ring 3.
    let mut regs = unsafe { regs_of(frame) };
    if !push_frame(&mut regs, fault.signal, action, Cause::Fault(fault)) {
        return false;
    }
    // SAFETY: as above.
    unsafe { resume_at(frame, &regs) };
    true
}
