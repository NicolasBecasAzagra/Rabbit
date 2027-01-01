// SPDX-License-Identifier: GPL-2.0-only
//! User mode, system calls and the ELF64 program loader (milestone M4b).
//!
//! The program is a normal Rust program built against the standard library for
//! `x86_64-unknown-linux-musl`: a static position independent executable that
//! the loader maps at [`loader::LOAD_BASE`]. Everything it needs below `main`
//! arrives through the Linux system call interface in [`syscall`], including
//! the thread local storage pointer, the program break, anonymous mappings and
//! futex waits.
//!
//! ## One address space, two halves
//!
//! The kernel keeps running from the higher half and keeps its direct map, and
//! the user program is mapped into the *same* page tables: PML4 entry 0, the
//! low half, holds the program and its stack, while the existing kernel
//! entries are untouched. There is no per-process address space in this
//! milestone, no `CR3` switch on entry and no address space teardown on exit.
//! The program is the only user context and it runs until it exits.
//!
//! ## Flow
//!
//! [`load`] parses the embedded image with `rabbit-elf`, maps every `PT_LOAD`
//! segment with the user bit set, copies the program header table into a user
//! page and builds the System V argument block on a fresh user stack.
//! Every processor programs its `SYSCALL`/`SYSRET` MSRs when it starts, and
//! [`run`] enters ring 3 with `iretq`.
//! The program leaves through the `exit_group` system call, from any of its
//! threads; once they have all stopped, thread 0 returns to the kernel frame
//! saved by the assembly entry and [`run`] reports the exit status.

pub(crate) mod cputime;
mod cwd;
mod devices;
mod dgram;
mod disk;
mod errno;
mod fd;
pub(crate) mod futex;
mod layout;
pub(crate) mod load;
mod loader;
mod mappings;
mod paging;
mod pins;
mod policy;
pub(crate) use policy::Sanitized;
pub(crate) mod process;
mod procfs;
mod ramfs;
mod share;
pub(crate) mod signal;
pub(crate) mod space;
mod stack;
mod syscall;
pub(crate) mod tty;
pub(crate) mod vm;

mod alarm;
mod epoll;
pub mod initramfs;
mod locks;

/// Devices a program can have open at once.
pub const MAX_OPEN_DEVICES: usize = devices::MAX_OPEN;

/// Stop every device a program drives, before the machine is restarted or off.
pub fn stop_devices() {
    devices::stop_all();
}

/// A device a program has open signalled its interrupt `vector`.
pub fn device_interrupt(vector: u8) {
    devices::on_interrupt(vector);
}
pub(crate) mod smp_test;

use core::arch::global_asm;

use rabbit_arch::cpu;

pub use loader::LoadError;
pub use stack::StackError;

use crate::thread::UserStart;

global_asm!(include_str!("syscall_entry.s"), options(att_syntax));

extern "C" {
    /// Load a saved user context and return to ring 3. Never returns.
    fn rabbit_enter_user_thread(start: *const UserStart) -> !;
}

pub use stack::MAX_ARGUMENTS;

/// The user program, built before the kernel by the Makefile.
///
/// The path is inside the repository so that Cargo records the file as a
/// dependency of the kernel: rebuilding the userland changes this file and
/// therefore relinks the kernel. The boot log prints the size, so a stale
/// image is visible.
static EMBEDDED: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../rabbit-userland/rabbit-userland.elf"
));

/// Reason why the user program could not be prepared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UserError {
    /// The ELF image, its segments or the program header copy is unusable.
    Load(LoadError),
    /// The initial stack could not be built.
    Stack(StackError),
    /// The interpreter the program names is not in the archive.
    NoInterpreter,
}

/// A loaded user program with its initial stack.
pub struct Program {
    image: loader::Image,
    /// Where it starts: its entry, or the one of its interpreter.
    start: u64,
    stack: u64,
}

/// The embedded user program, for the tests that load it into a space.
pub(crate) fn embedded_bytes() -> &'static [u8] {
    EMBEDDED
}

/// Bytes of the embedded user program.
pub fn embedded_size() -> usize {
    EMBEDDED.len()
}

/// The first program break of `image`: a random gap after its end, as Linux
/// leaves one.
fn initial_break(image: &loader::Image) -> u64 {
    let end = image.break_address();
    end.next_multiple_of(rabbit_mm::paging::PAGE_SIZE) + layout::slide(layout::BREAK_BITS)
}

/// Load the embedded program into the user half and build its stack.
pub fn load() -> Result<Program, UserError> {
    load_program(EMBEDDED, &[])
}

/// Load `bytes` into the user half and build the program's initial stack, with
/// `arguments` after the program name in `argv`.
pub fn load_program(bytes: &[u8], arguments: &[&[u8]]) -> Result<Program, UserError> {
    let mut all = alloc::vec![stack::PROGRAM_NAME];
    all.extend_from_slice(arguments);
    // The program the kernel starts is the first process.
    procfs::started(all[0], &all);
    load_with(bytes, &all, &[])
}

/// Load a program, and its interpreter when it names one, with the whole of
/// `argv` and `envp`.
fn load_with(
    bytes: &[u8],
    arguments: &[&[u8]],
    environment: &[&[u8]],
) -> Result<Program, UserError> {
    let image = loader::load_at(
        bytes,
        loader::LOAD_BASE + layout::slide(layout::PROGRAM_BITS),
    )
    .map_err(UserError::Load)?;
    let interpreter = match rabbit_elf::Elf::parse(bytes)
        .ok()
        .and_then(|elf| elf.interpreter())
    {
        Some(path) => {
            let bytes = initramfs::resolve_program(path).ok_or(UserError::NoInterpreter)?;
            let base = loader::INTERPRETER_BASE + layout::slide(layout::INTERPRETER_BITS);
            Some(loader::load_at(bytes, base).map_err(UserError::Load)?)
        }
        None => None,
    };
    // Before the program maps anything: its mappings start somewhere of their own.
    space::current().next_mapping.store(
        space::MMAP_BASE + layout::slide(layout::MAPPINGS_BITS),
        core::sync::atomic::Ordering::Release,
    );
    let loaded = stack::Loaded {
        program: &image,
        interpreter_base: interpreter.as_ref().map_or(0, loader::Image::load_base),
    };
    let stack = stack::build(&loaded, syscall::random_bytes(), arguments, environment)
        .map_err(UserError::Stack)?;
    // A dynamically linked program starts in its interpreter.
    let start = interpreter
        .as_ref()
        .map_or(image.entry(), loader::Image::entry);
    Ok(Program {
        image,
        start,
        stack,
    })
}

/// Load `bytes` into the address space the calling thread runs in and return
/// the register state that starts it: the entry, the new stack and nothing else.
pub(crate) fn exec_into(
    bytes: &[u8],
    arguments: &[&[u8]],
    environment: &[&[u8]],
) -> Result<UserStart, UserError> {
    let program = load_with(bytes, arguments, environment)?;
    syscall::set_break(initial_break(&program.image));
    Ok(UserStart {
        rip: program.start,
        rsp: program.stack,
        rflags: 0x202,
        rax: 0,
        rbx: 0,
        rbp: 0,
        r12: 0,
        r13: 0,
        r14: 0,
        r15: 0,
        rdi: 0,
        rsi: 0,
        rdx: 0,
        r8: 0,
        r9: 0,
        r10: 0,
    })
}

/// Entry point of a loaded program, with the load base applied.
pub fn entry(program: &Program) -> u64 {
    program.start
}

/// Address the program image was loaded at.
pub fn load_base(program: &Program) -> u64 {
    program.image.load_base()
}

/// Timer hook for the user subsystem.
///
/// The futex wait queue owns the timeouts, so the timer handler has to run its
/// expiry scan before the scheduler picks the next thread.
pub(crate) fn on_tick() {
    futex::on_tick();
    devices::on_tick();
    alarm::on_tick();
    tty::on_tick();
    load::on_tick();
}

/// Stop the calling user thread if its program is exiting.
pub(crate) fn stop_if_exiting() {
    process::park_while_stopped();
    syscall::stop_if_exiting();
}

/// The `nice` of the program in `slot`, for the scheduler.
pub(crate) fn nice_of(slot: usize) -> isize {
    process::nice_of(slot)
}

/// Enter ring 3 as the first action of a thread created by `clone`.
///
/// Called from the scheduler trampoline with interrupts enabled. The kernel
/// stack still holds `start`, and the assembly reads all registers out of it
/// before the `iretq` leaves the kernel for good.
pub(crate) fn enter_thread(start: UserStart) -> ! {
    stop_if_exiting();
    crate::tlb::enter_user();
    // SAFETY: the caller reached this point from the thread trampoline, the
    // page tables and the IDT are the ones the boot path installed, and `start`
    // holds a user return address and stack that the caller validated. The
    // assembly never returns, so the borrow of the local does not outlive it.
    unsafe { rabbit_enter_user_thread(&start) }
}

/// Load a thread local storage base into `IA32_FS_BASE`.
pub(crate) fn load_fs_base(base: u64) {
    syscall::load_fs_base(base);
}

/// Put a saved user stack pointer into the shared `GS:0` slot.
pub(crate) fn install_user_stack(stack: u64) {
    syscall::install_user_stack(stack);
}

/// The processors have `EFER.NXE` set: pages can forbid execution.
pub(crate) fn use_no_execute() {
    paging::use_no_execute();
}

/// Enable the system call instructions on the calling processor.
pub(crate) fn init_cpu() {
    syscall::init_cpu();
}

/// Print the total of the denials of the boot, when there were any.
pub(crate) fn report_denials() {
    policy::report_denials();
}

/// `true` when the calling processor is set up for system calls.
pub(crate) fn syscall_msrs_programmed() -> bool {
    syscall::msrs_programmed()
}

/// Run the program until it exits.
///
/// Returns the exit status the program passed to `exit_group`. Interrupts are
/// enabled again before returning, because the boot thread continues with the
/// timer driven checks.
pub fn run(program: &Program) -> u64 {
    syscall::set_break(initial_break(&program.image));
    // The boot thread starts without thread local storage; `arch_prctl` moves
    // the base once the program asks for it.
    syscall::load_fs_base(0);
    // The program runs under a page table root of its own, a copy of the boot one.
    if space::use_private_root() {
        crate::kprintln!("[user] page table root: a private copy is loaded");
    } else {
        crate::kprintln!("[user] no frame for a private page table root; keeping the boot one");
    }
    crate::tlb::enter_user();
    // The keyboards plugged in from now on are seen by a thread of their own.
    crate::usb::watch();

    // SAFETY: `load` mapped the entry point and the stack in the user half, the
    // IDT is installed, and the boot path enabled the system call model. The program
    // owns the transition: it returns only through the exit system call.
    let status = unsafe { syscall::enter(program.start, program.stack) };

    cpu::enable_interrupts();
    policy::report_denials();
    crate::kprintln!(
        "[user] threads running at return: {}",
        crate::thread::live_user_threads()
    );
    let (used, capacity) = vm::mapping_usage();
    crate::kprintln!("[user] mappings: {} of {} slots in use", used, capacity);
    crate::kprintln!("[user] large pages mapped: {}", vm::large_pages());
    crate::kprintln!(
        "[user] file page faults: {} ({} large pages)",
        vm::file_page_faults(),
        vm::file_large_pages()
    );
    crate::kprintln!(
        "[user] file large pages mapped in place: {}",
        vm::file_large_in_place()
    );
    crate::kprintln!(
        "[user] file pages mapped in place by mlock: {}",
        vm::file_pinned_in_place()
    );
    crate::kprintln!(
        "[user] pages mapped ahead of an anonymous fault: {}",
        vm::anonymous_pages_ahead()
    );
    crate::kprintln!(
        "[user] frames held in the allocation caches: {}",
        crate::memory::cached_frames()
    );
    crate::profile::report();
    crate::kprintln!(
        "[user] locked pages: {} ({} bytes)",
        vm::locked_pages(),
        vm::locked_bytes()
    );
    let resident = vm::resident();
    crate::kprintln!(
        "[user] resident bytes: {} (anonymous {}, copied file blocks {}, archive pages {})",
        resident.total(),
        resident.anonymous,
        resident.file_blocks,
        resident.archive_pages
    );
    // The frames in the per processor caches are free too: no program has them.
    let free = crate::memory::with(|manager| manager.free_frames()).unwrap_or(0) as u64
        + crate::memory::cached_frames();
    crate::kprintln!(
        "[user] free memory: {} bytes",
        free * rabbit_mm::FRAME_SIZE as u64
    );
    status
}
