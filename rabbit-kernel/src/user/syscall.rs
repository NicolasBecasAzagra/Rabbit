// SPDX-License-Identifier: GPL-2.0-only
//! System call entry configuration and the Linux dispatcher.
//!
//! The processor side is `SYSCALL`/`SYSRET`: `IA32_STAR` holds the kernel and
//! user selectors, `IA32_LSTAR` the entry stub, `IA32_SFMASK` the flags to
//! clear on entry, and `IA32_KERNEL_GS_BASE` the per-CPU area the stub uses to
//! save the user stack pointer. `EFER.SCE` is enabled here because the boot
//! trampoline only enables long mode.
//!
//! The dispatcher follows the Linux x86-64 convention: the number is in RAX,
//! the arguments in RDI, RSI, RDX, R10, R8 and R9, and the result in RAX. A
//! negative result is a negated errno; a call this kernel does not implement
//! returns `-ENOSYS` and prints its number, so a standard library program that
//! needs one more call makes the gap visible in the boot log.
//!
//! ## What the table covers
//!
//! The calls fall into four groups:
//!
//! * Process identity and lifetime: `getpid`, `gettid`, the ids, `exit`,
//!   `exit_group`, `set_tid_address`, `set_robust_list`, `kill`, `tgkill`.
//! * Memory: `brk`, `mmap`, `munmap`, `mprotect`, `madvise`, `mlock` and
//!   `munlock`, with the implementation in [`super::vm`]. Anonymous mappings
//!   reserve address space and fault in their frames on first touch; `mremap`
//!   is not supported and reports `EINVAL`. `sysinfo` reports the free memory.
//! * Threads and signals: `arch_prctl` (thread local storage), the signal
//!   calls, `futex` (with the wait queue in [`super::futex`]), `getcpu` and
//!   `rseq`.
//! * Input and output: the descriptor calls, `write`, `read`, `lseek`,
//!   `uname`, the clocks, `getrandom`, `nanosleep` and `getrusage`.
//!
//! `openat` and `newfstatat` reach the initramfs archive through
//! [`super::initramfs`]: the archive is the root file system, read only, and a
//! user program can open and read any entry. `statx`, `getdents64` and
//! `readlink` are still unimplemented because nothing in the acceptance boot
//! needs directory enumeration or links.

use core::mem::size_of;

use rabbit_arch::cpu;
use rabbit_elf::USER_SPACE_END;
use rabbit_mm::paging::PAGE_SIZE;

use crate::gdt::{CODE_SELECTOR, USER_CODE_SELECTOR};
use crate::net;
use crate::pit;
use crate::{sched, thread};

use rabbit_policy::Access;

use super::errno::*;
use super::{fd, futex, paging, policy, vm};

/// Model specific register that controls extended features.
const MSR_EFER: u32 = 0xc000_0080;
/// Model specific register with the `SYSCALL`/`SYSRET` selectors.
const MSR_STAR: u32 = 0xc000_0081;
/// Model specific register with the `SYSCALL` entry address.
const MSR_LSTAR: u32 = 0xc000_0082;
/// Model specific register with the flags `SYSCALL` clears.
const MSR_SFMASK: u32 = 0xc000_0084;
/// Model specific register with the user thread local storage base.
const MSR_FS_BASE: u32 = 0xc000_0100;
/// `EFER.SCE`: enable the `SYSCALL` and `SYSRET` instructions.
const EFER_SYSCALL_ENABLE: u64 = 1 << 0;
/// `RFLAGS.IF`: mask interrupts while a system call runs.
const RFLAGS_INTERRUPT_FLAG: u64 = 1 << 9;

/// The flags `syscall` clears on entry: trap, interrupt, direction, I/O
/// privilege, nested task and alignment check. A program sets all of these but
/// the interrupt and privilege ones as it likes, and the kernel must not run
/// with them: the compiled copies assume the direction flag is clear, a trap
/// flag raises a debug exception in ring 0 and a nested task flag makes `iretq`
/// fault.
const SYSCALL_CLEARS: u64 = 0x100 | RFLAGS_INTERRUPT_FLAG | 0x400 | 0x3000 | 0x4000 | 0x4_0000;

/// `arch_prctl` operation: set the thread local storage base.
const ARCH_SET_FS: u64 = 0x1002;
/// `arch_prctl` operation: read the thread local storage base.
const ARCH_GET_FS: u64 = 0x1003;

/// `FUTEX_WAIT`: sleep while the futex word keeps the expected value.
const FUTEX_WAIT: u64 = 0;
/// `FUTEX_WAKE`: wake waiters of a futex word.
const FUTEX_WAKE: u64 = 1;
/// `FUTEX_WAIT_BITSET`: the form the Rust standard library uses.
const FUTEX_WAIT_BITSET: u64 = 9;
/// `FUTEX_WAKE_BITSET`: the matching wake operation.
const FUTEX_WAKE_BITSET: u64 = 10;
/// Mask that selects the operation and hides the private and clock flags.
const FUTEX_OPERATION_MASK: u64 = 0x7f;
/// The deadline of `FUTEX_WAIT_BITSET` is read on the wall clock, not on the
/// monotonic one.
const FUTEX_CLOCK_REALTIME: u64 = 256;

/// `read` system call number.
const SYS_READ: u64 = 0;
const SYS_OPEN: u64 = 2;
/// `write` system call number.
const SYS_WRITE: u64 = 1;
/// `pread64`: `read` at an offset, which the loader of glibc uses.
const SYS_PREAD64: u64 = 17;
const SYS_PWRITE64: u64 = 18;
const SYS_PWRITEV2: u64 = 328;
const SYS_FSYNC: u64 = 74;
const SYS_FDATASYNC: u64 = 75;
const SYS_TRUNCATE: u64 = 76;
const SYS_FTRUNCATE: u64 = 77;
/// `readv`.
const SYS_READV: u64 = 19;
/// `writev`.
const SYS_WRITEV: u64 = 20;
/// `close` system call number.
const SYS_CLOSE: u64 = 3;
/// `fstat` system call number.
const SYS_FSTAT: u64 = 5;
/// `poll` system call number.
const SYS_POLL: u64 = 7;
/// `lseek` system call number.
const SYS_LSEEK: u64 = 8;
/// `mmap` system call number.
const SYS_MMAP: u64 = 9;
/// `mprotect` system call number.
const SYS_MPROTECT: u64 = 10;
/// `munmap` system call number.
const SYS_MUNMAP: u64 = 11;
/// `brk` system call number.
const SYS_BRK: u64 = 12;
/// `rt_sigaction` system call number.
const SYS_RT_SIGACTION: u64 = 13;
/// `rt_sigprocmask` system call number.
const SYS_RT_SIGPROCMASK: u64 = 14;
const SYS_RT_SIGRETURN: u64 = 15;
/// `ioctl` system call number.
const SYS_IOCTL: u64 = 16;
/// `sched_yield` system call number.
const SYS_SCHED_YIELD: u64 = 24;
/// `mremap` system call number.
const SYS_MREMAP: u64 = 25;
/// `madvise` system call number.
const F_SETFD: u64 = 2;
const F_GETFL: u64 = 3;
const F_SETFL: u64 = 4;
const SYS_MADVISE: u64 = 28;
const SYS_MSYNC: u64 = 26;
/// `dup` system call number.
const SYS_DUP: u64 = 32;
/// `dup2` system call number.
const SYS_DUP2: u64 = 33;
/// `nanosleep` system call number.
const SYS_NANOSLEEP: u64 = 35;
/// `socket` system call number.
const SYS_SOCKET: u64 = 41;
/// `connect` system call number.
const SYS_CONNECT: u64 = 42;
/// `accept` system call number.
const SYS_ACCEPT: u64 = 43;

/// `accept4` system call number: `accept` with flags (`SOCK_NONBLOCK`,
/// `SOCK_CLOEXEC`), which the standard library uses.
const SYS_ACCEPT4: u64 = 288;
/// `sendto` system call number.
const SYS_SENDTO: u64 = 44;
const SYS_SENDFILE: u64 = 40;
const SYS_SENDMSG: u64 = 46;
const SYS_STATFS: u64 = 137;
const SYS_GETPRIORITY: u64 = 140;
const SYS_SETPRIORITY: u64 = 141;
const SYS_FSTATFS: u64 = 138;
const SYS_RECVMSG: u64 = 47;
/// `recvfrom` system call number.
const SYS_RECVFROM: u64 = 45;
/// `shutdown` system call number.
const SYS_SHUTDOWN: u64 = 48;
/// `bind` system call number.
const SYS_BIND: u64 = 49;
/// `listen` system call number.
const SYS_LISTEN: u64 = 50;
/// `getsockname` system call number.
const SYS_GETSOCKNAME: u64 = 51;
const SYS_GETPEERNAME: u64 = 52;
const SYS_GETSOCKOPT: u64 = 55;
/// `setsockopt` system call number.
const SYS_SETSOCKOPT: u64 = 54;
/// `clone` system call number.
const SYS_CLONE: u64 = 56;
/// `getpid` system call number.
const SYS_GETPID: u64 = 39;
/// `exit` system call number.
const SYS_EXIT: u64 = 60;
/// `kill` system call number.
const SYS_EXECVE: u64 = 59;
const SYS_WAIT4: u64 = 61;
const SYS_KILL: u64 = 62;
/// `uname` system call number.
const SYS_UNAME: u64 = 63;
/// `fcntl` system call number.
const SYS_FCNTL: u64 = 72;
/// `getcwd` system call number.
const SYS_GETCWD: u64 = 79;
/// `readlink` system call number.
const SYS_READLINK: u64 = 89;
const SYS_LINK: u64 = 86;
const SYS_LINKAT: u64 = 265;
const SYS_SYMLINK: u64 = 88;
const SYS_SYMLINKAT: u64 = 266;
/// `sync` system call number.
const SYS_SYNC: u64 = 162;
const SYS_UTIMENSAT: u64 = 280;
/// `reboot` system call number.
const SYS_REBOOT: u64 = 169;
/// `readlinkat` system call number.
const SYS_READLINKAT: u64 = 267;
/// `gettimeofday` system call number.
const SYS_GETTIMEOFDAY: u64 = 96;
/// `time`: glibc calls it where there is no vDSO.
const SYS_TIME: u64 = 201;
/// `getrusage` system call number.
const SYS_GETRUSAGE: u64 = 98;
/// `sysinfo` system call number.
const SYS_SYSINFO: u64 = 99;
/// Size of `struct sysinfo` on x86-64.
const SYSINFO_SIZE: usize = 112;
/// `getuid` system call number.
const SYS_GETUID: u64 = 102;
/// `getgid` system call number.
const SYS_GETGID: u64 = 104;
/// `geteuid` system call number.
const SYS_GETEUID: u64 = 107;
/// `getegid` system call number.
const SYS_GETEGID: u64 = 108;
/// `getppid` system call number.
const SYS_GETPPID: u64 = 110;
const SYS_SETPGID: u64 = 109;
const SYS_GETPGRP: u64 = 111;
const SYS_SETSID: u64 = 112;
const SYS_GETPGID: u64 = 121;
const SYS_GETSID: u64 = 124;
/// `sigaltstack` system call number.
const SYS_SIGALTSTACK: u64 = 131;
/// `mlock` system call number.
const SYS_MLOCK: u64 = 149;
/// `munlock` system call number.
const SYS_MUNLOCK: u64 = 150;
/// `prctl` system call number.
const SYS_PRCTL: u64 = 157;
/// `arch_prctl` system call number.
const SYS_ARCH_PRCTL: u64 = 158;
/// `gettid` system call number.
const SYS_GETTID: u64 = 186;
/// `futex` system call number.
const SYS_FUTEX: u64 = 202;
/// `sched_getaffinity` system call number.
const SYS_SCHED_GETAFFINITY: u64 = 204;
/// `getdents64` system call number.
const SYS_GETDENTS64: u64 = 217;
/// `set_tid_address` system call number.
const SYS_SET_TID_ADDRESS: u64 = 218;
/// `fadvise64` system call number.
const SYS_FADVISE64: u64 = 221;
/// `clock_gettime` system call number.
const SYS_CLOCK_GETTIME: u64 = 228;
/// `clock_nanosleep` system call number.
const SYS_CLOCK_NANOSLEEP: u64 = 230;
/// `exit_group` system call number.
const SYS_EXIT_GROUP: u64 = 231;
/// `tgkill` system call number.
const SYS_TGKILL: u64 = 234;
/// `tkill` system call number, what `raise` of musl uses.
const SYS_TKILL: u64 = 200;
/// `openat` system call number.
const SYS_OPENAT: u64 = 257;
/// `newfstatat` system call number.
const SYS_NEWFSTATAT: u64 = 262;
/// `set_robust_list` system call number.
const SYS_SET_ROBUST_LIST: u64 = 273;
/// `dup3` system call number.
const SYS_DUP3: u64 = 292;
/// `pipe2` system call number.
const SYS_PIPE2: u64 = 293;
/// `pipe` system call number.
const SYS_PIPE: u64 = 22;
/// The calls on paths.
const SYS_STAT: u64 = 4;
const SYS_LSTAT: u64 = 6;
const SYS_ACCESS: u64 = 21;
const SYS_CHDIR: u64 = 80;
const SYS_RENAME: u64 = 82;
const SYS_MKDIR: u64 = 83;
const SYS_RMDIR: u64 = 84;
const SYS_UNLINK: u64 = 87;
const SYS_UMASK: u64 = 95;
const SYS_CHMOD: u64 = 90;
const SYS_FCHMOD: u64 = 91;
const SYS_CHOWN: u64 = 92;
const SYS_FCHOWN: u64 = 93;
const SYS_LCHOWN: u64 = 94;
const SYS_FCHOWNAT: u64 = 260;
const SYS_FCHMODAT: u64 = 268;
const SYS_EPOLL_CREATE: u64 = 213;
const SYS_EPOLL_WAIT: u64 = 232;
const SYS_EPOLL_CTL: u64 = 233;
const SYS_EPOLL_PWAIT: u64 = 281;
const SYS_EPOLL_CREATE1: u64 = 291;
const SYS_SOCKETPAIR: u64 = 53;
const SYS_GETITIMER: u64 = 36;
const SYS_ALARM: u64 = 37;
const SYS_SETITIMER: u64 = 38;
const SYS_SELECT: u64 = 23;
const SYS_PSELECT6: u64 = 270;
const SYS_MKDIRAT: u64 = 258;
const SYS_UNLINKAT: u64 = 263;
const SYS_RENAMEAT: u64 = 264;
const SYS_FACCESSAT: u64 = 269;
const SYS_PPOLL: u64 = 271;
const SYS_RENAMEAT2: u64 = 316;
const SYS_FACCESSAT2: u64 = 439;
/// `AT_REMOVEDIR` of `unlinkat`.
const AT_REMOVEDIR: u64 = 0x200;
/// `fork` system call number.
const SYS_FORK: u64 = 57;
/// `pause` system call number.
const SYS_PAUSE: u64 = 34;
/// `vfork` system call number.
const SYS_VFORK: u64 = 58;
/// `rt_sigsuspend` system call number.
const SYS_RT_SIGSUSPEND: u64 = 130;
/// `prlimit64` system call number.
const SYS_PRLIMIT64: u64 = 302;
/// `getcpu` system call number.
const SYS_GETCPU: u64 = 309;
/// `getrandom` system call number.
const SYS_GETRANDOM: u64 = 318;
/// `membarrier` system call number.
const SYS_MEMBARRIER: u64 = 324;
/// `statx` system call number.
const SYS_STATX: u64 = 332;
/// `rseq` system call number.
const SYS_RSEQ: u64 = 334;
/// `clone3` system call number.
const SYS_CLONE3: u64 = 435;
/// The private call that installs the capability policy of the program.
///
/// The number is Rabbit's own: Linux answers `ENOSYS` for it, and the agent
/// uses that answer to learn that the kernel has no such call, which does not
/// say which kernel it is. 500 is above the last
/// x86-64 Linux call this repository knows of, but no copy of the Linux
/// system call table is in the tree, so that it is free there is not verified
/// here.
const SYS_RABBIT_POLICY: u64 = 500;

/// Rabbit's call for the devices of the machine (issue 34): open one, size and read and write its
/// registers. The operations and the rules are in `devices`.
const SYS_RABBIT_DEVICE: u64 = 501;

/// `RLIMIT_STACK` resource number.
const RLIMIT_STACK: u64 = 3;
/// `RLIMIT_NOFILE` resource number.
const RLIMIT_NOFILE: u64 = 7;

/// `AT_FDCWD`: resolve a path against the process working directory.
///
/// The kernel has no working directory, so this value names the archive root.
/// A directory descriptor is an `int`: glibc leaves the upper half of the
/// register zero and musl sign extends it, so only the low half is compared.
const AT_FDCWD: i32 = -100;
/// `AT_SYMLINK_NOFOLLOW`: `newfstatat` must not follow a symbolic link.
const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
/// `AT_EMPTY_PATH`: `newfstatat` may describe the descriptor itself.
const AT_EMPTY_PATH: u64 = 0x1000;

/// Size of the kernel buffer a path is copied into: the longest path a policy
/// can accept, 255 bytes, and a byte more so a longer path is told apart.
const PATH_COPY_LEN: usize = rabbit_policy::PATH_BUFFER_LEN;

/// `AF_INET`: the internet address family.
const AF_INET: u16 = 2;
/// `SOCK_DGRAM`: a datagram socket.
const SOCK_DGRAM: u16 = 2;
/// `SOCK_STREAM`: a stream socket.
const SOCK_STREAM: u16 = 1;
/// Bits of the socket type that select the kind of socket.
const SOCK_TYPE_MASK: u64 = 0xf;
/// Size of `struct sockaddr_in`, the only address a socket call accepts.
const SOCKADDR_IN_SIZE: u64 = 16;

/// Stack limit reported to the program, 8 MiB.
const STACK_LIMIT: u64 = 8 * 1024 * 1024;
/// Open file limit reported to the program.
const NOFILE_LIMIT: u64 = fd::MAX_DESCRIPTORS as u64;

/// Share the address space with the parent.
const CLONE_VM: u64 = 0x0000_0100;
/// Share the file system information.
const CLONE_FS: u64 = 0x0000_0200;
/// Share the descriptor table.
const CLONE_FILES: u64 = 0x0000_0400;
/// Share the signal handlers.
const CLONE_SIGHAND: u64 = 0x0000_0800;
/// Put the child in the same thread group.
const CLONE_THREAD: u64 = 0x0001_0000;
/// Share the System V semaphore undo list.
const CLONE_SYSVSEM: u64 = 0x0004_0000;
/// Store the child's thread local storage base from the fifth argument.
const CLONE_SETTLS: u64 = 0x0008_0000;
/// Write the child thread identifier to `parent_tid` before the child runs.
const CLONE_PARENT_SETTID: u64 = 0x0010_0000;
/// Clear `child_tid` and wake its futex when the child exits.
const CLONE_CHILD_CLEARTID: u64 = 0x0020_0000;

/// The parent sleeps until the child ends.
const CLONE_VFORK: u64 = 0x0000_4000;
/// The exit signal of a child, the one `wait4` expects with it.
const SIGCHLD: u64 = 17;

/// A bit Linux ignores, which `pthread_create` of musl sets.
const CLONE_DETACHED: u64 = 0x0040_0000;

/// Flags this kernel implements for `clone`.
/// `CLONE_CHILD_SETTID`: the new thread finds its identifier at `child_tid`.
const CLONE_CHILD_SETTID: u64 = 0x0100_0000;

const CLONE_SUPPORTED: u64 = CLONE_CHILD_SETTID
    | CLONE_VM
    | CLONE_FS
    | CLONE_FILES
    | CLONE_SIGHAND
    | CLONE_THREAD
    | CLONE_SYSVSEM
    | CLONE_SETTLS
    | CLONE_PARENT_SETTID
    | CLONE_CHILD_CLEARTID
    | CLONE_DETACHED
    | CLONE_VFORK;

/// Number of bytes in each `utsname` field, including the terminating NUL.
const UTS_FIELD: usize = 65;

/// Size of `struct timespec` and `struct timeval`.
const TIME_SIZE: usize = 16;

/// Number of bytes `getrandom` writes per pseudo random draw.
const RANDOM_CHUNK: usize = 16;

/// How long thread 0 waits for the other threads of an exiting program. It is
/// longer than the longest wait inside a system call, the five seconds of the
/// network calls.
const EXIT_TIMEOUT_TICKS: u64 = 10 * pit::TICK_HZ;

extern "C" {
    /// Assembly entry point installed in `IA32_LSTAR`.
    fn rabbit_syscall_entry();
    /// Assembly transition from ring 0 to ring 3.
    fn rabbit_enter_user_mode(entry: u64, stack: u64) -> u64;
    /// Assembly return from an exit system call into the kernel.
    fn rabbit_user_return(status: u64) -> !;
}

/// The value of `IA32_STAR`.
///
/// STAR[47:32] is the kernel code selector and STAR[63:48] the base the SYSRET
/// selectors are derived from: code is base + 16 and stack is base + 8. With
/// the ring 3 data selector at 0x23 the base is the ring 3 code selector 0x1B,
/// so SYSRET returns to code 0x2B and stack 0x23.
const STAR: u64 = ((CODE_SELECTOR as u64) << 32) | ((USER_CODE_SELECTOR as u64) << 48);

/// Enable `SYSCALL`/`SYSRET` on the calling processor and point the entry at
/// the assembly stub.
///
/// The registers belong to one processor, so every processor calls this.
pub fn init_cpu() {
    let entry = rabbit_syscall_entry as *const () as u64;

    let efer = cpu::read_msr(MSR_EFER);
    // SAFETY: EFER exists on every x86_64 CPU that has SYSCALL, and only the
    // system call enable bit is added. STAR, LSTAR and SFMASK exist on the same
    // CPUs and receive values built from installed descriptors and the stub
    // address.
    unsafe {
        cpu::write_msr(MSR_EFER, efer | EFER_SYSCALL_ENABLE);
        cpu::write_msr(MSR_STAR, STAR);
        cpu::write_msr(MSR_LSTAR, entry);
        cpu::write_msr(MSR_SFMASK, SYSCALL_CLEARS);
    }
}

/// `true` when the registers of the calling processor hold what [`init_cpu`]
/// writes.
pub fn msrs_programmed() -> bool {
    cpu::read_msr(MSR_EFER) & EFER_SYSCALL_ENABLE != 0
        && cpu::read_msr(MSR_STAR) == STAR
        && cpu::read_msr(MSR_LSTAR) == rabbit_syscall_entry as *const () as u64
        && cpu::read_msr(MSR_SFMASK) == SYSCALL_CLEARS
}

/// Address of the per-CPU block, for a new user thread's initial GS state.
pub(crate) fn per_cpu_address() -> u64 {
    crate::percpu::this().base()
}

/// User stack pointer the stub stored at `GS:0` on entry.
pub(crate) fn user_stack() -> u64 {
    // SAFETY: the stub is the only writer, it runs on this CPU with interrupts
    // masked, and the caller holds the same exclusion.
    unsafe { *crate::percpu::this().user_stack.get() }
}

/// Put a saved user stack pointer back into the `GS:0` slot.
///
/// The scheduler calls this before switching to a thread that was inside a
/// system call, because the slot belongs to the processor, not to the thread.
pub(crate) fn install_user_stack(stack: u64) {
    // SAFETY: the caller runs with interrupts disabled, so no other thread can
    // enter a system call and race this write on the same CPU.
    unsafe {
        *crate::percpu::this().user_stack.get() = stack;
    }
}

/// Load a thread local storage base into `IA32_FS_BASE`.
///
/// The caller owns the MSR: the scheduler calls this when it switches to a
/// user thread, and `arch_prctl` when the running thread changes its own base.
pub(crate) fn load_fs_base(base: u64) {
    // SAFETY: FS_BASE exists on every x86_64 CPU and the scheduler and
    // `arch_prctl` only pass user addresses or the initial zero.
    unsafe { cpu::write_msr(MSR_FS_BASE, base) };
}

/// Remember the initial program break so `brk` can report it.
pub fn set_break(address: u64) {
    vm::set_break(address);
}

/// Move to ring 3 and return the program's exit status.
///
/// # Safety
///
/// The user half must be mapped and the IDT installed: the program runs until
/// it issues `exit_group`, and any fault it takes is reported by the kernel.
pub unsafe fn enter(entry: u64, stack: u64) -> u64 {
    // SAFETY: the caller guarantees the user address space and the exception
    // handlers are ready, which is what the assembly transition requires.
    unsafe { rabbit_enter_user_mode(entry, stack) }
}

/// Yield 16 random bytes for `AT_RANDOM`.
pub fn random_bytes() -> [u8; 16] {
    let mut output = [0u8; RANDOM_CHUNK];
    random_fill(&mut output);
    output
}

/// Fill `bytes` from the generator of the kernel (ChaCha20 seeded by the
/// hardware, see `random.rs`).
fn random_fill(bytes: &mut [u8]) {
    crate::random::fill(bytes);
}

/// Rust half of the system call entry.
///
/// The arguments arrive in the Linux order: `argument4` was R10, `argument5`
/// was R8 and `argument6` was R9.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn rabbit_syscall_dispatch(
    number: u64,
    argument1: u64,
    argument2: u64,
    argument3: u64,
    argument4: u64,
    argument5: u64,
    argument6: u64,
) -> i64 {
    // The stub left the user stack pointer in the per-CPU slot. Copy it into
    // the thread control block now, before any call can block and let another
    // thread overwrite the shared slot.
    if let Some(id) = crate::sched::current_id() {
        crate::thread::set_user_stack(id, user_stack());
    }

    stop_if_exiting();
    // What a futex wait asked for, to go back to it.
    let mut waited = None;
    let mut result = match number {
        SYS_READ => sys_read(argument1, argument2, argument3),
        SYS_WRITE => sys_write(argument1, argument2, argument3),
        SYS_PREAD64 => sys_pread(argument1, argument2, argument3, argument4),
        SYS_PWRITE64 => sys_pwrite(argument1, argument2, argument3, argument4, false),
        SYS_PWRITEV2 => sys_pwritev2(argument1, argument2, argument3, argument4, argument6),
        SYS_FTRUNCATE => match usize::try_from(argument2 as i64) {
            Ok(length) => fd::truncate_descriptor(argument1, length),
            Err(_) => EINVAL,
        },
        SYS_TRUNCATE => match usize::try_from(argument2 as i64) {
            Ok(length) => sys_change_path(AT_FDCWD as u64, argument1, true, |path| {
                fd::truncate(path, length)
            }),
            Err(_) => EINVAL,
        },
        SYS_FSYNC | SYS_FDATASYNC => fd::sync(argument1),
        SYS_UTIMENSAT => sys_utimensat(argument1, argument2, argument3, argument4),
        SYS_READV => sys_readv(argument1, argument2, argument3),
        SYS_WRITEV => sys_writev(argument1, argument2, argument3),
        SYS_OPEN => sys_open(argument1, argument2, argument3),
        SYS_OPENAT => sys_openat(argument1, argument2, argument3, argument4),
        SYS_CLOSE => fd::close(argument1),
        SYS_FSTAT => sys_fstat(argument1, argument2),
        SYS_LSEEK => fd::seek(argument1, argument2 as i64, argument3),
        SYS_NEWFSTATAT => sys_newfstatat(argument1, argument2, argument3, argument4),
        // A call that is not implemented answers ENOSYS, which is what tells
        // the standard library to try the older call. ENOENT would say that
        // the file does not exist, and a program that asks for the metadata
        // of a file that is there would believe it is gone.
        SYS_STATX => ENOSYS,
        SYS_GETDENTS64 => sys_getdents64(argument1, argument2, argument3),
        SYS_POLL => sys_poll(
            argument1,
            argument2,
            u64::try_from(argument3 as i32)
                .ok()
                .map(|ms| ms * 1_000_000),
        ),
        SYS_PPOLL => match user_timeout(argument3) {
            Ok(limit) => sys_poll(argument1, argument2, limit),
            Err(error) => error,
        },
        SYS_STAT => sys_newfstatat(AT_FDCWD as u64, argument1, argument2, 0),
        SYS_LSTAT => sys_newfstatat(AT_FDCWD as u64, argument1, argument2, AT_SYMLINK_NOFOLLOW),
        SYS_CHDIR => sys_chdir(argument1),
        SYS_MKDIR => sys_change_path(AT_FDCWD as u64, argument1, false, |path| {
            fd::make_directory(path, argument2 as u32)
        }),
        SYS_MKDIRAT => sys_change_path(argument1, argument2, false, |path| {
            fd::make_directory(path, argument3 as u32)
        }),
        SYS_RMDIR => sys_change_path(AT_FDCWD as u64, argument1, false, |path| {
            fd::remove(path, true)
        }),
        SYS_UNLINK => sys_change_path(AT_FDCWD as u64, argument1, false, |path| {
            fd::remove(path, false)
        }),
        SYS_UNLINKAT => sys_change_path(argument1, argument2, false, |path| {
            fd::remove(path, argument3 & AT_REMOVEDIR != 0)
        }),
        SYS_RENAME => sys_rename(AT_FDCWD as u64, argument1, AT_FDCWD as u64, argument2),
        SYS_RENAMEAT | SYS_RENAMEAT2 if number == SYS_RENAMEAT || argument5 == 0 => {
            sys_rename(argument1, argument2, argument3, argument4)
        }
        SYS_ACCESS => sys_access(AT_FDCWD as u64, argument1),
        SYS_FACCESSAT | SYS_FACCESSAT2 => sys_access(argument1, argument2),
        SYS_UMASK => i64::from(super::cwd::set_mask(argument1 as u32)),
        SYS_CHMOD => sys_change(AT_FDCWD as u64, argument1, true, mode_of(argument2)),
        SYS_FCHMODAT => sys_change(argument1, argument2, true, mode_of(argument3)),
        SYS_FCHMOD => fd::change_descriptor(argument1, mode_of(argument2)),
        SYS_CHOWN | SYS_LCHOWN => sys_change(
            AT_FDCWD as u64,
            argument1,
            number == SYS_CHOWN,
            owner_of(argument2, argument3),
        ),
        SYS_FCHOWN => fd::change_descriptor(argument1, owner_of(argument2, argument3)),
        SYS_FCHOWNAT => sys_change(
            argument1,
            argument2,
            argument5 & AT_SYMLINK_NOFOLLOW == 0,
            owner_of(argument3, argument4),
        ),
        // The size says nothing, and must still be positive.
        SYS_EPOLL_CREATE if (argument1 as i32) <= 0 => EINVAL,
        SYS_EPOLL_CREATE => sys_epoll_create(0),
        SYS_EPOLL_CREATE1 => sys_epoll_create(argument1),
        SYS_EPOLL_CTL => sys_epoll_ctl(argument1, argument2, argument3, argument4),
        // As for `ppoll`, the signal mask of `epoll_pwait` is not applied.
        SYS_EPOLL_WAIT | SYS_EPOLL_PWAIT => {
            sys_epoll_wait(argument1, argument2, argument3, argument4)
        }
        SYS_ALARM => sys_alarm(argument1),
        SYS_GETITIMER => sys_getitimer(argument1, argument2),
        SYS_SETITIMER => sys_setitimer(argument1, argument2, argument3),
        // A `timeval` counts microseconds, a `timespec` nanoseconds.
        SYS_SELECT => sys_select(
            argument1,
            [argument2, argument3, argument4],
            argument5,
            1000,
        ),
        // As for `ppoll`, the signal mask of the sixth argument is not applied.
        SYS_PSELECT6 => sys_select(argument1, [argument2, argument3, argument4], argument5, 1),
        // As `stat`, it says nothing of a path that is not there.
        SYS_GETPRIORITY => sys_getpriority(argument1, argument2),
        SYS_SETPRIORITY => sys_setpriority(argument1, argument2, argument3),
        SYS_STATFS => sys_statfs_path(argument1, argument2),
        SYS_FSTATFS if fd::is_open(argument1) => sys_statfs(argument2),
        SYS_FSTATFS => EBADF,
        SYS_SENDMSG => sys_sendmsg(argument1, argument2, argument3),
        SYS_RECVMSG => sys_recvmsg(argument1, argument2, argument3),
        SYS_SENDFILE => sys_sendfile(argument1, argument2, argument3, argument4),
        SYS_IOCTL => sys_ioctl(argument1, argument2, argument3),
        SYS_FCNTL if matches!(argument2, F_GETLK | F_SETLK | F_SETLKW) => {
            sys_record_lock(argument1, argument2, argument3)
        }
        SYS_FCNTL => fd::fcntl(argument1, argument2, argument3),
        SYS_PRLIMIT64 => sys_prlimit64(argument2, argument3, argument4),
        SYS_SCHED_GETAFFINITY => sys_sched_getaffinity(argument2, argument3),
        SYS_SCHED_YIELD => {
            sched::yield_now();
            0
        }
        SYS_GETCPU => sys_getcpu(argument1, argument2),
        SYS_BRK => i64::try_from(vm::sys_brk(argument1)).unwrap_or(i64::MAX),
        SYS_MMAP => sys_mmap(
            argument1, argument2, argument3, argument4, argument5, argument6,
        ),
        SYS_MUNMAP => result(vm::munmap(argument1, argument2)),
        SYS_MPROTECT => result(vm::mprotect(argument1, argument2, argument3)),
        // A shared mapping of a file is the file: nothing waits to be written.
        SYS_MSYNC if argument1 % 4096 != 0 => EINVAL,
        SYS_MSYNC => 0,
        SYS_MADVISE => result(vm::madvise(argument1, argument2, argument3)),
        SYS_MLOCK => result(vm::mlock(argument1, argument2)),
        SYS_MUNLOCK => result(vm::munlock(argument1, argument2)),
        SYS_MREMAP => sys_mremap(argument1, argument2, argument3, argument4, argument5),
        SYS_ARCH_PRCTL => sys_arch_prctl(argument1, argument2),
        SYS_RT_SIGACTION => sys_rt_sigaction(argument1, argument2, argument3),
        SYS_RT_SIGPROCMASK => sys_rt_sigprocmask(argument1, argument2, argument3),
        SYS_RT_SIGRETURN => super::signal::sigreturn(user_stack()),
        SYS_SIGALTSTACK => super::signal::sigaltstack(argument1, argument2, user_stack()),
        SYS_SET_TID_ADDRESS => current_tid(),
        SYS_SET_ROBUST_LIST => 0,
        // Nothing keeps a restartable sequence area up to date, and glibc
        // reads the processor from it when the call says it is registered.
        SYS_RSEQ => ENOSYS,
        // glibc tries it first and falls back to `clone`.
        SYS_CLONE3 => ENOSYS,
        SYS_PRCTL => 0,
        SYS_UNAME => sys_uname(argument1),
        SYS_CLOCK_GETTIME => sys_clock_gettime(argument1, argument2),
        SYS_GETTIMEOFDAY => sys_gettimeofday(argument1, argument2),
        SYS_TIME => sys_time(argument1),
        SYS_GETRANDOM => sys_getrandom(argument1, argument2, argument3),
        SYS_RABBIT_POLICY => policy::install(argument1, argument2),
        SYS_RABBIT_DEVICE => super::devices::call(
            argument1, argument2, argument3, argument4, argument5, argument6,
        ),
        SYS_FUTEX => sys_futex(argument1, argument2, argument3, argument4, &mut waited),
        SYS_EXECVE => sys_execve(argument1, argument2, argument3),
        SYS_WAIT4 => sys_wait4(argument1, argument2, argument3),
        SYS_CLONE => sys_clone(argument1, argument2, argument3, argument4, argument5),
        SYS_FORK => sys_clone(SIGCHLD, 0, 0, 0, 0),
        SYS_VFORK => sys_clone(CLONE_VM | CLONE_VFORK | SIGCHLD, 0, 0, 0, 0),
        SYS_RT_SIGSUSPEND => sys_rt_sigsuspend(argument1),
        SYS_PAUSE => sleep_until_signal(),
        SYS_EXIT => sys_exit(argument1),
        SYS_EXIT_GROUP => sys_exit_group(argument1),
        SYS_GETPID => super::process::current_pid() as i64,
        SYS_GETTID => current_tid(),
        SYS_GETPPID => super::process::current_ppid() as i64,
        SYS_SETPGID => sys_setpgid(argument1, argument2),
        SYS_GETPGRP => sys_getpgid(0),
        SYS_GETPGID => sys_getpgid(argument1),
        SYS_SETSID => super::process::new_session().map_or(EPERM, |pid| pid as i64),
        SYS_GETSID => sys_getsid(argument1),
        SYS_GETUID | SYS_GETEUID | SYS_GETGID | SYS_GETEGID => 0,
        // No links: glibc asks for the name of its executable and goes on.
        SYS_LINK => sys_link(AT_FDCWD as u64, argument1, AT_FDCWD as u64, argument2, 0),
        SYS_LINKAT => sys_link(argument1, argument2, argument3, argument4, argument5),
        SYS_SYMLINK => sys_symlink(argument1, AT_FDCWD as u64, argument2),
        SYS_SYMLINKAT => sys_symlink(argument1, argument2, argument3),
        SYS_READLINK => sys_readlink(AT_FDCWD as u64, argument1, argument2, argument3),
        SYS_READLINKAT => sys_readlink(argument1, argument2, argument3, argument4),
        // Nothing is ever written to a file, so there is nothing to flush.
        SYS_SYNC => 0,
        // Advice about reading a file: every file is in memory already.
        SYS_FADVISE64 => 0,
        // With someone at the terminal the machine can be turned off. A boot
        // that runs by itself is refused and the program then exits, which is
        // what keeps its status.
        SYS_REBOOT if super::tty::enabled() => sys_reboot(argument1, argument2, argument3),
        SYS_REBOOT => EPERM,
        SYS_GETCWD => sys_getcwd(argument1, argument2),
        SYS_PIPE => sys_pipe2(argument1, 0),
        SYS_PIPE2 => sys_pipe2(argument1, argument2),
        SYS_SOCKETPAIR => sys_socketpair(argument1, argument2, argument3, argument4),
        SYS_DUP => fd::dup(argument1, 0, false),
        SYS_DUP2 => fd::dup_to(argument1, argument2, false),
        SYS_DUP3 => {
            if argument3 & !fd::O_CLOEXEC != 0 || argument1 == argument2 {
                EINVAL
            } else {
                fd::dup_to(argument1, argument2, argument3 != 0)
            }
        }
        SYS_KILL => sys_kill(argument1, argument2),
        SYS_TGKILL => sys_tgkill(argument1, argument2, argument3),
        SYS_TKILL => sys_tkill(argument1, argument2),
        SYS_SOCKET => sys_socket(argument1, argument2, argument3),
        SYS_CONNECT => sys_connect(argument1, argument2, argument3),
        SYS_ACCEPT => sys_accept(argument1, argument2, argument3, 0),
        SYS_ACCEPT4 => sys_accept(argument1, argument2, argument3, argument4),
        SYS_BIND => sys_bind(argument1, argument2, argument3),
        SYS_LISTEN => sys_listen(argument1, argument2),
        SYS_SENDTO => sys_sendto(
            argument1, argument2, argument3, argument4, argument5, argument6,
        ),
        SYS_RECVFROM => sys_recvfrom(
            argument1, argument2, argument3, argument4, argument5, argument6,
        ),
        SYS_GETSOCKNAME => sys_getsockname(argument1, argument2, argument3),
        SYS_GETPEERNAME => sys_getpeername(argument1, argument2, argument3),
        SYS_GETSOCKOPT => sys_getsockopt(argument1, argument2, argument3, argument4, argument5),
        SYS_SETSOCKOPT => sys_setsockopt(argument1),
        SYS_SHUTDOWN => sys_shutdown(argument1, argument2),
        SYS_NANOSLEEP => sys_nanosleep(argument1, argument2),
        SYS_CLOCK_NANOSLEEP => sys_clock_nanosleep(argument1, argument2, argument3, argument4),
        SYS_GETRUSAGE => sys_getrusage(argument2),
        SYS_SYSINFO => sys_sysinfo(argument1),
        SYS_MEMBARRIER => 0,
        _ => {
            if !super::tty::enabled() {
                crate::kprintln!("syscall unimplemented: {}", number);
            }
            ENOSYS
        }
    };
    loop {
        super::process::park_while_stopped();
        stop_if_exiting();
        let restart = (result == EINTR && restarts(number, argument4)).then_some(number);
        if let Some(result) = deliver_signal(result, restart) {
            return result;
        }
        match waited {
            // No handler runs on this thread: the signal that woke it was for
            // another one, and the wait goes on to the same end.
            Some(wait) if result == EINTR => result = wait_again(wait),
            _ => return result,
        }
    }
}

/// A futex wait as it was asked for.
#[derive(Clone, Copy)]
struct Waited {
    address: u64,
    expected: u32,
    /// Uptime in nanoseconds at which it gives up.
    until: Option<u64>,
}

fn wait_again(wait: Waited) -> i64 {
    let left = wait
        .until
        .map(|until| until.saturating_sub(crate::clock::uptime_nanoseconds()));
    futex::wait(wait.address, wait.expected, left)
}

/// The calls that Linux runs again after a handler that asked with
/// `SA_RESTART`. Those that wait for a time, `poll` and the sleeps, are not
/// among them.
fn restarts(number: u64, argument4: u64) -> bool {
    matches!(
        number,
        SYS_READ
            | SYS_WRITE
            | SYS_READV
            | SYS_WRITEV
            | SYS_WAIT4
            | SYS_ACCEPT
            | SYS_ACCEPT4
            | SYS_CONNECT
            | SYS_RECVFROM
            | SYS_SENDTO
            | SYS_IOCTL
    ) || (number == SYS_FUTEX && argument4 == 0)
}

/// Run the handler of a pending signal before the thread goes back to ring 3.
///
/// The registers are the ones the stub saved; the handler gets its own, and the
/// result of the call is kept in the frame the handler returns through.
///
/// Returns what the call returns when a handler is to run, `None` when none is.
fn deliver_signal(result: i64, restart: Option<u64>) -> Option<i64> {
    if !super::signal::deliverable() {
        return None;
    }
    let frame = current_frame().cast_mut();
    // The slots of the frame, as `rabbit_syscall_entry` pushed them.
    let slot = |index: usize| -> *mut u64 { frame.wrapping_add(index) };
    // SAFETY: the stub wrote a pointer to its own frame on the current kernel
    // stack, interrupts are masked, and every index below is one of the fifteen
    // pushed words.
    let read = |index: usize| unsafe { slot(index).read_volatile() };
    let mut regs = super::signal::Regs {
        r15: read(0),
        r14: read(1),
        r13: read(2),
        r12: read(3),
        r10: read(4),
        r9: read(5),
        r8: read(6),
        rbp: read(7),
        rdi: read(8),
        rsi: read(9),
        rdx: read(10),
        rbx: read(11),
        rax: result as u64,
        r11: read(13),
        rcx: read(14),
        rip: read(14),
        rflags: read(13),
        rsp: user_stack(),
    };
    if !super::signal::deliver(&mut regs, restart) {
        return None;
    }
    // SAFETY: as above.
    let write = |index: usize, value: u64| unsafe { slot(index).write_volatile(value) };
    write(8, regs.rdi);
    write(9, regs.rsi);
    write(10, regs.rdx);
    write(14, regs.rip);
    write(13, regs.rflags);
    install_user_stack(regs.rsp);
    if let Some(id) = crate::sched::current_id() {
        crate::thread::set_user_stack(id, regs.rsp);
    }
    Some(0)
}

/// `true` when the program is exiting or a signal waits for it: what ends a
/// sleep early.
pub(super) fn interrupted() -> bool {
    exit_requested() || super::signal::deliverable()
}

/// Turn a `Result` that carries no value into the dispatcher return type.
fn result(operation: Result<(), i64>) -> i64 {
    match operation {
        Ok(()) => 0,
        Err(error) => error,
    }
}

/// `write`: send `length` bytes from the user buffer to a descriptor.
fn sys_write(descriptor: u64, buffer: u64, length: u64) -> i64 {
    // As large as `PIPE_BUF`, so a write a pipe must not split goes in one.
    let mut bounce = [0u8; fd::PIPE_BUF];
    let length = usize::try_from(length).unwrap_or(usize::MAX);
    let mut written = 0;
    loop {
        let count = (length - written).min(bounce.len());
        let Some(source) = buffer.checked_add(written as u64) else {
            return EFAULT;
        };
        let result = if copy_in(source, &mut bounce[..count]) {
            fd::write(descriptor, &bounce[..count])
        } else {
            EFAULT
        };
        // What went in stays written: an error after it is for the next call.
        if result < 0 {
            return if written == 0 { result } else { written as i64 };
        }
        written += result as usize;
        // A socket takes what it takes in one call.
        if written >= length || result == 0 || fd::socket_index(descriptor).is_ok() || interrupted()
        {
            return written as i64;
        }
    }
}

/// `pwrite64`: as [`sys_write`], at an offset of the file.
fn sys_pwrite(descriptor: u64, buffer: u64, length: u64, offset: u64, noappend: bool) -> i64 {
    if i64::try_from(offset).is_err() {
        return EINVAL;
    }
    let mut bounce = [0u8; fd::PIPE_BUF];
    let length = usize::try_from(length).unwrap_or(usize::MAX);
    let mut written = 0;
    loop {
        let count = (length - written).min(bounce.len());
        let Some(source) = buffer.checked_add(written as u64) else {
            return EFAULT;
        };
        let result = if copy_in(source, &mut bounce[..count]) {
            fd::write_at(
                descriptor,
                &bounce[..count],
                offset + written as u64,
                noappend,
            )
        } else {
            EFAULT
        };
        if result < 0 {
            return if written == 0 { result } else { written as i64 };
        }
        written += result as usize;
        if written >= length || result == 0 || interrupted() {
            return written as i64;
        }
    }
}

/// `pwritev2`, which is how musl writes at an offset: each buffer of the vector
/// after the one before. `RWF_NOAPPEND` writes at the offset even where the file
/// was opened to append; the flags about durability say nothing of a store in
/// memory, and the others are refused.
fn sys_pwritev2(descriptor: u64, vector: u64, count: u64, offset: u64, flags: u64) -> i64 {
    const RWF_HIPRI: u64 = 0x01;
    const RWF_DSYNC: u64 = 0x02;
    const RWF_SYNC: u64 = 0x04;
    const RWF_NOAPPEND: u64 = 0x20;
    if flags & !(RWF_HIPRI | RWF_DSYNC | RWF_SYNC | RWF_NOAPPEND) != 0 {
        return EOPNOTSUPP;
    }
    if count > MAX_IOVEC {
        return EINVAL;
    }
    // An offset of -1 is the position of the open file.
    if offset == u64::MAX {
        return sys_writev(descriptor, vector, count);
    }
    if i64::try_from(offset).is_err() {
        return EINVAL;
    }
    let mut written = 0u64;
    for index in 0..count {
        let Some([base, length]) = read_user::<[u64; 2]>(vector + index * 16) else {
            return EFAULT;
        };
        let result = sys_pwrite(
            descriptor,
            base,
            length,
            offset.saturating_add(written),
            flags & RWF_NOAPPEND != 0,
        );
        if result < 0 {
            return if written == 0 { result } else { written as i64 };
        }
        written += result as u64;
        if (result as u64) < length {
            break;
        }
    }
    written as i64
}

/// The most `struct iovec` a `readv` or `writev` reads: with 4096 bytes moved per
/// call, the rest could not be used anyway.
const MAX_IOVEC: u64 = 64;

/// `writev`: gather the buffers of the vector into the bounce buffer, as many as
/// it holds, and write them as one `write`.
fn sys_writev(descriptor: u64, vector: u64, count: u64) -> i64 {
    if count > MAX_IOVEC {
        return EINVAL;
    }
    let mut bounce = [0u8; fd::PIPE_BUF];
    let mut filled = 0;
    for index in 0..count {
        let Some([base, length]) = read_user::<[u64; 2]>(vector + index * 16) else {
            return EFAULT;
        };
        let take = usize::try_from(length)
            .unwrap_or(usize::MAX)
            .min(fd::PIPE_BUF - filled);
        if !copy_in(base, &mut bounce[filled..filled + take]) {
            return EFAULT;
        }
        filled += take;
        if filled == fd::PIPE_BUF {
            break;
        }
    }
    fd::write(descriptor, &bounce[..filled])
}

/// `readv`: one `read` into the bounce buffer, handed out to the buffers of the
/// vector in order.
fn sys_readv(descriptor: u64, vector: u64, count: u64) -> i64 {
    if count > MAX_IOVEC {
        return EINVAL;
    }
    let mut buffers = [[0u64; 2]; MAX_IOVEC as usize];
    let mut capacity = 0usize;
    for index in 0..count {
        let Some(entry) = read_user::<[u64; 2]>(vector + index * 16) else {
            return EFAULT;
        };
        buffers[index as usize] = entry;
        capacity = capacity.saturating_add(usize::try_from(entry[1]).unwrap_or(usize::MAX));
    }
    let capacity = capacity.min(BOUNCE);
    if capacity == 0 {
        return 0;
    }
    let mut bounce = [0u8; BOUNCE];
    let read = fd::read(descriptor, &mut bounce[..capacity]);
    if read <= 0 {
        return read;
    }
    let mut given = 0usize;
    let total = read as usize;
    for [base, length] in &buffers[..count as usize] {
        if given == total {
            break;
        }
        let take = usize::try_from(*length)
            .unwrap_or(usize::MAX)
            .min(total - given);
        if !copy_out(*base, &bounce[given..given + take]) {
            return EFAULT;
        }
        given += take;
    }
    read
}

/// `open`: open one entry of the initramfs archive.
///
/// The old call takes the path and the flags, and the working directory is
/// the root of the archive. The mode is ignored: nothing can be created.
fn sys_open(path: u64, flags: u64, permissions: u64) -> i64 {
    let result = sys_openat(AT_FDCWD as u64, path, flags, permissions);
    if result < 0 && !super::tty::enabled() {
        crate::kprintln!("open failed: number=2 path={path:#x} flags={flags:#x} error={result}");
    }
    result
}

/// `openat`: open one entry of the initramfs archive.
///
/// The mode argument is ignored.
///
/// The old `open` call is the same one with the working directory, and a
/// program that uses the standard library asks for it: without it the call
/// answers ENOSYS and the program cannot read a file.
fn sys_openat(dirfd: u64, address: u64, flags: u64, permissions: u64) -> i64 {
    // The program can rewrite its path while the kernel works, so the path is
    // copied into the kernel once, byte by byte, and the policy and the file
    // system only ever see the copy. With a policy installed they see the
    // normalized form the policy accepted, so the string that was checked is
    // the string that is opened.
    let mut copy = [0u8; PATH_COPY_LEN];
    let mut normalized = [0u8; PATH_COPY_LEN];
    let path = match checked_path(
        dirfd,
        address,
        Access::from_open_flags(flags),
        // Creating a name that must be new does not go through a link.
        flags & fd::O_NOFOLLOW == 0 && (flags & (0o100 | fd::O_EXCL)) != (0o100 | fd::O_EXCL),
        &mut copy,
        &mut normalized,
    ) {
        Ok(path) => path,
        Err(EFAULT) => {
            crate::kprintln!("openat refused: path={address:#x} is not readable");
            return EFAULT;
        }
        Err(error) => return error,
    };
    let result = fd::open(path, flags, permissions as u32);
    if result < 0 {
        // The name is in the log: a program that opens a file that is there
        // and does not find it needs to know which name it asked for. The
        // program chose the name, so it is sanitized before it is printed.
        if !super::tty::enabled() {
            crate::kprintln!(
                "open failed: number=257 address={address:#x} error={result} name={}",
                policy::Sanitized(path)
            );
        }
    }
    result
}

/// `newfstatat`: describe one entry of the initramfs archive.
///
/// The path goes through the same copy and the same policy check as `openat`:
/// whether a file exists is something a program outside the read roots does
/// not learn.
fn sys_newfstatat(dirfd: u64, path: u64, address: u64, flags: u64) -> i64 {
    if flags & !(AT_SYMLINK_NOFOLLOW | AT_EMPTY_PATH) != 0 {
        return EINVAL;
    }
    // An empty path with `AT_EMPTY_PATH` asks about the descriptor itself.
    let mut first = [0u8; 1];
    if flags & AT_EMPTY_PATH != 0 && copy_in(path, &mut first) && first[0] == 0 {
        return sys_fstat(dirfd, address);
    }
    let mut copy = [0u8; PATH_COPY_LEN];
    let mut normalized = [0u8; PATH_COPY_LEN];
    let path = match checked_path(
        dirfd,
        path,
        Access::Read,
        flags & AT_SYMLINK_NOFOLLOW == 0,
        &mut copy,
        &mut normalized,
    ) {
        Ok(path) => path,
        Err(error) => return error,
    };
    match fd::stat_path(path, flags & AT_SYMLINK_NOFOLLOW == 0) {
        Ok(block) => {
            if write_user_bytes(address, &block) {
                0
            } else {
                EFAULT
            }
        }
        Err(error) => error,
    }
}

/// `read`: take bytes from a descriptor into the user buffer.
///
/// The destination is the user buffer itself, not a kernel bounce buffer. The
/// kernel and the program share one address space, and a file entry already
/// borrows the archive module memory, so the copy goes straight from the
/// reserved archive to the program.
fn sys_read(descriptor: u64, address: u64, length: u64) -> i64 {
    // A call returns at most one buffer of the kernel, so only that much of the
    // range is checked. Checking all of it made every call of a program that
    // reads a large file in one `read` walk the whole remaining buffer: the cost
    // of reading a file of N bytes grew with N squared (80 MB took 3.3 s, where
    // 20 MB took 0.23 s). A bad address further in is reported by the call that
    // reaches it, as on Linux.
    let Some(length) = user_range_writable(address, length.min(BOUNCE as u64)) else {
        return EFAULT;
    };
    if length == 0 {
        return 0;
    }
    // The bytes go through a buffer of the kernel: the range was checked above
    // so that a bad pointer fails before anything is consumed, and the copy back
    // has a fault fixup for the thread that unmaps the buffer meanwhile.
    let mut bounce = [0u8; BOUNCE];
    let count = length.min(BOUNCE);
    let read = fd::read(descriptor, &mut bounce[..count]);
    if read > 0 && !copy_out(address, &bounce[..read as usize]) {
        return EFAULT;
    }
    read
}

/// `pread64`: as [`sys_read`], from an offset of the file.
fn sys_pread(descriptor: u64, address: u64, length: u64, offset: u64) -> i64 {
    let Some(length) = user_range_writable(address, length.min(BOUNCE as u64)) else {
        return EFAULT;
    };
    if i64::try_from(offset).is_err() {
        return EINVAL;
    }
    let mut bounce = [0u8; BOUNCE];
    let count = length.min(BOUNCE);
    let read = fd::read_at(descriptor, &mut bounce[..count], offset);
    if read > 0 && !copy_out(address, &bounce[..read as usize]) {
        return EFAULT;
    }
    read
}

/// `getdents64`: the entries of a directory, through a buffer of the kernel.
fn sys_getdents64(descriptor: u64, address: u64, length: u64) -> i64 {
    let mut bounce = [0u8; BOUNCE];
    let count = usize::try_from(length).unwrap_or(usize::MAX).min(BOUNCE);
    let written = fd::getdents(descriptor, &mut bounce[..count]);
    if written > 0 && !copy_out(address, &bounce[..written as usize]) {
        return EFAULT;
    }
    written
}

/// `poll`: report which descriptors are ready.
///
/// The standard library checks descriptors zero to two with a zero timeout
/// during startup, so the call has to answer instead of failing. A console
/// descriptor is always ready for its direction; a pipe reports ready when it
/// has data or room. The timeout is ignored because no wait is ever needed:
/// every descriptor this kernel can report is ready or permanently empty.
/// `poll` and `ppoll`: wait until a descriptor is ready, for at most
/// `timeout` nanoseconds, or for ever with `None`.
fn sys_poll(descriptors: u64, count: u64, timeout: Option<u64>) -> i64 {
    let deadline = timeout.map(|limit| crate::clock::uptime_nanoseconds().saturating_add(limit));
    loop {
        let ready = poll_once(descriptors, count);
        if ready != 0
            || count == 0 && timeout.is_none()
            || deadline.is_some_and(|deadline| crate::clock::uptime_nanoseconds() >= deadline)
        {
            return ready;
        }
        if interrupted() {
            return EINTR;
        }
        sleep_nanoseconds(1_000_000);
    }
}

/// One look at every descriptor of a `poll`.
fn poll_once(descriptors: u64, count: u64) -> i64 {
    /// `POLLIN`: data may be read.
    const POLLIN: i16 = 0x001;
    /// `POLLOUT`: data may be written.
    const POLLOUT: i16 = 0x004;
    /// `POLLNVAL`: the descriptor is not open.
    const POLLNVAL: i16 = 0x020;

    let Ok(count) = usize::try_from(count) else {
        return EINVAL;
    };
    if count == 0 {
        return 0;
    }
    if count > 128 {
        return EINVAL;
    }
    if user_range(descriptors, (count * 8) as u64).is_none() {
        return EFAULT;
    }

    let mut ready = 0;
    for index in 0..count {
        let entry = descriptors + (index * 8) as u64;
        let Some(descriptor) = read_user::<i32>(entry) else {
            return EFAULT;
        };
        let Some(events) = read_user::<i16>(entry + 4) else {
            return EFAULT;
        };
        let revents = if descriptor < 0 {
            0
        } else if !fd::is_open(descriptor as u64) {
            POLLNVAL
        } else {
            let mut ready = 0;
            if fd::readable(descriptor as u64) {
                ready |= events & POLLIN;
            }
            if fd::writable(descriptor as u64) {
                ready |= events & POLLOUT;
            }
            // Reported whether it was asked for or not.
            ready |= fd::hangup(descriptor as u64);
            ready
        };
        if !write_user_bytes(entry + 6, &revents.to_le_bytes()) {
            return EFAULT;
        }
        if revents != 0 {
            ready += 1;
        }
    }
    ready
}

const ITIMER_REAL: u64 = 0;

/// `alarm`: `SIGALRM` after `seconds`, or none with zero. Returns the seconds
/// that were left of the one before, rounded and at least one.
fn sys_alarm(seconds: u64) -> i64 {
    let value = u64::from(seconds as u32).saturating_mul(1_000_000_000);
    let (left, _) = super::alarm::set(super::process::current_slot(), value, 0);
    match left {
        0 => 0,
        left => ((left.saturating_add(500_000_000) / 1_000_000_000) as i64).max(1),
    }
}

/// Write a `struct itimerval`: the interval and what is left, each in seconds
/// and microseconds.
fn write_timer(address: u64, (left, interval): (u64, u64)) -> i64 {
    let mut bytes = [0u8; 32];
    let words = [interval, left].map(|nanoseconds| {
        let microseconds = nanoseconds.div_ceil(1000);
        [microseconds / 1_000_000, microseconds % 1_000_000]
    });
    for (slot, word) in bytes
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(words.as_flattened())
    {
        *slot = word.to_le_bytes();
    }
    if write_user_bytes(address, &bytes) {
        0
    } else {
        EFAULT
    }
}

fn sys_getitimer(which: u64, address: u64) -> i64 {
    if which != ITIMER_REAL {
        return EINVAL;
    }
    write_timer(address, super::alarm::read(super::process::current_slot()))
}

fn sys_setitimer(which: u64, new: u64, old: u64) -> i64 {
    if which != ITIMER_REAL {
        return EINVAL;
    }
    let mut times = [0u64; 2];
    if new != 0 {
        let Some(given) = read_user::<[[i64; 2]; 2]>(new) else {
            return EFAULT;
        };
        for (time, [seconds, microseconds]) in times.iter_mut().zip(given) {
            if seconds < 0 || !(0..1_000_000).contains(&microseconds) {
                return EINVAL;
            }
            *time = (seconds as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(microseconds as u64 * 1000);
        }
    }
    let [interval, value] = times;
    let before = super::alarm::set(super::process::current_slot(), value, interval);
    if old == 0 {
        0
    } else {
        write_timer(old, before)
    }
}

/// Words of the largest descriptor set looked at.
const SET_WORDS: usize = fd::MAX_DESCRIPTORS / 64;

/// `select` and `pselect6`: `sets` are the descriptors to read, to write and to
/// watch for exceptions, of which there are none here. `timeout` holds seconds
/// and then a fraction of `unit` nanoseconds each, and gets what was left.
fn sys_select(count: u64, sets: [u64; 3], timeout: u64, unit: u64) -> i64 {
    if (count as i32) < 0 {
        return EINVAL;
    }
    // Linux looks no further than the descriptors a process has.
    let count = (count as u32 as usize).min(fd::MAX_DESCRIPTORS);
    let words = count.div_ceil(64);
    let mut asked = [[0u64; SET_WORDS]; 3];
    for (set, &address) in asked.iter_mut().zip(&sets) {
        for (index, word) in set.iter_mut().enumerate().take(words) {
            if address == 0 {
                break;
            }
            let Some(value) = read_user::<u64>(address + 8 * index as u64) else {
                return EFAULT;
            };
            // Bits past `count` are not asked about.
            let past = (index + 1) * 64 - count.min((index + 1) * 64);
            *word = value & (u64::MAX >> past);
        }
    }
    let limit = if timeout == 0 {
        None
    } else {
        let Some([seconds, fraction]) = read_user::<[i64; 2]>(timeout) else {
            return EFAULT;
        };
        if seconds < 0 || fraction < 0 {
            return EINVAL;
        }
        Some(
            (seconds as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add((fraction as u64).saturating_mul(unit)),
        )
    };
    let deadline = limit.map(|limit| crate::clock::uptime_nanoseconds().saturating_add(limit));
    loop {
        let mut found = [[0u64; SET_WORDS]; 3];
        let mut ready = 0;
        for descriptor in 0..count {
            let (word, bit) = (descriptor / 64, 1u64 << (descriptor % 64));
            if (asked[0][word] | asked[1][word] | asked[2][word]) & bit == 0 {
                continue;
            }
            let number = descriptor as u64;
            if !fd::is_open(number) {
                return EBADF;
            }
            // The end of a pipe, or a pipe nobody reads, does not block either.
            let broken = fd::hangup(number) != 0;
            if asked[0][word] & bit != 0 && (broken || fd::readable(number)) {
                found[0][word] |= bit;
                ready += 1;
            }
            if asked[1][word] & bit != 0 && (broken || fd::writable(number)) {
                found[1][word] |= bit;
                ready += 1;
            }
        }
        let now = crate::clock::uptime_nanoseconds();
        if ready != 0 || deadline.is_some_and(|deadline| now >= deadline) {
            for (set, &address) in found.iter().zip(&sets) {
                for (index, word) in set.iter().enumerate().take(words) {
                    if address != 0
                        && !write_user_bytes(address + 8 * index as u64, &word.to_le_bytes())
                    {
                        return EFAULT;
                    }
                }
            }
            if let Some(deadline) = deadline {
                let left = deadline.saturating_sub(now);
                let mut bytes = [0u8; 16];
                bytes[..8].copy_from_slice(&(left / 1_000_000_000).to_le_bytes());
                bytes[8..].copy_from_slice(&(left % 1_000_000_000 / unit).to_le_bytes());
                if !write_user_bytes(timeout, &bytes) {
                    return EFAULT;
                }
            }
            return ready;
        }
        if interrupted() {
            return EINTR;
        }
        sleep_nanoseconds(1_000_000);
    }
}

const AF_UNIX: u64 = 1;

/// `socketpair`: a pair of connected local stream sockets, the only kind of
/// local socket there is. Like a pipe it reaches nobody else, so no policy is
/// asked.
fn sys_socketpair(domain: u64, socket_type: u64, protocol: u64, descriptors: u64) -> i64 {
    if domain != AF_UNIX {
        // As Linux answers for a family that has no pairs.
        return if domain == u64::from(AF_INET) {
            EOPNOTSUPP
        } else {
            EAFNOSUPPORT
        };
    }
    if protocol != 0 && protocol != AF_UNIX {
        return EPROTONOSUPPORT;
    }
    let kind = socket_type & SOCK_TYPE_MASK;
    let datagrams = kind == u64::from(SOCK_DGRAM);
    if !datagrams && kind != u64::from(SOCK_STREAM) {
        return EOPNOTSUPP;
    }
    if user_range_writable(descriptors, 8).is_none() {
        return EFAULT;
    }
    let flags = socket_type & (fd::O_NONBLOCK | fd::O_CLOEXEC);
    let made = if datagrams {
        fd::datagram_pair(flags)
    } else {
        fd::pair(flags)
    };
    match made {
        Ok((one, other)) => {
            let mut bytes = [0u8; 8];
            bytes[..4].copy_from_slice(&(one as u32).to_le_bytes());
            bytes[4..].copy_from_slice(&(other as u32).to_le_bytes());
            if write_user_bytes(descriptors, &bytes) {
                0
            } else {
                EFAULT
            }
        }
        Err(error) => error,
    }
}

const EPOLL_CTL_ADD: u64 = 1;
const EPOLL_CTL_DEL: u64 = 2;
const EPOLL_CTL_MOD: u64 = 3;
const EPOLLERR: u32 = 0x008;
const EPOLLHUP: u32 = 0x010;
const EPOLLONESHOT: u32 = 1 << 30;
const EPOLLET: u32 = 1 << 31;
/// Bytes of a `struct epoll_event`, which is packed on this architecture.
const EPOLL_EVENT: u64 = 12;

fn sys_epoll_create(flags: u64) -> i64 {
    if flags & !fd::O_CLOEXEC != 0 {
        return EINVAL;
    }
    match super::epoll::create() {
        Some(set) => fd::epoll(set, flags),
        None => ENFILE,
    }
}

fn sys_epoll_ctl(epoll: u64, operation: u64, descriptor: u64, event: u64) -> i64 {
    use super::epoll::{self, Entry, Refused};

    let set = match fd::epoll_of(epoll) {
        Ok(set) => set,
        Err(error) => return error,
    };
    let waits = match fd::can_wait(descriptor) {
        Ok(waits) => waits,
        // A set is not watched by another, nor by itself.
        Err(error) => return error,
    };
    if fd::epoll_of(descriptor).is_ok() {
        return EINVAL;
    }
    if !waits {
        return EPERM;
    }
    let Some(file) = fd::file_of(descriptor) else {
        return EBADF;
    };
    let mut entry = Entry {
        descriptor,
        file,
        events: 0,
        data: 0,
        spent: false,
    };
    if operation != EPOLL_CTL_DEL {
        let Some(words) = read_user::<[u32; 3]>(event) else {
            return EFAULT;
        };
        if words[0] & EPOLLET != 0 {
            return EINVAL;
        }
        // An error and a hang up are reported whether asked for or not.
        entry.events = words[0] | EPOLLERR | EPOLLHUP;
        entry.data = u64::from(words[1]) | u64::from(words[2]) << 32;
    }
    let done = match operation {
        EPOLL_CTL_ADD => epoll::add(set, entry),
        EPOLL_CTL_MOD => epoll::change(set, entry, true),
        EPOLL_CTL_DEL => epoll::change(set, entry, false),
        _ => return EINVAL,
    };
    match done {
        Ok(()) => 0,
        Err(Refused::Exists) => EEXIST,
        Err(Refused::Missing) => ENOENT,
        Err(Refused::Full) => ENOSPC,
    }
}

fn sys_epoll_wait(epoll: u64, events: u64, most: u64, timeout: u64) -> i64 {
    use super::epoll;

    let set = match fd::epoll_of(epoll) {
        Ok(set) => set,
        Err(error) => return error,
    };
    let most = most as i32;
    if most <= 0 {
        return EINVAL;
    }
    let most = (most as usize).min(epoll::ENTRIES);
    if user_range_writable(events, most as u64 * EPOLL_EVENT).is_none() {
        return EFAULT;
    }
    let deadline = u64::try_from(timeout as i32)
        .ok()
        .map(|ms| crate::clock::uptime_nanoseconds().saturating_add(ms * 1_000_000));
    loop {
        let mut found = 0;
        for position in 0..epoll::ENTRIES {
            if found == most {
                break;
            }
            let Some(entry) = epoll::entry(set, position) else {
                continue;
            };
            let ready = fd::ready_of_file(entry.file) & entry.events;
            if entry.spent || ready == 0 {
                continue;
            }
            let mut bytes = [0u8; EPOLL_EVENT as usize];
            bytes[..4].copy_from_slice(&ready.to_le_bytes());
            bytes[4..].copy_from_slice(&entry.data.to_le_bytes());
            if !write_user_bytes(events + found as u64 * EPOLL_EVENT, &bytes) {
                return EFAULT;
            }
            if entry.events & EPOLLONESHOT != 0 {
                epoll::spend(set, position);
            }
            found += 1;
        }
        if found != 0
            || deadline.is_some_and(|deadline| crate::clock::uptime_nanoseconds() >= deadline)
        {
            return found as i64;
        }
        if interrupted() {
            return EINTR;
        }
        sleep_nanoseconds(1_000_000);
    }
}

/// `socket`: create one internet socket.
///
/// The kernel has one address family and two socket types: a datagram socket
/// and a stream socket of the internet. Every other request is refused with
/// the error of the family or of the protocol. The type may carry the
/// `SOCK_CLOEXEC` and `SOCK_NONBLOCK` bits, which the standard library adds.
fn sys_socket(domain: u64, socket_type: u64, protocol: u64) -> i64 {
    // A policy lists what a program may reach, and a local socket is not on the
    // list: under one the family stays unknown.
    if domain == AF_UNIX && !policy::is_installed() {
        if protocol != 0 && protocol != AF_UNIX {
            return EPROTONOSUPPORT;
        }
        let flags = socket_type & (fd::O_NONBLOCK | fd::O_CLOEXEC);
        return match socket_type & SOCK_TYPE_MASK {
            value if value == u64::from(SOCK_STREAM) => fd::local_socket(flags),
            value if value == u64::from(SOCK_DGRAM) => fd::datagram_socket(flags),
            _ => EPROTONOSUPPORT,
        };
    }
    if domain == AF_UNIX {
        return policy::refuse(EAFNOSUPPORT, format_args!("socket family=unix"));
    }
    if domain != u64::from(AF_INET) {
        return EAFNOSUPPORT;
    }
    if protocol != 0 {
        return EPROTONOSUPPORT;
    }
    let kind = match socket_type & SOCK_TYPE_MASK {
        value if value == u64::from(SOCK_DGRAM) => net::SocketType::Datagram,
        value if value == u64::from(SOCK_STREAM) => net::SocketType::Stream,
        _ => return EPROTONOSUPPORT,
    };
    if let Err(error) = policy::check_socket(kind) {
        return error;
    }
    // `SOCK_NONBLOCK` and `SOCK_CLOEXEC` are the flags of `open`.
    fd::socket(kind, socket_type & (fd::O_NONBLOCK | fd::O_CLOEXEC))
}

/// The name in a `sockaddr_un`, a path made absolute from the working directory.
fn local_address(address: u64, length: u64) -> Result<fd::Name, i64> {
    let length = usize::try_from(length).map_err(|_| EINVAL)?;
    if !(3..=2 + fd::LOCAL_NAME).contains(&length) {
        return Err(EINVAL);
    }
    if u64::from(read_user::<u16>(address).ok_or(EFAULT)?) != AF_UNIX {
        return Err(EINVAL);
    }
    let mut name = fd::Name {
        bytes: [0; fd::LOCAL_NAME],
        length: length - 2,
    };
    if !copy_in(address + 2, &mut name.bytes[..length - 2]) {
        return Err(EFAULT);
    }
    // An abstract name is all of the bytes, zeros included.
    if name.bytes[0] == 0 {
        return Ok(name);
    }
    let end = name.bytes[..length - 2]
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(length - 2);
    let mut joined = alloc::vec::Vec::new();
    if name.bytes[0] != b'/' {
        joined.push(b'/');
        joined.extend(super::cwd::get());
        joined.push(b'/');
    }
    joined.extend_from_slice(&name.bytes[..end]);
    let key = super::ramfs::key(&joined).map_err(|_| ENOENT)?;
    if key.is_empty() || key.len() > fd::LOCAL_NAME {
        return Err(ENAMETOOLONG);
    }
    name.bytes = [0; fd::LOCAL_NAME];
    name.bytes[..key.len()].copy_from_slice(&key);
    name.length = key.len();
    Ok(name)
}

/// `bind` of a local socket. A path becomes a file of the store.
fn bind_local(local: usize, address: u64, length: u64) -> i64 {
    bind_name(address, length, fd::local_name(local).is_some(), |name| {
        fd::local_bind(local, name)
    })
}

/// The name of a `sockaddr_un` given to a socket by `give`, with its file when
/// it is a path.
fn bind_name(address: u64, length: u64, bound: bool, give: impl FnOnce(fd::Name) -> i64) -> i64 {
    if policy::is_installed() {
        return policy::deny(format_args!("bind family=unix"));
    }
    let name = match local_address(address, length) {
        Ok(name) => name,
        Err(error) => return error,
    };
    if bound {
        return EINVAL;
    }
    // From the check that the name is free to the socket that has it.
    let _names = super::ramfs::lock_names();
    if name.bytes[0] != 0 {
        let key = &name.bytes[..name.length];
        if super::ramfs::kind(key).is_some()
            || super::initramfs::resolve(key).is_ok_and(|e| e.is_some())
        {
            return EADDRINUSE;
        }
        if !super::ramfs::is_directory(super::ramfs::parent(key)) {
            return ENOENT;
        }
        if let Err(error) = super::ramfs::make_socket(key, 0o777 & !super::cwd::mask()) {
            return error;
        }
    }
    give(name)
}

/// The name of a `sockaddr_un` to send to, whose file has to be there when it is
/// a path.
fn peer_name(address: u64, length: u64) -> Result<fd::Name, i64> {
    if policy::is_installed() {
        return Err(policy::deny(format_args!("send family=unix")));
    }
    let name = local_address(address, length)?;
    if name.bytes[0] != 0 {
        let key = &name.bytes[..name.length];
        if !super::ramfs::is_socket(key) {
            return Err(if super::ramfs::kind(key).is_some() {
                ECONNREFUSED
            } else {
                ENOENT
            });
        }
    }
    Ok(name)
}

/// `connect` of a local socket.
fn connect_local(descriptor: u64, address: u64, length: u64) -> i64 {
    if policy::is_installed() {
        return policy::deny(format_args!("connect family=unix"));
    }
    let name = match local_address(address, length) {
        Ok(name) => name,
        Err(error) => return error,
    };
    if name.bytes[0] != 0 {
        let key = &name.bytes[..name.length];
        if !super::ramfs::is_socket(key) {
            return if super::ramfs::kind(key).is_some() {
                ECONNREFUSED
            } else {
                ENOENT
            };
        }
    }
    fd::local_connect(descriptor, &name)
}

/// `bind`: give a socket its local address and port.
fn sys_bind(descriptor: u64, address: u64, length: u64) -> i64 {
    if let Some(local) = fd::local_of(descriptor) {
        return bind_local(local, address, length);
    }
    if let Some((socket, _)) = fd::datagram_of(descriptor) {
        let bound = super::dgram::name(socket).is_some();
        return bind_name(address, length, bound, |name| {
            super::dgram::bind(socket, name)
        });
    }
    let index = match fd::socket_index(descriptor) {
        Ok(index) => index,
        Err(error) => return error,
    };
    let (port, address) = match read_sockaddr(address, length) {
        Ok(endpoint) => endpoint,
        Err(error) => return error,
    };
    let kind = match net::socket_type(index) {
        Ok(kind) => kind,
        Err(error) => return socket_errno(error),
    };
    if let Err(error) = policy::check_bind(kind, port) {
        return error;
    }
    match net::socket_bind(index, address, port) {
        Ok(()) => 0,
        Err(error) => socket_errno(error),
    }
}

/// `connect`: choose the other end of a socket.
fn sys_connect(descriptor: u64, address: u64, length: u64) -> i64 {
    if fd::local_of(descriptor).is_some() {
        return connect_local(descriptor, address, length);
    }
    if let Some((socket, _)) = fd::datagram_of(descriptor) {
        return match peer_name(address, length) {
            Ok(name) => super::dgram::connect(socket, name),
            Err(error) => error,
        };
    }
    let index = match fd::socket_index(descriptor) {
        Ok(index) => index,
        Err(error) => return error,
    };
    let (port, address) = match read_sockaddr(address, length) {
        Ok(endpoint) => endpoint,
        Err(error) => return error,
    };
    let kind = match net::socket_type(index) {
        Ok(kind) => kind,
        Err(error) => return socket_errno(error),
    };
    if let Err(error) = policy::check_connect(kind, address, port) {
        return error;
    }
    match net::socket_connect(index, address, port) {
        Ok(()) => 0,
        Err(error) => socket_errno(error),
    }
}

/// `sendto`: send one datagram, or the bytes of a stream, to the connected
/// peer.
fn sys_sendto(
    descriptor: u64,
    buffer: u64,
    length: u64,
    _flags: u64,
    address: u64,
    address_length: u64,
) -> i64 {
    if let Some((socket, nonblocking)) = fd::datagram_of(descriptor) {
        let to = if address == 0 {
            None
        } else {
            match peer_name(address, address_length) {
                Ok(name) => Some(name),
                Err(error) => return error,
            }
        };
        if length > super::dgram::MESSAGE as u64 {
            return EMSGSIZE;
        }
        let mut bounce = [0u8; super::dgram::MESSAGE];
        if !copy_in(buffer, &mut bounce[..length as usize]) {
            return EFAULT;
        }
        let nonblocking = nonblocking || _flags & MSG_DONTWAIT != 0;
        return fd::datagram_send(socket, to, &bounce[..length as usize], nonblocking);
    }
    // The two ends of a `socketpair` are connected: there is nowhere else to
    // send to.
    if fd::is_pair(descriptor) {
        return if address == 0 {
            sys_write(descriptor, buffer, length)
        } else {
            EISCONN
        };
    }
    let mut bounce = [0u8; BOUNCE];
    let requested = usize::try_from(length).unwrap_or(usize::MAX);
    let count = requested.min(BOUNCE);
    if !copy_in(buffer, &mut bounce[..count]) {
        return EFAULT;
    }
    let bytes = &bounce[..count];
    let length = count as u64;
    let index = match fd::socket_index(descriptor) {
        Ok(index) => index,
        Err(error) => return error,
    };
    if let Err(error) = policy::check_socket_use(index, "sendto") {
        return error;
    }
    match net::socket_type(index) {
        Ok(net::SocketType::Stream) => {
            // A stream has its other end from `connect`; an address here is a
            // call that does not make sense, and Linux reports the socket as
            // already connected.
            if address != 0 {
                return EISCONN;
            }
            match net::socket_send_stream(index, bytes) {
                Ok(count) => i64::try_from(count).unwrap_or(i64::MAX),
                Err(error) => socket_errno(error),
            }
        }
        Ok(net::SocketType::Datagram) => {
            // A datagram does not split: more than the buffer holds is refused.
            if requested > BOUNCE {
                return EMSGSIZE;
            }
            let destination = if address_length == 0 {
                // An address of zero length means the socket already has an
                // other end; `net::socket_send` reports `ENOTCONN` when it
                // does not.
                None
            } else {
                match read_sockaddr(address, address_length) {
                    Ok((port, address)) => {
                        // The destination replaces the other end of the
                        // socket, so it is a connect as far as the policy goes.
                        if let Err(error) =
                            policy::check_connect(net::SocketType::Datagram, address, port)
                        {
                            return error;
                        }
                        Some((address, port))
                    }
                    Err(error) => return error,
                }
            };
            match net::socket_send(index, destination, bytes) {
                Ok(()) => i64::try_from(length).unwrap_or(i64::MAX),
                Err(error) => socket_errno(error),
            }
        }
        Err(error) => socket_errno(error),
    }
}

/// `recvfrom`: receive one datagram and report who sent it.
///
/// The flags are ignored. A datagram longer than the buffer is truncated and
/// the number of bytes copied is returned, which is what Linux reports.
fn sys_recvfrom(
    descriptor: u64,
    buffer: u64,
    length: u64,
    _flags: u64,
    address: u64,
    address_length: u64,
) -> i64 {
    if let Some((socket, nonblocking)) = fd::datagram_of(descriptor) {
        const MSG_PEEK: u64 = 0x2;
        const MSG_TRUNC: u64 = 0x20;
        let mut bounce = [0u8; super::dgram::MESSAGE];
        let room = length.min(super::dgram::MESSAGE as u64) as usize;
        let nonblocking = nonblocking || _flags & MSG_DONTWAIT != 0;
        let (count, whole, from) = match fd::datagram_receive(
            socket,
            &mut bounce[..room],
            nonblocking,
            _flags & MSG_PEEK != 0,
        ) {
            Ok(taken) => taken,
            Err(error) => return error,
        };
        if !write_user_bytes(buffer, &bounce[..count]) {
            return EFAULT;
        }
        if address != 0 {
            let written = match from {
                Some(name) => write_local_name(&name, address, address_length),
                // A sender with no name leaves no address.
                None if write_user_bytes(address_length, &0u32.to_le_bytes()) => 0,
                None => EFAULT,
            };
            if written != 0 {
                return written;
            }
        }
        return if _flags & MSG_TRUNC != 0 {
            whole as i64
        } else {
            count as i64
        };
    }
    if fd::is_pair(descriptor) {
        return sys_read(descriptor, buffer, length);
    }
    let index = match fd::socket_index(descriptor) {
        Ok(index) => index,
        Err(error) => return error,
    };
    if let Err(error) = policy::check_socket_use(index, "recvfrom") {
        return error;
    }

    // The address of the sender is optional, but a length that is present has
    // to be large enough for the whole `sockaddr_in` before a datagram is
    // consumed.
    let destination = if address == 0 {
        None
    } else {
        if address_length == 0 {
            return EFAULT;
        }
        match read_user::<u32>(address_length) {
            Some(size) if u64::from(size) >= SOCKADDR_IN_SIZE => Some((address, address_length)),
            Some(_) => return EINVAL,
            None => return EFAULT,
        }
    };

    let Some(length) = user_range_writable(buffer, length) else {
        return EFAULT;
    };
    // The datagram goes through a buffer of the kernel and is copied back with a
    // fault fixup (see `BOUNCE`).
    let user_buffer = buffer;
    let mut bounce = [0u8; BOUNCE];
    let buffer = &mut bounce[..length.min(BOUNCE)];

    let kind = match net::socket_type(index) {
        Ok(kind) => kind,
        Err(error) => return socket_errno(error),
    };
    let received = match kind {
        net::SocketType::Stream => match net::socket_receive_stream(index, buffer) {
            Ok(Some(count)) => {
                if !copy_out(user_buffer, &buffer[..count]) {
                    return EFAULT;
                }
                let (peer_address, peer_port) = match net::socket_peer(index) {
                    Ok(peer) => peer,
                    Err(error) => return socket_errno(error),
                };
                if let Some((address, address_length)) = destination {
                    let result = write_sockaddr(address, address_length, peer_address, peer_port);
                    if result != 0 {
                        return result;
                    }
                }
                return i64::try_from(count).unwrap_or(i64::MAX);
            }
            Ok(None) => return EAGAIN,
            Err(error) => return socket_errno(error),
        },
        net::SocketType::Datagram => match net::socket_receive(index, buffer) {
            Ok(Some(received)) => received,
            Ok(None) => return EAGAIN,
            Err(error) => return socket_errno(error),
        },
    };

    if !copy_out(user_buffer, &buffer[..received.length.min(buffer.len())]) {
        return EFAULT;
    }
    if let Some((address, address_length)) = destination {
        let result = write_sockaddr(
            address,
            address_length,
            received.source_address,
            received.source_port,
        );
        if result != 0 {
            return result;
        }
    }
    i64::try_from(received.length).unwrap_or(i64::MAX)
}

/// The address of an end of a `socketpair`: the family and no name.
fn write_unnamed(address: u64, address_length: u64) -> i64 {
    let Some(room) = read_user::<u32>(address_length) else {
        return EFAULT;
    };
    let family = (AF_UNIX as u16).to_le_bytes();
    let count = (room as usize).min(family.len());
    if !write_user_bytes(address, &family[..count])
        || !write_user_bytes(address_length, &(family.len() as u32).to_le_bytes())
    {
        return EFAULT;
    }
    0
}

/// The `sockaddr_un` of a bound socket: a path is given from the root, an
/// abstract name as it is.
fn write_local_name(name: &fd::Name, address: u64, address_length: u64) -> i64 {
    let Some(room) = read_user::<u32>(address_length) else {
        return EFAULT;
    };
    let mut block = [0u8; 2 + 1 + fd::LOCAL_NAME + 1];
    block[..2].copy_from_slice(&(AF_UNIX as u16).to_le_bytes());
    let abstracted = name.bytes[0] == 0;
    let start = if abstracted {
        2
    } else {
        block[2] = b'/';
        3
    };
    block[start..start + name.length].copy_from_slice(&name.bytes[..name.length]);
    // A path is counted with the zero that ends it.
    let length = start + name.length + usize::from(!abstracted);
    let count = (room as usize).min(length);
    if !write_user_bytes(address, &block[..count])
        || !write_user_bytes(address_length, &(length as u32).to_le_bytes())
    {
        return EFAULT;
    }
    0
}

/// `PRIO_PROCESS` and `PRIO_PGRP`. There is one user, so `PRIO_USER` with
/// its number, root, is every process.
const PRIO_PGRP: u64 = 1;
const PRIO_USER: u64 = 2;

/// `getpriority`: 20 less the `nice`, as the call of Linux answers so that no
/// answer reads as an error.
fn sys_getpriority(which: u64, who: u64) -> i64 {
    if which > PRIO_USER {
        return EINVAL;
    }
    let who = who as u32 as usize;
    let found = if which == PRIO_USER {
        (who == 0).then(|| super::process::nice_of(super::process::current_slot()))
    } else {
        super::process::lowest_nice(who, which == PRIO_PGRP)
    };
    found.map_or(ESRCH, |nice| 20 - nice as i64)
}

/// `setpriority`. Every program runs as root and may favour itself; under a
/// policy it may only give way.
fn sys_setpriority(which: u64, who: u64, nice: u64) -> i64 {
    if which > PRIO_USER {
        return EINVAL;
    }
    let who = who as u32 as usize;
    let nice = (nice as u32 as i32).clamp(-20, 19) as isize;
    let group = which == PRIO_PGRP;
    let (who, group) = if which == PRIO_USER {
        if who != 0 {
            return ESRCH;
        }
        (0, false)
    } else {
        (who, group)
    };
    let Some(current) = super::process::lowest_nice(who, group) else {
        return ESRCH;
    };
    if nice < current && policy::is_installed() {
        return policy::deny(format_args!("setpriority nice={nice}"));
    }
    super::process::set_nice(who, group, nice);
    0
}

/// `statfs`: the path has to be there to be read, as for `stat`.
fn sys_statfs_path(path: u64, address: u64) -> i64 {
    let mut copy = [0u8; PATH_COPY_LEN];
    let mut normalized = [0u8; PATH_COPY_LEN];
    let found = checked_path(
        AT_FDCWD as u64,
        path,
        Access::Read,
        true,
        &mut copy,
        &mut normalized,
    )
    .and_then(|path| fd::stat_path(path, true).map(|_| ()));
    match found {
        Ok(()) => sys_statfs(address),
        Err(error) => error,
    }
}

/// `statfs` and `fstatfs`: one file system, in memory, whose room is that of the
/// writable store.
fn sys_statfs(address: u64) -> i64 {
    const TMPFS_MAGIC: u64 = 0x0102_1994;
    const BLOCK: u64 = 4096;
    let blocks = super::ramfs::MAX_TOTAL_BYTES as u64 / BLOCK;
    let free = blocks.saturating_sub(super::ramfs::held_bytes() as u64 / BLOCK);
    let files = super::ramfs::MAX_FILES as u64;
    let mut block = [0u8; 120];
    for (at, value) in [
        TMPFS_MAGIC,
        BLOCK,
        blocks,
        free,
        free,
        files,
        files.saturating_sub(super::ramfs::names().len() as u64),
        0,
        super::ramfs::MAX_NAME as u64,
        BLOCK,
    ]
    .iter()
    .enumerate()
    {
        block[at * 8..at * 8 + 8].copy_from_slice(&value.to_le_bytes());
    }
    if write_user_bytes(address, &block) {
        0
    } else {
        EFAULT
    }
}

/// `getpeername`: the other end of a connected socket.
fn sys_getpeername(descriptor: u64, address: u64, length: u64) -> i64 {
    if fd::is_pair(descriptor) {
        return write_unnamed(address, length);
    }
    let index = match fd::socket_index(descriptor) {
        Ok(index) => index,
        Err(error) => return error,
    };
    match net::socket_peer(index) {
        Ok((peer_address, peer_port)) => write_sockaddr(address, length, peer_address, peer_port),
        Err(error) => socket_errno(error),
    }
}

/// `getsockopt`, for what a runtime asks of a socket it is handed: its family,
/// type and protocol, and whether an error waits. None is ever kept.
fn sys_getsockopt(descriptor: u64, level: u64, option: u64, value: u64, length: u64) -> i64 {
    const SO_TYPE: u64 = 3;
    const SO_ERROR: u64 = 4;
    const SO_PROTOCOL: u64 = 38;
    const SO_DOMAIN: u64 = 39;
    let (domain, kind, protocol) = if fd::is_pair(descriptor) || fd::local_of(descriptor).is_some()
    {
        (AF_UNIX as u32, u32::from(SOCK_STREAM), 0)
    } else {
        let index = match fd::socket_index(descriptor) {
            Ok(index) => index,
            Err(error) => return error,
        };
        match net::socket_type(index) {
            Ok(net::SocketType::Stream) => (u32::from(AF_INET), u32::from(SOCK_STREAM), 6),
            Ok(net::SocketType::Datagram) => (u32::from(AF_INET), u32::from(SOCK_DGRAM), 17),
            Err(error) => return socket_errno(error),
        }
    };
    let answer = match (level, option) {
        (SOL_SOCKET, SO_TYPE) => kind,
        (SOL_SOCKET, SO_ERROR) => 0,
        (SOL_SOCKET, SO_PROTOCOL) => protocol,
        (SOL_SOCKET, SO_DOMAIN) => domain,
        _ => return ENOPROTOOPT,
    };
    let Some(room) = read_user::<u32>(length) else {
        return EFAULT;
    };
    let bytes = answer.to_le_bytes();
    let count = (room as usize).min(bytes.len());
    if !write_user_bytes(value, &bytes[..count])
        || !write_user_bytes(length, &(count as u32).to_le_bytes())
    {
        return EFAULT;
    }
    0
}

/// `getsockname`: report the local address and port of a socket.
fn sys_getsockname(descriptor: u64, address: u64, length: u64) -> i64 {
    if let Some(local) = fd::local_of(descriptor) {
        return match fd::local_name(local) {
            Some(name) => write_local_name(&name, address, length),
            None => write_unnamed(address, length),
        };
    }
    if fd::is_pair(descriptor) {
        return write_unnamed(address, length);
    }
    let index = match fd::socket_index(descriptor) {
        Ok(index) => index,
        Err(error) => return error,
    };
    let (local_address, local_port) = match net::socket_local(index) {
        Ok(endpoint) => endpoint,
        Err(error) => return socket_errno(error),
    };
    write_sockaddr(address, length, local_address, local_port)
}

/// `listen`: make a stream socket wait for a connection.
///
/// A datagram socket has no connection to wait for, so the call is refused
/// with the error Linux uses for an operation a socket type does not support.
fn sys_listen(descriptor: u64, _backlog: u64) -> i64 {
    if let Some(local) = fd::local_of(descriptor) {
        return fd::local_listen(local);
    }
    let index = match fd::socket_index(descriptor) {
        Ok(index) => index,
        Err(error) => return error,
    };
    // The port the socket is bound to; zero when it is not, which a policy has to
    // list as such to allow it.
    let port = net::socket_local(index).map_or(0, |(_, port)| port);
    if let Err(error) =
        policy::check_socket_use(index, "listen").and_then(|()| policy::check_listen(port))
    {
        return error;
    }
    match net::socket_listen(index) {
        Ok(()) => 0,
        Err(error) => socket_errno(error),
    }
}

/// `accept`: take the connection that arrived on a listening socket.
///
/// The accepted socket gets a descriptor of its own, and the listening socket
/// keeps waiting for the next connection.
fn sys_accept(descriptor: u64, address: u64, length: u64, flags: u64) -> i64 {
    if flags & !(fd::O_NONBLOCK | fd::O_CLOEXEC) != 0 {
        return EINVAL;
    }
    if fd::local_of(descriptor).is_some() {
        let accepted = fd::local_accept(descriptor, flags);
        // The one that connected has no name.
        if accepted >= 0 && address != 0 {
            let result = write_unnamed(address, length);
            if result != 0 {
                return result;
            }
        }
        return accepted;
    }
    let index = match fd::socket_index(descriptor) {
        Ok(index) => index,
        Err(error) => return error,
    };
    if let Err(error) = policy::check_accept(index) {
        return error;
    }
    let destination = if address == 0 {
        None
    } else {
        if length == 0 {
            return EFAULT;
        }
        match read_user::<u32>(length) {
            Some(size) if u64::from(size) >= SOCKADDR_IN_SIZE => Some((address, length)),
            Some(_) => return EINVAL,
            None => return EFAULT,
        }
    };
    let new_index = match net::socket_accept(index) {
        Ok(new_index) => new_index,
        Err(error) => return socket_errno(error),
    };
    let descriptor = fd::adopt(new_index, flags);
    if descriptor < 0 {
        return descriptor;
    }
    if let Some((address, length)) = destination {
        let (peer_address, peer_port) = match net::socket_peer(new_index) {
            Ok(peer) => peer,
            Err(error) => {
                return socket_errno(error);
            }
        };
        let result = write_sockaddr(address, length, peer_address, peer_port);
        if result != 0 {
            return result;
        }
    }
    descriptor
}

/// `setsockopt`: accept the option and change nothing.
///
/// The standard library asks for a receive timeout on some paths. This kernel
/// reports a would block from `recvfrom` instead of waiting, so there is no
/// timeout to store and the call succeeds without changing the socket.
fn sys_setsockopt(descriptor: u64) -> i64 {
    match fd::socket_index(descriptor) {
        Ok(_) => 0,
        Err(error) => error,
    }
}

/// `shutdown`: close one direction of a stream, or accept the request of a
/// datagram.
///
/// A datagram socket has no half closed state in this kernel, so the call is a
/// success once the descriptor is known to be a socket. A stream sends its FIN
/// when the write direction is closed.
fn sys_shutdown(descriptor: u64, how: u64) -> i64 {
    let index = match fd::socket_index(descriptor) {
        Ok(index) => index,
        Err(error) => return error,
    };
    let how = i64::try_from(how).unwrap_or(i64::MAX);
    match net::socket_shutdown(index, how) {
        Ok(()) => 0,
        Err(error) => socket_errno(error),
    }
}

/// Read one `sockaddr_in` from user memory.
///
/// The family is in host order and the port in network order; the port is
/// converted to the order of the host here. A length below sixteen is refused
/// before a byte is read.
fn read_sockaddr(address: u64, length: u64) -> Result<(u16, [u8; 4]), i64> {
    if length < SOCKADDR_IN_SIZE {
        return Err(EINVAL);
    }
    let Some(family) = read_user::<u16>(address) else {
        return Err(EFAULT);
    };
    if family != AF_INET {
        return Err(EAFNOSUPPORT);
    }
    let Some(port) = read_user::<u16>(address + 2) else {
        return Err(EFAULT);
    };
    let Some(address) = read_user::<[u8; 4]>(address + 4) else {
        return Err(EFAULT);
    };
    Ok((u16::from_be(port), address))
}

/// Write one `sockaddr_in` into user memory.
///
/// The caller passes the address of a `socklen_t` with the room of the buffer.
/// A room below sixteen is refused with `EINVAL`; on success the whole sixteen
/// bytes are written and the length is set to sixteen.
fn write_sockaddr(address: u64, address_length: u64, address_value: [u8; 4], port: u16) -> i64 {
    let Some(room) = read_user::<u32>(address_length) else {
        return EFAULT;
    };
    if u64::from(room) < SOCKADDR_IN_SIZE {
        return EINVAL;
    }

    let mut block = [0u8; SOCKADDR_IN_SIZE as usize];
    block[0..2].copy_from_slice(&AF_INET.to_le_bytes());
    block[2..4].copy_from_slice(&port.to_be_bytes());
    block[4..8].copy_from_slice(&address_value);
    if !write_user_bytes(address, &block) {
        return EFAULT;
    }
    if !write_user_bytes(address_length, &(SOCKADDR_IN_SIZE as u32).to_le_bytes()) {
        return EFAULT;
    }
    0
}

/// Turn the failure of a socket operation into the error number of the ABI.
pub(crate) fn socket_errno(error: net::SocketError) -> i64 {
    match error {
        net::SocketError::NotSocket => ENOTSOCK,
        net::SocketError::AddressInUse => EADDRINUSE,
        net::SocketError::AddressNotAvailable => EADDRNOTAVAIL,
        net::SocketError::NetworkUnreachable => ENETUNREACH,
        net::SocketError::HostUnreachable => EHOSTUNREACH,
        net::SocketError::NotConnected => ENOTCONN,
        net::SocketError::IsConnected => EISCONN,
        net::SocketError::Invalid => EINVAL,
        net::SocketError::NoBuffer => EMFILE,
        net::SocketError::Unsupported => EOPNOTSUPP,
        net::SocketError::TimedOut => ETIMEDOUT,
        net::SocketError::Refused => ECONNREFUSED,
        net::SocketError::Reset => ECONNRESET,
        net::SocketError::BrokenPipe => EPIPE,
    }
}

/// `fstat`: describe one descriptor.
fn sys_fstat(descriptor: u64, address: u64) -> i64 {
    match fd::stat(descriptor) {
        Ok(block) => {
            if write_user_bytes(address, &block) {
                0
            } else {
                EFAULT
            }
        }
        Err(error) => error,
    }
}

/// `struct msghdr`: the address and its length, the buffers and how many, the
/// control data and its length, and the flags.
type Message = [u64; 7];

const SOL_SOCKET: u64 = 1;
const SCM_RIGHTS: u64 = 1;
const MSG_CTRUNC: u64 = 0x8;
const MSG_DONTWAIT: u64 = 0x40;
const MSG_NOSIGNAL: u64 = 0x4000;
const MSG_CMSG_CLOEXEC: u64 = 0x4000_0000;
/// A `struct cmsghdr` before its data.
const CONTROL_HEADER: u64 = 16;

/// `sendmsg` over a `socketpair` or a connected local socket, with the files of
/// `SCM_RIGHTS` if it has any. The sockets of the card have no such call here.
fn sys_sendmsg(descriptor: u64, message: u64, flags: u64) -> i64 {
    if !fd::is_pair(descriptor) {
        return ENOSYS;
    }
    let Some([_, _, vector, count, control, control_length, _]) = read_user::<Message>(message)
    else {
        return EFAULT;
    };
    if count > MAX_IOVEC {
        return EINVAL;
    }
    let mut bounce = [0u8; fd::PIPE_BUF];
    let mut filled = 0;
    for index in 0..count {
        let Some([base, length]) = read_user::<[u64; 2]>(vector + index * 16) else {
            return EFAULT;
        };
        let take = usize::try_from(length)
            .unwrap_or(usize::MAX)
            .min(fd::PIPE_BUF - filled);
        if !copy_in(base, &mut bounce[filled..filled + take]) {
            return EFAULT;
        }
        filled += take;
    }
    let mut files = [0u64; fd::MAX_PASSED];
    let mut passed = 0;
    if control_length >= CONTROL_HEADER {
        let Some([length, what]) = read_user::<[u64; 2]>(control) else {
            return EFAULT;
        };
        // The level in the low half, the type in the high one.
        if what != SOL_SOCKET | SCM_RIGHTS << 32
            || !(CONTROL_HEADER..=control_length).contains(&length)
        {
            return EINVAL;
        }
        let asked = (length - CONTROL_HEADER) / 4;
        if asked > fd::MAX_PASSED as u64 {
            return EINVAL;
        }
        for index in 0..asked {
            let Some(number) = read_user::<i32>(control + CONTROL_HEADER + index * 4) else {
                return EFAULT;
            };
            let Ok(number) = u64::try_from(number) else {
                return EBADF;
            };
            files[passed] = number;
            passed += 1;
        }
    }
    let bytes = &bounce[..filled];
    let sent = if passed != 0 && filled != 0 {
        fd::send_files(
            descriptor,
            bytes,
            &files[..passed],
            flags & MSG_DONTWAIT != 0,
        )
    } else {
        fd::write(descriptor, bytes)
    };
    if sent == EPIPE && passed != 0 && flags & MSG_NOSIGNAL == 0 {
        let _ = super::process::kill(super::process::current_pid(), fd::SIGPIPE);
    }
    sent
}

/// `recvmsg`, the other side of [`sys_sendmsg`].
fn sys_recvmsg(descriptor: u64, address: u64, flags: u64) -> i64 {
    if !fd::is_pair(descriptor) {
        return ENOSYS;
    }
    let Some([_, _, vector, count, control, control_length, _]) = read_user::<Message>(address)
    else {
        return EFAULT;
    };
    if count > MAX_IOVEC {
        return EINVAL;
    }
    let mut buffers = [[0u64; 2]; MAX_IOVEC as usize];
    let mut capacity = 0usize;
    for index in 0..count {
        let Some(entry) = read_user::<[u64; 2]>(vector + index * 16) else {
            return EFAULT;
        };
        buffers[index as usize] = entry;
        capacity = capacity.saturating_add(usize::try_from(entry[1]).unwrap_or(usize::MAX));
    }
    let room = control_length.saturating_sub(CONTROL_HEADER) / 4;
    let room = room.min(fd::MAX_PASSED as u64) as usize;
    let mut bounce = [0u8; BOUNCE];
    let received = match fd::receive_files(
        descriptor,
        &mut bounce[..capacity.min(BOUNCE)],
        room,
        flags & MSG_CMSG_CLOEXEC != 0,
        flags & MSG_DONTWAIT != 0,
    ) {
        Ok(received) => received,
        Err(error) => return error,
    };
    let mut done = 0;
    for [base, length] in buffers.into_iter().take(count as usize) {
        let take = usize::try_from(length)
            .unwrap_or(usize::MAX)
            .min(received.length - done);
        if !write_user_bytes(base, &bounce[done..done + take]) {
            return EFAULT;
        }
        done += take;
    }
    let mut used = 0u64;
    if received.count != 0 {
        let length = CONTROL_HEADER + received.count as u64 * 4;
        let mut block = [0u8; CONTROL_HEADER as usize + 4 * fd::MAX_PASSED];
        block[..8].copy_from_slice(&length.to_le_bytes());
        block[8..12].copy_from_slice(&(SOL_SOCKET as u32).to_le_bytes());
        block[12..16].copy_from_slice(&(SCM_RIGHTS as u32).to_le_bytes());
        for (at, &number) in received.descriptors[..received.count].iter().enumerate() {
            let at = CONTROL_HEADER as usize + at * 4;
            block[at..at + 4].copy_from_slice(&(number as u32).to_le_bytes());
        }
        if !write_user_bytes(control, &block[..length as usize]) {
            return EFAULT;
        }
        // Rounded up to the next header, as far as there was room.
        used = length.next_multiple_of(8).min(control_length);
    }
    let what = if received.truncated { MSG_CTRUNC } else { 0 };
    // `msg_namelen`, `msg_controllen` and `msg_flags`.
    if !write_user_bytes(address + 8, &0u32.to_le_bytes())
        || !write_user_bytes(address + 40, &used.to_le_bytes())
        || !write_user_bytes(address + 48, &(what as u32).to_le_bytes())
    {
        return EFAULT;
    }
    received.length as i64
}

/// `sendfile`: copy from a file to another descriptor without going through the
/// program. With an offset it reads from there and leaves the position of the
/// file alone; without one it reads at the position and moves it.
fn sys_sendfile(to: u64, from: u64, offset_address: u64, count: u64) -> i64 {
    const SEEK_SET: u64 = 0;
    const SEEK_CUR: u64 = 1;
    let flags = fd::fcntl(to, F_GETFL, 0);
    if flags < 0 {
        return flags;
    }
    if flags as u64 & fd::O_APPEND != 0 {
        return EINVAL;
    }
    let start = if offset_address == 0 {
        fd::seek(from, 0, SEEK_CUR)
    } else {
        let Some(offset) = read_user::<i64>(offset_address) else {
            return EFAULT;
        };
        if offset < 0 {
            return EINVAL;
        }
        offset
    };
    // Only what can be read at an offset can be the source.
    let start = match start {
        ESPIPE => return EINVAL,
        start if start < 0 => return start,
        start => start as u64,
    };
    let mut bounce = [0u8; fd::PIPE_BUF];
    let count = count.min(SENDFILE_MAX);
    let mut moved = 0u64;
    let mut failed = 0;
    while moved < count {
        let want = (count - moved).min(bounce.len() as u64) as usize;
        let read = fd::read_at(from, &mut bounce[..want], start + moved);
        if read <= 0 {
            failed = if read == ESPIPE { EINVAL } else { read };
            break;
        }
        let written = fd::write(to, &bounce[..read as usize]);
        if written <= 0 {
            failed = written;
            break;
        }
        moved += written as u64;
        if written < read || interrupted() {
            break;
        }
    }
    if moved == 0 && failed < 0 {
        return failed;
    }
    let end = start + moved;
    if offset_address == 0 {
        fd::seek(from, end as i64, SEEK_SET);
    } else if !write_user_bytes(offset_address, &end.to_le_bytes()) {
        return EFAULT;
    }
    moved as i64
}

/// The most one `sendfile` moves. A program calls again for the rest, and gets
/// to see its signals in between.
const SENDFILE_MAX: u64 = 1 << 20;

/// The requests of a terminal, or `None` for one that is not among them.
fn terminal_ioctl(request: u32, argument: u64) -> Option<i64> {
    const TCGETS: u32 = 0x5401;
    const TCSETS: u32 = 0x5402;
    const TCSETSW: u32 = 0x5403;
    const TCSETSF: u32 = 0x5404;
    const TIOCGPGRP: u32 = 0x540f;
    const TIOCSPGRP: u32 = 0x5410;
    const TIOCGWINSZ: u32 = 0x5413;
    const FIONREAD: u32 = 0x541b;
    // The same with the two speeds after, which glibc 2.42 asks with.
    const TCGETS2: u32 = 0x802c_542a;
    const TCSETS2: u32 = 0x402c_542b;
    const TCSETSW2: u32 = 0x402c_542c;
    const TCSETSF2: u32 = 0x402c_542d;
    // Of Rabbit alone: the layout of the keyboard, read and chosen.
    const KEYMAP_GET: u32 = 0x5260;
    const KEYMAP_SET: u32 = 0x5261;
    /// `B38400`, as the settings say.
    const SPEED: u32 = 38_400;
    let written = |bytes: &[u8]| {
        if write_user_bytes(argument, bytes) {
            0
        } else {
            EFAULT
        }
    };
    Some(match request {
        TCGETS => written(&super::tty::settings()),
        TCGETS2 => {
            let mut block = [0u8; super::tty::TERMIOS + 8];
            block[..super::tty::TERMIOS].copy_from_slice(&super::tty::settings());
            for speed in block[super::tty::TERMIOS..].chunks_mut(4) {
                speed.copy_from_slice(&SPEED.to_le_bytes());
            }
            written(&block)
        }
        TCSETS | TCSETSW | TCSETSF | TCSETS2 | TCSETSW2 | TCSETSF2 => {
            match read_user::<[u8; super::tty::TERMIOS]>(argument) {
                Some(settings) => {
                    super::tty::set_settings(settings, matches!(request, TCSETSF | TCSETSF2));
                    0
                }
                None => EFAULT,
            }
        }
        TIOCGPGRP => written(&(super::tty::foreground() as u32).to_le_bytes()),
        TIOCSPGRP => match read_user::<i32>(argument).map(usize::try_from) {
            Some(Ok(group)) if group != 0 => {
                super::tty::set_foreground(group);
                0
            }
            Some(_) => EINVAL,
            None => EFAULT,
        },
        // The size of the screen; the serial line says nothing of the other
        // end, so without one it is 24 lines of 80 columns.
        TIOCGWINSZ => {
            let (columns, lines) = crate::console::screen_size().unwrap_or((80, 24));
            let mut size = [0u8; 8];
            size[..2].copy_from_slice(&(lines as u16).to_le_bytes());
            size[2..4].copy_from_slice(&(columns as u16).to_le_bytes());
            written(&size)
        }
        FIONREAD => written(&(super::tty::pending() as u32).to_le_bytes()),
        KEYMAP_GET => written(&super::tty::layouts()),
        // It is the machine's: a program under a policy does not choose it.
        KEYMAP_SET if policy::is_installed() => policy::refuse(EPERM, format_args!("keymap")),
        KEYMAP_SET => match read_user::<[u8; 16]>(argument) {
            Some(name) => {
                let length = name.iter().position(|&byte| byte == 0).unwrap_or(16);
                if super::tty::set_layout(&name[..length]) {
                    0
                } else {
                    EINVAL
                }
            }
            None => EFAULT,
        },
        _ => return None,
    })
}

/// `ioctl`: the requests any descriptor takes, which set the flags `fcntl`
/// sets. There is no terminal or device to answer the others.
fn sys_ioctl(descriptor: u64, request: u64, argument: u64) -> i64 {
    const FIONBIO: u32 = 0x5421;
    const FIONCLEX: u32 = 0x5450;
    const FIOCLEX: u32 = 0x5451;
    if !fd::is_open(descriptor) {
        return EBADF;
    }
    if fd::is_terminal(descriptor) {
        if let Some(result) = terminal_ioctl(request as u32, argument) {
            return result;
        }
    }
    match request as u32 {
        FIOCLEX => fd::fcntl(descriptor, F_SETFD, 1),
        FIONCLEX => fd::fcntl(descriptor, F_SETFD, 0),
        FIONBIO => {
            let Some(on) = read_user::<i32>(argument) else {
                return EFAULT;
            };
            let flags = fd::fcntl(descriptor, F_GETFL, 0);
            if flags < 0 {
                return flags;
            }
            let flags = if on != 0 {
                flags as u64 | fd::O_NONBLOCK
            } else {
                flags as u64 & !fd::O_NONBLOCK
            };
            fd::fcntl(descriptor, F_SETFL, flags)
        }
        _ => fd::ioctl_error(),
    }
}

/// `reboot`: turn the machine off or start it again, with the numbers Linux
/// asks for so that it is not done by chance.
fn sys_reboot(magic: u64, second: u64, command: u64) -> i64 {
    const MAGIC: u32 = 0xfee1_dead;
    const SECOND: [u32; 4] = [0x2812_1969, 0x0512_1996, 0x1604_1998, 0x2011_2000];
    const RESTART: u32 = 0x0123_4567;
    const HALT: u32 = 0xcdef_0123;
    const POWER_OFF: u32 = 0x4321_fedc;
    // Keeping or not the three keys that restart: there is no such thing here.
    const CAD_ON: u32 = 0x89ab_cdef;
    const CAD_OFF: u32 = 0;
    // Not for a program the policy keeps in.
    if policy::is_installed() {
        return policy::refuse(EPERM, format_args!("reboot"));
    }
    if magic as u32 != MAGIC || !SECOND.contains(&(second as u32)) {
        return EINVAL;
    }
    match command as u32 {
        POWER_OFF | HALT => crate::power::off(),
        RESTART => crate::power::restart(),
        CAD_ON | CAD_OFF => 0,
        _ => EINVAL,
    }
}

/// `prlimit64`: report the fixed limits, reject a change.
fn sys_prlimit64(resource: u64, new_limit: u64, old_limit: u64) -> i64 {
    if new_limit != 0 {
        return fd::limit_change_error();
    }
    if old_limit == 0 {
        return 0;
    }
    let current = match resource {
        RLIMIT_STACK => STACK_LIMIT,
        RLIMIT_NOFILE => NOFILE_LIMIT,
        _ => u64::MAX,
    };
    let mut block = [0u8; 16];
    block[0..8].copy_from_slice(&current.to_le_bytes());
    block[8..16].copy_from_slice(&current.to_le_bytes());
    if write_user_bytes(old_limit, &block) {
        0
    } else {
        EFAULT
    }
}

/// `sched_getaffinity`: report the processors the threads of the program are
/// placed on.
fn sys_sched_getaffinity(size: u64, address: u64) -> i64 {
    if size < 8 {
        return EINVAL;
    }
    if !write_user_bytes(address, &sched::user_processors().to_le_bytes()) {
        return EFAULT;
    }
    8
}

/// `getcpu`: report the index of the calling processor, and node zero.
fn sys_getcpu(cpu_address: u64, node_address: u64) -> i64 {
    let index = crate::percpu::this().index as u32;
    if cpu_address != 0 && !write_user_bytes(cpu_address, &index.to_le_bytes()) {
        return EFAULT;
    }
    if node_address != 0 && !write_user_bytes(node_address, &0u32.to_le_bytes()) {
        return EFAULT;
    }
    0
}

/// `mmap`: create a mapping through [`vm::mmap`].
fn sys_mmap(
    address: u64,
    length: u64,
    protection: u64,
    flags: u64,
    descriptor: u64,
    offset: u64,
) -> i64 {
    let descriptor = i64::try_from(descriptor).unwrap_or(-1);
    match vm::mmap(address, length, protection, flags, descriptor, offset) {
        Ok(base) => i64::try_from(base).unwrap_or(i64::MAX),
        Err(error) => {
            // The program only sees that the mapping failed. The reason is in
            // the log, because an allocation that fails with no explanation
            // is the hardest kind of failure to fix.
            if !super::tty::enabled() {
                crate::kprintln!(
                "mmap failed: address={address:#x} length={length:#x} flags={flags:#x} error={error} free_frames={}",
                crate::memory::with(|manager| manager.free_frames()).unwrap_or(0)
            );
            }
            let (in_use, capacity) = crate::user::mappings::usage();
            if !super::tty::enabled() {
                crate::kprintln!("mmap failed: mappings in use={in_use} of {capacity}");
            }
            error
        }
    }
}

/// `mremap`: resize a mapping, which this kernel does not support.
///
/// [`vm::mremap`] reports `EINVAL`; the wrapper only adapts the return type.
fn sys_mremap(address: u64, old_length: u64, new_length: u64, flags: u64, new_address: u64) -> i64 {
    match vm::mremap(address, old_length, new_length, flags, new_address) {
        Ok(base) => i64::try_from(base).unwrap_or(i64::MAX),
        Err(error) => error,
    }
}

/// `arch_prctl`: set or read the thread local storage base.
///
/// `ARCH_SET_GS` is rejected: a context switch rewrites both GS bases with the
/// per-CPU area, so a user value there would not last.
fn sys_arch_prctl(operation: u64, address: u64) -> i64 {
    match operation {
        ARCH_SET_FS => {
            if address >= USER_SPACE_END {
                return EPERM;
            }
            if let Some(id) = crate::sched::current_id() {
                crate::thread::set_fs_base(id, address);
            }
            // SAFETY: FS_BASE exists on every x86_64 CPU. The value is a user
            // address, so the kernel keeps its own segment bases unchanged.
            load_fs_base(address);
            0
        }
        ARCH_GET_FS => {
            let base = cpu::read_msr(MSR_FS_BASE);
            if write_user_bytes(address, &base.to_le_bytes()) {
                0
            } else {
                EFAULT
            }
        }
        _ => EINVAL,
    }
}

/// `rt_sigaction`: keep the action of a signal and report the one it had.
///
/// `struct sigaction` of the kernel is 32 bytes: the handler, the flags, the
/// restorer and the mask. `SIGKILL` and `SIGSTOP` cannot be changed.
fn sys_rt_sigaction(signal: u64, action: u64, old_action: u64) -> i64 {
    let Some(old) = super::signal::get(signal) else {
        return EINVAL;
    };
    let new = if action != 0 {
        let mut bytes = [0u8; 32];
        if !copy_in(action, &mut bytes) {
            return EFAULT;
        }
        let word = |index: usize| {
            let mut one = [0u8; 8];
            one.copy_from_slice(&bytes[index * 8..index * 8 + 8]);
            u64::from_le_bytes(one)
        };
        Some(super::signal::Action {
            handler: word(0),
            flags: word(1),
            restorer: word(2),
            mask: word(3),
        })
    } else {
        None
    };
    if old_action != 0 {
        let mut bytes = [0u8; 32];
        for (index, value) in [old.handler, old.flags, old.restorer, old.mask]
            .iter()
            .enumerate()
        {
            bytes[index * 8..index * 8 + 8].copy_from_slice(&value.to_le_bytes());
        }
        if !write_user_bytes(old_action, &bytes) {
            return EFAULT;
        }
    }
    match new {
        Some(action) => result(super::signal::set(signal, action)),
        None => 0,
    }
}

/// `rt_sigprocmask`: change the mask of the process and report the old one.
fn sys_rt_sigprocmask(how: u64, set: u64, old_mask: u64) -> i64 {
    let old = super::signal::mask();
    if old_mask != 0 && !write_user_bytes(old_mask, &old.to_le_bytes()) {
        return EFAULT;
    }
    if set == 0 {
        return 0;
    }
    let mut bytes = [0u8; 8];
    if !copy_in(set, &mut bytes) {
        return EFAULT;
    }
    let set = u64::from_le_bytes(bytes);
    match how {
        0 => super::signal::set_mask(old | set),
        1 => super::signal::set_mask(old & !set),
        2 => super::signal::set_mask(set),
        _ => return EINVAL,
    }
    0
}

/// `rt_sigsuspend`: block the mask given and sleep until a handler runs.
fn sys_rt_sigsuspend(mask: u64) -> i64 {
    let mut bytes = [0u8; 8];
    if !copy_in(mask, &mut bytes) {
        return EFAULT;
    }
    super::signal::suspend(u64::from_le_bytes(bytes));
    sleep_until_signal()
}

/// `pause`, and the end of `rt_sigsuspend`.
fn sleep_until_signal() -> i64 {
    while !interrupted() {
        sleep_nanoseconds(1_000_000);
    }
    EINTR
}

/// `mkdir`, `unlink` and `rmdir`: a change of a path, which needs the right to
/// write it.
fn sys_change_path(dirfd: u64, path: u64, follow: bool, change: impl FnOnce(&[u8]) -> i64) -> i64 {
    let mut copy = [0u8; PATH_COPY_LEN];
    let mut normalized = [0u8; PATH_COPY_LEN];
    match checked_path(
        dirfd,
        path,
        Access::Write,
        follow,
        &mut copy,
        &mut normalized,
    ) {
        Ok(path) => change(path),
        Err(error) => error,
    }
}

/// `rename`: both names need the right to write, and under a policy a file that
/// may not be read does not get a name that may.
fn sys_rename(from_dirfd: u64, from: u64, to_dirfd: u64, to: u64) -> i64 {
    sys_change_path(from_dirfd, from, false, |from| {
        sys_change_path(to_dirfd, to, false, |to| {
            match policy::check_rename(from, to) {
                Ok(()) => fd::rename(from, to),
                Err(error) => error,
            }
        })
    })
}

/// `linkat`. Refused under a policy, which lists paths: a second name would
/// give one of them what the other one may do.
fn sys_link(from_dirfd: u64, from: u64, to_dirfd: u64, to: u64, flags: u64) -> i64 {
    const AT_SYMLINK_FOLLOW: u64 = 0x400;
    if flags & !AT_SYMLINK_FOLLOW != 0 {
        return EINVAL;
    }
    if let Err(error) = policy::check_link() {
        return error;
    }
    sys_change_path(from_dirfd, from, flags & AT_SYMLINK_FOLLOW != 0, |from| {
        sys_change_path(to_dirfd, to, false, |to| fd::link(from, to))
    })
}

/// `tv_nsec` of a time that is "now", and of one that stays as it is.
const UTIME_NOW: i64 = (1 << 30) - 1;
const UTIME_OMIT: i64 = (1 << 30) - 2;

/// `utimensat`: set when a file was read and written. Without a path it is the
/// open file `dirfd`, which is how `futimens` calls it.
fn sys_utimensat(dirfd: u64, path: u64, times: u64, flags: u64) -> i64 {
    if flags & !AT_SYMLINK_NOFOLLOW != 0 {
        return EINVAL;
    }
    let now = crate::clock::wall_now();
    let mut chosen = [Some(now), Some(now)];
    if times != 0 {
        let Some(given) = read_user::<[[i64; 2]; 2]>(times) else {
            return EFAULT;
        };
        for (time, [seconds, nanoseconds]) in chosen.iter_mut().zip(given) {
            *time = match nanoseconds {
                UTIME_NOW => Some(now),
                UTIME_OMIT => None,
                0..=999_999_999 => Some((seconds as u64, nanoseconds as u64)),
                _ => return EINVAL,
            };
        }
    }
    let [accessed, modified] = chosen;
    // Nothing to set, and Linux does not look the file up then.
    if accessed.is_none() && modified.is_none() {
        return 0;
    }
    if path == 0 {
        return fd::set_descriptor_times(dirfd, accessed, modified);
    }
    sys_change_path(dirfd, path, flags & AT_SYMLINK_NOFOLLOW == 0, |path| {
        fd::set_times(path, accessed, modified)
    })
}

fn mode_of(mode: u64) -> fd::Change {
    fd::Change::Mode(mode as u32)
}

/// The ids of `chown`, where all ones keeps the one there.
fn owner_of(user: u64, group: u64) -> fd::Change {
    let given = |id: u64| Some(id as u32).filter(|&id| id != u32::MAX);
    fd::Change::Owner(given(user), given(group))
}

/// `chmod` and `chown` of a path: both need the right to write it.
fn sys_change(dirfd: u64, path: u64, follow: bool, change: fd::Change) -> i64 {
    sys_change_path(dirfd, path, follow, |path| fd::change(path, change))
}

const F_GETLK: u64 = 5;
const F_SETLK: u64 = 6;
const F_SETLKW: u64 = 7;
const F_RDLCK: i16 = 0;
const F_WRLCK: i16 = 1;
const F_UNLCK: i16 = 2;

/// `F_GETLK`, `F_SETLK` and `F_SETLKW`, with the `struct flock` at `address`:
/// the type and where the start counts from in its first word, then the start,
/// the length and the process.
fn sys_record_lock(descriptor: u64, command: u64, address: u64) -> i64 {
    use super::locks::{self, Lock, Refused};

    let Some([head, start, length, process]) = read_user::<[u64; 4]>(address) else {
        return EFAULT;
    };
    let (kind, whence) = (head as i16, (head >> 16) as i16);
    let target = match fd::lockable(descriptor) {
        Ok(target) => target,
        Err(error) => return error,
    };
    let base = match whence {
        0 => 0,
        1 => target.offset,
        2 => target.size,
        _ => return EINVAL,
    };
    // A length of zero reaches to the end however far that moves; a negative
    // one counts back from the start.
    let from = (base as i64).saturating_add(start as i64);
    let (from, to) = match length as i64 {
        0 => (from, i64::MAX),
        length if length > 0 => (from, from.saturating_add(length)),
        length => (from.saturating_add(length), from),
    };
    if from < 0 {
        return EINVAL;
    }
    let mut wanted = Lock {
        file: target.file,
        process: super::process::current_pid(),
        start: from as u64,
        end: to as u64,
        write: kind == F_WRLCK,
    };
    if command == F_GETLK {
        if kind != F_RDLCK && kind != F_WRLCK {
            return EINVAL;
        }
        let answer = match locks::conflict(&wanted) {
            Some(held) => {
                let length = if held.end == i64::MAX as u64 {
                    0
                } else {
                    held.end - held.start
                };
                let kind = if held.write { F_WRLCK } else { F_RDLCK };
                [
                    kind as u64,
                    held.start,
                    length,
                    head_of_pid(process, held.process),
                ]
            }
            // Nothing in the way: only the type changes.
            None => [(head & !0xffff) | F_UNLCK as u64, start, length, process],
        };
        let mut bytes = [0u8; 32];
        for (slot, word) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(answer) {
            *slot = word.to_le_bytes();
        }
        return if write_user_bytes(address, &bytes) {
            0
        } else {
            EFAULT
        };
    }
    let take = match kind {
        F_RDLCK if target.readable => true,
        F_WRLCK if target.writable => true,
        F_RDLCK | F_WRLCK => return EBADF,
        F_UNLCK => false,
        _ => return EINVAL,
    };
    loop {
        wanted.write = kind == F_WRLCK;
        match locks::set(wanted, take) {
            Ok(()) => return 0,
            Err(Refused::NoRoom) => return ENOLCK,
            Err(Refused::Conflict) if command == F_SETLK => return EAGAIN,
            Err(Refused::Conflict) => {}
        }
        if interrupted() {
            return EINTR;
        }
        sleep_nanoseconds(1_000_000);
    }
}

/// The last word of a `struct flock` with the process `pid` in its low half.
fn head_of_pid(before: u64, pid: usize) -> u64 {
    (before & !0xffff_ffff) | pid as u64
}

/// `access`: whether the path is there and may be read.
fn sys_access(dirfd: u64, path: u64) -> i64 {
    let mut copy = [0u8; PATH_COPY_LEN];
    let mut normalized = [0u8; PATH_COPY_LEN];
    match checked_path(dirfd, path, Access::Read, true, &mut copy, &mut normalized) {
        Ok(path) => match fd::stat_path(path, true) {
            Ok(_) => 0,
            Err(error) => error,
        },
        Err(error) => error,
    }
}

/// `symlink`: the new name is at `path`, and `target` is kept as it is given.
fn sys_symlink(target: u64, dirfd: u64, path: u64) -> i64 {
    let target = match copy_user_string(target) {
        Ok(target) => target,
        Err(error) => return error,
    };
    if target.is_empty() {
        return ENOENT;
    }
    // A policy lists paths, and a link would make one of them lead elsewhere.
    if let Err(error) = policy::check_link() {
        return error;
    }
    sys_change_path(dirfd, path, false, |path| fd::make_link(path, &target))
}

/// `readlink`: the target of a symbolic link of the archive.
fn sys_readlink(dirfd: u64, path: u64, address: u64, size: u64) -> i64 {
    let mut copy = [0u8; PATH_COPY_LEN];
    let mut normalized = [0u8; PATH_COPY_LEN];
    let path = match checked_path(dirfd, path, Access::Read, false, &mut copy, &mut normalized) {
        Ok(path) => path,
        Err(error) => return error,
    };
    let made = super::ramfs::key(path)
        .ok()
        .and_then(|key| super::ramfs::link_of(&key));
    let Some(target) = made
        .as_deref()
        .or_else(|| super::initramfs::link_target(path))
    else {
        return match fd::stat_path(path, true) {
            Ok(_) => EINVAL,
            Err(error) => error,
        };
    };
    let count = target
        .len()
        .min(usize::try_from(size).unwrap_or(usize::MAX));
    if write_user_bytes(address, &target[..count]) {
        count as i64
    } else {
        EFAULT
    }
}

/// `chdir`: the directory relative paths start from.
fn sys_chdir(path: u64) -> i64 {
    let mut copy = [0u8; PATH_COPY_LEN];
    let mut normalized = [0u8; PATH_COPY_LEN];
    let path = match checked_path(
        AT_FDCWD as u64,
        path,
        Access::Read,
        true,
        &mut copy,
        &mut normalized,
    ) {
        Ok(path) => path,
        Err(error) => return error,
    };
    let Ok(key) = super::ramfs::key(path) else {
        return ENOENT;
    };
    let in_proc = matches!(
        super::procfs::lookup(&key),
        super::procfs::Lookup::Directory
    );
    if in_proc {
        // `self` is who goes there, and stays that process.
        super::cwd::set(super::procfs::named(&key));
        return 0;
    }
    if !super::ramfs::is_directory(&key) {
        return match fd::stat_path(path, true) {
            Ok(_) => ENOTDIR,
            Err(error) => error,
        };
    }
    super::cwd::set(key);
    0
}

/// `uname`: fill the six fixed size fields with the kernel identity.
fn sys_uname(address: u64) -> i64 {
    let fields = [
        "Linux",
        "rabbit",
        "6.1.0-rabbit",
        "#1 SMP",
        "x86_64",
        "(none)",
    ];
    let mut buffer = [0u8; 6 * UTS_FIELD];
    for (index, text) in fields.iter().enumerate() {
        let start = index * UTS_FIELD;
        let bytes = text.as_bytes();
        if bytes.len() + 1 > UTS_FIELD {
            continue;
        }
        buffer[start..start + bytes.len()].copy_from_slice(bytes);
    }
    if write_user_bytes(address, &buffer) {
        0
    } else {
        EFAULT
    }
}

/// `clock_gettime`: seconds and nanoseconds since boot.
fn sys_clock_gettime(clock: u64, timespec: u64) -> i64 {
    // `CLOCK_REALTIME` (0) and its coarse twin (5) are the wall clock; the
    // others count from boot.
    let (seconds, nanoseconds) = if matches!(clock, 0 | 5) {
        crate::clock::wall_now()
    } else {
        clock_now()
    };
    let mut buffer = [0u8; TIME_SIZE];
    buffer[0..8].copy_from_slice(&(seconds as i64).to_le_bytes());
    buffer[8..16].copy_from_slice(&(nanoseconds as i64).to_le_bytes());
    if write_user_bytes(timespec, &buffer) {
        0
    } else {
        EFAULT
    }
}

/// `gettimeofday`: the same clock in `struct timeval` form.
fn sys_gettimeofday(timeval: u64, timezone: u64) -> i64 {
    let (seconds, nanoseconds) = crate::clock::wall_now();
    let mut buffer = [0u8; TIME_SIZE];
    buffer[0..8].copy_from_slice(&(seconds as i64).to_le_bytes());
    buffer[8..16].copy_from_slice(&((nanoseconds / 1000) as i64).to_le_bytes());
    if !write_user_bytes(timeval, &buffer) {
        return EFAULT;
    }
    if timezone != 0 && !write_user_bytes(timezone, &[0u8; 8]) {
        return EFAULT;
    }
    0
}

/// `time`: the seconds of the wall clock, stored at `address` too when it is not zero.
fn sys_time(address: u64) -> i64 {
    let seconds = crate::clock::wall_now().0 as i64;
    if address != 0 && !write_user_bytes(address, &seconds.to_le_bytes()) {
        return EFAULT;
    }
    seconds
}

/// Seconds and nanoseconds since boot from the wall clock.
fn clock_now() -> (u64, u64) {
    crate::clock::now()
}

/// Nanoseconds of the wall clock, or of the monotonic one.
fn nanoseconds_on(wall: bool) -> u64 {
    let (seconds, nanoseconds) = if wall {
        crate::clock::wall_now()
    } else {
        clock_now()
    };
    seconds
        .saturating_mul(1_000_000_000)
        .saturating_add(nanoseconds)
}

/// `getrandom`: fill the user buffer from the pseudo random generator.
fn sys_getrandom(buffer: u64, length: u64, flags: u64) -> i64 {
    const GRND_NONBLOCK: u64 = 0x1;
    const GRND_INSECURE: u64 = 0x4;
    // With no source of entropy only a caller that says weak numbers will do
    // gets them (see `random.rs`). Linux would block: there is nothing to wait
    // for here.
    if flags & GRND_INSECURE == 0 && !crate::random::seeded() {
        return if flags & GRND_NONBLOCK != 0 {
            EAGAIN
        } else {
            EIO
        };
    }
    let Some(length) = user_range(buffer, length) else {
        return EFAULT;
    };
    let mut offset = 0;
    while offset < length {
        let mut chunk = [0u8; RANDOM_CHUNK];
        random_fill(&mut chunk);
        let count = (length - offset).min(RANDOM_CHUNK);
        if !write_user_bytes(buffer + offset as u64, &chunk[..count]) {
            return EFAULT;
        }
        offset += count;
        // A long fill keeps interrupts off.
        crate::tlb::service_pending();
    }
    i64::try_from(length).unwrap_or(i64::MAX)
}

/// `sysinfo`: the uptime and the physical memory, in bytes.
///
/// The stacks of the threads that exited are taken back first, so they are not
/// counted as memory in use.
fn sys_sysinfo(address: u64) -> i64 {
    crate::thread::reclaim_finished();
    let (total, free) = super::procfs::memory();
    let (seconds, _) = clock_now();
    let mut block = [0u8; SYSINFO_SIZE];
    block[0..8].copy_from_slice(&seconds.to_le_bytes());
    block[32..40].copy_from_slice(&total.to_le_bytes());
    block[40..48].copy_from_slice(&free.to_le_bytes());
    // The load averages, with sixteen bits of fraction.
    for (field, load) in block[8..32].chunks_mut(8).zip(super::load::averages()) {
        field.copy_from_slice(&(load * (65536 / super::load::ONE)).to_le_bytes());
    }
    // One process, and the sizes above are in bytes.
    block[80..82].copy_from_slice(&1u16.to_le_bytes());
    block[104..108].copy_from_slice(&1u32.to_le_bytes());
    if write_user_bytes(address, &block) {
        0
    } else {
        EFAULT
    }
}

/// `futex`: wait on or wake a futex word.
fn sys_futex(
    address: u64,
    operation: u64,
    expected: u64,
    timeout: u64,
    waited: &mut Option<Waited>,
) -> i64 {
    if read_user_u32(address).is_none() {
        return EFAULT;
    }
    match operation & FUTEX_OPERATION_MASK {
        FUTEX_WAIT | FUTEX_WAIT_BITSET => {
            let timeout = match user_timeout(timeout) {
                Ok(timeout) => timeout,
                Err(error) => return error,
            };
            // The argument is an `int`: what the register holds above it
            // says nothing, and a C library may extend its sign into it.
            let expected = expected as u32;
            // `FUTEX_WAIT` takes how long to wait, `FUTEX_WAIT_BITSET` the
            // time at which to stop: `glibc` and the Rust standard library
            // wait that way.
            let timeout = match operation & FUTEX_OPERATION_MASK {
                FUTEX_WAIT_BITSET => timeout.map(|deadline| {
                    deadline.saturating_sub(nanoseconds_on(operation & FUTEX_CLOCK_REALTIME != 0))
                }),
                _ => timeout,
            };
            *waited = Some(Waited {
                address,
                expected,
                until: timeout.map(|left| crate::clock::uptime_nanoseconds().saturating_add(left)),
            });
            futex::wait(address, expected, timeout)
        }
        FUTEX_WAKE | FUTEX_WAKE_BITSET => futex::wake(address, expected),
        _ => {
            if !super::tty::enabled() {
                crate::kprintln!("syscall unimplemented: {} (futex {})", SYS_FUTEX, operation);
            }
            ENOSYS
        }
    }
}

/// Read an optional `struct timespec` and convert it to nanoseconds.
///
/// A null pointer means "wait without a timeout".
fn user_timeout(address: u64) -> Result<Option<u64>, i64> {
    if address == 0 {
        return Ok(None);
    }
    let Some(seconds) = read_user::<i64>(address) else {
        return Err(EFAULT);
    };
    let Some(nanoseconds) = read_user::<i64>(address + 8) else {
        return Err(EFAULT);
    };
    if seconds < 0 || !(0..1_000_000_000).contains(&nanoseconds) {
        return Err(EINVAL);
    }
    let seconds = u64::try_from(seconds).map_err(|_| EINVAL)?;
    let nanoseconds = u64::try_from(nanoseconds).map_err(|_| EINVAL)?;
    let total = seconds
        .checked_mul(1_000_000_000)
        .and_then(|value| value.checked_add(nanoseconds))
        .ok_or(EINVAL)?;
    Ok(Some(total))
}

/// `clone`: create a thread that shares the address space of the caller.
///
/// With `CLONE_THREAD` the child is a thread of the caller. Without it, it is a
/// process: with `CLONE_VM` it shares the memory of its parent, as `vfork` and
/// `posix_spawn` ask, and without it it has a copy of it, as `fork` asks. The
/// child resumes at the
/// `syscall` return address of the parent with RAX zero, exactly like Linux, and
/// the parent receives the child thread identifier.
fn sys_clone(flags: u64, child_stack: u64, parent_tid: u64, child_tid: u64, tls: u64) -> i64 {
    let exit_signal = flags & 0xff;
    let flags = flags & !0xff;
    if flags & !CLONE_SUPPORTED != 0 {
        if !super::tty::enabled() {
            crate::kprintln!(
                "syscall unimplemented: {} (clone flags {:#x})",
                SYS_CLONE,
                flags
            );
        }
        return EINVAL;
    }
    let is_thread = flags & CLONE_THREAD != 0;
    if !is_thread {
        if let Err(error) = policy::check_spawn() {
            return error;
        }
    }
    if is_thread {
        if flags & CLONE_VM == 0 || exit_signal != 0 {
            return EINVAL;
        }
    } else if exit_signal != 0 && exit_signal != SIGCHLD {
        return EINVAL;
    }
    // A new process may go on with the stack pointer of its parent; a thread
    // needs a stack of its own.
    let child_stack = if child_stack == 0 && !is_thread {
        user_stack()
    } else {
        child_stack
    };
    let copy_memory = flags & CLONE_VM == 0;
    if child_stack == 0 || child_stack >= USER_SPACE_END {
        return EINVAL;
    }
    let Some(current) = crate::sched::current_id() else {
        return EINVAL;
    };

    // `rabbit_syscall_entry` published the frame it saved, so the parent's
    // registers are still available while the dispatcher runs.
    let frame = current_frame();
    let saved = |index: usize| -> u64 {
        // SAFETY: the stub wrote a pointer to its own frame, the frame is on
        // the current kernel stack, and interrupts stay masked for the whole
        // system call. Every index below is inside the fifteen pushed words.
        unsafe { frame.add(index).read_volatile() }
    };

    let return_address = saved(14);
    if !(2 * PAGE_SIZE..USER_SPACE_END).contains(&return_address) {
        return EINVAL;
    }

    let fs_base = if flags & CLONE_SETTLS != 0 {
        if tls >= USER_SPACE_END {
            return EPERM;
        }
        tls
    } else {
        crate::thread::fs_base(current).unwrap_or(0)
    };

    let start = crate::thread::UserStart {
        rip: return_address,
        rsp: child_stack,
        // Keep the parent flags, force interrupts on so the timer can preempt
        // the new thread, and clear the bits a ring 3 context must not carry
        // (IOPL, NT and VM).
        rflags: (saved(13) | RFLAGS_INTERRUPT_FLAG) & !(0x3000 | 0x4000 | 0x2_0000),
        rax: 0,
        rbx: saved(11),
        rbp: saved(7),
        r12: saved(3),
        r13: saved(2),
        r14: saved(1),
        r15: saved(0),
        rdi: saved(8),
        rsi: saved(9),
        rdx: saved(10),
        r8: saved(6),
        r9: saved(5),
        r10: saved(4),
    };

    let clear_child_tid = if flags & CLONE_CHILD_CLEARTID != 0 {
        if child_tid >= USER_SPACE_END {
            return EFAULT;
        }
        child_tid
    } else {
        0
    };

    let set_parent_tid = flags & CLONE_PARENT_SETTID != 0;
    if set_parent_tid && user_range_faulted(parent_tid, 4).is_none() {
        return EFAULT;
    }
    let publish = |id: usize| {
        if set_parent_tid {
            // The range was mapped above. Another thread can unmap it since,
            // and the failed write is ignored, as Linux does.
            let _ = write_user_bytes(parent_tid, &(id as u32 + 1).to_le_bytes());
        }
    };
    let child_slot = if is_thread {
        super::process::thread_started();
        None
    } else {
        match super::process::create() {
            Some(slot) => Some(slot),
            None => return EAGAIN,
        }
    };
    // The memory of a `fork`, copied before the child can run.
    let child_space = if copy_memory {
        let space = super::space::fork();
        if space.is_none() {
            if let Some(slot) = child_slot {
                super::process::abandon(slot);
            }
            return ENOMEM;
        }
        space
    } else {
        None
    };
    if flags & CLONE_CHILD_SETTID != 0 {
        // In the memory of the child, which is a copy for a `fork`.
        let parent_space = super::space::current();
        if let Some(space) = child_space {
            space.enter();
        }
        let tid = child_slot.map_or(0, |slot| slot as u32 + 1);
        // A bad address is the program's to find out, as on Linux.
        let _ = write_user_bytes(child_tid, &tid.to_le_bytes());
        if child_space.is_some() {
            parent_space.enter();
        }
    }
    // Read before the child can run: once it ended, another can have its slot.
    let generation = child_slot.map_or(0, super::process::generation);
    let altstack = crate::thread::altstack(current);
    // Whether the thread was given a use of this space before it failed.
    let retained = core::cell::Cell::new(false);
    let publish = |id: usize| {
        // The handed on registers, for a thread as for a process.
        crate::thread::inherit_vector(id);
        if let Some(slot) = child_slot {
            crate::thread::set_process(id, slot);
            crate::thread::set_altstack(id, altstack);
        }
        match child_space {
            // The use `fork` made the space with is the one of this thread.
            Some(space) => {
                let address = space as *const super::space::AddressSpace as usize;
                crate::thread::set_space(id, address, space.cr3());
            }
            // Before the thread can run and let go of it.
            None => {
                super::space::current().retain();
                retained.set(true);
            }
        }
        publish(id);
    };
    let spawned = crate::sched::spawn_user(
        "user",
        start,
        fs_base,
        clear_child_tid,
        per_cpu_address(),
        publish,
    );
    match spawned {
        Ok(id) => match child_slot {
            Some(slot) => {
                if flags & CLONE_VFORK != 0 && !copy_memory {
                    // Only what ends the parent ends the wait: the child may
                    // be on the parent's stack, and a handler runs after it.
                    let held = || super::process::holds_parent(slot, generation);
                    while held() && !exit_requested() {
                        crate::sched::wait_turn(held);
                    }
                }
                (slot + 1) as i64
            }
            None => i64::try_from(id + 1).unwrap_or(i64::MAX),
        },
        Err(error) => {
            // The reason belongs in the log: a bare EAGAIN sends the reader
            // looking for the problem in the program instead of in the kernel.
            crate::kprintln!("[user] clone refused: {error:?}");
            if retained.get() {
                super::space::current().cancel_retain();
            }
            match child_slot {
                Some(slot) => {
                    super::process::abandon(slot);
                    if let Some(space) = child_space {
                        // SAFETY: no thread was made to run in it.
                        unsafe { super::space::release(space) };
                    }
                }
                None => super::process::thread_ended(0),
            }
            // No thread has that identifier, so the word does not keep it.
            if set_parent_tid {
                let _ = write_user_bytes(parent_tid, &0u32.to_le_bytes());
            }
            EAGAIN
        }
    }
}

/// Longest argument `execve` passes on, in bytes.
const EXEC_ARGUMENT_LEN: usize = 4096;

/// Read the NUL terminated string at `address`.
fn copy_user_string(address: u64) -> Result<alloc::vec::Vec<u8>, i64> {
    let mut bytes = alloc::vec::Vec::new();
    loop {
        let Some(position) = address.checked_add(bytes.len() as u64) else {
            return Err(EFAULT);
        };
        let mut one = [0u8; 1];
        if !copy_in(position, &mut one) {
            return Err(EFAULT);
        }
        if one[0] == 0 {
            return Ok(bytes);
        }
        if bytes.len() >= EXEC_ARGUMENT_LEN {
            return Err(E2BIG);
        }
        bytes.try_reserve(1).map_err(|_| ENOMEM)?;
        bytes.push(one[0]);
    }
}

/// Read the list of strings at `address`, a vector of pointers ended by a zero.
fn copy_user_strings(address: u64) -> Result<alloc::vec::Vec<alloc::vec::Vec<u8>>, i64> {
    let mut strings = alloc::vec::Vec::new();
    if address == 0 {
        return Ok(strings);
    }
    for index in 0..=super::MAX_ARGUMENTS as u64 {
        let Some(pointer) = read_user::<u64>(address + index * 8) else {
            return Err(EFAULT);
        };
        if pointer == 0 {
            return Ok(strings);
        }
        strings.try_reserve(1).map_err(|_| ENOMEM)?;
        strings.push(copy_user_string(pointer)?);
    }
    Err(E2BIG)
}

/// `execve`: replace the program of the process with one from the archive.
fn sys_execve(path: u64, argv: u64, envp: u64) -> i64 {
    match replace_program(path, argv, envp) {
        // Entering never returns, so it happens here, where nothing is left to
        // free: what the load allocated was dropped with its function.
        Ok(start) => super::enter_thread(start),
        Err(error) => error,
    }
}

/// Load the program `execve` asks for in place of the one of the process, and
/// return where it starts.
///
/// The new program is loaded into an address space of its own, so the old one,
/// which a child made by `clone` shares with its parent, is left as it was. Only
/// a process with one thread can do it. The space a process made by an earlier
/// `execve` or by `fork` is given back here, and the one it has when it ends is
/// given back then.
fn replace_program(path: u64, argv: u64, envp: u64) -> Result<super::UserStart, i64> {
    let mut copy = [0u8; PATH_COPY_LEN];
    let mut normalized = [0u8; PATH_COPY_LEN];
    let path = match copy_user_path(path, &mut copy) {
        UserPath::Unreadable => return Err(EFAULT),
        UserPath::TooLong => {
            policy::check_long_path()?;
            return Err(ENOENT);
        }
        UserPath::Copied(length) => policy::check_exec(&copy[..length], &mut normalized)?,
    };
    let followed = if policy::is_installed() {
        None
    } else {
        super::ramfs::follow(path, true)?
    };
    let path = followed.as_deref().unwrap_or(path);
    let Some(bytes) = super::initramfs::resolve_program(path) else {
        return Err(ENOENT);
    };
    // After the policy: a program that may not read the file learns the same
    // whatever its threads do.
    if !super::process::is_single_thread() {
        return Err(EAGAIN);
    }
    let (arguments, environment) = match (copy_user_strings(argv), copy_user_strings(envp)) {
        (Ok(arguments), Ok(environment)) => (arguments, environment),
        (Err(error), _) | (_, Err(error)) => return Err(error),
    };
    let views: alloc::vec::Vec<&[u8]> = arguments.iter().map(alloc::vec::Vec::as_slice).collect();
    let variables: alloc::vec::Vec<&[u8]> =
        environment.iter().map(alloc::vec::Vec::as_slice).collect();

    let old = super::space::current();
    let Some(new) = super::space::AddressSpace::create() else {
        return Err(ENOMEM);
    };
    new.enter();
    match super::exec_into(bytes, &views, &variables) {
        Ok(start) => {
            super::procfs::started(path, &views);
            if let Some(id) = crate::sched::current_id() {
                crate::thread::set_fs_base(id, 0);
            }
            load_fs_base(0);
            super::process::release_parent();
            fd::close_all(super::process::current_slot(), true);
            // Nor a device: the new program asks for its own.
            super::devices::release_all(super::process::current_pid());
            super::signal::reset_on_exec(super::process::current_slot());
            if let Some(id) = crate::sched::current_id() {
                crate::thread::set_altstack(id, (0, 0));
            }
            // SAFETY: this thread, the only one of the process, now runs in the
            // new space; a process that shares the old one holds its own use.
            unsafe { super::space::release(old) };
            Ok(start)
        }
        Err(error) => {
            old.enter();
            // SAFETY: nobody runs in it and no thread keeps its address.
            unsafe { super::space::release(new) };
            Err(match error {
                super::UserError::Stack(super::stack::StackError::OutOfMemory)
                | super::UserError::Load(super::loader::LoadError::OutOfMemory) => ENOMEM,
                _ => ENOEXEC,
            })
        }
    }
}

/// `WNOHANG`: do not wait for a child that has not ended.
const WNOHANG: u64 = 1;

/// `wait4`: collect the status of a child that ended, and wait for one when
/// none has.
fn sys_wait4(pid: u64, status: u64, options: u64) -> i64 {
    let pid = i64::from(pid as u32 as i32);
    loop {
        match super::process::reap(pid, options) {
            super::process::Reaped::Child(child, wait_status) => {
                if status != 0 && !write_user_bytes(status, &(wait_status as u32).to_le_bytes()) {
                    return EFAULT;
                }
                return child as i64;
            }
            super::process::Reaped::None => return ECHILD,
            super::process::Reaped::Running => {
                if options & WNOHANG != 0 {
                    return 0;
                }
                if interrupted() {
                    return EINTR;
                }
                // The child runs now when it waits for this processor, and the
                // interrupt that says it ended ends the `hlt` when it is on
                // another one. Interrupts are masked up to the `hlt`, so that
                // one cannot slip in before it.
                crate::sched::wait_turn(|| !super::process::has_news(pid, options));
            }
        }
    }
}

/// Thread identifier of the calling thread, one based like Linux.
fn current_tid() -> i64 {
    match crate::sched::current_id() {
        Some(id) => i64::try_from(id + 1).unwrap_or(i64::MAX),
        None => 0,
    }
}

/// Words the system call stub pushes, the frame [`current_frame`] points at.
const FRAME_WORDS: u64 = 15;

/// Pointer to the register frame the system call stub saved for the running
/// thread.
///
/// The stub pushes it at the top of the kernel stack of the thread. It is found
/// from there and not from a slot of the processor: a call that sleeps lets
/// other threads make calls of their own, and the slot would name the last one.
fn current_frame() -> *const u64 {
    let top = crate::sched::current_id()
        .and_then(crate::thread::kernel_stack_top)
        .unwrap_or(0);
    (top - FRAME_WORDS * 8) as *const u64
}

/// `exit`: end the calling thread only.
fn sys_exit(status: u64) -> ! {
    match crate::sched::current_id() {
        // The boot thread owns the frame `rabbit_enter_user_mode` saved, so it
        // stays until the other threads are done.
        Some(0) | None => leave(status),
        Some(id) => {
            // A thread created by `clone` wakes whoever waits on its
            // `child_tid` futex, then retires without touching the boot frame.
            let address = crate::thread::clear_child_tid(id);
            // Before the joiner wakes, so the thread it creates next sees this
            // processor as free.
            crate::sched::release_user_thread();
            super::process::thread_ended(status);
            if address != 0 && write_user_bytes(address, &0u32.to_le_bytes()) {
                futex::wake(address, u64::MAX);
            }
            leave_space();
            crate::sched::retire_current()
        }
    }
}

/// The calling thread, which is about to retire, lets go of its address space.
fn leave_space() {
    // SAFETY: the thread is leaving for good and touches no user memory again.
    unsafe { super::space::release(super::space::current()) };
}

/// `exit_group`: end every thread of the program.
///
/// The other threads stop at their next system call, at the next interrupt that
/// finds them in ring 3 or in their wait. The first call decides the status.
fn sys_exit_group(status: u64) -> ! {
    super::process::request_exit(status);
    // Its own threads only: a waiter of another process was not woken.
    futex::wake_process(super::process::current_slot());
    super::devices::wake_all();
    sys_exit(status)
}

/// `true` once a thread of the program called `exit_group`.
pub(super) fn exit_requested() -> bool {
    super::process::group_exit() != 0
}

/// Stop the calling user thread if the program is exiting.
///
/// Runs with no lock held. It does not return for a thread that stops.
pub(super) fn stop_if_exiting() {
    if !exit_requested() {
        return;
    }
    match sched::current_id() {
        // The status of the group replaces the one given here.
        Some(0) | None => leave(0),
        Some(_) => {
            sched::release_user_thread();
            super::process::thread_ended(0);
            leave_space();
            sched::retire_current()
        }
    }
}

/// Return thread 0 to the kernel once the other threads of the program have
/// finished.
fn leave(status: u64) -> ! {
    let mut deadline = None;
    // Whoever closes the shell closes what it left running or stopped.
    if super::tty::enabled() {
        super::process::end_all();
    }
    while thread::live_user_threads() > 0 {
        // Without `exit_group` the others may run for as long as they like.
        if exit_requested()
            && pit::ticks() >= *deadline.get_or_insert(pit::ticks() + EXIT_TIMEOUT_TICKS)
        {
            crate::kprintln!(
                "Rabbit: user program FAILED: {} threads did not stop",
                thread::live_user_threads()
            );
            crate::console::console().flush();
            crate::debug_exit::exit(crate::debug_exit::EXIT_USER_FAILED);
        }
        sched::yield_now();
        cpu::enable_interrupts();
        cpu::hlt();
        cpu::disable_interrupts();
    }
    let status = match super::process::group_exit() {
        0 => status,
        group => group,
    };
    // SAFETY: only thread 0 gets here, and the assembly return path restores the
    // kernel frame saved by the transition into user mode. The program is never
    // resumed.
    unsafe { rabbit_user_return(status & 0xff) }
}

/// `getcwd`: the program lives at the root of an empty file system.
fn sys_getcwd(buffer: u64, size: u64) -> i64 {
    let mut path = alloc::vec![b'/'];
    path.extend(super::cwd::get());
    path.push(0);
    if size < path.len() as u64 {
        return ERANGE;
    }
    if !write_user_bytes(buffer, &path) {
        return EFAULT;
    }
    path.len() as i64
}

/// `pipe2`: create an anonymous pipe and store the two descriptors.
fn sys_pipe2(address: u64, flags: u64) -> i64 {
    if flags & !(fd::O_CLOEXEC | fd::O_NONBLOCK) != 0 {
        return EINVAL;
    }
    if user_range(address, 8).is_none() {
        return EFAULT;
    }
    match fd::create_pipe(flags) {
        Ok((read, write)) => {
            let mut block = [0u8; 8];
            block[0..4].copy_from_slice(&(read as u32).to_le_bytes());
            block[4..8].copy_from_slice(&(write as u32).to_le_bytes());
            if write_user_bytes(address, &block) {
                0
            } else {
                EFAULT
            }
        }
        Err(error) => error,
    }
}

/// `kill`: end the process `pid` with `signal`.
///
/// `kill`. A process signals itself and, under a policy, only its children; the
/// first process, the one the kernel started, is neither ended nor stopped.
fn sys_kill(pid: u64, signal: u64) -> i64 {
    if signal > 64 {
        return EINVAL;
    }
    // `pid_t` is 32 bits wide, whatever the upper half of the register holds.
    let sent = match pid as u32 as i32 {
        0 => super::process::kill_many(super::process::group_id(0), signal),
        -1 => super::process::kill_many(None, signal),
        pid @ 1.. => super::process::kill(pid as usize, signal),
        group => super::process::kill_many(Some(group.unsigned_abs() as usize), signal),
    };
    match sent {
        Ok(()) => 0,
        // Only a policy forbids a signal.
        Err(error @ super::process::SignalError::NotAllowed) => policy::refuse(
            signal_error(error),
            format_args!("kill pid={} signal={signal}", pid as u32 as i32),
        ),
        Err(error) => signal_error(error),
    }
}

/// `setpgid`.
fn sys_setpgid(pid: u64, group: u64) -> i64 {
    use super::process::GroupError;
    let Ok(group) = usize::try_from(group as u32 as i32) else {
        return EINVAL;
    };
    let Ok(pid) = usize::try_from(pid as u32 as i32) else {
        return ESRCH;
    };
    match super::process::set_group(pid, group) {
        Ok(()) => 0,
        Err(GroupError::NoProcess) => ESRCH,
        Err(GroupError::Executed) => EACCES,
        Err(GroupError::NotAllowed) => EPERM,
    }
}

/// `getpgid`, and `getpgrp` with zero.
fn sys_getpgid(pid: u64) -> i64 {
    usize::try_from(pid as u32 as i32)
        .ok()
        .and_then(super::process::group_id)
        .map_or(ESRCH, |group| group as i64)
}

/// `getsid`.
fn sys_getsid(pid: u64) -> i64 {
    usize::try_from(pid as u32 as i32)
        .ok()
        .and_then(super::process::session_id)
        .map_or(ESRCH, |session| session as i64)
}

/// The error number of a refused signal.
fn signal_error(error: super::process::SignalError) -> i64 {
    match error {
        super::process::SignalError::NoProcess => ESRCH,
        super::process::SignalError::NotAllowed => EPERM,
    }
}

/// `tgkill`: a signal for a thread of the caller's own process. The mask and the
/// pending set belong to the process, so it is sent to the process.
fn sys_tgkill(tgid: u64, tid: u64, signal: u64) -> i64 {
    if tgid as usize != super::process::current_pid() || tid == 0 {
        return ESRCH;
    }
    if crate::thread::process(tid as usize - 1) != Some(super::process::current_slot()) {
        return ESRCH;
    }
    sys_kill(tgid, signal)
}

/// `tkill`: `tgkill` without the thread group, what `raise` of musl calls.
fn sys_tkill(tid: u64, signal: u64) -> i64 {
    sys_tgkill(super::process::current_pid() as u64, tid, signal)
}

/// `clock_nanosleep`: with `TIMER_ABSTIME` the request is the time of `clock`
/// at which to wake, and without it how long to sleep, as for `nanosleep`.
fn sys_clock_nanosleep(clock: u64, flags: u64, request: u64, remaining: u64) -> i64 {
    const TIMER_ABSTIME: u64 = 1;
    if flags & TIMER_ABSTIME == 0 {
        return sys_nanosleep(request, remaining);
    }
    let deadline = match user_timeout(request) {
        Ok(Some(deadline)) => deadline,
        Ok(None) => return EFAULT,
        Err(error) => return error,
    };
    // `CLOCK_REALTIME` and its coarse twin are the wall clock, as in
    // `clock_gettime`. Nothing is left to write back: the deadline stands.
    let now = nanoseconds_on(matches!(clock, 0 | 5));
    sleep_nanoseconds(deadline.saturating_sub(now));
    if interrupted() {
        EINTR
    } else {
        0
    }
}

/// `nanosleep` and `clock_nanosleep`: wait for the requested duration.
fn sys_nanosleep(request: u64, remaining: u64) -> i64 {
    let requested = match user_timeout(request) {
        Ok(Some(nanoseconds)) => nanoseconds,
        Ok(None) => return EINVAL,
        Err(error) => return error,
    };
    if remaining != 0 && !write_user_bytes(remaining, &[0u8; TIME_SIZE]) {
        return EFAULT;
    }
    sleep_nanoseconds(requested);
    if super::signal::deliverable() && !exit_requested() {
        return EINTR;
    }
    0
}

/// Wait for `nanoseconds`, or until a signal or the end of the program.
///
/// The end is read from the clock and not counted in ticks of 10 ms, so a short
/// wait ends with the next interrupt of a millisecond after it.
pub(super) fn sleep_nanoseconds(nanoseconds: u64) {
    if nanoseconds == 0 {
        return;
    }
    let now = || {
        let (seconds, rest) = clock_now();
        seconds.saturating_mul(1_000_000_000).saturating_add(rest)
    };
    let until = now().saturating_add(nanoseconds);
    while now() < until && !interrupted() {
        // A stopped process goes no further with what it was waiting for.
        super::process::park_while_stopped();
        crate::sched::wait_turn(|| now() < until);
    }
}

/// `getrusage`: report zeros, because no time is accounted per resource.
fn sys_getrusage(address: u64) -> i64 {
    if address == 0 {
        return 0;
    }
    if write_user_bytes(address, &[0u8; 144]) {
        0
    } else {
        EFAULT
    }
}

/// The most bytes one `read`, `write`, `sendto` or `recvfrom` moves through the
/// kernel at a time: the kernel copies user memory into a buffer of its own (and
/// back), so a thread that unmaps the memory meanwhile cannot fault the kernel.
/// A call that is asked for more moves this many and says so, as Linux may.
const BOUNCE: usize = 2048;

/// Whether `[address, address + length)` is inside the user half, past the null
/// page.
fn user_span(address: u64, length: usize) -> bool {
    match address.checked_add(length as u64) {
        Some(end) => address >= PAGE_SIZE && end <= USER_SPACE_END,
        None => false,
    }
}

/// Copy user memory into `out`. `false` when a page of it is not there, which
/// the demand paging could not provide: the copy has a fault fixup, so it never
/// ends the program.
pub(super) fn copy_in(address: u64, out: &mut [u8]) -> bool {
    if out.is_empty() {
        return true;
    }
    if !user_span(address, out.len()) || hides(address, out.len()) {
        return false;
    }
    // SAFETY: `out` is a kernel buffer of its length and the user end is inside
    // the user half; a fault on it is recovered by the fixup.
    unsafe { crate::fault::copy_user(out.as_mut_ptr(), address as *const u8, out.len()) }
}

/// `true` when a page of the range is one the program may not touch: ring 0
/// could read it all the same, so it has to be asked.
fn hides(address: u64, length: usize) -> bool {
    let mut page = address & !(PAGE_SIZE - 1);
    while page < address + length as u64 {
        if paging::is_hidden(page) {
            return true;
        }
        page += PAGE_SIZE;
    }
    false
}

/// Copy `bytes` into user memory. `false` when a page of the range is not there
/// or is not writable.
pub(super) fn copy_out(address: u64, bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    if !user_span(address, bytes.len()) || hides(address, bytes.len()) {
        return false;
    }
    // SAFETY: as `copy_in`, the other way round.
    unsafe { crate::fault::copy_user(address as *mut u8, bytes.as_ptr(), bytes.len()) }
}

/// What came of reading a NUL terminated path out of user memory.
enum UserPath {
    /// The path is in the buffer, this many bytes long, without the NUL.
    Copied(usize),
    /// The path is [`PATH_COPY_LEN`] bytes or longer.
    TooLong,
    /// A byte of the path is not mapped user memory.
    Unreadable,
}

/// Copy a NUL terminated path out of user memory into `out`.
///
/// Every byte is validated against the mapped user range and read once, with a
/// volatile read, because the program may write it meanwhile. No reference to
/// user memory is made, so a bad pointer or a string that runs off the mapped
/// pages is [`UserPath::Unreadable`] instead of a fault in the kernel, and a
/// missing terminator stops at the size of the buffer.
fn copy_user_path(address: u64, out: &mut [u8; PATH_COPY_LEN]) -> UserPath {
    for (offset, slot) in out.iter_mut().enumerate() {
        let Some(position) = address.checked_add(offset as u64) else {
            return UserPath::Unreadable;
        };
        let mut one = [0u8; 1];
        if !copy_in(position, &mut one) {
            return UserPath::Unreadable;
        }
        let byte = one[0];
        if byte == 0 {
            return UserPath::Copied(offset);
        }
        *slot = byte;
    }
    UserPath::TooLong
}

/// Make the relative path in `copy` absolute, from the directory `dirfd` names.
///
/// With a policy installed a relative path is left as it is, and the policy
/// refuses it: what it checks is what the program wrote.
fn from_directory(dirfd: u64, copy: &mut [u8; PATH_COPY_LEN], length: usize) -> Result<usize, i64> {
    if length == 0 {
        return Err(ENOENT);
    }
    if copy[0] == b'/' || policy::is_installed() {
        return Ok(length);
    }
    let base = if dirfd as i32 == AT_FDCWD {
        super::cwd::get()
    } else {
        fd::directory_of(dirfd)?
    };
    // A slash before the directory and one after it, unless it is the root.
    let prefix = if base.is_empty() { 1 } else { base.len() + 2 };
    if prefix + length > PATH_COPY_LEN {
        return Err(ENAMETOOLONG);
    }
    copy.copy_within(..length, prefix);
    copy[0] = b'/';
    if !base.is_empty() {
        copy[1..=base.len()].copy_from_slice(&base);
        copy[base.len() + 1] = b'/';
    }
    Ok(prefix + length)
}

/// Bring the path at `address` into the kernel and ask the policy about it.
///
/// Returns the path to use: the bytes the policy accepted in normalized form
/// when a policy is installed, the copy as it is otherwise. A path of
/// [`PATH_COPY_LEN`] bytes or longer is refused by a policy before any of its
/// bytes is read; without one it names nothing, because the archive holds no
/// name that long.
fn checked_path<'a>(
    dirfd: u64,
    address: u64,
    access: Access,
    follow: bool,
    copy: &'a mut [u8; PATH_COPY_LEN],
    normalized: &'a mut [u8; PATH_COPY_LEN],
) -> Result<&'a [u8], i64> {
    match copy_user_path(address, copy) {
        UserPath::Unreadable => Err(EFAULT),
        UserPath::TooLong => {
            policy::check_long_path()?;
            Err(ENOENT)
        }
        UserPath::Copied(length) => {
            let mut length = from_directory(dirfd, copy, length)?;
            // Under a policy no link is followed: the path it checks is the
            // path that is used.
            if !policy::is_installed() {
                if let Some(path) = super::ramfs::follow(&copy[..length], follow)? {
                    if path.len() > PATH_COPY_LEN {
                        return Err(ENAMETOOLONG);
                    }
                    copy[..path.len()].copy_from_slice(&path);
                    length = path.len();
                }
            }
            policy::check_open(&copy[..length], access, normalized)
        }
    }
}

/// Check that `[address, address + length)` is mapped user memory.
///
/// Returns the length as a `usize`, or `None` when the range is empty, crosses
/// the end of the user half, starts at the null page or touches a page with no
/// translation. Rejecting the range here keeps a bad pointer from becoming a
/// kernel page fault.
/// Check a range of user memory and bring in the pages that are missing.
///
/// A program that reads into a buffer it has just allocated asks for pages
/// that the kernel has not mapped yet: the demand paging maps them when the
/// program touches them, and a system call that writes into the buffer has to
/// do the same. A range that cannot be brought in is refused.
pub(super) fn user_range_faulted(address: u64, length: u64) -> Option<usize> {
    if length == 0 {
        return Some(0);
    }
    let end = address.checked_add(length)?;
    if address < PAGE_SIZE || end > USER_SPACE_END {
        return None;
    }
    let mut page = address & !(PAGE_SIZE - 1);
    while page < end {
        if paging::frame_at(page).is_none() {
            // The page is missing: the demand paging maps it when the program
            // touches it, and the call is the touch.
            if vm::handle_page_fault(page, vm::PAGE_FAULT_WRITE) != vm::PageFaultOutcome::Resolved {
                return None;
            }
        }
        page += PAGE_SIZE;
    }
    usize::try_from(length).ok()
}

fn user_range(address: u64, length: u64) -> Option<usize> {
    if length == 0 {
        return Some(0);
    }
    let end = address.checked_add(length)?;
    if address < PAGE_SIZE || end > USER_SPACE_END {
        return None;
    }
    let mut page = address & !(PAGE_SIZE - 1);
    while page < end {
        paging::frame_at(page)?;
        if paging::is_hidden(page) {
            return None;
        }
        page += PAGE_SIZE;
    }
    usize::try_from(length).ok()
}

/// `true` when the leaf of every page of the range lets ring 3 write to it.
///
/// The kernel writes through the user address, and `CR0.WP` makes ring 0 obey
/// the writable bit of the page like ring 3 does, so a range that is checked
/// here is one the program itself could write. The range is not empty and was
/// checked by [`user_range`] or [`user_range_faulted`].
fn pages_are_writable(address: u64, length: usize) -> bool {
    let end = address + length as u64;
    let mut page = address & !(PAGE_SIZE - 1);
    while page < end {
        if !paging::permits(page, true)
            && !(paging::is_copy_on_write(page)
                && vm::handle_page_fault(page, vm::PAGE_FAULT_WRITE)
                    == vm::PageFaultOutcome::Resolved)
        {
            return false;
        }
        page += PAGE_SIZE;
    }
    true
}

/// Check a range of user memory that the kernel is about to write, and bring in
/// the pages that are missing.
///
/// Like [`user_range_faulted`], and a page that is mapped but not writable (a
/// read only file mapping, or a page after `mprotect(PROT_READ)`) is refused:
/// the call answers `EFAULT` as it does for an address that is not mapped.
fn user_range_writable(address: u64, length: u64) -> Option<usize> {
    let length = user_range_faulted(address, length)?;
    if length == 0 || pages_are_writable(address, length) {
        Some(length)
    } else {
        None
    }
}

/// Read one value of type `T` from user memory.
fn read_user<T: Copy>(address: u64) -> Option<T> {
    let mut value = core::mem::MaybeUninit::<T>::zeroed();
    // SAFETY: the value is zeroed, so every byte is initialized, and `T` is a
    // plain old data type for which any bytes are a value.
    let bytes =
        unsafe { core::slice::from_raw_parts_mut(value.as_mut_ptr().cast::<u8>(), size_of::<T>()) };
    if !copy_in(address, bytes) {
        return None;
    }
    // SAFETY: the bytes were all written by the copy or are zero.
    Some(unsafe { value.assume_init() })
}

/// Read one 32-bit futex word from user memory.
pub(super) fn read_user_u32(address: u64) -> Option<u32> {
    read_user::<u32>(address)
}

/// Copy `bytes` into a user buffer, if the whole range is mapped.
pub(super) fn write_user_bytes(address: u64, bytes: &[u8]) -> bool {
    copy_out(address, bytes)
}
