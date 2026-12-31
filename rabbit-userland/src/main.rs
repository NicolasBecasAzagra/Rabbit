// SPDX-License-Identifier: GPL-2.0-only
//! Rabbit ring 3 test program, built against the standard library.
//!
//! This is a normal Rust program for the `x86_64-unknown-linux-musl` target,
//! statically linked. It shares no code with the kernel: every operation it
//! performs below `main` goes through the Linux system call interface that the
//! kernel implements in `rabbit-kernel/src/user/syscall.rs`. Printing with
//! `println!` therefore reaches the serial console through `write`, and the
//! explicit `exit` leaves the program through `exit_group`.
//!
//! After the greeting the program checks the memory calls that cut a 2 MiB
//! page, where what they leave alone keeps its content and its protection, and
//! that the break stops at a fixed mapping. It prints `VM OK`, or `VM FAIL` and
//! exits 1. In a boot with an initramfs it also checks that a file mapping at an
//! offset shows the file from there, and prints `VM FILE OK`; without one it
//! prints `VM FILE SKIP no-initramfs`. With a file of at least 6 MiB at
//! `/large` it checks that a mapping of it with large pages keeps its content
//! when pages of it are cut out and when it is mapped again, and prints
//! `VM LARGE OK`; without one it prints `VM LARGE SKIP no-file`. In a boot with
//! an initramfs it also checks that `read` into a read only file mapping fails
//! with `EFAULT` and leaves the file as it was, and prints `VM READONLY OK`; a
//! check that fails prints `VM READONLY FAIL` and the reason and exits 1, and a
//! boot without an initramfs prints `VM READONLY SKIP no-initramfs`.
//!
//! Then it checks the private system call that installs
//! a capability policy: garbage is refused, a valid policy is accepted once,
//! and a second install is refused. The garbage goes first because the answer
//! for it could not be told apart from the answer of a policy that is already
//! installed.
//!
//! Then it asks for what the policy it installed forbids and for what it lists,
//! and prints `POLICY ENFORCE OK` only if the kernel refused the first with
//! `EACCES` and did not refuse the second. A guest with no network card cannot
//! run the checks that need a socket, so it prints `POLICY ENFORCE SKIP no-nic`
//! instead, and a check that fails prints `POLICY ENFORCE FAIL` and exits 1.
//! The policy lists a bind to an ephemeral port only, so a `bind` of a datagram
//! socket to a fixed port is refused with `EACCES` and a `bind` to port zero is
//! not.
//! It also makes more denied calls than the log has lines for, which the kernel
//! has to count and report as `POLICY deny total=` when the program exits.
//! `POLICY ACCESS OK` says that the access mode of an open, the changes through
//! a descriptor and the calls refused under any policy answered as they should.
//!
//! Last it starts threads and prints the processors they ran on, as
//! `SMP USER cpus={..}`, and runs the tests of [`smp`]: how work spreads over
//! the processors, the futex under contention and the memory calls while other
//! threads hold translations of the same pages. The threads are made with
//! `clone` directly: not all the flags the standard library passes for a thread
//! are implemented.

mod smp;

use std::io::Read;
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

use rabbit_policy::{Capabilities, Capability, Endpoint, Policy, Protocol, MAX_ENCODED_LEN};

/// The private system call of Rabbit that installs the policy.
const SYS_RABBIT_POLICY: i64 = 500;
const SYS_RABBIT_DEVICE: i64 = 501;
const SYS_READ: i64 = 0;
const SYS_OPENAT: i64 = 257;
const SYS_SYNC: i64 = 162;
const SYS_GETRANDOM: i64 = 318;
const SYS_SOCKET: i64 = 41;
const SYS_CONNECT: i64 = 42;
const SYS_SENDTO: i64 = 44;
const SYS_BIND: i64 = 49;
const SYS_NEWFSTATAT: i64 = 262;
const SYS_CLONE: i64 = 56;
const SYS_EXIT: i64 = 60;
const SYS_WAIT4: i64 = 61;
const SYS_EXECVE: i64 = 59;
const SYS_KILL: i64 = 62;
const SYS_RT_SIGACTION: i64 = 13;
const SYS_RT_SIGPROCMASK: i64 = 14;
const SYS_NANOSLEEP_SIGNALS: i64 = 35;
const SYS_GETPID: i64 = 39;
const SYS_GETPPID: i64 = 110;
const SYS_SCHED_YIELD: i64 = 24;
const SYS_NANOSLEEP: i64 = 35;
const SYS_FUTEX: i64 = 202;
const SYS_GETCPU: i64 = 309;
const FUTEX_WAIT: usize = 0;
const FUTEX_WAKE: usize = 1;
/// `CLONE_VM`, `CLONE_FS`, `CLONE_FILES`, `CLONE_SIGHAND`, `CLONE_THREAD`,
/// `CLONE_SYSVSEM` and `CLONE_CHILD_CLEARTID`.
const THREAD_FLAGS: u64 = 0x0025_0f00;
const CLONE_PARENT_SETTID: u64 = 0x0010_0000;
const THREAD_STACK: usize = 16 * PAGE;
/// `EPERM`, negated as the kernel returns it.
const EPERM: i64 = -1;
const ENOENT: i64 = -2;
/// `EFAULT`, negated as the kernel returns it.
const EFAULT: i64 = -14;
/// `EACCES`, negated as the kernel returns it.
const EACCES: i64 = -13;
/// `EROFS`, negated as the kernel returns it.
const EROFS: i64 = -30;
/// `EINVAL`, negated as the kernel returns it.
const EINVAL: i64 = -22;
/// `ENOSYS`, negated as the kernel returns it.
const ENOSYS: i64 = -38;
const AT_FDCWD: usize = -100i64 as usize;
const O_RDONLY: usize = 0;
const O_WRONLY: usize = 1;
const AF_INET: usize = 2;
const SYS_MMAP: i64 = 9;
const SYS_MPROTECT: i64 = 10;
const SYS_MUNMAP: i64 = 11;
const SYS_BRK: i64 = 12;
const SYS_MADVISE: i64 = 28;
const SYS_MLOCK: i64 = 149;
const SYS_MUNLOCK: i64 = 150;
const PROT_READ: usize = 1;
const PROT_READ_WRITE: usize = 3;
const MAP_PRIVATE: usize = 0x2;
const MAP_PRIVATE_ANONYMOUS: usize = 0x22;
const MAP_FIXED: usize = 0x10;
const MADV_HUGEPAGE: usize = 14;
const PAGE: usize = 4096;
const HUGE: usize = 2 << 20;
const SOCK_STREAM: usize = 1;
const SOCK_DGRAM: usize = 2;

/// The only server the policy of the test lists.
const SERVER: [u8; 4] = [10, 0, 2, 2];
const SERVER_PORT: u16 = 9999;

/// Raw `syscall` with six arguments.
///
/// # Safety
///
/// `number` must be a system call that takes these arguments, and a pointer
/// among them must be valid for what the call does with it.
unsafe fn syscall(number: i64, arguments: [usize; 6]) -> i64 {
    let result: i64;
    // SAFETY: the caller upholds the contract above.
    unsafe {
        std::arch::asm!(
            "syscall",
            inlateout("rax") number => result,
            in("rdi") arguments[0],
            in("rsi") arguments[1],
            in("rdx") arguments[2],
            in("r10") arguments[3],
            in("r8") arguments[4],
            in("r9") arguments[5],
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack),
        );
    }
    result
}

/// A memory call: none of the ones used here reads a pointer.
fn memory(number: i64, address: usize, length: usize, third: usize) -> i64 {
    // SAFETY: the callers only pass ranges they mapped themselves.
    unsafe { syscall(number, [address, length, third, 0, 0, 0]) }
}

/// Anonymous private memory, at `address` when `flags` holds `MAP_FIXED`.
fn map(address: usize, length: usize, flags: usize) -> i64 {
    let flags = MAP_PRIVATE_ANONYMOUS | flags;
    // SAFETY: the call takes no pointer, and the fixed addresses of the callers
    // are inside mappings they own.
    unsafe {
        syscall(
            SYS_MMAP,
            [address, length, PROT_READ_WRITE, flags, usize::MAX, 0],
        )
    }
}

fn byte(address: usize) -> u8 {
    // SAFETY: the callers only read pages they have mapped.
    unsafe { std::ptr::read_volatile(address as *const u8) }
}

fn set_byte(address: usize, value: u8) {
    // SAFETY: the callers only write pages they have mapped writable.
    unsafe { std::ptr::write_volatile(address as *mut u8, value) }
}

fn mark(page: usize) -> u8 {
    (page % 251) as u8 + 1
}

/// A mapping with one 2 MiB page at the returned address, every 4 KiB of it
/// marked. The mapping starts at the first value and is `2 * HUGE` long.
fn large_page() -> Option<(usize, usize)> {
    let base = usize::try_from(map(0, 2 * HUGE, 0)).ok()?;
    if memory(SYS_MADVISE, base, 2 * HUGE, MADV_HUGEPAGE) != 0 {
        return None;
    }
    let chunk = base.next_multiple_of(HUGE);
    for page in 0..HUGE / PAGE {
        set_byte(chunk + page * PAGE, mark(page));
    }
    Some((base, chunk))
}

/// Every page of the chunk but `skipped` still holds its mark.
fn marked_except(chunk: usize, skipped: usize) -> bool {
    (0..HUGE / PAGE)
        .filter(|page| *page != skipped)
        .all(|page| byte(chunk + page * PAGE) == mark(page))
}

/// `munmap` and `MAP_FIXED` of one page of a 2 MiB page leave the rest alone.
fn cut_large_pages() -> Option<()> {
    let (base, chunk) = large_page()?;
    (memory(SYS_MLOCK, chunk + 3 * PAGE, 2 * PAGE, 0) == 0).then_some(())?;
    (memory(SYS_MUNMAP, chunk + 8 * PAGE, PAGE, 0) == 0).then_some(())?;
    marked_except(chunk, 8).then_some(())?;
    (memory(SYS_MUNLOCK, chunk + 3 * PAGE, 2 * PAGE, 0) == 0).then_some(())?;
    marked_except(chunk, 8).then_some(())?;
    (memory(SYS_MUNMAP, base, 2 * HUGE, 0) == 0).then_some(())?;

    let (base, chunk) = large_page()?;
    let hole = chunk + 8 * PAGE;
    (map(hole, PAGE, MAP_FIXED) == hole as i64).then_some(())?;
    (byte(hole) == 0 && marked_except(chunk, 8)).then_some(())?;
    (memory(SYS_MUNMAP, base, 2 * HUGE, 0) == 0).then_some(())?;

    // More blocks than the guest has memory for: frames that a cut, a pin or an
    // unmap lost would run the machine out before the last round.
    for _ in 0..300 {
        let (base, chunk) = large_page()?;
        (memory(SYS_MLOCK, chunk, HUGE, 0) == 0).then_some(())?;
        (memory(SYS_MUNMAP, chunk + PAGE, PAGE, 0) == 0).then_some(())?;
        (memory(SYS_MUNMAP, base, 2 * HUGE, 0) == 0).then_some(())?;
        (memory(SYS_MUNLOCK, chunk, HUGE, 0) == 0).then_some(())?;
    }
    Some(())
}

/// `mprotect` of one page of a 2 MiB page leaves the others writable. A kernel
/// that protects the whole of it stops the program with a page fault here.
fn protect_in_large_page() -> Option<()> {
    let (base, chunk) = large_page()?;
    let page = chunk + 8 * PAGE;
    (memory(SYS_MPROTECT, page, PAGE, PROT_READ) == 0).then_some(())?;
    set_byte(chunk + 9 * PAGE, mark(9));
    set_byte(chunk + 7 * PAGE, mark(7));
    marked_except(chunk, HUGE / PAGE).then_some(())?;
    (memory(SYS_MPROTECT, page, PAGE, PROT_READ_WRITE) == 0).then_some(())?;
    set_byte(page, mark(8));
    (memory(SYS_MUNMAP, base, 2 * HUGE, 0) == 0).then_some(())
}

/// The break does not grow over a mapping that `MAP_FIXED` put in its way.
fn break_meets_mapping() -> Option<()> {
    let start = usize::try_from(memory(SYS_BRK, 0, 0, 0)).ok()?;
    let page = (start + HUGE).next_multiple_of(PAGE);
    (map(page, PAGE, MAP_FIXED) == page as i64).then_some(())?;
    set_byte(page, 42);
    let grown = memory(SYS_BRK, page + PAGE, 0, 0);
    (grown != (page + PAGE) as i64 && byte(page) == 42).then_some(())?;
    (memory(SYS_MUNMAP, page, PAGE, 0) == 0).then_some(())
}

/// A file mapping at an offset shows the file from that offset on. It needs a
/// file, so a boot with no initramfs does not run it and gets `Some(false)`.
fn file_mapping_offset() -> Option<bool> {
    let mut file = match std::fs::File::open("/init") {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Some(false),
        Err(_) => return None,
    };
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).ok()?;
    let expected = bytes.get(PAGE..3 * PAGE)?;
    let descriptor = file.as_raw_fd() as usize;
    // SAFETY: the call takes no pointer.
    let base = unsafe {
        syscall(
            SYS_MMAP,
            [0, 2 * PAGE, PROT_READ, MAP_PRIVATE, descriptor, PAGE],
        )
    };
    let base = usize::try_from(base).ok()?;
    (0..2 * PAGE)
        .all(|index| byte(base + index) == expected[index])
        .then_some(())?;
    (memory(SYS_MUNMAP, base, 2 * PAGE, 0) == 0).then_some(())?;
    file_mapping_end(descriptor, &bytes)?;
    Some(true)
}

/// A mapping may run past the end of the file inside its last page, and reads
/// zeros there instead of what follows in the archive.
fn file_mapping_end(descriptor: usize, bytes: &[u8]) -> Option<()> {
    let filled = bytes.len() % PAGE;
    if filled == 0 {
        return Some(());
    }
    let offset = bytes.len() - filled - PAGE;
    // SAFETY: the call takes no pointer.
    let base = unsafe {
        syscall(
            SYS_MMAP,
            [0, PAGE + filled, PROT_READ, MAP_PRIVATE, descriptor, offset],
        )
    };
    let base = usize::try_from(base).ok()?;
    let held = (0..PAGE + filled).all(|index| byte(base + index) == bytes[offset + index]);
    let zeros = (PAGE + filled..2 * PAGE).all(|index| byte(base + index) == 0);
    (held && zeros).then_some(())?;
    (memory(SYS_MUNMAP, base, 2 * PAGE, 0) == 0).then_some(())
}

/// A read only mapping of `length` bytes of `descriptor` from `offset` on, with
/// large pages asked for. Rabbit puts it where `base - offset` is a multiple of
/// the large page.
fn map_large_file(descriptor: usize, length: usize, offset: usize) -> Option<usize> {
    // SAFETY: the call takes no pointer.
    let base = unsafe {
        syscall(
            SYS_MMAP,
            [0, length, PROT_READ, MAP_PRIVATE, descriptor, offset],
        )
    };
    let base = usize::try_from(base).ok()?;
    (base.wrapping_sub(offset) % HUGE == 0).then_some(())?;
    (memory(SYS_MADVISE, base, length, MADV_HUGEPAGE) == 0).then_some(base)
}

/// The mapping at `base` shows `expected`, leaving out the page at `skipped`.
fn shows(base: usize, expected: &[u8], skipped: Option<usize>) -> bool {
    expected
        .chunks(PAGE)
        .enumerate()
        .filter(|(page, _)| Some(*page) != skipped)
        .all(|(page, bytes)| {
            // SAFETY: the callers map `expected.len()` bytes at `base`, and the
            // one page they unmapped is skipped.
            let mapped = unsafe {
                std::slice::from_raw_parts((base + page * PAGE) as *const u8, bytes.len())
            };
            mapped == bytes
        })
}

/// Cutting pages out of the large pages of a file mapping leaves the rest of it,
/// and mapping the file again shows the same bytes. It needs a file at `/large`,
/// so a boot without one does not run it and gets `Some(false)`.
fn large_file_mapping() -> Option<bool> {
    let mut file = match std::fs::File::open("/large") {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Some(false),
        Err(_) => return None,
    };
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).ok()?;
    let length = bytes.len() / PAGE * PAGE;
    (length >= 3 * HUGE).then_some(())?;
    let expected = &bytes[..length];
    let descriptor = file.as_raw_fd() as usize;
    // A page in the middle of the second large page of a mapping of the file.
    let cut = HUGE / PAGE + 8;

    // Faults map the large pages, then a pin and a cut split one of them.
    let base = map_large_file(descriptor, length, 0)?;
    shows(base, expected, None).then_some(())?;
    (memory(SYS_MPROTECT, base + 3 * PAGE, PAGE, PROT_READ_WRITE) == EROFS).then_some(())?;
    (memory(SYS_MLOCK, base + HUGE, HUGE, 0) == 0).then_some(())?;
    (memory(SYS_MLOCK, base + 3 * PAGE, 2 * PAGE, 0) == 0).then_some(())?;
    (memory(SYS_MUNMAP, base + cut * PAGE, PAGE, 0) == 0).then_some(())?;
    shows(base, expected, Some(cut)).then_some(())?;
    (memory(SYS_MUNLOCK, base, length, 0) == 0).then_some(())?;
    shows(base, expected, Some(cut)).then_some(())?;
    (memory(SYS_MUNMAP, base, length, 0) == 0).then_some(())?;

    // `mlock` maps the large pages itself, and the cut splits one it pinned.
    let base = map_large_file(descriptor, length, 0)?;
    (memory(SYS_MLOCK, base, length, 0) == 0).then_some(())?;
    (memory(SYS_MUNMAP, base + cut * PAGE, PAGE, 0) == 0).then_some(())?;
    shows(base, expected, Some(cut)).then_some(())?;
    (memory(SYS_MUNMAP, base, length, 0) == 0).then_some(())?;
    (memory(SYS_MUNLOCK, base, length, 0) == 0).then_some(())?;

    // A mapping at an offset, beside a second one of the same bytes.
    let shifted = map_large_file(descriptor, length - PAGE, PAGE)?;
    let whole = map_large_file(descriptor, length, 0)?;
    shows(shifted, &expected[PAGE..], None).then_some(())?;
    (memory(SYS_MLOCK, shifted, length - PAGE, 0) == 0).then_some(())?;
    shows(whole, expected, None).then_some(())?;
    (memory(SYS_MLOCK, whole, length, 0) == 0).then_some(())?;
    (memory(SYS_MUNMAP, shifted + cut * PAGE, PAGE, 0) == 0).then_some(())?;
    (memory(SYS_MUNLOCK, shifted, length - PAGE, 0) == 0).then_some(())?;
    (memory(SYS_MUNMAP, shifted, length - PAGE, 0) == 0).then_some(())?;
    shows(whole, expected, None).then_some(())?;
    (memory(SYS_MUNMAP, whole, length, 0) == 0).then_some(())?;
    (memory(SYS_MUNLOCK, whole, length, 0) == 0).then_some(())?;

    // Memory taken after the cuts must not be memory of the file.
    let filler = usize::try_from(map(0, 32 * HUGE, 0)).ok()?;
    for page in 0..32 * HUGE / PAGE {
        set_byte(filler + page * PAGE, mark(page));
    }
    let base = map_large_file(descriptor, length, 0)?;
    shows(base, expected, None).then_some(())?;
    (memory(SYS_MUNMAP, base, length, 0) == 0).then_some(())?;
    (memory(SYS_MUNMAP, filler, 32 * HUGE, 0) == 0).then_some(())?;

    // The bytes `read` copies out of the archive are still the same.
    let mut again = Vec::new();
    std::fs::File::open("/large")
        .ok()?
        .read_to_end(&mut again)
        .ok()?;
    (again == bytes).then_some(true)
}

/// `read` into a page of a read only file mapping fails with `EFAULT` and does
/// not write to the page, so the file keeps its bytes. It needs a file, so a boot
/// with no initramfs does not run it and gets `Ok(false)`.
fn readonly_mapping() -> Result<bool, &'static str> {
    let mut file = match std::fs::File::open("/init") {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(_) => return Err("open"),
    };
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).map_err(|_| "read")?;
    let expected = bytes.get(..PAGE).ok_or("short")?;
    (expected.iter().any(|byte| *byte != 0))
        .then_some(())
        .ok_or("zeros")?;
    let descriptor = file.as_raw_fd() as usize;
    // SAFETY: the call takes no pointer.
    let base = unsafe { syscall(SYS_MMAP, [0, PAGE, PROT_READ, MAP_PRIVATE, descriptor, 0]) };
    let base = usize::try_from(base).map_err(|_| "map")?;
    // Read once, so that the page is present and `read` does not fault it in.
    (0..PAGE)
        .all(|index| byte(base + index) == expected[index])
        .then_some(())
        .ok_or("shows")?;

    // A second descriptor, at the start of the same file.
    let source = std::fs::File::open("/init").map_err(|_| "reopen")?;
    // SAFETY: the call writes at most `PAGE` bytes at `base`, which is mapped
    // for that long; the kernel must refuse to write to it, as it is read only.
    let result = unsafe { syscall(SYS_READ, [source.as_raw_fd() as usize, base, PAGE, 0, 0, 0]) };
    let shown = (0..PAGE).all(|index| byte(base + index) == expected[index]);
    (memory(SYS_MUNMAP, base, PAGE, 0) == 0)
        .then_some(())
        .ok_or("unmap")?;
    (result == EFAULT).then_some(()).ok_or("read-not-efault")?;
    shown.then_some(()).ok_or("mapping-changed")?;

    let mut again = Vec::new();
    std::fs::File::open("/init")
        .and_then(|mut file| file.read_to_end(&mut again))
        .map_err(|_| "reread")?;
    (again == bytes).then_some(true).ok_or("file-changed")
}

/// The file system of the disk, when the machine has one: `/disk/known.bin`
/// is read in full and in pieces, hashed with FNV-1a, and the mount is checked
/// to refuse writes. `Ok(None)` means there is no disk, which is not a failure.
fn disk_roundtrip() -> Result<Option<(usize, u64, f64)>, &'static str> {
    use std::io::{Seek, SeekFrom};

    let started = std::time::Instant::now();
    let mut file = match std::fs::File::open("/disk/known.bin") {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err("open"),
    };
    // The size first, so the buffer is allocated once instead of growing while
    // the file is read.
    let size = file.seek(SeekFrom::End(0)).map_err(|_| "size")?;
    file.seek(SeekFrom::Start(0)).map_err(|_| "rewind")?;
    let mut whole = vec![0u8; size as usize];
    file.read_exact(&mut whole).map_err(|_| "read")?;
    let read_ms = started.elapsed().as_secs_f64() * 1000.0;
    let hash = whole.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    // A piece from the middle through `lseek` must equal the same bytes of
    // the whole file.
    let mut file = std::fs::File::open("/disk/known.bin").map_err(|_| "open")?;
    let at = whole.len() / 3;
    file.seek(SeekFrom::Start(at as u64)).map_err(|_| "seek")?;
    let mut piece = [0u8; 100];
    let want = piece.len().min(whole.len() - at);
    file.read_exact(&mut piece[..want]).map_err(|_| "piece")?;
    (piece[..want] == whole[at..at + want])
        .then_some(())
        .ok_or("piece content")?;
    // Writing is refused (EROFS is 30) and a name that is not there is missing.
    match std::fs::OpenOptions::new()
        .write(true)
        .open("/disk/known.bin")
    {
        Err(error) if error.raw_os_error() == Some(30) => {}
        _ => return Err("write allowed"),
    }
    match std::fs::File::open("/disk/no-such-file") {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        _ => return Err("missing file found"),
    }
    Ok(Some((whole.len(), hash, read_ms)))
}

/// A file written, read back, appended to and found in a listing of its
/// directory, on the writable store of the kernel (issue 15).
fn ramfs_roundtrip() -> Result<(), &'static str> {
    use std::io::Write;

    std::fs::write("/ramfs.txt", b"hello ramfs").map_err(|_| "write")?;
    let back = std::fs::read("/ramfs.txt").map_err(|_| "read")?;
    (back == b"hello ramfs").then_some(()).ok_or("content")?;
    // The size through `lseek`: the standard library asks `statx` first, which
    // the kernel does not have.
    let size = std::fs::File::open("/ramfs.txt")
        .and_then(|mut file| std::io::Seek::seek(&mut file, std::io::SeekFrom::End(0)))
        .map_err(|_| "size")?;
    (size == 11).then_some(()).ok_or("size")?;
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open("/ramfs.txt")
        .map_err(|_| "append")?;
    file.write_all(b" more").map_err(|_| "append-write")?;
    drop(file);
    let again = std::fs::read("/ramfs.txt").map_err(|_| "reread")?;
    (again == b"hello ramfs more")
        .then_some(())
        .ok_or("appended")?;
    let names: Vec<String> = std::fs::read_dir("/")
        .map_err(|_| "dir")?
        .filter_map(Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    names
        .iter()
        .any(|name| name == "ramfs.txt")
        .then_some(())
        .ok_or("listing")?;
    // A file in a directory that does not exist is refused, as on Linux.
    std::fs::write("/no-such-directory/x", b"x")
        .is_err()
        .then_some(())
        .ok_or("missing-directory")
}

/// What a TLS client needs from the kernel (issue 19): random bytes that are not
/// the same twice and not zero, in a short and in a long request, and a wall
/// clock that says a date of this decade.
fn entropy_and_time() -> Result<&'static str, &'static str> {
    if !std::arch::is_x86_feature_detected!("rdrand")
        && !std::arch::is_x86_feature_detected!("rdseed")
    {
        return no_entropy();
    }
    let mut first = [0u8; 64];
    let mut second = [0u8; 64];
    // SAFETY: the call writes at most 64 bytes into each array, which are valid.
    let (a, b) = unsafe {
        (
            syscall(SYS_GETRANDOM, [first.as_mut_ptr() as usize, 64, 0, 0, 0, 0]),
            syscall(
                SYS_GETRANDOM,
                [second.as_mut_ptr() as usize, 64, 0, 0, 0, 0],
            ),
        )
    };
    (a == 64 && b == 64)
        .then_some(())
        .ok_or("getrandom-count")?;
    (first != second).then_some(()).ok_or("getrandom-repeats")?;
    (first.iter().any(|&byte| byte != 0))
        .then_some(())
        .ok_or("getrandom-zero")?;
    let mut long = vec![0u8; 5000];
    // SAFETY: the call writes at most 5000 bytes into `long`, which has them.
    let count = unsafe {
        syscall(
            SYS_GETRANDOM,
            [long.as_mut_ptr() as usize, 5000, 0, 0, 0, 0],
        )
    };
    (count == 5000).then_some(()).ok_or("getrandom-long")?;
    (long[..64] != long[64..128])
        .then_some(())
        .ok_or("getrandom-blocks")?;
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|_| "clock-before-1970")?
        .as_secs();
    Ok(if seconds > 1_700_000_000 {
        "wall-clock"
    } else {
        "no-wall-clock"
    })
}

/// With no `RDSEED` or `RDRAND`, `getrandom` hands out nothing unless the
/// caller says that weak numbers will do (`GRND_INSECURE`).
fn no_entropy() -> Result<&'static str, &'static str> {
    const GRND_NONBLOCK: usize = 1;
    const GRND_INSECURE: usize = 4;
    let mut bytes = [0u8; 64];
    let mut get = |flags: usize| {
        // SAFETY: the call writes at most 64 bytes into `bytes`.
        unsafe {
            syscall(
                SYS_GETRANDOM,
                [bytes.as_mut_ptr() as usize, 64, flags, 0, 0, 0],
            )
        }
    };
    (get(0) == -5).then_some(()).ok_or("getrandom-blocking")?;
    (get(GRND_NONBLOCK) == -11)
        .then_some(())
        .ok_or("getrandom-nonblock")?;
    (get(GRND_INSECURE) == 64)
        .then_some(())
        .ok_or("getrandom-insecure")?;
    // `/dev/random` is the same promise as `getrandom`, `/dev/urandom` is not.
    (open("/dev/random", O_RDONLY) == -5)
        .then_some(())
        .ok_or("dev-random")?;
    (open("/dev/urandom", O_RDONLY) >= 0)
        .then_some(())
        .ok_or("dev-urandom")?;
    Ok("no-entropy-refused")
}

/// Install the policy encoded in `bytes`.
fn install(bytes: &[u8]) -> i64 {
    // SAFETY: the call reads `bytes.len()` bytes from a slice that is valid.
    unsafe {
        syscall(
            SYS_RABBIT_POLICY,
            [bytes.as_ptr() as usize, bytes.len(), 0, 0, 0, 0],
        )
    }
}

/// `openat` of `path` against the working directory.
fn open(path: &str, flags: usize) -> i64 {
    let mut text = path.as_bytes().to_vec();
    text.push(0);
    // SAFETY: the call reads the NUL terminated path of `text`, which is valid.
    unsafe {
        syscall(
            SYS_OPENAT,
            [AT_FDCWD, text.as_ptr() as usize, flags, 0, 0, 0],
        )
    }
}

/// What a static glibc program asks for that musl does not: `AT_FDCWD` with the
/// upper half of the register zero, and `sync`.
fn glibc_calls() -> bool {
    let path = b"/no-such-file\0";
    let dirfd = AT_FDCWD & 0xffff_ffff;
    // SAFETY: the call reads the NUL terminated path, which is valid.
    let opened = unsafe { syscall(SYS_OPENAT, [dirfd, path.as_ptr() as usize, 0, 0, 0, 0]) };
    // SAFETY: the call takes no pointer.
    let synced = unsafe { syscall(SYS_SYNC, [0; 6]) };
    opened == ENOENT && synced == 0
}

/// `newfstatat` of `path` against the working directory.
fn stat(path: &str) -> i64 {
    let mut text = path.as_bytes().to_vec();
    text.push(0);
    let mut block = [0u8; 144];
    // SAFETY: the call reads the NUL terminated path of `text` and writes at
    // most the 144 bytes of a `struct stat` into `block`, which are valid.
    unsafe {
        syscall(
            SYS_NEWFSTATAT,
            [
                AT_FDCWD,
                text.as_ptr() as usize,
                block.as_mut_ptr() as usize,
                0,
                0,
                0,
            ],
        )
    }
}

fn socket(kind: usize) -> i64 {
    // SAFETY: the call takes no pointer.
    unsafe { syscall(SYS_SOCKET, [AF_INET, kind, 0, 0, 0, 0]) }
}

/// A `sockaddr_in` for `ip` and `port`.
fn sockaddr(ip: [u8; 4], port: u16) -> [u8; 16] {
    let mut address = [0; 16];
    address[..2].copy_from_slice(&(AF_INET as u16).to_ne_bytes());
    address[2..4].copy_from_slice(&port.to_be_bytes());
    address[4..8].copy_from_slice(&ip);
    address
}

fn connect(descriptor: i64, ip: [u8; 4], port: u16) -> i64 {
    let address = sockaddr(ip, port);
    // SAFETY: the call reads the sixteen bytes of `address`, which is valid.
    unsafe {
        syscall(
            SYS_CONNECT,
            [
                descriptor as usize,
                address.as_ptr() as usize,
                address.len(),
                0,
                0,
                0,
            ],
        )
    }
}

fn bind(descriptor: i64, port: u16) -> i64 {
    let address = sockaddr([0; 4], port);
    // SAFETY: the call reads the sixteen bytes of `address`, which are valid.
    unsafe {
        syscall(
            SYS_BIND,
            [
                descriptor as usize,
                address.as_ptr() as usize,
                address.len(),
                0,
                0,
                0,
            ],
        )
    }
}

fn send_to(descriptor: i64, ip: [u8; 4], port: u16) -> i64 {
    let address = sockaddr(ip, port);
    let text = b"x";
    // SAFETY: the call reads one byte of `text` and the sixteen bytes of
    // `address`, which are valid.
    unsafe {
        syscall(
            SYS_SENDTO,
            [
                descriptor as usize,
                text.as_ptr() as usize,
                text.len(),
                0,
                address.as_ptr() as usize,
                address.len(),
            ],
        )
    }
}

/// Answers of a connect that the policy let through and that the network
/// refused for its own reasons: no route to the network or to the host. Any
/// other answer than success or these means the call was not what the policy
/// allowed.
const ROUTE_ERRORS: [i64; 2] = [-101, -113];

/// The corners of the policy that are not a path or an address of the manifest:
/// the access mode of an open, a change through a descriptor, and the calls that
/// are refused to any program under a policy.
mod access {
    use super::*;

    const SYS_WAIT4: i64 = 61;
    const SYS_RENAME: i64 = 82;
    const SYS_FCHMOD: i64 = 91;
    const SYS_FCHOWN: i64 = 93;
    const SYS_SETPRIORITY: i64 = 141;
    const SYS_REBOOT: i64 = 169;
    const SYS_UTIMENSAT: i64 = 280;
    const O_RDWR: usize = 2;
    const O_CREAT: usize = 0o100;
    const AF_UNIX: usize = 1;
    const SIGCHLD: usize = 17;

    /// Before the install: a file under the read root to open later, the
    /// directory of the write root and a local socket to use afterwards.
    pub(super) fn prepare() -> (i64, bool) {
        let _ = std::fs::create_dir("/data");
        let _ = std::fs::create_dir("/drop");
        let _ = std::fs::create_dir("/data/rw");
        let prepared = std::fs::write("/data/kept", b"kept").is_ok()
            && std::fs::write("/drop/.here", b"").is_ok();
        // SAFETY: the call takes no pointer.
        let local = unsafe { syscall(SYS_SOCKET, [AF_UNIX, SOCK_STREAM, 0, 0, 0, 0]) };
        (local, prepared)
    }

    /// `number` with arguments that hold no pointer.
    fn call(number: i64, arguments: [usize; 4]) -> i64 {
        let [a, b, c, d] = arguments;
        // SAFETY: the callers pass numbers and null pointers only.
        unsafe { syscall(number, [a, b, c, d, 0, 0]) }
    }

    /// What a child gets for `kill` of its parent.
    fn kill_of_the_parent() -> i64 {
        let child = call(SYS_CLONE, [SIGCHLD, 0, 0, 0]);
        if child == 0 {
            let answer = call(SYS_KILL, [1, 0, 0, 0]);
            call(SYS_EXIT, [(answer == EPERM) as usize, 0, 0, 0]);
        }
        let mut status = 0u32;
        // SAFETY: the call writes four bytes into `status`.
        let waited = unsafe {
            syscall(
                SYS_WAIT4,
                [child as usize, &mut status as *mut u32 as usize, 0, 0, 0, 0],
            )
        };
        if child > 0 && waited == child && status >> 8 == 1 {
            EPERM
        } else {
            0
        }
    }

    /// `connect` of a local socket to a name.
    fn connect_local(descriptor: i64) -> i64 {
        let mut address = [0u8; 8];
        address[..2].copy_from_slice(&(AF_UNIX as u16).to_ne_bytes());
        address[2..7].copy_from_slice(b"/drop");
        // SAFETY: the call reads the eight bytes of `address`.
        unsafe {
            syscall(
                SYS_CONNECT,
                [descriptor as usize, address.as_ptr() as usize, 8, 0, 0, 0],
            )
        }
    }

    /// `rename` of one name to another.
    fn rename(from: &std::ffi::CStr, to: &std::ffi::CStr) -> i64 {
        // SAFETY: the call reads the two NUL terminated names, which are valid.
        unsafe {
            syscall(
                SYS_RENAME,
                [from.as_ptr() as usize, to.as_ptr() as usize, 0, 0, 0, 0],
            )
        }
    }

    pub(super) fn check(local: i64, prepared: bool) {
        let created = open("/drop/file", O_WRONLY | O_CREAT);
        let written = call(SYS_FCHMOD, [created as usize, 0o600, 0, 0]);
        let both = open("/drop/file", O_RDWR);
        // The access mode 3 gives a descriptor what `O_RDWR` gives.
        let third = open("/drop/file", 3);
        // What may only be written does not move to where it can be read; it
        // moves within the write root, and what can be read moves either way.
        let exposed = rename(c"/drop/file", c"/data/rw/file");
        let within = rename(c"/drop/file", c"/drop/moved");
        let _ = open("/data/rw/new", O_WRONLY | O_CREAT);
        let readable = rename(c"/data/rw/new", c"/data/rw/renamed");
        let only_read = open("/data/kept", O_RDONLY);
        let kept = only_read as usize;
        let chmod = call(SYS_FCHMOD, [kept, 0o777, 0, 0]);
        let chown = call(SYS_FCHOWN, [kept, 1, 1, 0]);
        let times = call(SYS_UTIMENSAT, [kept, 0, 0, 0]);
        let unix = call(SYS_SOCKET, [AF_UNIX, SOCK_STREAM, 0, 0]);
        let dial = connect_local(local);
        let nicer = call(SYS_SETPRIORITY, [0, 0, -5isize as usize, 0]);
        let reboot = call(SYS_REBOOT, [0, 0, 0, 0]);
        let kill = kill_of_the_parent();
        let results = [
            ("prepared", prepared as i64, prepared),
            ("wronly", created.min(0), created >= 0),
            ("fchmod_written", written, written == 0),
            ("rdwr", both, both == EACCES),
            ("mode3", third, third == EACCES),
            ("rename_exposing", exposed, exposed == EACCES),
            ("rename_within", within, within == 0),
            ("rename_readable", readable, readable == 0),
            ("rdonly", only_read.min(0), only_read >= 0),
            ("fchmod", chmod, chmod == EACCES),
            ("fchown", chown, chown == EACCES),
            ("futimens", times, times == EACCES),
            ("unix", unix, unix == -97),
            ("local_connect", dial, dial == EACCES),
            ("nice", nicer, nicer == EACCES),
            ("reboot", reboot, reboot == EPERM),
            ("kill", kill, kill == EPERM),
        ];
        let values: Vec<String> = results
            .iter()
            .map(|(name, value, _)| format!("{name}={value}"))
            .collect();
        let verdict = if results.iter().all(|(_, _, held)| *held) {
            "OK"
        } else {
            "FAIL"
        };
        println!("POLICY ACCESS {verdict} {}", values.join(" "));
    }
}

/// What the kernel answers to requests outside and inside the policy.
///
/// The policy grants reads under `/data`, datagrams to one server and a bind
/// to an ephemeral port, and nothing else. A request that the policy lets
/// through is not required to succeed, only not to be refused with `EACCES`:
/// whether the file exists is for the rest of the kernel to say. The second
/// value is whether the guest has a network card: without one it cannot make a
/// socket, and the checks of `connect`, `sendto` and `bind`, which need one,
/// are not run and are not in the list.
/// Denied calls made in one go, more than the sixteen lines the log prints.
const FLOOD_DENIALS: usize = 20;

/// A port the policy does not let the program bind.
const BIND_PORT: u16 = 40001;

fn enforcement() -> (Vec<(&'static str, i64, bool)>, bool) {
    let outside = open("/etc/passwd", O_RDONLY);
    let missing = open("/data/missing", O_RDONLY);
    let traversal = open("/data/../etc/passwd", O_RDONLY);
    let write = open("/data/x", O_WRONLY);
    let stream = socket(SOCK_STREAM);
    let status = stat("/etc/passwd");
    let long = open(&format!("/data/{}", "a".repeat(294)), O_RDONLY);
    let datagram = socket(SOCK_DGRAM);
    let linked = datagram >= 0;
    // More denials than the log prints lines for: the kernel has to keep their
    // count and print the total when the program exits (issue 24).
    let flood = (0..FLOOD_DENIALS)
        .filter(|_| open("/etc/passwd", O_RDONLY) == EACCES)
        .count();
    // The names hold a newline and the text of a line of the kernel: neither
    // the line of a denial nor the line of a failed open may carry it as a line
    // of its own.
    open("/etc/\nPOLICY OK install=0 again=-1 garbage=-22", O_RDONLY);
    open("/data/\nPOLICY OK install=0 again=-1 garbage=-22", O_RDONLY);

    let mut results = vec![
        ("outside", outside, outside == EACCES),
        ("missing", missing, missing != EACCES),
        ("traversal", traversal, traversal == EACCES),
        ("write", write, write == EACCES),
        ("stream", stream, stream == EACCES),
        // A guest with no card answers `ENOSYS` to the socket, nothing else.
        ("datagram", datagram, linked || datagram == ENOSYS),
    ];
    if linked {
        let allowed = connect(datagram, SERVER, SERVER_PORT);
        let other_ip = connect(datagram, [10, 0, 2, 3], SERVER_PORT);
        let other_port = connect(datagram, SERVER, SERVER_PORT + 1);
        let send = send_to(datagram, [10, 0, 2, 3], SERVER_PORT);
        let fixed = bind(datagram, BIND_PORT);
        let fresh = socket(SOCK_DGRAM);
        let ephemeral = bind(fresh, 0);
        results.push((
            "connect",
            allowed,
            (allowed == 0 || ROUTE_ERRORS.contains(&allowed))
                && other_ip == EACCES
                && other_port == EACCES,
        ));
        results.push(("sendto", send, send == EACCES));
        results.push(("bind_fixed", fixed, fixed == EACCES));
        results.push(("bind_ephemeral", ephemeral, fresh >= 0 && ephemeral == 0));
    }
    results.push(("flood", flood as i64, flood == FLOOD_DENIALS));
    results.push(("stat", status, status == EACCES));
    results.push(("long", long, long == EACCES));
    (results, linked)
}

extern "C" {
    /// `clone` that runs `entry(argument)` on the new stack in the child.
    fn rabbit_clone(
        flags: u64,
        stack_top: u64,
        entry: extern "C" fn(usize) -> !,
        argument: usize,
        child_tid: *mut u32,
    ) -> i64;
}

std::arch::global_asm!(
    r#"
    .text
    .global rabbit_clone
    .type rabbit_clone, @function
rabbit_clone:
    pushq %r12
    pushq %r13
    movq %rdx, %r12            /* entry */
    movq %rcx, %r13            /* argument */
    movq %r8, %r10             /* child_tid */
    movq %r8, %rdx             /* parent_tid, the same word */
    xorl %r8d, %r8d            /* tls */
    movl ${clone}, %eax
    syscall
    testq %rax, %rax
    jne 1f
    movq %r13, %rdi
    andq $-16, %rsp
    callq *%r12
    ud2
1:
    popq %r13
    popq %r12
    ret
"#,
    clone = const SYS_CLONE,
    options(att_syntax)
);

/// Start a thread. The word returned turns zero when the thread has exited.
///
/// The thread shares the thread local storage of its parent, so `entry` must
/// not print or allocate.
fn spawn(entry: extern "C" fn(usize) -> !, argument: usize) -> Option<&'static AtomicU32> {
    let stack = usize::try_from(map(0, THREAD_STACK, 0)).ok()?;
    let done: &'static AtomicU32 = Box::leak(Box::new(AtomicU32::new(1)));
    let top = (stack + THREAD_STACK) as u64;
    // SAFETY: the stack is a fresh mapping that nothing else uses, and the word
    // lives as long as the program.
    let child = unsafe { rabbit_clone(THREAD_FLAGS, top, entry, argument, done.as_ptr()) };
    (child > 0).then_some(done)
}

fn exit_thread() -> ! {
    loop {
        // SAFETY: the call takes no pointer and ends the thread.
        unsafe { syscall(SYS_EXIT, [0; 6]) };
    }
}

/// Sleep while `word` holds `expected`.
fn futex_wait(word: &AtomicU32, expected: u32) {
    let address = word.as_ptr() as usize;
    // SAFETY: the call reads the word, which is valid for the whole program.
    unsafe { syscall(SYS_FUTEX, [address, FUTEX_WAIT, expected as usize, 0, 0, 0]) };
}

/// Wait for a thread that [`spawn`] started.
fn join(done: &AtomicU32) {
    while done.load(Ordering::Acquire) != 0 {
        futex_wait(done, 1);
    }
}

/// A child process: it checks who it is and who its parent is, and exits with
/// 7 if both are right, 9 if not.
extern "C" fn child_process(parent: usize) -> ! {
    // SAFETY: the calls take no pointer.
    let (pid, ppid) = unsafe { (syscall(SYS_GETPID, [0; 6]), syscall(SYS_GETPPID, [0; 6])) };
    let code = if ppid == parent as i64 && pid != ppid {
        7
    } else {
        9
    };
    loop {
        // SAFETY: the call takes no pointer and ends the thread, and with it
        // the process.
        unsafe { syscall(SYS_EXIT, [code, 0, 0, 0, 0, 0]) };
    }
}

/// A child that only exits with 3, for a parent that waits without `vfork`.
extern "C" fn child_three(_: usize) -> ! {
    loop {
        // SAFETY: as above.
        unsafe { syscall(SYS_EXIT, [3, 0, 0, 0, 0, 0]) };
    }
}

/// The child of the `execve` test: replace itself with the program of the
/// archive, told to report its arguments.
extern "C" fn child_exec(which: usize) -> ! {
    // The program the policy lists, or one next to it that it does not.
    let path: &[u8] = if which == 0 {
        b"/data/child\0"
    } else {
        b"/data/other\0"
    };
    let first = b"x\0";
    let second = b"--exec-child\0";
    let third = b"one\0";
    let argv = [
        first.as_ptr() as usize,
        second.as_ptr() as usize,
        third.as_ptr() as usize,
        0,
    ];
    // SAFETY: the strings and the vector live for the call, which does not
    // return unless it fails.
    let refused = unsafe {
        syscall(
            SYS_EXECVE,
            [path.as_ptr() as usize, argv.as_ptr() as usize, 0, 0, 0, 0],
        )
    };
    // The error number is the status, so the parent sees why it failed.
    let code = refused.unsigned_abs() as usize & 0xff;
    loop {
        // SAFETY: the call takes no pointer.
        unsafe { syscall(SYS_EXIT, [code, 0, 0, 0, 0, 0]) };
    }
}

std::arch::global_asm!(
    r#"
    .text
    .global rabbit_restore
    .type rabbit_restore, @function
rabbit_restore:
    movl $15, %eax            /* rt_sigreturn */
    syscall

/* u64 rabbit_kill_with_xmm(pid, signal, value): kill(pid, signal) with `value`
 * held in xmm1 across the call, and return what xmm1 holds after it. */
    .global rabbit_kill_with_xmm
    .type rabbit_kill_with_xmm, @function
rabbit_kill_with_xmm:
    movq %rdx, %xmm1
    movl $62, %eax
    syscall
    movq %xmm1, %rax
    ret
"#,
    options(att_syntax)
);

extern "C" {
    fn rabbit_restore();
    fn rabbit_kill_with_xmm(pid: i64, signal: i64, value: u64) -> u64;
}

/// The signals the handler of the parent saw, a bit for each.
static HANDLED: AtomicU64 = AtomicU64::new(0);
/// The same for the handler of a child, which shares the memory.
static CHILD_HANDLED: AtomicU64 = AtomicU64::new(0);

extern "C" fn on_signal(signal: usize) {
    HANDLED.fetch_or(1 << signal, Ordering::SeqCst);
    // A handler is free to use the vector registers: the program that was
    // interrupted must find its own back.
    // SAFETY: the instruction only clears a register the compiler may not use.
    unsafe { std::arch::asm!("xorps xmm1, xmm1", out("xmm1") _) };
}

extern "C" fn on_child_signal(signal: usize) {
    CHILD_HANDLED.fetch_or(1 << signal, Ordering::SeqCst);
}

/// `rt_sigaction` with a handler and the restorer; the result of the call.
fn catch(signal: usize, handler: extern "C" fn(usize)) -> i64 {
    const SA_RESTORER: u64 = 0x0400_0000;
    let action = [
        handler as usize as u64,
        SA_RESTORER,
        rabbit_restore as *const () as usize as u64,
        0,
    ];
    // SAFETY: the action lives for the call, and so does nothing else.
    unsafe {
        syscall(
            SYS_RT_SIGACTION,
            [signal, action.as_ptr() as usize, 0, 8, 0, 0],
        )
    }
}

/// A child that catches `SIGUSR1`, spins in ring 3 until the handler has run,
/// and ends with 42.
extern "C" fn child_catching(_: usize) -> ! {
    if catch(10, on_child_signal) != 0 {
        loop {
            // SAFETY: the call takes no pointer.
            unsafe { syscall(SYS_EXIT, [98, 0, 0, 0, 0, 0]) };
        }
    }
    while CHILD_HANDLED.load(Ordering::SeqCst) & (1 << 10) == 0 {
        std::hint::spin_loop();
    }
    loop {
        // SAFETY: the call takes no pointer.
        unsafe { syscall(SYS_EXIT, [42, 0, 0, 0, 0, 0]) };
    }
}

std::arch::global_asm!(
    r#"
    .text
/* i64 rabbit_probe_call(pid, signal, out): kill(pid, signal) with known values
 * in the registers the program keeps, which the handler's return must give back.
 * out[0..5] = rbx, r12, r13, r14, r15 after the call, out[5] = its result. */
    .global rabbit_probe_call
    .type rabbit_probe_call, @function
rabbit_probe_call:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rdx
    movq $0x1111111111111111, %rbx
    movq $0x2222222222222222, %r12
    movq $0x3333333333333333, %r13
    movq $0x4444444444444444, %r14
    movq $0x5555555555555555, %r15
    movl $62, %eax
    syscall
    .global rabbit_probe_after
rabbit_probe_after:
    popq %rdx
    movq %rbx, 0(%rdx)
    movq %r12, 8(%rdx)
    movq %r13, 16(%rdx)
    movq %r14, 24(%rdx)
    movq %r15, 32(%rdx)
    movq %rax, 40(%rdx)
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    ret
"#,
    options(att_syntax)
);

extern "C" {
    fn rabbit_probe_call(pid: i64, signal: i64, out: *mut u64) -> i64;
    fn rabbit_probe_after();
}

/// What the handler of the frame test saw.
static FRAME_FACTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

/// The handler of the frame test: it reads the `siginfo` and the `ucontext`
/// the kernel built and keeps what the layout of Linux fixes.
extern "C" fn probe_handler(signal: usize, info: *const u8, context: *const u8) {
    let word = |base: *const u8, offset: usize| -> u64 {
        // SAFETY: the kernel gave pointers to a frame of 440 bytes.
        unsafe { (base.add(offset) as *const u64).read_unaligned() }
    };
    let half = |base: *const u8, offset: usize| -> u32 {
        // SAFETY: as above.
        unsafe { (base.add(offset) as *const u32).read_unaligned() }
    };
    let frame = context as usize - 8;
    // `mcontext` starts 40 bytes into the `ucontext`: r8..r15, rdi, rsi, rbp,
    // rbx, rdx, rax, rcx, rsp, rip, eflags.
    let saved_rsp = word(context, 40 + 8 * 15);
    let saved_rip = word(context, 40 + 8 * 16);
    let mut mask = 0u64;
    // SAFETY: the old mask lives for the call.
    unsafe {
        syscall(
            SYS_RT_SIGPROCMASK,
            [0, 0, std::ptr::addr_of_mut!(mask) as usize, 8, 0, 0],
        )
    };
    let facts = [
        u64::from(half(info, 0)),                   // signo
        u64::from(half(info, 8)),                   // code
        u64::from(half(info, 16)),                  // pid
        (info as usize - context as usize) as u64,  // info after the ucontext
        (frame % 16) as u64,                        // entry alignment
        u64::from(saved_rsp - frame as u64 >= 128), // below the red zone
        u64::from(saved_rip == rabbit_probe_after as *const () as usize as u64),
        mask,                                            // the mask in the handler
        word(context, 40 + 8 * 18 + 8 + 4 * 8 + 64 + 8), // the mask to come back to
        signal as u64,
    ];
    for (slot, value) in FRAME_FACTS.iter().zip(facts) {
        slot.store(value, Ordering::SeqCst);
    }
}

/// `rt_sigaction` with the flags given.
fn catch_with(signal: usize, handler: usize, flags: u64, mask: u64) -> i64 {
    let action = [
        handler as u64,
        flags,
        rabbit_restore as *const () as usize as u64,
        mask,
    ];
    // SAFETY: the action lives for the call.
    unsafe {
        syscall(
            SYS_RT_SIGACTION,
            [signal, action.as_ptr() as usize, 0, 8, 0, 0],
        )
    }
}

/// The facts of a handler's frame, the same lines on Linux and on Rabbit. A
/// difference is a frame that Linux would not have built.
fn signal_frame_facts() -> bool {
    const SIGUSR1: usize = 10;
    const SIGUSR2: usize = 12;
    const SA_SIGINFO: u64 = 4;
    const SA_RESTORER: u64 = 0x0400_0000;
    const SA_NODEFER: u64 = 0x4000_0000;
    const SA_RESETHAND: u64 = 0x8000_0000;
    // SAFETY: the call takes no pointer.
    let me = unsafe { syscall(SYS_GETPID, [0; 6]) };
    let handler = probe_handler as *const () as usize;

    // One: a plain handler with a signal mask of its own.
    let extra = 1u64 << (SIGUSR2 - 1);
    if catch_with(SIGUSR1, handler, SA_RESTORER | SA_SIGINFO, extra) != 0 {
        return false;
    }
    let mut out = [0u64; 6];
    // SAFETY: `out` has six words.
    unsafe { rabbit_probe_call(me, SIGUSR1 as i64, out.as_mut_ptr()) };
    let facts: Vec<u64> = FRAME_FACTS
        .iter()
        .map(|f| f.load(Ordering::SeqCst))
        .collect();
    let kept = out[..5]
        == [
            0x1111_1111_1111_1111,
            0x2222_2222_2222_2222,
            0x3333_3333_3333_3333,
            0x4444_4444_4444_4444,
            0x5555_5555_5555_5555,
        ];
    println!(
        "SIGFRAME plain signo={} code={} pid_is_self={} info_after_uc={} entry_mod16={} \
         below_red_zone={} rip_is_next={} mask_in_handler={:#x} mask_to_restore={:#x} kept={} result={}",
        facts[0],
        facts[1],
        u8::from(facts[2] == me as u64),
        facts[3],
        facts[4],
        facts[5],
        facts[6],
        facts[7],
        facts[8],
        u8::from(kept),
        out[5]
    );
    // After the handler the mask is the one before.
    let mut after = 0u64;
    // SAFETY: the old mask lives for the call.
    unsafe {
        syscall(
            SYS_RT_SIGPROCMASK,
            [0, 0, std::ptr::addr_of_mut!(after) as usize, 8, 0, 0],
        )
    };
    println!("SIGFRAME plain mask_after={after:#x}");

    // Two: SA_NODEFER lets the signal in during the handler, SA_RESETHAND puts
    // the default back.
    if catch_with(
        SIGUSR2,
        handler,
        SA_RESTORER | SA_SIGINFO | SA_NODEFER | SA_RESETHAND,
        0,
    ) != 0
    {
        return false;
    }
    // SAFETY: `out` has six words.
    unsafe { rabbit_probe_call(me, SIGUSR2 as i64, out.as_mut_ptr()) };
    let mut old = [0u64; 4];
    // SAFETY: the old action lives for the call.
    unsafe {
        syscall(
            SYS_RT_SIGACTION,
            [SIGUSR2, 0, old.as_mut_ptr() as usize, 8, 0, 0],
        )
    };
    println!(
        "SIGFRAME resethand mask_in_handler={:#x} handler_after={}",
        FRAME_FACTS[7].load(Ordering::SeqCst),
        old[0]
    );

    // Three: what no program may do, and what a mask and an action give back.
    let kill_caught = catch_with(9, handler, SA_RESTORER, 0);
    let stop_caught = catch_with(19, handler, SA_RESTORER, 0);
    let bad_number = catch_with(65, handler, SA_RESTORER, 0);
    let everything = u64::MAX;
    // SAFETY: the masks live for the call.
    let mut read_back = 0u64;
    unsafe {
        syscall(
            SYS_RT_SIGPROCMASK,
            [2, std::ptr::addr_of!(everything) as usize, 0, 8, 0, 0],
        );
        syscall(
            SYS_RT_SIGPROCMASK,
            [0, 0, std::ptr::addr_of_mut!(read_back) as usize, 8, 0, 0],
        );
        let none = 0u64;
        syscall(
            SYS_RT_SIGPROCMASK,
            [2, std::ptr::addr_of!(none) as usize, 0, 8, 0, 0],
        );
    }
    println!(
        "SIGFRAME limits kill={kill_caught} stop={stop_caught} number={bad_number} blocked_all={read_back:#x}"
    );
    true
}

/// Handlers: a signal a process sends to itself runs its handler before the
/// call returns and leaves the vector registers as they were; a blocked signal
/// waits for the mask to open; a signal sent to a child that spins in ring 3
/// reaches its handler by the timer interrupt; `SIGKILL` cannot be caught.
fn signals() -> Option<()> {
    const SIGUSR1: usize = 10;
    const SIGUSR2: usize = 12;
    if catch(SIGUSR1, on_signal) != 0 || catch(SIGUSR2, on_signal) != 0 {
        println!("SIGNAL FAIL sigaction");
        return None;
    }
    // SAFETY: the call takes no pointer.
    let me = unsafe { syscall(SYS_GETPID, [0; 6]) };
    let pattern = 0x0123_4567_89ab_cdef_u64;
    // SAFETY: the function only reads its arguments.
    let kept = unsafe { rabbit_kill_with_xmm(me, SIGUSR1 as i64, pattern) };
    if HANDLED.load(Ordering::SeqCst) & (1 << SIGUSR1) == 0 || kept != pattern {
        println!(
            "SIGNAL FAIL self handled={:#x} xmm1={kept:#x}",
            HANDLED.load(Ordering::SeqCst)
        );
        return None;
    }
    // Blocked: pending until the mask opens, then delivered at once.
    let block = 1u64 << (SIGUSR2 - 1);
    // SAFETY: the mask lives for the call.
    unsafe {
        syscall(
            SYS_RT_SIGPROCMASK,
            [0, std::ptr::addr_of!(block) as usize, 0, 8, 0, 0],
        )
    };
    // SAFETY: the call takes no pointer.
    unsafe { syscall(SYS_KILL, [me as usize, SIGUSR2, 0, 0, 0, 0]) };
    let early = HANDLED.load(Ordering::SeqCst) & (1 << SIGUSR2);
    // SAFETY: the mask lives for the call.
    unsafe {
        syscall(
            SYS_RT_SIGPROCMASK,
            [1, std::ptr::addr_of!(block) as usize, 0, 8, 0, 0],
        )
    };
    let late = HANDLED.load(Ordering::SeqCst) & (1 << SIGUSR2);
    if early != 0 || late == 0 {
        println!("SIGNAL FAIL mask early={early:#x} late={late:#x}");
        return None;
    }
    if catch(9, on_signal) != EINVAL {
        println!("SIGNAL FAIL SIGKILL was caught");
        return None;
    }
    // A child that spins is interrupted by the timer and runs its handler.
    let child = start_process(0x0000_0100 | 17, child_catching, 0)?;
    let request = [0u64, 50_000_000];
    // SAFETY: the request lives for the call.
    unsafe {
        syscall(
            SYS_NANOSLEEP_SIGNALS,
            [request.as_ptr() as usize, 0, 0, 0, 0, 0],
        )
    };
    // SAFETY: the call takes no pointer.
    let sent = unsafe { syscall(SYS_KILL, [child as usize, SIGUSR1, 0, 0, 0, 0]) };
    let (got, status) = wait_child(child);
    if sent != 0 || got != child || status != 42 << 8 {
        println!("SIGNAL FAIL child sent={sent} got={got} status={status:#x}");
        return None;
    }
    Some(())
}

/// A child that never ends by itself.
extern "C" fn child_spin(_: usize) -> ! {
    loop {
        std::hint::spin_loop();
    }
}

/// Start a process with `flags` (the exit signal included) on a fresh stack.
fn start_process(flags: u64, entry: extern "C" fn(usize) -> !, argument: usize) -> Option<i64> {
    let stack = usize::try_from(map(0, THREAD_STACK, 0)).ok()?;
    let top = (stack + THREAD_STACK) as u64;
    // SAFETY: the stack is a fresh mapping that nothing else uses.
    let child = unsafe { rabbit_clone(flags, top, entry, argument, std::ptr::null_mut()) };
    (child > 0).then_some(child)
}

/// `wait4` of one child: its pid and wait status.
fn wait_child(pid: i64) -> (i64, u32) {
    let mut status = 0u32;
    // SAFETY: `status` lives for the call.
    let got = unsafe {
        syscall(
            SYS_WAIT4,
            [
                pid as usize,
                std::ptr::addr_of_mut!(status) as usize,
                0,
                0,
                0,
                0,
            ],
        )
    };
    (got, status)
}

/// Processes: a child made with `CLONE_VM | CLONE_VFORK` has its own pid, its
/// parent is the caller and its status reaches `wait4`; a second child made
/// without `CLONE_VFORK` is waited for while it runs; with none left `wait4`
/// says `ECHILD`.
fn processes() -> Option<()> {
    const SPAWN: u64 = 0x0000_0100 | 0x0000_4000 | 17;
    // SAFETY: the call takes no pointer.
    let me = unsafe { syscall(SYS_GETPID, [0; 6]) };
    let first = start_process(SPAWN, child_process, me as usize)?;
    let (got, status) = wait_child(first);
    if first == me || got != first || status != 7 << 8 {
        println!("PROC FAIL first child={first} got={got} status={status:#x}");
        return None;
    }
    let second = start_process(0x0000_0100 | 17, child_three, 0)?;
    let (got, status) = wait_child(-1);
    if got != second || status != 3 << 8 {
        println!("PROC FAIL second child={second} got={got} status={status:#x}");
        return None;
    }
    // A child that loops in ring 3 is ended by `kill`, and `wait4` says by which
    // signal. Another process is not for it to signal.
    let looping = start_process(0x0000_0100 | 17, child_spin, 0)?;
    // SAFETY: the call takes no pointer.
    let outside = unsafe { syscall(SYS_KILL, [1, 9, 0, 0, 0, 0]) };
    let missing = unsafe { syscall(SYS_KILL, [60_000, 9, 0, 0, 0, 0]) };
    // SAFETY: the call takes no pointer.
    let sent = unsafe { syscall(SYS_KILL, [looping as usize, 9, 0, 0, 0, 0]) };
    let (got, status) = wait_child(looping);
    if sent != 0 || got != looping || status != 9 || outside != 0 || missing != -3 {
        println!(
            "PROC FAIL kill sent={sent} got={got} status={status:#x} first={outside} missing={missing}"
        );
        return None;
    }
    println!("PROC kill OK");
    // The boots without an archive have no program to start.
    if std::fs::File::open("/data/child").is_ok() {
        let third = start_process(SPAWN, child_exec, 0)?;
        let (got, status) = wait_child(third);
        if got != third || status != 5 << 8 {
            println!("PROC FAIL exec child={third} got={got} status={status:#x}");
            return None;
        }
        // A program the policy does not list is refused, whether it exists or not.
        let fourth = start_process(SPAWN, child_exec, 1)?;
        let (got, status) = wait_child(fourth);
        if got != fourth || status != 13 << 8 {
            println!("PROC FAIL unlisted child={fourth} got={got} status={status:#x}");
            return None;
        }
        println!("EXEC unlisted refused");
    } else {
        println!("EXEC SKIP no archive");
    }
    let (got, _) = wait_child(-1);
    if got != -10 {
        println!("PROC FAIL wait without children gave {got}");
        return None;
    }
    Some(())
}

/// What the thread of [`parent_settid`] found in its own word.
static CHILD_SAW: AtomicU32 = AtomicU32::new(0);

extern "C" fn read_own_tid(word: usize) -> ! {
    // SAFETY: the argument is the address of a leaked `AtomicU32`.
    let word = unsafe { &*(word as *const AtomicU32) };
    CHILD_SAW.store(word.load(Ordering::Acquire), Ordering::Release);
    exit_thread();
}

/// `CLONE_PARENT_SETTID`, which glibc asks for: the identifier of the thread is
/// in the word before the thread runs, and its exit clears it.
fn parent_settid() -> Option<()> {
    let stack = usize::try_from(map(0, THREAD_STACK, 0)).ok()?;
    let word: &'static AtomicU32 = Box::leak(Box::new(AtomicU32::new(0)));
    let top = (stack + THREAD_STACK) as u64;
    let argument = word.as_ptr() as usize;
    // SAFETY: the stack is a fresh mapping that nothing else uses, and the word
    // lives as long as the program.
    let child = unsafe {
        rabbit_clone(
            THREAD_FLAGS | CLONE_PARENT_SETTID,
            top,
            read_own_tid,
            argument,
            word.as_ptr(),
        )
    };
    let child = u32::try_from(child).ok()?;
    loop {
        let held = word.load(Ordering::Acquire);
        if held == 0 {
            break;
        }
        futex_wait(word, held);
    }
    (CHILD_SAW.load(Ordering::Acquire) == child).then_some(())
}

/// Threads of the standard library, which go through `pthread_create` of musl
/// and are joined by it.
fn std_threads() -> Option<()> {
    let workers: Vec<_> = (0..3u64)
        .map(|value| std::thread::Builder::new().spawn(move || value + 1))
        .collect::<Result<_, _>>()
        .ok()?;
    let mut sum = 0;
    for worker in workers {
        sum += worker.join().ok()?;
    }
    (sum == 6).then_some(())
}

/// Processors the threads of [`thread_processors`] ran on, one bit each.
static CPUS: AtomicU64 = AtomicU64::new(0);
/// Set when `getcpu` did not answer.
const CPU_UNKNOWN: u32 = 63;
/// Threads that reported their processor, and the word that lets them go.
static REPORTED: AtomicU32 = AtomicU32::new(0);
static RELEASE: AtomicU32 = AtomicU32::new(0);

extern "C" fn report_cpu(_argument: usize) -> ! {
    let mut cpu = CPU_UNKNOWN;
    let address = &mut cpu as *mut u32 as usize;
    // SAFETY: the call writes the four bytes of `cpu`, which is valid.
    if unsafe { syscall(SYS_GETCPU, [address, 0, 0, 0, 0, 0]) } != 0 {
        cpu = CPU_UNKNOWN;
    }
    CPUS.fetch_or(1 << cpu.min(CPU_UNKNOWN), Ordering::AcqRel);
    REPORTED.fetch_add(1, Ordering::AcqRel);
    // A thread that exited would leave its processor to the next one.
    while RELEASE.load(Ordering::Acquire) == 0 {
        futex_wait(&RELEASE, 0);
    }
    exit_thread()
}

/// The set of processors that four threads ran on at the same time.
fn thread_processors() -> Option<String> {
    let mut threads = Vec::new();
    for _ in 0..4 {
        threads.push(spawn(report_cpu, 0)?);
    }
    while REPORTED.load(Ordering::Acquire) < 4 {
        sched_yield();
    }
    release(&RELEASE);
    threads.iter().for_each(|done| join(done));
    let set = CPUS.load(Ordering::Acquire);
    (set != 0 && set & (1 << CPU_UNKNOWN) == 0).then_some(())?;
    let names: Vec<String> = (0..CPU_UNKNOWN)
        .filter(|cpu| set & (1 << cpu) != 0)
        .map(|cpu| cpu.to_string())
        .collect();
    Some(names.join(","))
}

fn sched_yield() {
    // SAFETY: the call takes no pointer.
    unsafe { syscall(SYS_SCHED_YIELD, [0; 6]) };
}

/// Set `word` and wake every thread that sleeps on it.
fn release(word: &AtomicU32) {
    word.store(1, Ordering::Release);
    let address = word.as_ptr() as usize;
    // SAFETY: the call reads no memory but the word, which is valid.
    unsafe { syscall(SYS_FUTEX, [address, FUTEX_WAKE, i32::MAX as usize, 0, 0, 0]) };
}

fn nanosleep(duration: Duration) {
    let request = [duration.as_secs(), u64::from(duration.subsec_nanos())];
    // SAFETY: the call reads the sixteen bytes of `request`, which are valid.
    unsafe { syscall(SYS_NANOSLEEP, [request.as_ptr() as usize, 0, 0, 0, 0, 0]) };
}

/// Rounds of the thread of [`yield_hands_over`].
static ROUNDS: AtomicU64 = AtomicU64::new(0);
static ROUNDS_STOP: AtomicU32 = AtomicU32::new(0);
static ROUNDS_CPU: AtomicU32 = AtomicU32::new(CPU_UNKNOWN);

extern "C" fn count_rounds(_argument: usize) -> ! {
    let mut cpu = CPU_UNKNOWN;
    let address = &mut cpu as *mut u32 as usize;
    // SAFETY: the call writes the four bytes of `cpu`, which is valid.
    unsafe { syscall(SYS_GETCPU, [address, 0, 0, 0, 0, 0]) };
    ROUNDS_CPU.store(cpu, Ordering::Release);
    while ROUNDS_STOP.load(Ordering::Acquire) == 0 {
        ROUNDS.fetch_add(1, Ordering::AcqRel);
    }
    exit_thread()
}

/// Lets the threads of [`parked`] go.
static UNPARK: AtomicU32 = AtomicU32::new(0);

/// Hold a place on a processor until [`UNPARK`] is set.
extern "C" fn parked(_argument: usize) -> ! {
    while UNPARK.load(Ordering::Acquire) == 0 {
        futex_wait(&UNPARK, 0);
    }
    exit_thread()
}

/// `sched_yield` gives the processor to a thread that is waiting for it. A call
/// that only returns leaves the other thread where it was, but for a timer tick
/// that falls inside it.
///
/// The thread that counts has to share the processor of the first one. A new
/// thread goes to the processor with the fewest, so each of the others gets a
/// thread that sleeps first.
fn yield_hands_over() -> Option<()> {
    let mut others = Vec::new();
    for _ in 1..smp::processors()? {
        others.push(spawn(parked, 0)?);
    }
    let thread = spawn(count_rounds, 0)?;
    while ROUNDS.load(Ordering::Acquire) == 0 {
        sched_yield();
    }
    // Most of the calls, not all: on a loaded host two ticks can bring the
    // processor back before the other thread has counted once. A call that only
    // returns scores next to nothing.
    let mut handed_over = 0;
    for _ in 0..20 {
        let before = ROUNDS.load(Ordering::Acquire);
        sched_yield();
        handed_over += u32::from(ROUNDS.load(Ordering::Acquire) != before);
    }
    ROUNDS_STOP.store(1, Ordering::Release);
    join(thread);
    release(&UNPARK);
    others.iter().for_each(|done| join(done));
    // Where it ran says whether the check was about one processor.
    let mut own = CPU_UNKNOWN;
    let address = &mut own as *mut u32 as usize;
    // SAFETY: the call writes the four bytes of `own`, which is valid.
    unsafe { syscall(SYS_GETCPU, [address, 0, 0, 0, 0, 0]) };
    let other = ROUNDS_CPU.load(Ordering::Acquire);
    let passed = handed_over >= 15 && other == own;
    if !passed {
        println!("SMP USER yield handed_over={handed_over} cpu={own} other={other}");
    }
    passed.then_some(())
}

/// Threads of [`exit_with_threads`] that are running.
static STARTED: AtomicU32 = AtomicU32::new(0);
/// A word nobody wakes.
static NEVER: AtomicU32 = AtomicU32::new(0);

extern "C" fn spinner(_argument: usize) -> ! {
    STARTED.fetch_add(1, Ordering::AcqRel);
    loop {
        std::hint::spin_loop();
    }
}

extern "C" fn yielder(_argument: usize) -> ! {
    STARTED.fetch_add(1, Ordering::AcqRel);
    loop {
        sched_yield();
    }
}

extern "C" fn sleeper(_argument: usize) -> ! {
    STARTED.fetch_add(1, Ordering::AcqRel);
    loop {
        nanosleep(Duration::from_secs(60));
    }
}

extern "C" fn waiter(_argument: usize) -> ! {
    STARTED.fetch_add(1, Ordering::AcqRel);
    loop {
        futex_wait(&NEVER, 0);
    }
}

extern "C" fn exiter(_argument: usize) -> ! {
    // Long enough for the parent to be inside its join.
    nanosleep(Duration::from_millis(50));
    std::process::exit(0)
}

/// A page whose word [`unmapped_waiter`] sleeps on.
static UNMAPPED: AtomicU64 = AtomicU64::new(0);

/// What the wait of [`unmapped_waiter`] answered, plus one so that zero means
/// that it has not answered.
static UNMAPPED_ANSWER: AtomicU64 = AtomicU64::new(0);

extern "C" fn unmapped_waiter(_argument: usize) -> ! {
    let address = UNMAPPED.load(Ordering::Acquire) as usize;
    // Long enough for the parent to unmap the page under the wait.
    let timeout = [0u64, 200_000_000];
    STARTED.fetch_add(1, Ordering::AcqRel);
    // SAFETY: the call reads the sixteen bytes of `timeout`, which are valid,
    // and the word, whose page the parent takes away to see what the kernel
    // does about it.
    let answer = unsafe {
        syscall(
            SYS_FUTEX,
            [address, FUTEX_WAIT, 0, timeout.as_ptr() as usize, 0, 0],
        )
    };
    UNMAPPED_ANSWER.store((answer as u64).wrapping_add(1), Ordering::Release);
    exit_thread()
}

/// Unmap a page while the kernel uses it for a call of another thread. The call
/// answers `EFAULT` and the kernel goes on.
fn unmap_under_a_call() -> ! {
    if let Ok(page) = usize::try_from(map(0, PAGE, 0)) {
        set_byte(page, 0);
        UNMAPPED.store(page as u64, Ordering::Release);
        if let Some(done) = spawn(unmapped_waiter, 0) {
            while STARTED.load(Ordering::Acquire) == 0 {
                sched_yield();
            }
            // Long enough for the thread to be inside its wait.
            nanosleep(Duration::from_millis(20));
            println!("SMP USER unmap under a call");
            memory(SYS_MUNMAP, page, PAGE, 0);
            join(done);
            let answer = UNMAPPED_ANSWER.load(Ordering::Acquire).wrapping_sub(1) as i64;
            if answer == -14 {
                println!("SMP USER unmap under a call EFAULT");
                std::process::exit(0);
            }
            println!("SMP USER unmap answered {answer}");
        }
    }
    println!("SMP USER FAIL unmap");
    std::process::exit(1)
}

/// End the program while threads of it that never return are running.
///
/// With `main` the first thread calls `exit_group`. Otherwise another thread
/// does, while the first one is in a join, or with `spin` in a loop in ring 3.
///
/// `main` starts no futex waiter: waking one hands the processor over, and the
/// other threads would then stop before the first one goes on, whether or not
/// the kernel waits for them.
fn exit_with_threads(mode: &str) -> ! {
    let entries: [extern "C" fn(usize) -> !; 4] = [spinner, yielder, sleeper, waiter];
    let count = if mode == "main" { 3 } else { 4 };
    for entry in &entries[..count] {
        if spawn(*entry, 0).is_none() {
            println!("SMP USER FAIL spawn");
            std::process::exit(1);
        }
    }
    while STARTED.load(Ordering::Acquire) < count as u32 {
        sched_yield();
    }
    // Long enough for the last ones to be inside their calls.
    nanosleep(Duration::from_millis(20));
    println!("SMP USER exit mode={mode}");
    if mode == "main" {
        std::process::exit(0);
    }
    if spawn(exiter, 0).is_none() {
        println!("SMP USER FAIL spawn");
        std::process::exit(1);
    }
    if mode == "spin" {
        loop {
            std::hint::spin_loop();
        }
    }
    // Like `pthread_join`, this waits for a word that a thread writes when it
    // returns. The exiter never returns, so only `exit_group` ends the wait.
    static RETURNED: AtomicU32 = AtomicU32::new(0);
    while RETURNED.load(Ordering::Acquire) == 0 {
        futex_wait(&RETURNED, 0);
    }
    println!("SMP USER FAIL join returned");
    std::process::exit(1);
}

/// One call of the device system call.
fn device_call(operation: usize, a: usize, b: usize, c: usize, d: usize) -> i64 {
    // SAFETY: the call takes numbers only, no pointer.
    unsafe { syscall(SYS_RABBIT_DEVICE, [operation, a, b, c, d, 0]) }
}

/// The same with a fifth argument, for the copies that carry an address and a length.
///
/// # Safety
///
/// For the copies, `c` must be an address of this program that is valid for `d` bytes.
unsafe fn device_copy(
    operation: usize,
    a: usize,
    b: usize,
    offset: usize,
    address: usize,
    length: usize,
) -> i64 {
    // SAFETY: the caller upholds the contract above.
    unsafe {
        syscall(
            SYS_RABBIT_DEVICE,
            [operation, a, b, offset, address, length],
        )
    }
}

const DEVICE_OPEN: usize = 1;
const DEVICE_BAR_SIZE: usize = 2;
const DEVICE_READ32: usize = 3;
const DEVICE_WRITE32: usize = 4;
const DEVICE_CLOSE: usize = 5;
const DEVICE_DMA_ALLOC: usize = 6;
const DEVICE_DMA_ADDR: usize = 7;
const DEVICE_DMA_WRITE: usize = 8;
const DEVICE_DMA_READ: usize = 9;
const DEVICE_DMA_FREE: usize = 10;
const DEVICE_FAULTS: usize = 11;
const DEVICE_IRQ_ENABLE: usize = 12;
const DEVICE_IRQ_COUNT: usize = 13;
const DEVICE_IRQ_WAIT: usize = 14;
const DEVICE_MAP: usize = 15;
const SYS_WRITE: i64 = 1;

const EEXIST: i64 = -17;
const ENOMEM: i64 = -12;

const ETIMEDOUT: i64 = -110;
const EBADF: i64 = -9;
const ENODEV: i64 = -19;
const EBUSY: i64 = -16;

/// What a program can do with a device through the kernel, on the `edu` device of QEMU (a toy
/// PCI device: an identification register, a liveness register and a factorial unit). It prints
/// one line per fact and ends with `DEVICE OK`.
fn device_facts(id: u16, kernel_owned: Option<u16>, bridge: Option<u16>) -> bool {
    // No policy: nothing, even for a device that exists.
    if device_call(DEVICE_OPEN, usize::from(id), 0, 0, 0) != EACCES {
        println!("DEVICE FAIL no-policy");
        return false;
    }
    println!("DEVICE no policy refused");

    let mut granted = Capabilities::EMPTY;
    granted.insert(Capability::Device);
    let mut policy = Policy::new(granted);
    if policy.add_device(id).is_err()
        || kernel_owned.is_some_and(|other| policy.add_device(other).is_err())
        || bridge.is_some_and(|other| policy.add_device(other).is_err())
    {
        return false;
    }
    let mut bytes = [0u8; MAX_ENCODED_LEN];
    let Ok(length) = policy.encode(&mut bytes) else {
        return false;
    };
    if install(&bytes[..length]) != 0 {
        println!("DEVICE FAIL install");
        return false;
    }

    // A device the policy does not list.
    if device_call(DEVICE_OPEN, usize::from(id) + 8, 0, 0, 0) != EACCES {
        println!("DEVICE FAIL unlisted");
        return false;
    }
    println!("DEVICE unlisted refused");

    // Listed by the policy and still refused: a device the kernel drives, and a bridge.
    if let Some(other) = kernel_owned {
        let answer = device_call(DEVICE_OPEN, usize::from(other), 0, 0, 0);
        if answer != EBUSY {
            println!("DEVICE FAIL kernel-owned {answer}");
            return false;
        }
        println!("DEVICE kernel's own refused");
    }
    if let Some(other) = bridge {
        let answer = device_call(DEVICE_OPEN, usize::from(other), 0, 0, 0);
        if answer != ENODEV {
            println!("DEVICE FAIL bridge {answer}");
            return false;
        }
        println!("DEVICE bridge refused");
    }

    let handle = device_call(DEVICE_OPEN, usize::from(id), 0, 0, 0);
    if handle < 0 {
        println!("DEVICE FAIL open {handle}");
        return false;
    }
    let handle = handle as usize;
    let size = device_call(DEVICE_BAR_SIZE, handle, 0, 0, 0);
    println!("DEVICE bar0 size={size}");
    if size != 1 << 20 {
        return false;
    }
    let read = |offset: usize| device_call(DEVICE_READ32, handle, 0, offset, 0);
    let write =
        |offset: usize, value: u32| device_call(DEVICE_WRITE32, handle, 0, offset, value as usize);

    // The identification register of `edu`: the low byte is 0xed, the high half the version.
    let identification = read(0);
    println!("DEVICE edu id=0x{identification:08x}");
    if identification != 0x0100_00ed {
        return false;
    }
    // The liveness register answers the complement of what was written.
    if write(4, 0x1234_5678) != 0 || read(4) != i64::from(!0x1234_5678u32) {
        println!("DEVICE FAIL liveness");
        return false;
    }
    println!("DEVICE liveness OK");
    // The factorial unit: write n, wait until the busy bit of the status register clears, read it.
    if write(8, 10) != 0 {
        return false;
    }
    let mut waited = 0;
    while read(0x20) & 1 != 0 {
        waited += 1;
        if waited > 1_000_000 {
            println!("DEVICE FAIL busy");
            return false;
        }
    }
    let factorial = read(8);
    println!("DEVICE factorial 10!={factorial}");
    if factorial != 3_628_800 {
        return false;
    }
    // Offsets and handles the kernel must refuse.
    if read(1 << 20) != EINVAL || read(2) != EINVAL {
        println!("DEVICE FAIL bounds");
        return false;
    }
    if device_call(DEVICE_READ32, handle + 1, 0, 0, 0) != EBADF
        || device_call(DEVICE_READ32, handle, 3, 0, 0) != EINVAL
    {
        println!("DEVICE FAIL handles");
        return false;
    }
    println!("DEVICE bounds refused");

    // DMA. Two buffers of the kernel, mapped for this device only; a pattern goes into the first,
    // the DMA engine of `edu` copies it into the memory of the device and out again into the
    // second, and the program compares them. Addresses go to the device through registers.
    let first = device_call(DEVICE_DMA_ALLOC, handle, 4096, 0, 0);
    let second = device_call(DEVICE_DMA_ALLOC, handle, 4096, 0, 0);
    if first < 0 || second < 0 || device_call(DEVICE_DMA_ALLOC, handle, 0, 0, 0) != EINVAL {
        println!("DEVICE FAIL dma-alloc {first} {second}");
        return false;
    }
    let (first, second) = (first as usize, second as usize);
    let at_first = device_call(DEVICE_DMA_ADDR, handle, first, 0, 0);
    let at_second = device_call(DEVICE_DMA_ADDR, handle, second, 0, 0);
    println!("DEVICE dma buffers at 0x{at_first:x} and 0x{at_second:x}");
    let pattern: Vec<u8> = (0..4096usize).map(|index| (index * 7 + 3) as u8).collect();
    // SAFETY: `pattern` is valid for 4096 bytes.
    let copied = unsafe {
        device_copy(
            DEVICE_DMA_WRITE,
            handle,
            first,
            0,
            pattern.as_ptr() as usize,
            4096,
        )
    };
    if copied != 4096 {
        println!("DEVICE FAIL dma-write {copied}");
        return false;
    }
    // The device starts a copy and the bit 0 of the command register stays set until it is done.
    let dma = |source: i64, destination: i64, count: u32, command: u32| -> bool {
        if write(0x80, source as u32) != 0
            || write(0x88, destination as u32) != 0
            || write(0x90, count) != 0
            || write(0x98, command) != 0
        {
            return false;
        }
        let mut waited = 0;
        while read(0x98) & 1 != 0 {
            waited += 1;
            if waited > 1_000_000 {
                return false;
            }
        }
        true
    };
    // The memory of the device that DMA reaches starts at 0x40000. Bit 0 starts, bit 1 turns the
    // direction from "RAM to the device" into "the device to RAM".
    if !dma(at_first, 0x40000, 4096, 1) || !dma(0x40000, at_second, 4096, 3) {
        println!("DEVICE FAIL dma-run");
        return false;
    }
    let mut back = vec![0u8; 4096];
    // SAFETY: `back` is valid for 4096 bytes.
    let copied = unsafe {
        device_copy(
            DEVICE_DMA_READ,
            handle,
            second,
            0,
            back.as_mut_ptr() as usize,
            4096,
        )
    };
    if copied != 4096 || back != pattern {
        println!("DEVICE FAIL dma-compare");
        return false;
    }
    println!("DEVICE dma roundtrip OK bytes=4096");
    let clean = device_call(DEVICE_FAULTS, handle, 0, 0, 0);
    if clean != 0 {
        println!("DEVICE FAIL faults before {clean}");
        return false;
    }
    // Memory that was never mapped for the device: a copy from address 0x1000 must be refused by
    // the IOMMU, so the unit counts a fault and the memory of the device keeps what it had.
    if !dma(0x1000, 0x40000, 64, 1) {
        println!("DEVICE FAIL dma-unmapped-run");
        return false;
    }
    // What the device memory holds now: what it had, or nothing, and in neither case the bytes of
    // the address that was never mapped.
    let mut after = [0xffu8; 64];
    if !dma(0x40000, at_second, 64, 3) {
        println!("DEVICE FAIL dma-unmapped-check-run");
        return false;
    }
    // SAFETY: `after` is valid for 64 bytes.
    let copied = unsafe {
        device_copy(
            DEVICE_DMA_READ,
            handle,
            second,
            0,
            after.as_mut_ptr() as usize,
            64,
        )
    };
    if copied != 64 || (after[..] != pattern[..64] && after.iter().any(|byte| *byte != 0)) {
        println!("DEVICE FAIL dma-unmapped-arrived");
        return false;
    }
    let refused = device_call(DEVICE_FAULTS, handle, 0, 0, 0);
    println!("DEVICE dma unmapped refused faults={refused}");
    // QEMU names a device in its event log by slot and function and leaves the bus out, so behind
    // a bridge the count does not reach the device that faulted; the data check above holds.
    if refused <= 0 && id >> 8 == 0 {
        return false;
    }
    // An interrupt. The kernel points the message interrupt of the device at a vector of its own;
    // the device raises it when the program writes to the register at 0x60, the program polls the
    // count, and acknowledges through the register at 0x64.
    let vector = device_call(DEVICE_IRQ_ENABLE, handle, 0, 0, 0);
    if vector < 0 || device_call(DEVICE_IRQ_COUNT, handle, 0, 0, 0) != 0 {
        println!("DEVICE FAIL irq-enable {vector}");
        return false;
    }
    if write(0x60, 0x2a) != 0 {
        return false;
    }
    let mut waited = 0;
    while device_call(DEVICE_IRQ_COUNT, handle, 0, 0, 0) < 1 {
        waited += 1;
        if waited > 50_000_000 {
            println!("DEVICE FAIL irq-wait");
            return false;
        }
        std::hint::spin_loop();
    }
    let status = read(0x24);
    if write(0x64, status as u32) != 0 {
        return false;
    }
    println!(
        "DEVICE interrupt OK vector=0x{vector:x} count={} status=0x{status:x}",
        device_call(DEVICE_IRQ_COUNT, handle, 0, 0, 0)
    );
    // Sleeping for an interrupt. The DMA engine of `edu` takes about 100 ms and raises an interrupt
    // when its command has bit 2 set, so the thread has to sleep that long and be woken by it.
    let seen = device_call(DEVICE_IRQ_COUNT, handle, 0, 0, 0);
    let started = std::time::Instant::now();
    if write(0x80, at_first as u32) != 0
        || write(0x88, 0x40000) != 0
        || write(0x90, 4096) != 0
        || write(0x98, 1 | 4) != 0
    {
        return false;
    }
    let count = device_call(DEVICE_IRQ_WAIT, handle, seen as usize, 5000, 0);
    let slept = started.elapsed().as_millis();
    let status = read(0x24);
    if count != seen + 1 || slept < 50 || write(0x64, status as u32) != 0 {
        println!("DEVICE FAIL wait count={count} slept={slept} status=0x{status:x}");
        return false;
    }
    println!(
        "DEVICE wait woken by interrupt count={count} status=0x{status:x} after_ms_at_least=50"
    );
    // With nothing coming, the time limit ends the wait.
    let started = std::time::Instant::now();
    let timed_out = device_call(DEVICE_IRQ_WAIT, handle, count as usize, 60, 0);
    let slept = started.elapsed().as_millis();
    if timed_out != ETIMEDOUT
        || slept < 50
        || device_call(DEVICE_IRQ_WAIT, handle, 0, 0, 0) != EINVAL
    {
        println!("DEVICE FAIL timeout {timed_out} slept={slept}");
        return false;
    }
    println!("DEVICE wait timed out");
    if device_call(DEVICE_DMA_FREE, handle, first, 0, 0) != 0
        || device_call(DEVICE_DMA_FREE, handle, first, 0, 0) != EINVAL
    {
        println!("DEVICE FAIL dma-free");
        return false;
    }
    println!("DEVICE dma freed");

    // The registers mapped into the program: no call per access.
    let mapped = device_call(DEVICE_MAP, handle, 0, 0, 4096);
    if mapped <= 0 || device_call(DEVICE_MAP, handle, 0, 0, 4096) != EEXIST {
        println!("DEVICE FAIL map {mapped}");
        return false;
    }
    let registers = mapped as usize as *mut u32;
    // SAFETY: the kernel mapped one page of registers at `registers`; the offsets are inside it
    // and aligned, and the accesses are volatile as for a device.
    let (identification, complement, factorial) = unsafe {
        let identification = registers.read_volatile();
        registers.add(1).write_volatile(0x0f0f_0f0f);
        let complement = registers.add(1).read_volatile();
        registers.add(2).write_volatile(7);
        while registers.add(8).read_volatile() & 1 != 0 {
            std::hint::spin_loop();
        }
        (identification, complement, registers.add(2).read_volatile())
    };
    if identification != 0x0100_00ed || complement != !0x0f0f_0f0f || factorial != 5040 {
        println!("DEVICE FAIL mapped id=0x{identification:x} {complement:x} {factorial}");
        return false;
    }
    println!("DEVICE mapped registers OK 7!={factorial}");
    // A device is not memory: it cannot be pinned.
    // SAFETY: the call changes no memory of the program.
    let locked = unsafe { syscall(SYS_MLOCK, [mapped as usize, 4096, 0, 0, 0, 0]) };
    if locked != ENOMEM {
        println!("DEVICE FAIL mlock {locked}");
        return false;
    }
    if device_call(DEVICE_CLOSE, handle, 0, 0, 0) != 0 || read(0) != EBADF {
        println!("DEVICE FAIL close");
        return false;
    }
    // The mapping went with the handle: the kernel finds nothing there to copy from.
    // SAFETY: the call reads four bytes at an address it checks; nothing is mapped there.
    let gone = unsafe { syscall(SYS_WRITE, [1, mapped as usize, 4, 0, 0, 0]) };
    if gone != EFAULT {
        println!("DEVICE FAIL unmapped {gone}");
        return false;
    }
    println!("DEVICE mapping gone with the handle");

    // A thread asleep on a device that another thread closes comes back.
    let handle = device_call(DEVICE_OPEN, usize::from(id), 0, 0, 0);
    if handle < 0 {
        println!("DEVICE FAIL reopen {handle}");
        return false;
    }
    let handle = handle as usize;
    let wait = move || device_call(DEVICE_IRQ_WAIT, handle, i32::MAX as usize, 60_000, 0);
    let waiter = std::thread::spawn(wait);
    std::thread::sleep(std::time::Duration::from_millis(100));
    let started = std::time::Instant::now();
    if device_call(DEVICE_CLOSE, handle, 0, 0, 0) != 0 {
        println!("DEVICE FAIL close with a waiter");
        return false;
    }
    let answer = waiter.join().unwrap_or(0);
    if answer != EBADF || started.elapsed().as_secs() >= 30 {
        println!("DEVICE FAIL waiter after close {answer}");
        return false;
    }
    println!("DEVICE close woke the waiter");

    // A thread asleep on a device when the program exits: the exit must not wait for its time
    // limit of a minute, which the gate checks by the time the machine takes to stop.
    let handle = device_call(DEVICE_OPEN, usize::from(id), 0, 0, 0);
    if handle < 0 {
        println!("DEVICE FAIL reopen {handle}");
        return false;
    }
    let handle = handle as usize;
    std::thread::spawn(move || device_call(DEVICE_IRQ_WAIT, handle, i32::MAX as usize, 60_000, 0));
    std::thread::sleep(std::time::Duration::from_millis(100));
    println!("DEVICE OK");
    true
}

/// On a machine with no IOMMU a program has the registers of a device and nothing else: no
/// memory for it to reach and no interrupt, since both need it to be a bus master.
fn device_without_iommu(id: u16) -> bool {
    let mut granted = Capabilities::EMPTY;
    granted.insert(Capability::Device);
    let mut policy = Policy::new(granted);
    let mut bytes = [0u8; MAX_ENCODED_LEN];
    if policy.add_device(id).is_err() {
        return false;
    }
    let Ok(length) = policy.encode(&mut bytes) else {
        return false;
    };
    if install(&bytes[..length]) != 0 {
        return false;
    }
    let handle = device_call(DEVICE_OPEN, usize::from(id), 0, 0, 0);
    if handle < 0 {
        println!("DEVICE FAIL open {handle}");
        return false;
    }
    let handle = handle as usize;
    let identification = device_call(DEVICE_READ32, handle, 0, 0, 0);
    let memory = device_call(DEVICE_DMA_ALLOC, handle, 4096, 0, 0);
    let interrupt = device_call(DEVICE_IRQ_ENABLE, handle, 0, 0, 0);
    if identification != 0x0100_00ed || memory != ENODEV || interrupt != ENODEV {
        println!("DEVICE FAIL no-iommu 0x{identification:x} {memory} {interrupt}");
        return false;
    }
    println!("DEVICE no IOMMU: registers only, no DMA and no interrupt");
    true
}

/// Open a device and become another program with `execve`: [`device_after_exec`] then asks
/// whether the new one inherited it.
fn device_before_exec(id: u16) -> bool {
    let mut granted = Capabilities::EMPTY;
    granted.insert(Capability::Device);
    granted.insert(Capability::Exec);
    let mut policy = Policy::new(granted);
    let mut bytes = [0u8; MAX_ENCODED_LEN];
    if policy.add_device(id).is_err() || policy.add_exec_path(b"/init").is_err() {
        return false;
    }
    let Ok(length) = policy.encode(&mut bytes) else {
        return false;
    };
    if install(&bytes[..length]) != 0 {
        return false;
    }
    let handle = device_call(DEVICE_OPEN, usize::from(id), 0, 0, 0);
    if handle != 0 {
        println!("DEVICE FAIL open {handle}");
        return false;
    }
    let target = format!("{id}\0");
    let argv = [
        c"x".as_ptr() as usize,
        c"--device-after-exec".as_ptr() as usize,
        target.as_ptr() as usize,
        0,
    ];
    // SAFETY: the strings and the vector live for the call, which does not return unless it
    // fails.
    let refused = unsafe {
        syscall(
            SYS_EXECVE,
            [
                c"/init".as_ptr() as usize,
                argv.as_ptr() as usize,
                0,
                0,
                0,
                0,
            ],
        )
    };
    println!("DEVICE FAIL execve {refused}");
    false
}

/// The handle of the program before is gone, and the device is free to be opened again.
fn device_after_exec(id: u16) -> bool {
    let old = device_call(DEVICE_BAR_SIZE, 0, 0, 0, 0);
    let again = device_call(DEVICE_OPEN, usize::from(id), 0, 0, 0);
    if old != EBADF || again < 0 {
        println!("DEVICE FAIL after exec {old} {again}");
        return false;
    }
    println!("DEVICE execve closed the device");
    true
}

/// Read both ends of every region the kernel mapped for a device. A region that is not mapped
/// all the way would fault the kernel on the far end, so the reads show the mapping covers it,
/// wherever the firmware placed it (the kernel prints the address).
fn device_memory_facts(id: u16) -> bool {
    let mut granted = Capabilities::EMPTY;
    granted.insert(Capability::Device);
    let mut policy = Policy::new(granted);
    if policy.add_device(id).is_err() {
        return false;
    }
    let mut bytes = [0u8; MAX_ENCODED_LEN];
    let Ok(length) = policy.encode(&mut bytes) else {
        return false;
    };
    if install(&bytes[..length]) != 0 {
        println!("DEVICE FAIL install");
        return false;
    }
    let handle = device_call(DEVICE_OPEN, usize::from(id), 0, 0, 0);
    if handle < 0 {
        println!("DEVICE FAIL open {handle}");
        return false;
    }
    let handle = handle as usize;
    let mut checked = 0;
    for bar in 0..6 {
        let size = device_call(DEVICE_BAR_SIZE, handle, bar, 0, 0);
        if size < 4096 {
            continue;
        }
        let size = size as usize;
        let first = device_call(DEVICE_READ32, handle, bar, 0, 0);
        let last = device_call(DEVICE_READ32, handle, bar, size - 4, 0);
        // The page of the MSI-X table stays with the kernel, at either end.
        if first == EACCES || last == EACCES {
            println!("DEVICE memory bar{bar} size=0x{size:x} holds a table the kernel keeps");
            continue;
        }
        if first < 0 || last < 0 {
            println!("DEVICE FAIL memory bar{bar} first={first} last={last}");
            return false;
        }
        println!("DEVICE memory bar{bar} size=0x{size:x} first=0x{first:x} last=0x{last:x}");
        checked += 1;
    }
    if checked == 0 {
        println!("DEVICE FAIL no region");
        return false;
    }
    println!("DEVICE MEMORY OK");
    true
}

/// A driver of the random number device of QEMU (`virtio-rng`, modern mode) written in this
/// program, which is what a user space driver of an accelerator looks like: the queue lives in DMA
/// memory, the registers are mapped, a write rings the doorbell, the interrupt (MSI-X) wakes the
/// program and the device has written the answer by DMA. The places of the structures inside the
/// region are those of QEMU's `virtio-pci`: the common configuration at 0, the notifications at
/// 0x3000 with 4 bytes per queue.
fn virtio_random_facts(id: u16) -> bool {
    let mut granted = Capabilities::EMPTY;
    granted.insert(Capability::Device);
    let mut policy = Policy::new(granted);
    let mut bytes = [0u8; MAX_ENCODED_LEN];
    if policy.add_device(id).is_err() {
        return false;
    }
    let Ok(length) = policy.encode(&mut bytes) else {
        return false;
    };
    if install(&bytes[..length]) != 0 {
        println!("VIRTIO FAIL install");
        return false;
    }
    let handle = device_call(DEVICE_OPEN, usize::from(id), 0, 0, 0);
    if handle < 0 {
        println!("VIRTIO FAIL open {handle}");
        return false;
    }
    let handle = handle as usize;
    // The table of MSI-X is in region 1 and stays with the kernel.
    if device_call(DEVICE_READ32, handle, 1, 0, 0) != EACCES
        || device_call(DEVICE_WRITE32, handle, 1, 0, 0) != EACCES
        || device_call(DEVICE_MAP, handle, 1, 0, 4096) != EACCES
    {
        println!("VIRTIO FAIL msix table reachable");
        return false;
    }
    println!("VIRTIO msix table refused to the program");
    let mapped = device_call(DEVICE_MAP, handle, 4, 0, 0x4000);
    let buffer = device_call(DEVICE_DMA_ALLOC, handle, 4096, 0, 0);
    if mapped <= 0 || buffer < 0 {
        println!("VIRTIO FAIL map {mapped} {buffer}");
        return false;
    }
    let buffer = buffer as usize;
    let iova = device_call(DEVICE_DMA_ADDR, handle, buffer, 0, 0) as u64;
    let base = mapped as usize;
    // SAFETY (all of the accessors): the kernel mapped 0x4000 bytes of registers at `base`, and
    // every offset used below is inside them and aligned to its width.
    let read8 = |at: usize| unsafe { ((base + at) as *const u8).read_volatile() };
    let read16 = |at: usize| unsafe { ((base + at) as *const u16).read_volatile() };
    let read32 = |at: usize| unsafe { ((base + at) as *const u32).read_volatile() };
    let write8 = |at: usize, value: u8| unsafe { ((base + at) as *mut u8).write_volatile(value) };
    let write16 =
        |at: usize, value: u16| unsafe { ((base + at) as *mut u16).write_volatile(value) };
    let write32 =
        |at: usize, value: u32| unsafe { ((base + at) as *mut u32).write_volatile(value) };
    let write64 = |at: usize, value: u64| {
        write32(at, value as u32);
        write32(at + 4, (value >> 32) as u32);
    };

    // The queue: a descriptor for 64 bytes the device writes, offered in the available ring.
    let mut page = vec![0u8; 4096];
    page[0..8].copy_from_slice(&(iova + 0xc00).to_le_bytes());
    page[8..12].copy_from_slice(&64u32.to_le_bytes());
    page[12..14].copy_from_slice(&2u16.to_le_bytes());
    page[0x402..0x404].copy_from_slice(&1u16.to_le_bytes());
    // SAFETY: `page` is valid for 4096 bytes.
    if unsafe {
        device_copy(
            DEVICE_DMA_WRITE,
            handle,
            buffer,
            0,
            page.as_ptr() as usize,
            4096,
        )
    } != 4096
    {
        return false;
    }

    // Reset, acknowledge, take the version 1 and platform (IOMMU) features.
    write8(0x14, 0);
    while read8(0x14) != 0 {
        std::hint::spin_loop();
    }
    write8(0x14, 1);
    write8(0x14, 3);
    write32(0x00, 1);
    let offered = read32(0x04);
    if offered & 3 != 3 {
        println!("VIRTIO FAIL features 0x{offered:x}");
        return false;
    }
    write32(0x08, 0);
    write32(0x0c, 0);
    write32(0x08, 1);
    write32(0x0c, 3);
    write8(0x14, 3 | 8);
    if read8(0x14) & 8 == 0 {
        println!("VIRTIO FAIL features refused");
        return false;
    }
    let vector = device_call(DEVICE_IRQ_ENABLE, handle, 0, 0, 0);
    if vector < 0 {
        println!("VIRTIO FAIL msix {vector}");
        return false;
    }
    write16(0x16, 0);
    write16(0x18, 8);
    write16(0x1a, 0);
    if read16(0x1a) != 0 {
        println!("VIRTIO FAIL queue vector");
        return false;
    }
    write64(0x20, iova);
    write64(0x28, iova + 0x400);
    write64(0x30, iova + 0x800);
    let notify = 0x3000 + usize::from(read16(0x1e)) * 4;
    write16(0x1c, 1);
    write8(0x14, 3 | 8 | 4);
    // Ring the doorbell and sleep until the interrupt.
    write16(notify, 0);
    let count = device_call(DEVICE_IRQ_WAIT, handle, 0, 3000, 0);
    if count < 1 {
        println!("VIRTIO FAIL wait {count}");
        return false;
    }
    // SAFETY: `page` is valid for 4096 bytes.
    if unsafe {
        device_copy(
            DEVICE_DMA_READ,
            handle,
            buffer,
            0,
            page.as_mut_ptr() as usize,
            4096,
        )
    } != 4096
    {
        return false;
    }
    let used = u16::from_le_bytes([page[0x802], page[0x803]]);
    let written = u32::from_le_bytes([page[0x808], page[0x809], page[0x80a], page[0x80b]]);
    let random = page[0xc00..0xc40].iter().any(|&byte| byte != 0);
    if used != 1 || written == 0 || !random {
        println!("VIRTIO FAIL used={used} written={written} random={random}");
        return false;
    }
    println!("VIRTIO msix interrupt vector=0x{vector:x}, {written} random bytes by DMA");
    if device_call(DEVICE_FAULTS, handle, 0, 0, 0) != 0 {
        println!("VIRTIO FAIL faults");
        return false;
    }
    if device_call(DEVICE_CLOSE, handle, 0, 0, 0) != 0 {
        return false;
    }
    println!("VIRTIO OK");
    true
}

fn main() {
    // The program a test started with `execve`: it says what it was given and
    // ends with 5.
    let given: Vec<String> = std::env::args().skip(1).collect();
    if given.first().map(String::as_str) == Some("--exec-child") {
        println!("EXEC child ok {}", given[1..].join(" "));
        std::process::exit(5);
    }
    if given.first().map(String::as_str) == Some("--device-test") {
        let id_at = |at: usize| {
            given
                .get(at)
                .and_then(|text| u16::from_str_radix(text.trim_start_matches("0x"), 16).ok())
        };
        std::process::exit(match id_at(1) {
            Some(id) if device_facts(id, id_at(2), id_at(3)) => 0,
            _ => 1,
        });
    }
    if given.first().map(String::as_str) == Some("--device-noiommu-test") {
        let id = given
            .get(1)
            .and_then(|text| u16::from_str_radix(text.trim_start_matches("0x"), 16).ok());
        std::process::exit(match id {
            Some(id) if device_without_iommu(id) => 0,
            _ => 1,
        });
    }
    if let Some(mode @ ("--device-exec-test" | "--device-after-exec")) =
        given.first().map(String::as_str)
    {
        let id = given.get(1).and_then(|text| {
            text.strip_prefix("0x").map_or_else(
                || text.parse().ok(),
                |hex| u16::from_str_radix(hex, 16).ok(),
            )
        });
        let passed = id.is_some_and(|id| {
            if mode == "--device-exec-test" {
                device_before_exec(id)
            } else {
                device_after_exec(id)
            }
        });
        std::process::exit(if passed { 0 } else { 1 });
    }
    if given.first().map(String::as_str) == Some("--device-memory-test") {
        let id = given
            .get(1)
            .and_then(|text| u16::from_str_radix(text.trim_start_matches("0x"), 16).ok());
        std::process::exit(match id {
            Some(id) if device_memory_facts(id) => 0,
            _ => 1,
        });
    }
    if given.first().map(String::as_str) == Some("--device-virtio-test") {
        let id = given
            .get(1)
            .and_then(|text| u16::from_str_radix(text.trim_start_matches("0x"), 16).ok());
        std::process::exit(match id {
            Some(id) if virtio_random_facts(id) => 0,
            _ => 1,
        });
    }
    if given.first().map(String::as_str) == Some("--signal-frame") {
        std::process::exit(if signal_frame_facts() { 0 } else { 1 });
    }
    println!("Hello from Rabbit userland");
    // Read before the policy, which does not let it be read. A boot without the
    // file exits from a thread while the first one is in a join.
    let exit_mode = std::fs::read_to_string("/exit").unwrap_or_default();
    let exit_mode = match exit_mode.trim() {
        "" => "join",
        mode => mode,
    };

    if cut_large_pages().is_none() {
        println!("VM FAIL cut");
        std::process::exit(1);
    }
    if protect_in_large_page().is_none() {
        println!("VM FAIL protect");
        std::process::exit(1);
    }
    if break_meets_mapping().is_none() {
        println!("VM FAIL break");
        std::process::exit(1);
    }
    println!("VM OK");
    if !glibc_calls() {
        println!("GLIBC CALLS FAIL");
        std::process::exit(1);
    }
    println!("GLIBC CALLS OK");
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if !arguments.is_empty() {
        println!("ARGS OK {}", arguments.join(" "));
    }
    match file_mapping_offset() {
        Some(true) => println!("VM FILE OK"),
        Some(false) => println!("VM FILE SKIP no-initramfs"),
        None => {
            println!("VM FAIL file");
            std::process::exit(1);
        }
    }

    match large_file_mapping() {
        Some(true) => println!("VM LARGE OK"),
        Some(false) => println!("VM LARGE SKIP no-file"),
        None => {
            println!("VM FAIL large");
            std::process::exit(1);
        }
    }

    match readonly_mapping() {
        Ok(true) => println!("VM READONLY OK"),
        Ok(false) => println!("VM READONLY SKIP no-initramfs"),
        Err(reason) => {
            println!("VM READONLY FAIL {reason}");
            std::process::exit(1);
        }
    }

    match entropy_and_time() {
        Ok(clock) => println!("RANDOM OK {clock}"),
        Err(reason) => {
            println!("RANDOM FAIL {reason}");
            std::process::exit(1);
        }
    }
    match ramfs_roundtrip() {
        Ok(()) => println!("RAMFS OK"),
        Err(reason) => {
            println!("RAMFS FAIL {reason}");
            std::process::exit(1);
        }
    }

    match disk_roundtrip() {
        Ok(Some((bytes, hash, ms))) => {
            println!("DISK OK bytes={bytes} fnv={hash:016x} read_ms={ms:.1}")
        }
        Ok(None) => println!("DISK none"),
        Err(reason) => {
            println!("DISK FAIL {reason}");
            std::process::exit(1);
        }
    }

    let garbage = install(&[0xff; 16]);

    let (kept_local, prepared) = access::prepare();

    let mut granted = Capabilities::EMPTY;
    granted.insert(Capability::FsRead);
    granted.insert(Capability::FsWrite);
    granted.insert(Capability::NetUdp);
    granted.insert(Capability::Exec);
    let mut policy = Policy::new(granted);
    let mut wire = [0; MAX_ENCODED_LEN];
    let length = policy
        .add_read_root(b"/data")
        .and_then(|()| policy.add_write_root(b"/drop"))
        .and_then(|()| policy.add_write_root(b"/data/rw"))
        .and_then(|()| policy.add_exec_path(b"/data/child"))
        .and_then(|()| {
            policy.add_endpoint(Endpoint {
                protocol: Protocol::Udp,
                ip: SERVER,
                port: SERVER_PORT,
            })
        })
        .and_then(|()| policy.add_bind(Protocol::Udp, 0))
        .and_then(|()| policy.encode(&mut wire));
    let Ok(length) = length else {
        println!("POLICY FAIL encode={length:?}");
        std::process::exit(1);
    };
    let first = install(&wire[..length]);
    let again = install(&wire[..length]);

    if (first, again, garbage) == (0, EPERM, EINVAL) {
        println!("POLICY OK install={first} again={again} garbage={garbage}");
    } else {
        println!("POLICY FAIL install={first} again={again} garbage={garbage}");
        std::process::exit(1);
    }

    let (results, linked) = enforcement();
    let values: Vec<String> = results
        .iter()
        .map(|(name, value, _)| format!("{name}={value}"))
        .collect();
    if !results.iter().all(|(_, _, held)| *held) {
        println!("POLICY ENFORCE FAIL {}", values.join(" "));
        std::process::exit(1);
    }
    // The line that says OK says it only for checks that ran: a guest with no
    // card skipped the ones that need a socket, and says that instead.
    if linked {
        println!("POLICY ENFORCE OK {}", values.join(" "));
    } else {
        println!("POLICY ENFORCE SKIP no-nic");
    }
    access::check(kept_local, prepared);

    match thread_processors() {
        Some(set) => println!("SMP USER cpus={{{set}}}"),
        None => {
            println!("SMP USER FAIL cpus");
            std::process::exit(1);
        }
    }
    if yield_hands_over().is_none() {
        println!("SMP USER FAIL yield");
        std::process::exit(1);
    }
    println!("SMP USER yield OK");
    if parent_settid().is_none() {
        println!("SMP USER FAIL parent-settid");
        std::process::exit(1);
    }
    println!("SMP USER parent-settid OK");
    if std_threads().is_none() {
        println!("SMP USER FAIL std-threads");
        std::process::exit(1);
    }
    println!("SMP USER std-threads OK");
    if processes().is_none() {
        println!("PROC FAIL");
        std::process::exit(1);
    }
    println!("PROC spawn OK");
    if signals().is_none() {
        println!("SIGNAL FAIL");
        std::process::exit(1);
    }
    println!("SIGNAL handlers OK");
    if !signal_frame_facts() {
        println!("SIGFRAME FAIL");
        std::process::exit(1);
    }
    smp::run();
    if exit_mode == "unmapped" {
        unmap_under_a_call();
    }
    exit_with_threads(exit_mode);
}
