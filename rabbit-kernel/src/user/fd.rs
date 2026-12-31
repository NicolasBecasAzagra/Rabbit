// SPDX-License-Identifier: GPL-2.0-only
//! User file descriptor table.
//!
//! The descriptors a program can hold are the three standard streams,
//! duplicated handles to them, anonymous pipes, entries of the initramfs
//! archive, the two character devices that archive carries, and sockets. A
//! socket is a datagram socket, driven by `sendto` and `recvfrom`, or a stream
//! socket, whose bytes move through `read` and `write` as well as through those
//! two calls. The table keeps those, which is enough for the standard library
//! startup path and for a program that opens and reads a file.
//!
//! ## Files read in place
//!
//! A file descriptor holds the [`Entry`] the archive parser returned and the
//! current offset. `Entry` borrows the archive bytes from the reserved module
//! memory, so no file is copied into the kernel heap. `read` copies from that
//! borrowed slice straight into the caller's buffer; because the kernel and the
//! program share one address space, the destination is the user buffer itself.
//! The archive is read only, so an attempt to open for writing returns `EROFS`.
//!
//! A pipe is a 64 KiB buffer on the heap, as large as the default of Linux. A
//! read from an empty pipe waits for a writer to put something in it, or gives
//! zero once no descriptor writes to it; a write to a full one waits for room.
//! With `O_NONBLOCK` both answer `EAGAIN`. The wait is a sleep of a
//! millisecond at a time, as in `wait4`: there is no wait queue of its own.
//!
//! ## Descriptors and open files
//!
//! As in Linux, each process has its own table of descriptors, and a descriptor
//! names an open file: the thing opened, its offset and its status flags. `dup`,
//! and the copy a new process gets of the table of its parent, name the same
//! open file, so they share the offset. An open file goes away with the last
//! descriptor that names it.
//!
//! The table is behind one spinlock, shared by every processor: every operation
//! is a few array writes or one copy, and no operation blocks while it holds it.

use core::cell::UnsafeCell;

use alloc::boxed::Box;
use alloc::vec::Vec;

use rabbit_initramfs::Entry;
use rabbit_mm::virt_to_phys;

use crate::net;
use crate::sync::{IrqLockGuard, IrqSpinLock};

use super::errno::{
    EACCES, EADDRINUSE, EAGAIN, EBADF, ECONNREFUSED, EEXIST, EINTR, EINVAL, EIO, EISCONN, EISDIR,
    ELOOP, EMFILE, EMSGSIZE, ENAMETOOLONG, ENFILE, ENODEV, ENOENT, ENOMEM, ENOSYS, ENOTCONN,
    ENOTDIR, ENOTEMPTY, ENOTSOCK, ENOTTY, EOPNOTSUPP, EPERM, EPIPE, EROFS, ESPIPE, EXDEV,
};
use super::process::MAX_PROCESSES;
use super::procfs;
use super::ramfs;

/// Number of descriptors of a process.
pub const MAX_DESCRIPTORS: usize = 256;

/// Number of open files of all the processes together: a descriptor keeps the
/// index of one, plus one, in a byte.
const MAX_FILES: usize = 255;

/// Number of pipes at once.
const MAX_PIPES: usize = 64;

/// One bit for each descriptor of a process.
#[derive(Clone, Copy)]
struct Bits([u64; MAX_DESCRIPTORS / 64]);

impl Bits {
    const NONE: Self = Self([0; MAX_DESCRIPTORS / 64]);

    fn has(&self, descriptor: usize) -> bool {
        self.0[descriptor / 64] & (1 << (descriptor % 64)) != 0
    }

    fn set(&mut self, descriptor: usize, on: bool) {
        let word = &mut self.0[descriptor / 64];
        *word &= !(1 << (descriptor % 64));
        *word |= u64::from(on) << (descriptor % 64);
    }
}

/// Capacity of one pipe buffer.
const PIPE_CAPACITY: usize = 64 * 1024;

/// A write of at most this many bytes to a pipe is never split.
pub(super) const PIPE_BUF: usize = 4096;

/// Bytes of a console write between two answers to a shootdown.
const CONSOLE_CHUNK: usize = 4096;

/// Time a blocked read or write of a pipe sleeps before it looks again.
const PIPE_WAIT_NS: u64 = 1_000_000;

/// `O_NONBLOCK`.
pub(super) const O_NONBLOCK: u64 = 0o4000;
/// `O_CLOEXEC`.
pub(super) const O_CLOEXEC: u64 = 0o2000000;
/// `FD_CLOEXEC`, the descriptor flag of `fcntl`.
const FD_CLOEXEC: u64 = 1;
/// `SIGPIPE`.
pub const SIGPIPE: u64 = 13;

/// Bytes of a file `read` copies at a time.
const FILE_CHUNK: usize = 1 << 20;

/// Size of the x86-64 `struct stat`, in bytes.
pub const STAT_SIZE: usize = 144;

/// `S_IFLNK`: symbolic link.
const S_IFLNK: u32 = 0o120000;
/// `S_IFCHR`: character device.
const S_IFCHR: u32 = 0o020000;
/// `S_IFIFO`: named pipe.
const S_IFIFO: u32 = 0o010000;
/// `S_IFSOCK`: socket.
const S_IFSOCK: u32 = 0o140000;

/// `O_ACCMODE`: the access mode bits of an `openat` flags word.
pub(super) const O_ACCMODE: u64 = 0o3;
/// `O_WRONLY`: a write only stream.
const O_WRONLY: u64 = 1;
/// `O_CREAT`: create the file when it does not exist.
const O_CREAT: u64 = 0o100;
/// `O_EXCL`: with `O_CREAT`, the name must be free.
pub const O_EXCL: u64 = 0o200;
/// `O_NOFOLLOW`: a link at the end of the path is not opened through.
pub const O_NOFOLLOW: u64 = 0o400000;
/// `O_TRUNC`: empty the file when it is opened for writing.
const O_TRUNC: u64 = 0o1000;
/// `O_APPEND`: every write goes to the end.
pub const O_APPEND: u64 = 0o2000;
/// `O_DIRECTORY`: the path has to name a directory.
const O_DIRECTORY: u64 = 0o200000;
/// `S_IFDIR`: directory.
const S_IFDIR: u32 = 0o040000;
/// `S_IFREG`: regular file.
const S_IFREG: u32 = 0o100000;
/// Longest directory path a descriptor keeps.
const MAX_DIR_PATH: usize = 120;

/// `fcntl` command: duplicate with a minimum descriptor number.
const F_DUPFD: u64 = 0;
/// `fcntl` command: read the descriptor flags.
const F_GETFD: u64 = 1;
/// `fcntl` command: set the descriptor flags.
const F_SETFD: u64 = 2;
/// `fcntl` command: read the status flags.
const F_GETFL: u64 = 3;
/// `fcntl` command: set the status flags.
const F_SETFL: u64 = 4;
/// `fcntl` command: duplicate with a minimum number and close-on-exec.
const F_DUPFD_CLOEXEC: u64 = 1030;

/// `lseek` origin: the start of the file.
const SEEK_SET: u64 = 0;
/// `lseek` origin: the current offset.
const SEEK_CUR: u64 = 1;
/// `lseek` origin: the end of the file.
const SEEK_END: u64 = 2;

/// One open file of the initramfs.
#[derive(Clone, Copy)]
struct File {
    /// Archive entry that backs the descriptor.
    entry: Entry<'static>,
    /// Offset of the next byte `read` returns.
    offset: usize,
}

/// One open file of the disk ([`super::disk`]).
#[derive(Clone, Copy)]
struct DiskHandle {
    /// Where the data is and how long it is.
    file: super::disk::DiskFile,
    /// Offset of the next byte `read` returns.
    offset: u64,
}

/// One open file of the writable store ([`ramfs`]).
#[derive(Clone, Copy)]
struct RamHandle {
    /// Slot of the file in the store.
    slot: usize,
    /// Offset of the next byte.
    offset: usize,
    /// Opened for reading.
    read: bool,
    /// Opened for writing.
    write: bool,
    /// Every write goes to the end.
    append: bool,
}

/// One open directory: the key of its path and how many entries `getdents64`
/// already gave.
#[derive(Clone, Copy)]
struct DirHandle {
    prefix: [u8; MAX_DIR_PATH],
    length: usize,
    next: usize,
}

/// What a descriptor refers to.
#[derive(Clone, Copy)]
enum Kind {
    /// A file of the writable store.
    Ram(RamHandle),
    /// `/dev/zero`: reads give zeros and writes are discarded.
    Zero,
    /// `/dev/urandom` and `/dev/random`: reads give random bytes.
    Random,
    /// A file of `/proc`, with where the next read starts.
    Proc(procfs::File, usize),
    /// A directory, listed by `getdents64`.
    Dir(DirHandle),
    /// One of the three standard streams, or `/dev/console`; writes reach the
    /// serial console. The stored mode is what `fstat` reports.
    Console(u32),
    /// `/dev/null`: writes are discarded and reads report end of file. The
    /// stored mode is what `fstat` reports.
    Null,
    /// Read end of a pipe.
    PipeRead(usize),
    /// One end of a `socketpair`: the pipe it reads and the pipe it writes.
    Pair(usize, usize),
    /// A set of descriptors to wait on.
    Epoll(usize),
    /// A local stream socket that is not connected: new, bound or listening.
    /// A connected one is a [`Kind::Pair`].
    Local(usize),
    /// A local datagram socket, by its place in [`super::dgram`].
    Datagram(usize),
    /// Write end of a pipe.
    PipeWrite(usize),
    /// One file of the initramfs archive.
    File(File),
    /// One file of the disk, mounted at `/disk` and read only.
    Disk(DiskHandle),
    /// A socket, named by its slot in [`crate::net`]. The kind of the socket
    /// (datagram or stream) is the business of that module.
    Socket(usize),
}

/// One anonymous pipe. Each end is one open file, however many descriptors
/// name it.
struct Pipe {
    buffer: Box<[u8]>,
    read: usize,
    length: usize,
    read_open: bool,
    write_open: bool,
    /// Bytes read out of it since it was made: where its passed files are.
    taken: u64,
}

/// An open file: what descriptors name.
/// Local sockets that are not connected, over the whole system.
const MAX_LOCALS: usize = 16;
/// Connections that wait for their `accept` on one listening socket. Linux
/// makes a `connect` past the backlog wait; here it is answered `EAGAIN`.
const BACKLOG: usize = 16;
/// The bytes of `sun_path`.
pub const LOCAL_NAME: usize = 108;

/// The name a local socket is bound to: a path of the writable store, or an
/// abstract name, which starts with a zero byte and is in no directory.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Name {
    pub bytes: [u8; LOCAL_NAME],
    pub length: usize,
}

#[derive(Clone, Copy)]
struct Local {
    name: Option<Name>,
    listening: bool,
    /// The pipes of the server end of each connection not yet accepted, the
    /// oldest first.
    waiting: [(usize, usize); BACKLOG],
    queued: usize,
}

/// The most files one message passes.
pub const MAX_PASSED: usize = 16;
/// Messages with files that can be on their way, over the whole system.
const MAX_IN_FLIGHT: usize = 16;

/// Files sent with a byte of a `socketpair` and not yet received. Each holds a
/// reference of its open file.
#[derive(Clone, Copy)]
struct Passed {
    pipe: usize,
    /// The byte of the pipe they go with, counted as [`Pipe::taken`] does.
    at: u64,
    /// The first byte after the message: a read stops there.
    end: u64,
    files: [usize; MAX_PASSED],
    count: usize,
}

#[derive(Clone, Copy)]
struct OpenFile {
    kind: Kind,
    /// Descriptors that name it, in every process.
    references: u16,
    /// `O_NONBLOCK` is set.
    nonblocking: bool,
}

struct Table {
    files: [Option<OpenFile>; MAX_FILES],
    /// For each process, the open file of each descriptor: its index plus one,
    /// zero for a free descriptor.
    descriptors: [[u8; MAX_DESCRIPTORS]; MAX_PROCESSES],
    /// For each process, a bit for each descriptor that `execve` closes.
    close_on_exec: [Bits; MAX_PROCESSES],
    pipes: [Option<Pipe>; MAX_PIPES],
    locals: [Option<Local>; MAX_LOCALS],
    passed: [Option<Passed>; MAX_IN_FLIGHT],
}

/// What is left to do, outside the lock, when an open file goes away.
#[must_use]
struct Release(Option<usize>);

impl Release {
    const NOTHING: Self = Self(None);

    fn finish(self) {
        if let Some(socket) = self.0 {
            net::socket_close(socket);
        }
    }
}

impl Table {
    /// A table where the first process has the three standard streams open.
    const fn new() -> Self {
        let mut files = [None; MAX_FILES];
        files[0] = Some(OpenFile {
            kind: Kind::Console(S_IFCHR | 0o666),
            references: 3,
            nonblocking: false,
        });
        let mut descriptors = [[0; MAX_DESCRIPTORS]; MAX_PROCESSES];
        descriptors[0][0] = 1;
        descriptors[0][1] = 1;
        descriptors[0][2] = 1;
        Self {
            files,
            descriptors,
            close_on_exec: [Bits::NONE; MAX_PROCESSES],
            pipes: [const { None }; MAX_PIPES],
            locals: [None; MAX_LOCALS],
            passed: [None; MAX_IN_FLIGHT],
        }
    }

    /// The open file behind a descriptor of the running process.
    fn file_index(&self, descriptor: u64) -> Option<usize> {
        let descriptor = usize::try_from(descriptor).ok()?;
        let entry = *self.descriptors[super::process::current_slot()].get(descriptor)?;
        usize::from(entry).checked_sub(1)
    }

    fn file(&self, descriptor: u64) -> Option<OpenFile> {
        self.files[self.file_index(descriptor)?]
    }

    fn kind(&self, descriptor: u64) -> Option<Kind> {
        Some(self.file(descriptor)?.kind)
    }

    /// Store what a read or a write changed, the offset.
    fn update(&mut self, descriptor: u64, kind: Kind) {
        if let Some(index) = self.file_index(descriptor) {
            if let Some(file) = &mut self.files[index] {
                file.kind = kind;
            }
        }
    }

    /// First free descriptor of the running process at or above `minimum`.
    fn free_from(&self, minimum: usize) -> Option<usize> {
        let table = &self.descriptors[super::process::current_slot()];
        (minimum..MAX_DESCRIPTORS).find(|&index| table[index] == 0)
    }

    /// Point a free descriptor of the running process at an open file.
    fn attach(&mut self, descriptor: usize, file: usize, close_on_exec: bool) {
        let slot = super::process::current_slot();
        self.descriptors[slot][descriptor] = file as u8 + 1;
        self.close_on_exec[slot].set(descriptor, close_on_exec);
        if let Some(open) = &mut self.files[file] {
            open.references += 1;
        }
    }

    /// Open `kind` on the lowest free descriptor of the running process.
    fn open(&mut self, kind: Kind, flags: u64) -> Result<usize, i64> {
        let descriptor = self.free_from(0).ok_or(EMFILE)?;
        let file = self.files.iter().position(Option::is_none).ok_or(ENFILE)?;
        self.files[file] = Some(OpenFile {
            kind,
            references: 0,
            nonblocking: flags & O_NONBLOCK != 0,
        });
        if let Kind::Ram(handle) = kind {
            ramfs::opened(handle.slot);
        }
        self.attach(descriptor, file, flags & O_CLOEXEC != 0);
        Ok(descriptor)
    }

    /// Closing any descriptor of a file drops the record locks of the process on
    /// it. The number of a process is its slot plus one.
    fn unlock(&self, slot: usize, file: usize) {
        if let Some(number) = self.files[file].and_then(|open| file_number(open.kind)) {
            super::locks::release(number, slot + 1);
        }
    }

    /// Nobody holds the writing or the reading side of a pipe any more.
    /// Drop the files that go with bytes of `pipe` before `end`: nobody asked
    /// for them, or nobody can any more.
    fn discard(&mut self, pipe: usize, end: u64) {
        for index in 0..MAX_IN_FLIGHT {
            let Some(passed) = self.passed[index].filter(|p| p.pipe == pipe && p.at < end) else {
                continue;
            };
            self.passed[index] = None;
            for &file in &passed.files[..passed.count] {
                // No socket of the card is passed, so there is none to close.
                let _ = self.drop_reference(file);
            }
        }
    }

    fn close_side(&mut self, pipe: usize, write: bool) {
        if !write {
            self.discard(pipe, u64::MAX);
        }
        if let Some(state) = &mut self.pipes[pipe] {
            if write {
                state.write_open = false;
            } else {
                state.read_open = false;
            }
            if !state.read_open && !state.write_open {
                self.pipes[pipe] = None;
            }
        }
    }

    /// Drop the messages with files that no process can receive any more: a
    /// socket sent into its own queue, or sockets that are only on their way to
    /// each other, would keep themselves for good.
    fn collect(&mut self) {
        if self.passed.iter().all(Option::is_none) {
            return;
        }
        let mut on_the_way = [0u16; MAX_FILES];
        for passed in self.passed.iter().flatten() {
            for &file in &passed.files[..passed.count] {
                on_the_way[file] += 1;
            }
        }
        // First the files with a descriptor, then what they can receive.
        let mut reached = [false; MAX_FILES];
        for (index, file) in self.files.iter().enumerate() {
            reached[index] = file.is_some_and(|file| file.references > on_the_way[index]);
        }
        let mut received = [false; MAX_IN_FLIGHT];
        let mut more = true;
        while more {
            more = false;
            for (index, passed) in self.passed.iter().enumerate() {
                let Some(passed) = passed else { continue };
                if received[index] || !self.can_receive(&reached, passed.pipe) {
                    continue;
                }
                received[index] = true;
                more = true;
                for &file in &passed.files[..passed.count] {
                    reached[file] = true;
                }
            }
        }
        // All taken out before any is dropped: dropping one closes pipes.
        let mut lost = [None; MAX_IN_FLIGHT];
        for index in 0..MAX_IN_FLIGHT {
            if !received[index] {
                lost[index] = self.passed[index].take();
            }
        }
        for passed in lost.iter().flatten() {
            for &file in &passed.files[..passed.count] {
                // No socket of the card is passed, so there is none to close.
                let _ = self.drop_reference(file);
            }
        }
    }

    /// Whether one of the `reached` files reads `pipe`, or will once it accepts.
    fn can_receive(&self, reached: &[bool; MAX_FILES], pipe: usize) -> bool {
        self.files.iter().zip(reached).any(|(file, &reached)| {
            reached
                && match file.map(|file| file.kind) {
                    Some(Kind::Pair(reads, _)) => reads == pipe,
                    Some(Kind::Local(local)) => self.locals[local].is_some_and(|local| {
                        local.waiting[..local.queued]
                            .iter()
                            .any(|&(reads, _)| reads == pipe)
                    }),
                    _ => false,
                }
        })
    }

    /// Drop one reference to an open file.
    fn drop_reference(&mut self, index: usize) -> Release {
        let Some(file) = &mut self.files[index] else {
            return Release::NOTHING;
        };
        file.references -= 1;
        if file.references != 0 {
            return Release::NOTHING;
        }
        let kind = file.kind;
        self.files[index] = None;
        super::epoll::forget(index);
        match kind {
            Kind::Socket(socket) => return Release(Some(socket)),
            Kind::Ram(handle) => ramfs::closed(handle.slot),
            Kind::Epoll(set) => super::epoll::destroy(set),
            Kind::PipeRead(pipe) => self.close_side(pipe, false),
            Kind::PipeWrite(pipe) => self.close_side(pipe, true),
            Kind::Pair(reads, writes) => {
                self.close_side(reads, false);
                self.close_side(writes, true);
            }
            Kind::Datagram(socket) => super::dgram::destroy(socket),
            Kind::Local(local) => {
                // Those who connected and were never accepted see the end.
                if let Some(gone) = self.locals[local].take() {
                    for &(reads, writes) in &gone.waiting[..gone.queued] {
                        self.close_side(reads, false);
                        self.close_side(writes, true);
                    }
                }
            }
            _ => {}
        }
        Release::NOTHING
    }

    /// Close a descriptor of the process in `slot`, if it is open.
    fn detach(&mut self, slot: usize, descriptor: usize) -> Option<Release> {
        let entry = core::mem::take(&mut self.descriptors[slot][descriptor]);
        self.close_on_exec[slot].set(descriptor, false);
        let file = usize::from(entry).checked_sub(1)?;
        self.unlock(slot, file);
        let release = self.drop_reference(file);
        self.collect();
        Some(release)
    }
}

struct Cell(UnsafeCell<Table>);

// SAFETY: the table is only reached through `lock`, which holds [`TABLE_LOCK`]
// for as long as the borrow lives.
unsafe impl Sync for Cell {}

static TABLE: Cell = Cell(UnsafeCell::new(Table::new()));

/// Serialises the descriptor table between processors.
static TABLE_LOCK: IrqSpinLock = IrqSpinLock::new("descriptor table");

/// Short critical section over the descriptor table.
struct Guard<'a> {
    table: &'a mut Table,
    _held: IrqLockGuard<'static>,
}

/// Enter the critical section.
fn lock() -> Guard<'static> {
    let held = TABLE_LOCK.lock();
    // SAFETY: the lock is held, so no other path can borrow the table until the
    // guard is dropped.
    let table = unsafe { &mut *TABLE.0.get() };
    Guard { table, _held: held }
}

/// A new process gets a copy of the descriptors of its parent.
pub fn inherit(parent: usize, child: usize) {
    let guard = lock();
    guard.table.descriptors[child] = guard.table.descriptors[parent];
    guard.table.close_on_exec[child] = guard.table.close_on_exec[parent];
    for entry in guard.table.descriptors[child] {
        if let Some(index) = usize::from(entry).checked_sub(1) {
            if let Some(file) = &mut guard.table.files[index] {
                file.references += 1;
            }
        }
    }
}

/// Close every descriptor of the process in `slot`, or with `only_on_exec` the
/// ones marked close-on-exec.
pub fn close_all(slot: usize, only_on_exec: bool) {
    for descriptor in 0..MAX_DESCRIPTORS {
        let release = {
            let guard = lock();
            if only_on_exec && !guard.table.close_on_exec[slot].has(descriptor) {
                continue;
            }
            guard.table.detach(slot, descriptor)
        };
        if let Some(release) = release {
            release.finish();
        }
    }
}

/// `openat`: open a read only file of the initramfs.
///
/// The access mode must be `O_RDONLY`, because the archive cannot be written.
/// A directory reports `EISDIR`, a missing entry reports `ENOENT`, and a path
/// that climbs above the archive root is rejected the same way. The two
/// character devices the archive carries keep their console and null
/// behaviour; any other device node reports `ENODEV`.
pub fn open(path: &[u8], flags: u64, permissions: u32) -> i64 {
    let mode = flags & O_ACCMODE;
    let write = mode != 0;
    if super::disk::is_mounted_path(path) {
        return open_disk(path, write, flags);
    }
    let Ok(key) = ramfs::key(path) else {
        return ENOENT;
    };
    // Until the descriptor names the file: `O_EXCL` has one winner, and the
    // slot found is not given to another file before it is held.
    let _names = ramfs::lock_names();

    // The devices are the kernel's: they are there whatever the archive holds.
    if let Some(device) = device(&key) {
        if flags & O_DIRECTORY != 0 {
            return ENOTDIR;
        }
        if flags & O_CREAT != 0 && flags & O_EXCL != 0 {
            return EEXIST;
        }
        // With no source of entropy `/dev/random` gives nothing, like
        // `getrandom`; `/dev/urandom` answers (see `random.rs`).
        if key == b"dev/random" && !crate::random::seeded() {
            return EIO;
        }
        return install_descriptor(device.0, flags);
    }

    match procfs::lookup(&key) {
        procfs::Lookup::Elsewhere => {}
        procfs::Lookup::Directory if write || flags & O_CREAT != 0 => return EISDIR,
        // `self` is who opens it, so the number is kept and not the word.
        procfs::Lookup::Directory => {
            return open_directory(&procfs::named(&key), flags);
        }
        procfs::Lookup::File(_) if write => return EACCES,
        procfs::Lookup::File(_) if flags & O_DIRECTORY != 0 => return ENOTDIR,
        procfs::Lookup::File(file) => return install_descriptor(Kind::Proc(file, 0), flags),
        procfs::Lookup::Missing => return ENOENT,
    }

    let link = ramfs::link_of(&key).is_some();
    if flags & O_CREAT != 0 && flags & O_EXCL != 0 && (link || stat_path(path, false).is_ok()) {
        return EEXIST;
    }
    // Still a link here: not to be followed, by the flag or by the policy.
    if link {
        return ELOOP;
    }

    // A file of the writable store comes first: it is what the program made.
    let kind = if let Some(slot) = ramfs::find(&key) {
        if flags & O_DIRECTORY != 0 {
            return ENOTDIR;
        }
        if write && flags & O_TRUNC != 0 {
            ramfs::truncate(slot);
        }
        Kind::Ram(RamHandle {
            slot,
            offset: 0,
            read: mode != O_WRONLY,
            write,
            append: flags & O_APPEND != 0,
        })
    } else if !write && ramfs::is_directory(&key) {
        if flags & O_CREAT != 0 {
            return EISDIR;
        }
        // A directory: of the archive, or a name that a file lives under. The
        // lookup does not log, which the lookup of a file does on every call.
        if key.len() > MAX_DIR_PATH {
            return ENAMETOOLONG;
        }
        return open_directory(&key, flags);
    } else {
        match super::initramfs::resolve(path) {
            Ok(Some(entry)) => {
                if entry.is_directory() {
                    if write || flags & O_CREAT != 0 {
                        return EISDIR;
                    }
                    return open_directory(&key, flags);
                }
                if write {
                    return EROFS;
                }
                if flags & O_DIRECTORY != 0 {
                    return ENOTDIR;
                }
                if entry.is_regular_file() {
                    Kind::File(File { entry, offset: 0 })
                } else if entry.is_character_device() {
                    match entry.normalized_name() {
                        Some("dev/console") => Kind::Console(entry.mode()),
                        Some("dev/null") => Kind::Null,
                        _ => return ENODEV,
                    }
                } else {
                    return EINVAL;
                }
            }
            Ok(None) | Err(_) => {
                if !write && ramfs::is_directory(&key) {
                    // A directory that only exists because a file lives under it.
                    if flags & O_CREAT != 0 {
                        return EISDIR;
                    }
                    return open_directory(&key, flags);
                }
                if flags & O_CREAT == 0 {
                    return ENOENT;
                }
                if flags & O_DIRECTORY != 0 {
                    return ENOTDIR;
                }
                // The directory the file goes in has to exist, as on Linux.
                if !ramfs::is_directory(ramfs::parent(&key)) {
                    return ENOENT;
                }
                let slot = match ramfs::create(&key, permissions & 0o7777 & !super::cwd::mask()) {
                    Ok(slot) => slot,
                    Err(error) => return error,
                };
                Kind::Ram(RamHandle {
                    slot,
                    offset: 0,
                    read: mode != O_WRONLY,
                    write,
                    append: flags & O_APPEND != 0,
                })
            }
        }
    };
    install_descriptor(kind, flags)
}

/// Open a file of the disk. The mount is read only, so a request to write
/// reports `EROFS`, whether the file exists or not.
fn open_disk(path: &[u8], write: bool, flags: u64) -> i64 {
    use super::disk::{lookup, Lookup};
    if write {
        return EROFS;
    }
    // A directory of the archive is opened like one of the initramfs, and listed by
    // `getdents64` from the disk.
    if let Ok(key) = ramfs::key(path) {
        let relative = key
            .strip_prefix(b"disk")
            .map(|rest| rest.strip_prefix(b"/").unwrap_or(rest));
        if let Some(relative) = relative {
            if super::disk::is_directory(relative) {
                if flags & O_CREAT != 0 {
                    return EISDIR;
                }
                return open_directory(&key, flags);
            }
        }
    }
    match lookup(path) {
        Ok(file) => {
            if flags & O_DIRECTORY != 0 {
                return ENOTDIR;
            }
            install_descriptor(Kind::Disk(DiskHandle { file, offset: 0 }), flags)
        }
        Err(Lookup::Io) => EIO,
        Err(_) if flags & O_CREAT != 0 => EROFS,
        Err(_) => ENOENT,
    }
}

/// Open `kind` on the lowest free descriptor, with the status flags of `flags`.
fn install_descriptor(kind: Kind, flags: u64) -> i64 {
    let guard = lock();
    match guard.table.open(kind, flags) {
        Ok(descriptor) => i64::try_from(descriptor).unwrap_or(i64::MAX),
        Err(error) => error,
    }
}

/// Open the directory named `key` for `getdents64`.
fn open_directory(key: &[u8], flags: u64) -> i64 {
    if key.len() > MAX_DIR_PATH {
        return ENAMETOOLONG;
    }
    let mut prefix = [0u8; MAX_DIR_PATH];
    prefix[..key.len()].copy_from_slice(key);
    install_descriptor(
        Kind::Dir(DirHandle {
            prefix,
            length: key.len(),
            next: 0,
        }),
        flags,
    )
}

/// `getdents64`: write the next entries of a directory into `out` as
/// `struct linux_dirent64` records (inode, offset of the next record, length of
/// this one, type, the name and its NUL, padded to eight bytes), `.` and `..`
/// first. Returns the bytes written, and zero at the end.
pub fn getdents(descriptor: u64, out: &mut [u8]) -> i64 {
    let guard = lock();
    let Some(kind) = guard.table.kind(descriptor) else {
        return EBADF;
    };
    let Kind::Dir(mut handle) = kind else {
        return ENOTDIR;
    };
    let mut entries: Vec<(Vec<u8>, bool)> = Vec::new();
    entries.push((b".".to_vec(), true));
    entries.push((b"..".to_vec(), true));
    let key = &handle.prefix[..handle.length];
    match key.strip_prefix(b"disk") {
        // The mount: its names come from the disk, not from the archive of the boot.
        Some(rest) if rest.is_empty() || rest.starts_with(b"/") => {
            let relative = rest.strip_prefix(b"/").unwrap_or(rest);
            entries.extend(super::disk::children(relative));
        }
        _ if key == b"proc" || key.starts_with(b"proc/") => {
            entries.extend(procfs::entries(key));
        }
        _ => entries.extend(ramfs::children(key)),
    }
    let mut written = 0;
    while let Some((name, directory)) = entries.get(handle.next) {
        let record = (19 + name.len() + 1).next_multiple_of(8);
        if written + record > out.len() {
            if written == 0 {
                return EINVAL;
            }
            break;
        }
        let at = &mut out[written..written + record];
        at.fill(0);
        at[..8].copy_from_slice(&((handle.next as u64) + 2).to_le_bytes());
        at[8..16].copy_from_slice(&((handle.next as i64) + 1).to_le_bytes());
        at[16..18].copy_from_slice(&(record as u16).to_le_bytes());
        // 4 a directory, 10 a symbolic link, 8 a file.
        let mut whole = key.to_vec();
        if !whole.is_empty() {
            whole.push(b'/');
        }
        whole.extend_from_slice(name);
        at[18] = match () {
            () if *directory => 4,
            () if ramfs::link_of(&whole).is_some() => 10,
            () => 8,
        };
        at[19..19 + name.len()].copy_from_slice(name);
        written += record;
        handle.next += 1;
    }
    guard.table.update(descriptor, Kind::Dir(handle));
    i64::try_from(written).unwrap_or(i64::MAX)
}

/// `write`: send bytes to the console, discard them for `/dev/null`, or fill the
/// write end of a pipe, waiting for room unless the end is non blocking.
pub fn write(descriptor: u64, bytes: &[u8]) -> i64 {
    loop {
        let guard = lock();
        let Some(file) = guard.table.file(descriptor) else {
            return EBADF;
        };
        let kind = file.kind;
        return match kind {
            Kind::Local(_) => ENOTCONN,
            Kind::Datagram(socket) => {
                drop(guard);
                datagram_send(socket, None, bytes, file.nonblocking)
            }
            Kind::Console(_) => {
                // The serial line is slow and interrupts are off, so a shootdown
                // is answered between the chunks.
                for chunk in bytes.chunks(CONSOLE_CHUNK) {
                    crate::console::write_bytes(chunk);
                    crate::tlb::service_pending();
                }
                i64::try_from(bytes.len()).unwrap_or(i64::MAX)
            }
            Kind::Null | Kind::Zero | Kind::Random => {
                i64::try_from(bytes.len()).unwrap_or(i64::MAX)
            }
            Kind::PipeRead(_) | Kind::File(_) | Kind::Disk(_) | Kind::Dir(_) | Kind::Proc(..) => {
                EBADF
            }
            Kind::Epoll(_) => EINVAL,
            Kind::Ram(mut handle) => {
                if !handle.write {
                    return EBADF;
                }
                let at = if handle.append {
                    ramfs::size(handle.slot)
                } else {
                    handle.offset
                };
                match ramfs::write_at(handle.slot, at, bytes) {
                    Ok(count) => {
                        handle.offset = at + count;
                        guard.table.update(descriptor, Kind::Ram(handle));
                        i64::try_from(count).unwrap_or(i64::MAX)
                    }
                    Err(error) => error,
                }
            }
            Kind::Socket(index) => {
                // The socket path polls the card and can wait, so the table lock
                // must be gone before it runs.
                drop(guard);
                if let Err(error) = super::policy::check_socket_use(index, "write") {
                    return error;
                }
                match net::socket_type(index) {
                    Ok(net::SocketType::Stream) => match net::socket_send_stream(index, bytes) {
                        Ok(count) => i64::try_from(count).unwrap_or(i64::MAX),
                        Err(error) => super::syscall::socket_errno(error),
                    },
                    // A datagram socket is driven by `sendto`, not by `write`.
                    Ok(net::SocketType::Datagram) => EOPNOTSUPP,
                    Err(error) => super::syscall::socket_errno(error),
                }
            }
            Kind::PipeWrite(index) | Kind::Pair(_, index) => {
                if bytes.is_empty() {
                    return 0;
                }
                let Some(pipe) = &mut guard.table.pipes[index] else {
                    return EBADF;
                };
                if !pipe.read_open {
                    drop(guard);
                    // A signal that ends the process or runs a handler, and
                    // the error for a program that ignores it.
                    let _ = super::process::kill(super::process::current_pid(), SIGPIPE);
                    return EPIPE;
                }
                let room = PIPE_CAPACITY - pipe.length;
                // A short write goes in whole or waits.
                if room == 0 || (bytes.len() <= PIPE_BUF && room < bytes.len()) {
                    drop(guard);
                    if file.nonblocking {
                        return EAGAIN;
                    }
                    if super::syscall::interrupted() {
                        return EINTR;
                    }
                    super::syscall::sleep_nanoseconds(PIPE_WAIT_NS);
                    continue;
                }
                let count = room.min(bytes.len());
                let mut written = 0;
                while written < count {
                    // `pipe.length` already counts the bytes copied so far, so
                    // the write position is its sum with the read position.
                    let position = (pipe.read + pipe.length) % PIPE_CAPACITY;
                    let chunk = (PIPE_CAPACITY - position).min(count - written);
                    pipe.buffer[position..position + chunk]
                        .copy_from_slice(&bytes[written..written + chunk]);
                    pipe.length += chunk;
                    written += chunk;
                }
                i64::try_from(count).unwrap_or(i64::MAX)
            }
        };
    }
}

/// `read`: take bytes from a file, a pipe or the console.
///
/// A file read copies from the archive entry at the current offset and advances
/// it; reading at or past the end reports zero. The standard input is an empty
/// console and `/dev/null` has no data, so both report end of file. A read of an
/// empty pipe that something can still write to waits.
pub fn read(descriptor: u64, buffer: &mut [u8]) -> i64 {
    loop {
        let guard = lock();
        let Some(file) = guard.table.file(descriptor) else {
            return EBADF;
        };
        let kind = file.kind;
        return match kind {
            Kind::Console(_) if super::tty::enabled() => {
                drop(guard);
                super::tty::read(buffer, file.nonblocking)
            }
            Kind::Console(_) | Kind::Null => 0,
            Kind::Zero => {
                buffer.fill(0);
                i64::try_from(buffer.len()).unwrap_or(i64::MAX)
            }
            Kind::Random => {
                random(buffer);
                i64::try_from(buffer.len()).unwrap_or(i64::MAX)
            }
            Kind::PipeWrite(_) => EBADF,
            Kind::Local(_) => ENOTCONN,
            Kind::Datagram(socket) => {
                drop(guard);
                datagram_receive(socket, buffer, file.nonblocking, false)
                    .map_or_else(|error| error, |(count, ..)| count as i64)
            }
            Kind::Epoll(_) => EINVAL,
            Kind::Dir(_) => EISDIR,
            Kind::Ram(mut handle) => {
                if !handle.read {
                    return EBADF;
                }
                let count = ramfs::read_at(handle.slot, handle.offset, buffer);
                handle.offset += count;
                guard.table.update(descriptor, Kind::Ram(handle));
                i64::try_from(count).unwrap_or(i64::MAX)
            }
            Kind::Socket(index) => {
                // The socket path polls the card and can wait, so the table lock
                // must be gone before it runs.
                drop(guard);
                if let Err(error) = super::policy::check_socket_use(index, "read") {
                    return error;
                }
                match net::socket_type(index) {
                    Ok(net::SocketType::Stream) => {
                        match net::socket_receive_stream(index, buffer) {
                            Ok(Some(count)) => i64::try_from(count).unwrap_or(i64::MAX),
                            Ok(None) => EAGAIN,
                            Err(error) => super::syscall::socket_errno(error),
                        }
                    }
                    // A datagram socket is read with `recvfrom`, not with `read`.
                    Ok(net::SocketType::Datagram) => EOPNOTSUPP,
                    Err(error) => super::syscall::socket_errno(error),
                }
            }
            Kind::PipeRead(pipe_index) | Kind::Pair(pipe_index, _) => {
                let Some(pipe) = &mut guard.table.pipes[pipe_index] else {
                    return EBADF;
                };
                if buffer.is_empty() {
                    return 0;
                }
                if pipe.length == 0 {
                    if !pipe.write_open {
                        return 0;
                    }
                    drop(guard);
                    if file.nonblocking {
                        return EAGAIN;
                    }
                    if super::syscall::interrupted() {
                        return EINTR;
                    }
                    super::syscall::sleep_nanoseconds(PIPE_WAIT_NS);
                    continue;
                }
                let count = pipe.length.min(buffer.len());
                let mut taken = 0;
                while taken < count {
                    let position = (pipe.read + taken) % PIPE_CAPACITY;
                    let chunk = (PIPE_CAPACITY - position).min(count - taken);
                    buffer[taken..taken + chunk]
                        .copy_from_slice(&pipe.buffer[position..position + chunk]);
                    taken += chunk;
                }
                pipe.read = (pipe.read + count) % PIPE_CAPACITY;
                pipe.length -= count;
                pipe.taken += count as u64;
                let taken = pipe.taken;
                guard.table.discard(pipe_index, taken);
                i64::try_from(count).unwrap_or(i64::MAX)
            }
            Kind::Disk(handle) => {
                // The read waits for the controller, so the table lock goes first.
                drop(guard);
                match super::disk::read_at(&handle.file, handle.offset, buffer) {
                    Ok(count) => {
                        let guard = lock();
                        if let Some(Kind::Disk(mut current)) = guard.table.kind(descriptor) {
                            current.offset = handle.offset + count as u64;
                            guard.table.update(descriptor, Kind::Disk(current));
                        }
                        i64::try_from(count).unwrap_or(i64::MAX)
                    }
                    Err(_) => EIO,
                }
            }
            Kind::Proc(file, at) => {
                let count = procfs::read(file, at, buffer);
                guard.table.update(descriptor, Kind::Proc(file, at + count));
                i64::try_from(count).unwrap_or(i64::MAX)
            }
            Kind::File(mut file) => {
                let remaining = file.entry.data().get(file.offset..).unwrap_or(&[]);
                let count = remaining.len().min(buffer.len());
                // As for the console: a large file is a long copy.
                for (to, from) in buffer[..count]
                    .chunks_mut(FILE_CHUNK)
                    .zip(remaining.chunks(FILE_CHUNK))
                {
                    to.copy_from_slice(&from[..to.len()]);
                    crate::tlb::service_pending();
                }
                file.offset += count;
                guard.table.update(descriptor, Kind::File(file));
                i64::try_from(count).unwrap_or(i64::MAX)
            }
        };
    }
}

/// `pread64`: read from `offset` of a file and leave the offset of the
/// descriptor where it was. Only what can seek can be read this way.
pub fn read_at(descriptor: u64, buffer: &mut [u8], offset: u64) -> i64 {
    let guard = lock();
    let Some(kind) = guard.table.kind(descriptor) else {
        return EBADF;
    };
    let Ok(start) = usize::try_from(offset) else {
        return EINVAL;
    };
    match kind {
        Kind::File(file) => {
            let rest = file.entry.data().get(start..).unwrap_or(&[]);
            let count = rest.len().min(buffer.len());
            buffer[..count].copy_from_slice(&rest[..count]);
            i64::try_from(count).unwrap_or(i64::MAX)
        }
        Kind::Ram(handle) if handle.read => {
            let count = ramfs::read_at(handle.slot, start, buffer);
            i64::try_from(count).unwrap_or(i64::MAX)
        }
        Kind::Ram(_) => EBADF,
        Kind::Disk(handle) => {
            // As in `read`: the controller is waited for without the table lock.
            drop(guard);
            match super::disk::read_at(&handle.file, offset, buffer) {
                Ok(count) => i64::try_from(count).unwrap_or(i64::MAX),
                Err(_) => EIO,
            }
        }
        Kind::Proc(file, _) => i64::try_from(procfs::read(file, start, buffer)).unwrap_or(i64::MAX),
        Kind::Dir(_) => EISDIR,
        _ => ESPIPE,
    }
}

/// `pwrite64`: write at `offset` of a file and leave the offset of the
/// descriptor where it was. As on Linux, a descriptor that appends writes at the
/// end whatever the offset says.
pub fn write_at(descriptor: u64, bytes: &[u8], offset: u64, noappend: bool) -> i64 {
    let guard = lock();
    let Some(kind) = guard.table.kind(descriptor) else {
        return EBADF;
    };
    let Ok(start) = usize::try_from(offset) else {
        return EINVAL;
    };
    match kind {
        Kind::Ram(handle) if handle.write => {
            let at = if handle.append && !noappend {
                ramfs::size(handle.slot)
            } else {
                start
            };
            match ramfs::write_at(handle.slot, at, bytes) {
                Ok(count) => i64::try_from(count).unwrap_or(i64::MAX),
                Err(error) => error,
            }
        }
        Kind::Null | Kind::Zero | Kind::Random => i64::try_from(bytes.len()).unwrap_or(i64::MAX),
        Kind::Console(_)
        | Kind::PipeRead(_)
        | Kind::PipeWrite(_)
        | Kind::Pair(..)
        | Kind::Socket(_) => ESPIPE,
        _ => EBADF,
    }
}

/// `ftruncate`: change the length of a file open for writing.
pub fn truncate_descriptor(descriptor: u64, length: usize) -> i64 {
    let guard = lock();
    match guard.table.kind(descriptor) {
        None => EBADF,
        Some(Kind::Ram(handle)) if handle.write => match ramfs::resize(handle.slot, length) {
            Ok(()) => 0,
            Err(error) => error,
        },
        Some(_) => EINVAL,
    }
}

/// `truncate`: change the length of the file named `path`.
pub fn truncate(path: &[u8], length: usize) -> i64 {
    let Ok(key) = ramfs::key(path) else {
        return ENOENT;
    };
    let disk = on_disk(path);
    let _names = ramfs::lock_names();
    if let Some(slot) = ramfs::find(&key) {
        return match ramfs::resize(slot, length) {
            Ok(()) => 0,
            Err(error) => error,
        };
    }
    if ramfs::is_directory(&key) {
        return EISDIR;
    }
    if exists(path, &key, disk) {
        EROFS
    } else {
        ENOENT
    }
}

/// `fsync` and `fdatasync`. Nothing Rabbit writes leaves memory, so a file has
/// nothing to wait for; what is no file cannot be synchronised.
pub fn sync(descriptor: u64) -> i64 {
    match lock().table.kind(descriptor) {
        None => EBADF,
        Some(Kind::Ram(_) | Kind::File(_) | Kind::Dir(_) | Kind::Disk(_)) => 0,
        // As on Linux, a file of `/proc` has nothing to synchronise.
        Some(Kind::Proc(..)) => EINVAL,
        Some(_) => EINVAL,
    }
}

/// `lseek`: move the offset of a file descriptor.
///
/// Only archive entries can seek; the console, `/dev/null` and the pipes report
/// `ESPIPE`. The new offset is relative to the start, the current offset or the
/// end of the file, and a negative result is rejected with `EINVAL`. Seeking
/// past the end is allowed, like Linux, and the next read reports zero.
pub fn seek(descriptor: u64, offset: i64, whence: u64) -> i64 {
    let guard = lock();
    let Some(kind) = guard.table.kind(descriptor) else {
        return EBADF;
    };
    if let Kind::Ram(mut handle) = kind {
        let base: i128 = match whence {
            SEEK_SET => 0,
            SEEK_CUR => handle.offset as i128,
            SEEK_END => ramfs::size(handle.slot) as i128,
            _ => return EINVAL,
        };
        let target = base + i128::from(offset);
        let Ok(target) = usize::try_from(target) else {
            return EINVAL;
        };
        handle.offset = target;
        guard.table.update(descriptor, Kind::Ram(handle));
        return i64::try_from(target).unwrap_or(i64::MAX);
    }
    if let Kind::Proc(file, at) = kind {
        // The size is not known before the file is made, as on Linux.
        let base: i128 = match whence {
            SEEK_SET => 0,
            SEEK_CUR => at as i128,
            _ => return EINVAL,
        };
        let Ok(target) = usize::try_from(base + i128::from(offset)) else {
            return EINVAL;
        };
        guard.table.update(descriptor, Kind::Proc(file, target));
        return i64::try_from(target).unwrap_or(i64::MAX);
    }
    if let Kind::Disk(mut handle) = kind {
        let base: i128 = match whence {
            SEEK_SET => 0,
            SEEK_CUR => handle.offset as i128,
            SEEK_END => handle.file.size as i128,
            _ => return EINVAL,
        };
        let target = base + i128::from(offset);
        let Ok(target) = u64::try_from(target) else {
            return EINVAL;
        };
        handle.offset = target;
        guard.table.update(descriptor, Kind::Disk(handle));
        return i64::try_from(target).unwrap_or(i64::MAX);
    }
    let Kind::File(mut file) = kind else {
        return ESPIPE;
    };
    let base: i128 = match whence {
        SEEK_SET => 0,
        SEEK_CUR => file.offset as i128,
        SEEK_END => file.entry.data().len() as i128,
        _ => return EINVAL,
    };
    let target = base + i128::from(offset);
    if target < 0 {
        return EINVAL;
    }
    let Ok(target) = usize::try_from(target) else {
        return EINVAL;
    };
    file.offset = target;
    guard.table.update(descriptor, Kind::File(file));
    i64::try_from(target).unwrap_or(i64::MAX)
}

/// Physical address and length of the file behind a descriptor.
///
/// `mmap` uses it to point the page table entry at the archive bytes instead
/// of copying them. The entry data comes from reserved module memory, so the
/// address is stable and through the direct map. A descriptor that is not a
/// regular file reports `ENODEV`.
pub fn file_backing(descriptor: u64) -> Result<(u64, u64), i64> {
    let guard = lock();
    let Some(kind) = guard.table.kind(descriptor) else {
        return Err(EBADF);
    };
    let Kind::File(file) = kind else {
        return Err(ENODEV);
    };
    let data = file.entry.data();
    let Some(physical) = virt_to_phys(data.as_ptr() as u64) else {
        return Err(ENODEV);
    };
    Ok((physical, data.len() as u64))
}

/// What a record lock is on, and what decides how it may be taken.
pub struct Lockable {
    pub file: u64,
    pub readable: bool,
    pub writable: bool,
    /// Where `SEEK_CUR` and `SEEK_END` count from.
    pub offset: u64,
    pub size: u64,
}

/// The number that tells a file from the others, for those that can be locked.
fn file_number(kind: Kind) -> Option<u64> {
    match kind {
        Kind::Ram(handle) => Some(STORE_INODE + handle.slot as u64),
        Kind::File(file) => Some(archive_inode(&file.entry)),
        _ => None,
    }
}

/// What a lock on `descriptor` is about.
pub fn lockable(descriptor: u64) -> Result<Lockable, i64> {
    let kind = lock().table.kind(descriptor).ok_or(EBADF)?;
    let file = file_number(kind).ok_or(EINVAL)?;
    Ok(match kind {
        Kind::Ram(handle) => Lockable {
            file,
            readable: handle.read,
            writable: handle.write,
            offset: handle.offset as u64,
            size: ramfs::size(handle.slot) as u64,
        },
        Kind::File(open) => Lockable {
            file,
            readable: true,
            writable: false,
            offset: open.offset as u64,
            size: open.entry.data().len() as u64,
        },
        _ => return Err(EINVAL),
    })
}

/// Whether `descriptor` is a file of the writable store, open for reading.
pub fn is_own_file(descriptor: u64) -> Result<bool, i64> {
    match lock().table.kind(descriptor) {
        None => Err(EBADF),
        Some(Kind::Ram(handle)) if handle.read => Ok(true),
        Some(Kind::Ram(_)) => Err(EACCES),
        Some(_) => Ok(false),
    }
}

/// The slot of the store `descriptor` reads, and whether it may write to it.
pub fn own_file(descriptor: u64) -> Option<(usize, bool)> {
    match lock().table.kind(descriptor) {
        Some(Kind::Ram(handle)) if handle.read => Some((handle.slot, handle.write)),
        _ => None,
    }
}

/// Send on a datagram socket, waiting for room unless it does not block.
pub fn datagram_send(socket: usize, to: Option<Name>, bytes: &[u8], nonblocking: bool) -> i64 {
    if bytes.len() > super::dgram::MESSAGE {
        return EMSGSIZE;
    }
    loop {
        if let Some(sent) = super::dgram::send(socket, to, bytes) {
            return sent;
        }
        if nonblocking {
            return EAGAIN;
        }
        if super::syscall::interrupted() {
            return EINTR;
        }
        super::syscall::sleep_nanoseconds(PIPE_WAIT_NS);
    }
}

/// Receive from a datagram socket: what was copied, how long the message was and
/// who sent it.
pub fn datagram_receive(
    socket: usize,
    buffer: &mut [u8],
    nonblocking: bool,
    keep: bool,
) -> Result<(usize, usize, Option<Name>), i64> {
    loop {
        if let Some(taken) = super::dgram::receive(socket, buffer, keep) {
            return Ok(taken);
        }
        if nonblocking {
            return Err(EAGAIN);
        }
        if super::syscall::interrupted() {
            return Err(EINTR);
        }
        super::syscall::sleep_nanoseconds(PIPE_WAIT_NS);
    }
}

/// The datagram socket behind `descriptor` and whether it does not block.
pub fn datagram_of(descriptor: u64) -> Option<(usize, bool)> {
    match lock().table.file(descriptor) {
        Some(OpenFile {
            kind: Kind::Datagram(socket),
            nonblocking,
            ..
        }) => Some((socket, nonblocking)),
        _ => None,
    }
}

/// `socket` of the local family with datagrams.
pub fn datagram_socket(flags: u64) -> i64 {
    let socket = match super::dgram::create() {
        Ok(socket) => socket,
        Err(error) => return error,
    };
    let opened = lock().table.open(Kind::Datagram(socket), flags);
    match opened {
        Ok(descriptor) => descriptor as i64,
        Err(error) => {
            super::dgram::destroy(socket);
            error
        }
    }
}

/// `socketpair` of datagrams.
pub fn datagram_pair(flags: u64) -> Result<(u64, u64), i64> {
    let one = datagram_socket(flags);
    if one < 0 {
        return Err(one);
    }
    let other = datagram_socket(flags);
    if other < 0 {
        close(one as u64);
        return Err(other);
    }
    if let (Some((first, _)), Some((second, _))) =
        (datagram_of(one as u64), datagram_of(other as u64))
    {
        super::dgram::join(first, second);
    }
    Ok((one as u64, other as u64))
}

/// `socket` of the local family.
pub fn local_socket(flags: u64) -> i64 {
    let guard = lock();
    let Some(free) = guard.table.locals.iter().position(Option::is_none) else {
        return ENFILE;
    };
    match guard.table.open(Kind::Local(free), flags) {
        Ok(descriptor) => {
            guard.table.locals[free] = Some(Local {
                name: None,
                listening: false,
                waiting: [(0, 0); BACKLOG],
                queued: 0,
            });
            descriptor as i64
        }
        Err(error) => error,
    }
}

/// The local socket behind `descriptor`, if it is one that is not connected.
pub fn local_of(descriptor: u64) -> Option<usize> {
    match lock().table.kind(descriptor) {
        Some(Kind::Local(local)) => Some(local),
        _ => None,
    }
}

/// The name of the local socket `local`.
pub fn local_name(local: usize) -> Option<Name> {
    lock().table.locals[local].and_then(|local| local.name)
}

/// Give the socket `local` the name `name`. A path is in the store already, made
/// for this call, so whoever had the name before loses it.
pub fn local_bind(local: usize, name: Name) -> i64 {
    let guard = lock();
    if guard.table.locals[local].is_none_or(|local| local.name.is_some()) {
        return EINVAL;
    }
    let is_path = name.bytes[0] != 0;
    for other in guard.table.locals.iter_mut().flatten() {
        if other.name == Some(name) {
            if !is_path {
                return EADDRINUSE;
            }
            other.name = None;
        }
    }
    if let Some(local) = &mut guard.table.locals[local] {
        local.name = Some(name);
    }
    0
}

/// `listen` on a bound local socket.
pub fn local_listen(local: usize) -> i64 {
    match &mut lock().table.locals[local] {
        Some(local) if local.name.is_some() => {
            local.listening = true;
            0
        }
        _ => EINVAL,
    }
}

/// `connect`: the socket behind `descriptor` becomes an end of two pipes, and
/// the other end waits on the listener for its `accept`.
pub fn local_connect(descriptor: u64, name: &Name) -> i64 {
    // Outside the lock, as in `create_pipe`.
    let (first, second) = match new_pipe().and_then(|first| Ok((first, new_pipe()?))) {
        Ok(pipes) => pipes,
        Err(error) => return error,
    };
    let guard = lock();
    let Some(file) = guard.table.file_index(descriptor) else {
        return EBADF;
    };
    let Some(Kind::Local(client)) = guard.table.kind(descriptor) else {
        return EISCONN;
    };
    let listener =
        guard.table.locals.iter().position(|local| {
            local.is_some_and(|local| local.listening && local.name == Some(*name))
        });
    let Some(listener) = listener else {
        return ECONNREFUSED;
    };
    if guard.table.locals[listener].is_some_and(|local| local.queued == BACKLOG) {
        return EAGAIN;
    }
    // As on Linux. Those who wait on it would be left with nobody to accept.
    if guard.table.locals[client].is_some_and(|local| local.listening) {
        return EINVAL;
    }
    let mut free = guard
        .table
        .pipes
        .iter()
        .enumerate()
        .filter(|(_, pipe)| pipe.is_none())
        .map(|(index, _)| index);
    let (Some(there), Some(back)) = (free.next(), free.next()) else {
        return ENFILE;
    };
    drop(free);
    guard.table.pipes[there] = Some(first);
    guard.table.pipes[back] = Some(second);
    if let Some(local) = &mut guard.table.locals[listener] {
        local.waiting[local.queued] = (there, back);
        local.queued += 1;
    }
    if let Some(open) = &mut guard.table.files[file] {
        open.kind = Kind::Pair(back, there);
    }
    guard.table.locals[client] = None;
    0
}

/// `accept`: the oldest connection that waits, as a new descriptor. Waits for one
/// unless the listener does not block.
pub fn local_accept(descriptor: u64, flags: u64) -> i64 {
    loop {
        let guard = lock();
        let Some(file) = guard.table.file(descriptor) else {
            return EBADF;
        };
        let Kind::Local(listener) = file.kind else {
            return EINVAL;
        };
        let Some(local) = guard.table.locals[listener].filter(|local| local.listening) else {
            return EINVAL;
        };
        if local.queued != 0 {
            let (reads, writes) = local.waiting[0];
            return match guard.table.open(Kind::Pair(reads, writes), flags) {
                Ok(accepted) => {
                    if let Some(local) = &mut guard.table.locals[listener] {
                        local.waiting.copy_within(1.., 0);
                        local.queued -= 1;
                    }
                    accepted as i64
                }
                Err(error) => error,
            };
        }
        let nonblocking = file.nonblocking;
        drop(guard);
        if nonblocking {
            return EAGAIN;
        }
        if super::syscall::interrupted() {
            return EINTR;
        }
        super::syscall::sleep_nanoseconds(PIPE_WAIT_NS);
    }
}

/// `sendmsg` of files over a `socketpair`: all of `bytes` goes in at once, with
/// the files of `descriptors` beside its first byte.
pub fn send_files(descriptor: u64, bytes: &[u8], descriptors: &[u64], dontwait: bool) -> i64 {
    loop {
        let guard = lock();
        let Some(file) = guard.table.file(descriptor) else {
            return EBADF;
        };
        let Kind::Pair(_, writes) = file.kind else {
            return ENOTSOCK;
        };
        let mut files = [0; MAX_PASSED];
        for (held, &sent) in files.iter_mut().zip(descriptors) {
            let Some(index) = guard.table.file_index(sent) else {
                return EBADF;
            };
            // A socket of the card is closed outside this lock, which a file
            // dropped on the way could not do.
            if matches!(guard.table.kind(sent), Some(Kind::Socket(_))) {
                return EOPNOTSUPP;
            }
            *held = index;
        }
        let free = guard.table.passed.iter().position(Option::is_none);
        let Some(pipe) = &mut guard.table.pipes[writes] else {
            return EPIPE;
        };
        if !pipe.read_open {
            drop(guard);
            return EPIPE;
        }
        let room = PIPE_CAPACITY - pipe.length;
        let Some(free) = free.filter(|_| room >= bytes.len()) else {
            drop(guard);
            if file.nonblocking || dontwait {
                return EAGAIN;
            }
            if super::syscall::interrupted() {
                return EINTR;
            }
            super::syscall::sleep_nanoseconds(PIPE_WAIT_NS);
            continue;
        };
        let at = pipe.taken + pipe.length as u64;
        for &byte in bytes {
            pipe.buffer[(pipe.read + pipe.length) % PIPE_CAPACITY] = byte;
            pipe.length += 1;
        }
        for &index in &files[..descriptors.len()] {
            if let Some(held) = &mut guard.table.files[index] {
                held.references += 1;
            }
        }
        guard.table.passed[free] = Some(Passed {
            pipe: writes,
            at,
            end: at + bytes.len() as u64,
            files,
            count: descriptors.len(),
        });
        return bytes.len() as i64;
    }
}

/// What a `recvmsg` of a `socketpair` took.
pub struct Received {
    pub length: usize,
    pub descriptors: [u64; MAX_PASSED],
    pub count: usize,
    /// Some of the files had no room and were closed.
    pub truncated: bool,
}

/// `recvmsg` of a `socketpair`: bytes, and the files that came with them, at
/// most `room` of them. As on Linux it takes no bytes past a message with
/// files.
pub fn receive_files(
    descriptor: u64,
    buffer: &mut [u8],
    room: usize,
    close_on_exec: bool,
    dontwait: bool,
) -> Result<Received, i64> {
    let mut received = Received {
        length: 0,
        descriptors: [0; MAX_PASSED],
        count: 0,
        truncated: false,
    };
    loop {
        let guard = lock();
        let Some(file) = guard.table.file(descriptor) else {
            return Err(EBADF);
        };
        let Kind::Pair(reads, _) = file.kind else {
            return Err(ENOTSOCK);
        };
        let Some(pipe) = &guard.table.pipes[reads] else {
            return Err(EBADF);
        };
        if pipe.length == 0 {
            if !pipe.write_open || buffer.is_empty() {
                return Ok(received);
            }
            drop(guard);
            if file.nonblocking || dontwait {
                return Err(EAGAIN);
            }
            if super::syscall::interrupted() {
                return Err(EINTR);
            }
            super::syscall::sleep_nanoseconds(PIPE_WAIT_NS);
            continue;
        }
        let start = pipe.taken;
        let mut count = pipe.length.min(buffer.len());
        // The oldest message with files that is not read yet.
        let first = guard
            .table
            .passed
            .iter()
            .enumerate()
            .filter_map(|(index, passed)| passed.map(|passed| (index, passed)))
            .filter(|(_, passed)| passed.pipe == reads)
            .min_by_key(|(_, passed)| passed.at);
        if let Some((_, passed)) = first {
            count = count.min(usize::try_from(passed.end - start).unwrap_or(usize::MAX));
        }
        if let Some(pipe) = &mut guard.table.pipes[reads] {
            for byte in &mut buffer[..count] {
                *byte = pipe.buffer[pipe.read];
                pipe.read = (pipe.read + 1) % PIPE_CAPACITY;
                pipe.length -= 1;
            }
            pipe.taken += count as u64;
        }
        received.length = count;
        let due = first.filter(|(_, passed)| passed.at < start + count as u64);
        if let Some(passed) = due.and_then(|(index, _)| guard.table.passed[index].take()) {
            for &index in &passed.files[..passed.count] {
                let free = guard.table.free_from(0).filter(|_| received.count < room);
                match free {
                    Some(descriptor) => {
                        guard.table.attach(descriptor, index, close_on_exec);
                        received.descriptors[received.count] = descriptor as u64;
                        received.count += 1;
                    }
                    None => received.truncated = true,
                }
                // The reference it held on the way.
                let _ = guard.table.drop_reference(index);
            }
            // One that found no room may have been the last way to others.
            guard.table.collect();
        }
        return Ok(received);
    }
}

/// Whether `descriptor` is the console and there is a terminal on it.
pub fn is_terminal(descriptor: u64) -> bool {
    super::tty::enabled() && matches!(lock().table.kind(descriptor), Some(Kind::Console(_)))
}

/// Whether `descriptor` is an end of a `socketpair`.
pub fn is_pair(descriptor: u64) -> bool {
    matches!(lock().table.kind(descriptor), Some(Kind::Pair(..)))
}

/// `socketpair`: two connected local stream sockets, which are two pipes, one
/// for each way. Returns the two descriptors.
pub fn pair(flags: u64) -> Result<(u64, u64), i64> {
    let (first, second) = (new_pipe()?, new_pipe()?);
    let guard = lock();
    let mut free = guard
        .table
        .pipes
        .iter()
        .enumerate()
        .filter(|(_, pipe)| pipe.is_none())
        .map(|(index, _)| index);
    let (there, back) = match (free.next(), free.next()) {
        (Some(there), Some(back)) => (there, back),
        _ => return Err(ENFILE),
    };
    drop(free);
    guard.table.pipes[there] = Some(first);
    guard.table.pipes[back] = Some(second);
    let one = match guard.table.open(Kind::Pair(there, back), flags) {
        Ok(one) => one,
        Err(error) => {
            guard.table.pipes[there] = None;
            guard.table.pipes[back] = None;
            return Err(error);
        }
    };
    match guard.table.open(Kind::Pair(back, there), flags) {
        Ok(other) => Ok((one as u64, other as u64)),
        Err(error) => {
            // Closing the first end frees neither pipe: the other end is not
            // there to close its side of them.
            let slot = super::process::current_slot();
            let _ = guard.table.detach(slot, one);
            guard.table.pipes[there] = None;
            guard.table.pipes[back] = None;
            Err(error)
        }
    }
}

/// `close`: release one descriptor.
///
/// What it named is released only when no descriptor of any process names it
/// any more.
pub fn close(descriptor: u64) -> i64 {
    let release = {
        let guard = lock();
        match usize::try_from(descriptor) {
            Ok(index) if index < MAX_DESCRIPTORS => {
                guard.table.detach(super::process::current_slot(), index)
            }
            _ => None,
        }
    };
    match release {
        Some(release) => {
            release.finish();
            0
        }
        None => EBADF,
    }
}

/// `dup` and `F_DUPFD`: duplicate a descriptor at the lowest free number from
/// `minimum`.
pub fn dup(descriptor: u64, minimum: u64, close_on_exec: bool) -> i64 {
    let Ok(minimum) = usize::try_from(minimum) else {
        return EINVAL;
    };
    if minimum >= MAX_DESCRIPTORS {
        return EINVAL;
    }
    let guard = lock();
    let Some(file) = guard.table.file_index(descriptor) else {
        return EBADF;
    };
    let Some(index) = guard.table.free_from(minimum) else {
        return EMFILE;
    };
    guard.table.attach(index, file, close_on_exec);
    i64::try_from(index).unwrap_or(i64::MAX)
}

/// `dup2` and `dup3`: duplicate a descriptor at an exact number, closing what
/// was there. With `dup2` the same number is left as it is.
pub fn dup_to(descriptor: u64, target: u64, close_on_exec: bool) -> i64 {
    let Ok(target) = usize::try_from(target) else {
        return EBADF;
    };
    if target >= MAX_DESCRIPTORS {
        return EBADF;
    }
    let release = {
        let guard = lock();
        let Some(file) = guard.table.file_index(descriptor) else {
            return EBADF;
        };
        if usize::try_from(descriptor).ok() == Some(target) {
            return i64::try_from(target).unwrap_or(i64::MAX);
        }
        // Held while the target goes, which can name the same open file.
        if let Some(open) = &mut guard.table.files[file] {
            open.references += 1;
        }
        let release = guard.table.detach(super::process::current_slot(), target);
        guard.table.attach(target, file, close_on_exec);
        // The attach counted the descriptor; the hold goes.
        let _ = guard.table.drop_reference(file);
        release
    };
    if let Some(release) = release {
        release.finish();
    }
    i64::try_from(target).unwrap_or(i64::MAX)
}

/// An empty pipe. Its buffer is taken before the table is locked.
fn new_pipe() -> Result<Pipe, i64> {
    // A request this large may fail with memory left but no run of pages: the program is told.
    let mut buffer = alloc::vec::Vec::new();
    buffer
        .try_reserve_exact(PIPE_CAPACITY)
        .map_err(|_| ENOMEM)?;
    buffer.resize(PIPE_CAPACITY, 0u8);
    let buffer = buffer.into_boxed_slice();
    Ok(Pipe {
        buffer,
        read: 0,
        length: 0,
        read_open: true,
        write_open: true,
        taken: 0,
    })
}

/// `pipe2`: create a pipe and return its read and write descriptors.
pub fn create_pipe(flags: u64) -> Result<(u64, u64), i64> {
    // The buffer is allocated outside the lock, which the allocator is not to
    // be taken under.
    let made = new_pipe()?;
    let guard = lock();
    let pipe = guard
        .table
        .pipes
        .iter()
        .position(Option::is_none)
        .ok_or(ENFILE)?;
    guard.table.pipes[pipe] = Some(made);
    let read = match guard.table.open(Kind::PipeRead(pipe), flags) {
        Ok(read) => read,
        Err(error) => {
            guard.table.pipes[pipe] = None;
            return Err(error);
        }
    };
    let write = match guard.table.open(Kind::PipeWrite(pipe), flags) {
        Ok(write) => write,
        Err(error) => {
            // A pipe is not a socket, so nothing is left to do outside.
            let _ = guard.table.detach(super::process::current_slot(), read);
            guard.table.pipes[pipe] = None;
            return Err(error);
        }
    };
    Ok((read as u64, write as u64))
}

/// `fcntl`: descriptor and status flags, duplication, and nothing else.
pub fn fcntl(descriptor: u64, command: u64, argument: u64) -> i64 {
    match command {
        F_DUPFD => dup(descriptor, argument, false),
        F_DUPFD_CLOEXEC => dup(descriptor, argument, true),
        _ => {
            let guard = lock();
            let Some(index) = guard.table.file_index(descriptor) else {
                return EBADF;
            };
            let slot = super::process::current_slot();
            // `file_index` took it, so the number is in the table.
            match command {
                F_GETFD => i64::from(guard.table.close_on_exec[slot].has(descriptor as usize)),
                F_SETFD => {
                    guard.table.close_on_exec[slot]
                        .set(descriptor as usize, argument & FD_CLOEXEC != 0);
                    0
                }
                F_SETFL => {
                    if let Some(file) = &mut guard.table.files[index] {
                        file.nonblocking = argument & O_NONBLOCK != 0;
                        if let Kind::Ram(handle) = &mut file.kind {
                            handle.append = argument & O_APPEND != 0;
                        }
                    }
                    0
                }
                F_GETFL => {
                    let Some(file) = guard.table.files[index] else {
                        return EBADF;
                    };
                    let status = match file.kind {
                        Kind::Ram(handle) => {
                            let access = match (handle.read, handle.write) {
                                (true, true) => 2,
                                (false, true) => O_WRONLY,
                                _ => 0,
                            };
                            access | if handle.append { O_APPEND } else { 0 }
                        }
                        Kind::PipeWrite(_) => O_WRONLY,
                        Kind::Pair(..) | Kind::Epoll(_) | Kind::Local(_) | Kind::Datagram(_) => 2,
                        Kind::Socket(_) => 2,
                        Kind::Console(_)
                        | Kind::Null
                        | Kind::Zero
                        | Kind::Random
                        | Kind::File(_)
                        | Kind::Disk(_)
                        | Kind::Dir(_)
                        | Kind::Proc(..)
                        | Kind::PipeRead(_) => 0,
                    };
                    let nonblocking = if file.nonblocking { O_NONBLOCK } else { 0 };
                    (status | nonblocking) as i64
                }
                _ => EINVAL,
            }
        }
    }
}

/// `fstat`: describe one descriptor.
pub fn stat(descriptor: u64) -> Result<[u8; STAT_SIZE], i64> {
    let guard = lock();
    let Some(kind) = guard.table.kind(descriptor) else {
        return Err(EBADF);
    };
    let (mode, size, inode) = match kind {
        Kind::Null => return Ok(device_block(1 << 8 | 3)),
        Kind::Zero => return Ok(device_block(1 << 8 | 5)),
        Kind::Random => return Ok(device_block(1 << 8 | 9)),
        Kind::Console(mode) => (mode, 0, 1),
        Kind::PipeRead(pipe) | Kind::PipeWrite(pipe) => (S_IFIFO | 0o600, 0, 2 + pipe as u64),
        Kind::Pair(reads, _) => (S_IFSOCK | 0o600, 0, 2 + reads as u64),
        Kind::Local(local) => (S_IFSOCK | 0o600, 0, 200 + local as u64),
        Kind::Datagram(socket) => (S_IFSOCK | 0o600, 0, 300 + socket as u64),
        // No kind of file, as Linux says of one.
        Kind::Epoll(set) => (0o600, 0, 48 + set as u64),
        Kind::Proc(..) => (S_IFREG | 0o444, 0, PROC_INODE),
        Kind::File(file) => (
            file.entry.mode(),
            file.entry.data().len() as u64,
            archive_inode(&file.entry),
        ),
        Kind::Disk(handle) => (
            handle.file.mode,
            handle.file.size,
            DISK_INODE + handle.file.start,
        ),
        Kind::Ram(handle) => {
            let mut block = stat_block(
                S_IFREG,
                ramfs::links(handle.slot),
                ramfs::size(handle.slot) as u64,
                STORE_INODE + handle.slot as u64,
            );
            put_store(&mut block, handle.slot);
            return Ok(block);
        }
        Kind::Dir(handle) => (
            S_IFDIR | 0o755,
            0,
            directory_inode(&handle.prefix[..handle.length]),
        ),
        Kind::Socket(socket) => (S_IFSOCK | 0o600, 0, 32 + socket as u64),
    };
    Ok(stat_block(mode, 1, size, inode))
}

/// The directory a descriptor is open on, as a key.
pub fn directory_of(descriptor: u64) -> Result<Vec<u8>, i64> {
    let guard = lock();
    match guard.table.kind(descriptor) {
        Some(Kind::Dir(handle)) => Ok(handle.prefix[..handle.length].to_vec()),
        Some(_) => Err(ENOTDIR),
        None => Err(EBADF),
    }
}

/// `mkdir` in the writable store.
pub fn make_directory(path: &[u8], permissions: u32) -> i64 {
    let Ok(key) = ramfs::key(path) else {
        return ENOENT;
    };
    let disk = on_disk(path);
    let _names = ramfs::lock_names();
    if exists(path, &key, disk) {
        return EEXIST;
    }
    if !ramfs::is_directory(ramfs::parent(&key)) {
        return ENOENT;
    }
    match ramfs::make_directory(&key, permissions & 0o1777 & !super::cwd::mask()) {
        Ok(()) => 0,
        Err(error) => error,
    }
}

/// `unlink`, or `rmdir` when `directory`. Only what the program made can go:
/// the archive is read only.
pub fn remove(path: &[u8], directory: bool) -> i64 {
    let Ok(key) = ramfs::key(path) else {
        return ENOENT;
    };
    let disk = on_disk(path);
    let _names = ramfs::lock_names();
    match ramfs::kind(&key) {
        Some(true) if !directory => EISDIR,
        Some(false) if directory => ENOTDIR,
        Some(true) if !ramfs::children(&key).is_empty() => ENOTEMPTY,
        Some(_) => {
            ramfs::remove(&key);
            0
        }
        None if exists(path, &key, disk) => EROFS,
        None => ENOENT,
    }
}

/// `link`: another name for a file the program made, or for a symbolic link.
pub fn link(from: &[u8], to: &[u8]) -> i64 {
    let (Ok(source), Ok(target)) = (ramfs::key(from), ramfs::key(to)) else {
        return ENOENT;
    };
    let (from_disk, to_disk) = (on_disk(from), on_disk(to));
    let _names = ramfs::lock_names();
    if ramfs::is_directory(&source) {
        return EPERM;
    }
    match ramfs::kind(&source) {
        Some(false) => {}
        Some(true) => return EPERM,
        // Another file system, as far as a name of the store goes.
        None if exists(from, &source, from_disk) => return EXDEV,
        None => return ENOENT,
    }
    if ramfs::kind(&target).is_some() || exists(to, &target, to_disk) {
        return EEXIST;
    }
    if !ramfs::is_directory(ramfs::parent(&target)) {
        return ENOENT;
    }
    match ramfs::add_name(&source, &target) {
        Ok(()) => 0,
        Err(error) => error,
    }
}

/// `rename` of a file the program made, over another or to a free name.
pub fn rename(from: &[u8], to: &[u8]) -> i64 {
    let (Ok(source), Ok(target)) = (ramfs::key(from), ramfs::key(to)) else {
        return ENOENT;
    };
    let (from_disk, to_disk) = (on_disk(from), on_disk(to));
    let _names = ramfs::lock_names();
    match ramfs::kind(&source) {
        Some(false) => {}
        // A directory would take everything under it along.
        Some(true) => return EPERM,
        None if exists(from, &source, from_disk) => return EROFS,
        None => return ENOENT,
    }
    if !ramfs::is_directory(ramfs::parent(&target)) {
        return ENOENT;
    }
    // Two names of one file: nothing is done, as on Linux.
    if source == target
        || ramfs::slot_of(&source).is_some_and(|slot| ramfs::slot_of(&target) == Some(slot))
    {
        return 0;
    }
    match ramfs::kind(&target) {
        Some(false) => ramfs::remove(&target),
        Some(true) => return EISDIR,
        None if exists(to, &target, to_disk) => return EROFS,
        None => {}
    }
    ramfs::rename(&source, &target);
    0
}

/// `newfstatat`: describe one path of the archive.
///
/// The entry mode comes from the archive, so a program that was stored with an
/// execute bit still reports it. A path that climbs above the root or names no
/// entry reports `ENOENT`, exactly like `openat`.
pub fn stat_path(path: &[u8], follow: bool) -> Result<[u8; STAT_SIZE], i64> {
    if let Ok(key) = ramfs::key(path) {
        if let Some((_, number)) = device(&key) {
            return Ok(device_block(number));
        }
        match procfs::lookup(&key) {
            procfs::Lookup::Elsewhere => {}
            procfs::Lookup::Directory => {
                return Ok(stat_block(S_IFDIR | 0o555, 2, 0, directory_inode(&key)));
            }
            procfs::Lookup::File(_) => {
                return Ok(stat_block(S_IFREG | 0o444, 1, 0, PROC_INODE));
            }
            procfs::Lookup::Missing => return Err(ENOENT),
        }
        if let Some(target) = ramfs::link_of(&key) {
            // The path was followed already, unless a policy forbids it.
            if follow {
                return Err(ELOOP);
            }
            let slot = ramfs::slot_of(&key).unwrap_or(0);
            let mut block = stat_block(
                S_IFLNK | 0o777,
                1,
                target.len() as u64,
                STORE_INODE + slot as u64,
            );
            if let Some(times) = ramfs::times(slot) {
                put_times(&mut block, times);
            }
            return Ok(block);
        }
        if ramfs::is_socket(&key) {
            let slot = ramfs::find(&key).unwrap_or(0);
            let mut block = stat_block(S_IFSOCK | 0o600, 1, 0, STORE_INODE + slot as u64);
            put_store(&mut block, slot);
            return Ok(block);
        }
        if let Some(slot) = ramfs::find(&key) {
            let size = ramfs::size(slot) as u64;
            let mut block =
                stat_block(S_IFREG, ramfs::links(slot), size, STORE_INODE + slot as u64);
            put_store(&mut block, slot);
            return Ok(block);
        }
        if ramfs::is_directory(&key) {
            // One the program made has its own permissions; one that is only
            // part of a name has the usual ones.
            let made = ramfs::slot_of(&key);
            let usual = if made.is_some() { 0 } else { 0o755 };
            let mut block = stat_block(S_IFDIR | usual, 2, 0, directory_inode(&key));
            if let Some(slot) = made {
                put_store(&mut block, slot);
            }
            return Ok(block);
        }
    }
    if super::disk::is_mounted_path(path) {
        return stat_disk(path);
    }
    if !follow {
        if let Some(target) = super::initramfs::link_target(path) {
            let inode = LINK_INODE + super::initramfs::offset_of(target);
            return Ok(stat_block(S_IFLNK | 0o777, 1, target.len() as u64, inode));
        }
    }
    match super::initramfs::resolve(path) {
        Ok(Some(entry)) => Ok(stat_block(
            entry.mode(),
            1,
            entry.data().len() as u64,
            archive_inode(&entry),
        )),
        Ok(None) | Err(_) => Err(ENOENT),
    }
}

/// `stat_path` of a path of the disk that the store does not have.
fn stat_disk(path: &[u8]) -> Result<[u8; STAT_SIZE], i64> {
    if let Ok(key) = ramfs::key(path) {
        let relative = key
            .strip_prefix(b"disk")
            .map(|rest| rest.strip_prefix(b"/").unwrap_or(rest));
        if relative.is_some_and(super::disk::is_directory) {
            return Ok(stat_block(S_IFDIR | 0o755, 2, 0, directory_inode(&key)));
        }
    }
    match super::disk::lookup(path) {
        Ok(file) => Ok(stat_block(file.mode, 1, file.size, DISK_INODE + file.start)),
        Err(_) => Err(ENOENT),
    }
}

/// For a path of the disk, whether the disk has it; `None` for any other. Asked
/// before the names are locked: it reads the disk, which takes long, and others
/// wait for the lock with interrupts off. The disk is read only, so the answer
/// holds.
fn on_disk(path: &[u8]) -> Option<bool> {
    super::disk::is_mounted_path(path).then(|| stat_disk(path).is_ok())
}

/// Whether `path`, whose key is `key`, is there, with the names locked.
/// `on_disk` is what [`on_disk`] said of it.
fn exists(path: &[u8], key: &[u8], on_disk: Option<bool>) -> bool {
    match on_disk {
        Some(found) => found || ramfs::kind(key).is_some() || ramfs::is_directory(key),
        None => stat_path(path, false).is_ok(),
    }
}

/// Inode numbers. A program tells two files apart by them (the loader of musl
/// does, for its libraries), so each kind of thing has a range of its own.
const STORE_INODE: u64 = 1 << 32;
const DISK_INODE: u64 = 2 << 32;
const DIRECTORY_INODE: u64 = 3 << 32;
const LINK_INODE: u64 = 4 << 32;
const PROC_INODE: u64 = 5 << 32;

/// The inode of a file of the archive: where its name is in it, which no other
/// entry has.
fn archive_inode(entry: &Entry<'_>) -> u64 {
    64 + super::initramfs::offset_of(entry.name())
}

/// The inode of a directory, from its key: many are only a part of a name.
fn directory_inode(key: &[u8]) -> u64 {
    let hash = key.iter().fold(0x811c_9dc5u32, |hash, byte| {
        (hash ^ u32::from(*byte)).wrapping_mul(0x0100_0193)
    });
    DIRECTORY_INODE + u64::from(hash)
}

/// Build a zeroed `struct stat` with the fields a program reads.
fn stat_block(mode: u32, links: u64, size: u64, inode: u64) -> [u8; STAT_SIZE] {
    let mut buffer = [0u8; STAT_SIZE];
    buffer[8..16].copy_from_slice(&inode.to_le_bytes()); // st_ino
    buffer[16..24].copy_from_slice(&links.to_le_bytes()); // st_nlink
    buffer[24..28].copy_from_slice(&mode.to_le_bytes()); // st_mode
    buffer[48..56].copy_from_slice(&size.to_le_bytes()); // st_size
    buffer[56..64].copy_from_slice(&4096i64.to_le_bytes()); // st_blksize
    buffer[64..72].copy_from_slice(&size.div_ceil(512).to_le_bytes()); // st_blocks
    buffer
}

/// The device a key names, with its number as Linux gives it.
fn device(key: &[u8]) -> Option<(Kind, u64)> {
    let (kind, minor) = match key {
        b"dev/null" => (Kind::Null, 3),
        b"dev/zero" => (Kind::Zero, 5),
        b"dev/random" => (Kind::Random, 8),
        b"dev/urandom" => (Kind::Random, 9),
        // Major 5, the terminals.
        b"dev/console" => return Some((Kind::Console(S_IFCHR | 0o600), 5 << 8 | 1)),
        _ => return None,
    };
    // Major 1, the memory devices.
    Some((kind, 1 << 8 | minor))
}

/// The `struct stat` of one of those devices.
fn device_block(number: u64) -> [u8; STAT_SIZE] {
    let mut block = stat_block(S_IFCHR | 0o666, 1, 0, number);
    block[40..48].copy_from_slice(&number.to_le_bytes()); // st_rdev
    block
}

/// Fill `bytes` with what a read of `/dev/urandom` gives.
fn random(bytes: &mut [u8]) {
    for chunk in bytes.chunks_mut(256) {
        crate::random::fill(chunk);
    }
}

/// Put what the store keeps about `slot` in its `struct stat`, whose mode holds
/// the kind of file only.
fn put_store(block: &mut [u8; STAT_SIZE], slot: usize) {
    let (Some(owner), Some(times)) = (ramfs::owner(slot), ramfs::times(slot)) else {
        return;
    };
    block[24] |= owner.mode as u8;
    block[25] |= (owner.mode >> 8) as u8;
    block[28..32].copy_from_slice(&owner.user.to_le_bytes());
    block[32..36].copy_from_slice(&owner.group.to_le_bytes());
    put_times(block, times);
}

/// The three times of a `struct stat`.
fn put_times(block: &mut [u8; STAT_SIZE], times: ramfs::Times) {
    for (at, (seconds, nanoseconds)) in [
        (72, times.accessed),
        (88, times.modified),
        (104, times.changed),
    ] {
        block[at..at + 8].copy_from_slice(&seconds.to_le_bytes());
        block[at + 8..at + 16].copy_from_slice(&nanoseconds.to_le_bytes());
    }
}

/// What `chmod` and `chown` change.
#[derive(Clone, Copy)]
pub enum Change {
    Mode(u32),
    Owner(Option<u32>, Option<u32>),
}

fn apply(slot: usize, change: Change) {
    match change {
        Change::Mode(mode) => ramfs::set_mode(slot, mode),
        Change::Owner(user, group) => ramfs::set_owner(slot, user, group),
    }
}

/// `chmod` or `chown` of a path.
pub fn change(path: &[u8], change: Change) -> i64 {
    let Ok(key) = ramfs::key(path) else {
        return ENOENT;
    };
    let disk = on_disk(path);
    let _names = ramfs::lock_names();
    if let Some(slot) = ramfs::slot_of(&key) {
        apply(slot, change);
        return 0;
    }
    if exists(path, &key, disk) {
        EROFS
    } else {
        ENOENT
    }
}

/// `fchmod` or `fchown`.
pub fn change_descriptor(descriptor: u64, change: Change) -> i64 {
    // Taken out of the lock: a refusal of the policy prints a line.
    let kind = lock().table.kind(descriptor);
    match kind {
        None => EBADF,
        Some(Kind::Ram(handle)) => {
            if let Err(error) = super::policy::check_change(handle.write) {
                return error;
            }
            apply(handle.slot, change);
            0
        }
        Some(Kind::File(_) | Kind::Disk(_)) => EROFS,
        Some(_) => EINVAL,
    }
}

/// `symlink`: make `path` lead to `target`.
pub fn make_link(path: &[u8], target: &[u8]) -> i64 {
    let Ok(key) = ramfs::key(path) else {
        return ENOENT;
    };
    let disk = on_disk(path);
    let _names = ramfs::lock_names();
    if key.is_empty() || ramfs::kind(&key).is_some() || exists(path, &key, disk) {
        return EEXIST;
    }
    if !ramfs::is_directory(ramfs::parent(&key)) {
        return ENOENT;
    }
    match ramfs::make_link(&key, target) {
        Ok(()) => 0,
        Err(error) => error,
    }
}

/// `utimensat` of a path: set the times of what the program made. The archive
/// and the disk are read only.
pub fn set_times(path: &[u8], accessed: Option<ramfs::Time>, modified: Option<ramfs::Time>) -> i64 {
    let Ok(key) = ramfs::key(path) else {
        return ENOENT;
    };
    let disk = on_disk(path);
    let _names = ramfs::lock_names();
    if let Some(slot) = ramfs::slot_of(&key) {
        ramfs::set_times(slot, accessed, modified);
        return 0;
    }
    if exists(path, &key, disk) {
        EROFS
    } else {
        ENOENT
    }
}

/// `futimens`: the same for an open file.
pub fn set_descriptor_times(
    descriptor: u64,
    accessed: Option<ramfs::Time>,
    modified: Option<ramfs::Time>,
) -> i64 {
    let kind = lock().table.kind(descriptor);
    match kind {
        None => EBADF,
        Some(Kind::Ram(handle)) => {
            if let Err(error) = super::policy::check_change(handle.write) {
                return error;
            }
            ramfs::set_times(handle.slot, accessed, modified);
            0
        }
        Some(Kind::File(_) | Kind::Disk(_)) => EROFS,
        // A directory of the archive, a pipe and the console keep no times.
        Some(_) => EINVAL,
    }
}

/// `true` when a read of `descriptor` can return data now.
///
/// The descriptor is resolved under the table lock and the socket is asked
/// after that lock is gone: the socket path polls the card, which must not
/// happen with the table locked.
pub fn readable(descriptor: u64) -> bool {
    let kind = lock().table.kind(descriptor);
    readable_kind(kind)
}

fn readable_kind(kind: Option<Kind>) -> bool {
    match kind {
        Some(Kind::Console(_)) if super::tty::enabled() => super::tty::readable(),
        Some(
            Kind::Console(_)
            | Kind::Null
            | Kind::File(_)
            | Kind::Disk(_)
            | Kind::Ram(_)
            | Kind::Proc(..)
            | Kind::Zero
            | Kind::Random
            | Kind::Dir(_),
        ) => true,
        Some(Kind::Datagram(socket)) => super::dgram::readable(socket),
        Some(Kind::Local(local)) => {
            lock().table.locals[local].is_some_and(|local| local.queued != 0)
        }
        Some(Kind::PipeRead(index) | Kind::Pair(index, _)) => {
            let guard = lock();
            // Data, or the end of it.
            guard.table.pipes[index]
                .as_ref()
                .is_none_or(|pipe| pipe.length > 0 || !pipe.write_open)
        }
        // A set is not waited on by another here.
        Some(Kind::PipeWrite(_) | Kind::Epoll(_)) => false,
        Some(Kind::Socket(index)) => net::socket_readable(index),
        None => false,
    }
}

/// `true` when a write of `descriptor` can make progress now.
pub fn writable(descriptor: u64) -> bool {
    let kind = lock().table.kind(descriptor);
    writable_kind(kind)
}

fn writable_kind(kind: Option<Kind>) -> bool {
    match kind {
        Some(Kind::Console(_) | Kind::Null | Kind::Zero | Kind::Random) => true,
        Some(Kind::PipeWrite(index) | Kind::Pair(_, index)) => {
            let guard = lock();
            guard.table.pipes[index]
                .as_ref()
                .is_none_or(|pipe| pipe.length < PIPE_CAPACITY || !pipe.read_open)
        }
        Some(Kind::Ram(handle)) => handle.write,
        Some(
            Kind::PipeRead(_)
            | Kind::File(_)
            | Kind::Disk(_)
            | Kind::Dir(_)
            | Kind::Proc(..)
            | Kind::Epoll(_)
            | Kind::Local(_),
        ) => false,
        Some(Kind::Datagram(_)) => true,
        Some(Kind::Socket(index)) => net::socket_writable(index),
        None => false,
    }
}

/// `POLLHUP` for a pipe nobody writes to any more, `POLLERR` for one nobody
/// reads, and nothing for the rest.
pub fn hangup(descriptor: u64) -> i16 {
    let kind = lock().table.kind(descriptor);
    hangup_kind(kind)
}

fn hangup_kind(kind: Option<Kind>) -> i16 {
    let Some(kind) = kind else {
        return 0;
    };
    let guard = lock();
    let gone = |index: usize, write: bool| {
        guard.table.pipes[index].as_ref().is_some_and(|pipe| {
            !if write {
                pipe.write_open
            } else {
                pipe.read_open
            }
        })
    };
    match kind {
        Kind::PipeRead(index) if gone(index, true) => 0x10,
        Kind::PipeWrite(index) if gone(index, false) => 0x08,
        // The other end closed: both ways are over.
        Kind::Pair(reads, _) if gone(reads, true) => 0x10,
        _ => 0,
    }
}

/// The open file a descriptor of the running process names.
pub fn file_of(descriptor: u64) -> Option<usize> {
    lock().table.file_index(descriptor)
}

/// What the open file `file` is ready for, as the bits of `poll`, which those of
/// `epoll` share: to read, to write, an error and a hang up.
pub fn ready_of_file(file: usize) -> u32 {
    let kind = lock().table.files[file].map(|open| open.kind);
    let mut ready = hangup_kind(kind) as u32;
    // The end of an empty pipe is a hang up and no data, as Linux says it; a
    // read does not wait either way.
    let ended = match kind {
        Some(Kind::PipeRead(pipe)) => lock().table.pipes[pipe]
            .as_ref()
            .is_some_and(|pipe| pipe.length == 0 && !pipe.write_open),
        _ => false,
    };
    if readable_kind(kind) && !ended {
        ready |= 0x001;
    }
    if writable_kind(kind) {
        ready |= 0x004;
    }
    ready
}

/// What `epoll_ctl` may watch: what can make a program wait.
pub fn can_wait(descriptor: u64) -> Result<bool, i64> {
    match lock().table.kind(descriptor) {
        None => Err(EBADF),
        Some(
            Kind::PipeRead(_)
            | Kind::PipeWrite(_)
            | Kind::Pair(..)
            | Kind::Local(_)
            | Kind::Datagram(_)
            | Kind::Socket(_)
            | Kind::Console(_),
        ) => Ok(true),
        Some(_) => Ok(false),
    }
}

/// A new descriptor for the set `set`.
pub fn epoll(set: usize, flags: u64) -> i64 {
    let result = lock().table.open(Kind::Epoll(set), flags);
    match result {
        Ok(descriptor) => descriptor as i64,
        Err(error) => {
            super::epoll::destroy(set);
            error
        }
    }
}

/// The set a descriptor names.
pub fn epoll_of(descriptor: u64) -> Result<usize, i64> {
    match lock().table.kind(descriptor) {
        None => Err(EBADF),
        Some(Kind::Epoll(set)) => Ok(set),
        Some(_) => Err(EINVAL),
    }
}

/// `true` when `descriptor` names an open descriptor.
pub fn is_open(descriptor: u64) -> bool {
    let guard = lock();
    guard.table.kind(descriptor).is_some()
}

/// `socket`: create a socket of `kind` and store it in a free descriptor.
pub fn socket(kind: net::SocketType, flags: u64) -> i64 {
    let index = match net::socket_open(kind) {
        Ok(index) => index,
        Err(net::SocketError::NoBuffer) => return EMFILE,
        Err(_) => return ENOSYS,
    };
    adopt(index, flags)
}

/// Store an existing socket slot in the next free descriptor.
///
/// `accept` creates the socket in the table of [`crate::net`] before this call,
/// so a table with no room gives the slot back instead of leaking it.
pub fn adopt(index: usize, flags: u64) -> i64 {
    let guard = lock();
    let descriptor = match guard.table.open(Kind::Socket(index), flags) {
        Ok(descriptor) => descriptor,
        Err(error) => {
            drop(guard);
            net::socket_close(index);
            return error;
        }
    };
    super::policy::socket_made(index);
    i64::try_from(descriptor).unwrap_or(i64::MAX)
}

/// Slot in [`crate::net`] behind a descriptor.
///
/// Reports `ENOTSOCK` for an open descriptor that is not a socket, so the
/// socket calls tell the two failures apart.
pub fn socket_index(descriptor: u64) -> Result<usize, i64> {
    let kind = {
        let guard = lock();
        guard.table.kind(descriptor)
    };
    match kind {
        Some(Kind::Socket(index)) => Ok(index),
        Some(_) => Err(ENOTSOCK),
        None => Err(EBADF),
    }
}

/// `ioctl`: no device control operation is supported.
pub const fn ioctl_error() -> i64 {
    ENOTTY
}

/// `prlimit64`: report `EPERM` for a change, because limits are fixed.
pub const fn limit_change_error() -> i64 {
    EPERM
}
