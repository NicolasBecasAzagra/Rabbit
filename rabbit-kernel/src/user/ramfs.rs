// SPDX-License-Identifier: GPL-2.0-only
//! A writable file store in memory, next to the read only archive.
//!
//! The archive of the initramfs is not touched: it stays the file system of the
//! boot, and what a program creates lives here, in the kernel heap, under the
//! same paths. A path is looked up here first, then in the archive. There are no
//! directories of their own: a directory exists when the archive has one by that
//! name or when a file lives under it, so a program can create `agent/out.txt`
//! next to `agent/hello.txt` and `list_dir` shows both.
//!
//! The store is bounded and says so: [`MAX_FILES`] files of at most
//! [`MAX_FILE_BYTES`] each, and [`MAX_TOTAL_BYTES`] in all. A write beyond them
//! answers `EFBIG` or `ENOSPC`. The policy decides who may write where; this
//! module only keeps the bytes.

use alloc::vec::Vec;

use rabbit_mm::{phys_to_virt, FRAME_SIZE};

use crate::memory;

use super::share;
use core::cell::UnsafeCell;

use crate::sync::{IrqLockGuard, IrqSpinLock};

use super::errno::{EFBIG, EINVAL, ELOOP, ENAMETOOLONG, ENOENT, ENOMEM, ENOSPC};

/// Most files the store keeps.
pub const MAX_FILES: usize = 1024;
/// Largest file.
pub const MAX_FILE_BYTES: usize = 64 << 20;
/// Most bytes in all the files.
pub const MAX_TOTAL_BYTES: usize = 256 << 20;
/// Longest normalized path.
pub const MAX_NAME: usize = 255;

/// Seconds since 1970 and nanoseconds.
pub type Time = (u64, u64);

/// When a file was read, written and last changed. Reading does not move the
/// first one, as on a file system mounted `noatime`.
#[derive(Clone, Copy)]
pub struct Times {
    pub accessed: Time,
    pub modified: Time,
    pub changed: Time,
}

/// One file.
struct RamFile {
    /// Normalized paths, without a leading slash: more than one for a hard
    /// link, and none once removed, when the file goes with its last open file.
    names: Vec<Vec<u8>>,
    /// Contents.
    data: Content,
    /// A directory the program made, which holds nothing of its own.
    directory: bool,
    /// Open files that name it.
    open: u32,
    /// The name a local socket is bound to: it holds nothing and cannot be
    /// opened.
    socket: bool,
    /// A symbolic link: its data is where it leads.
    link: bool,
    times: Times,
    owner: Owner,
}

const PAGE: usize = FRAME_SIZE;

/// The bytes of a file, in frames of their own so that a `MAP_SHARED` mapping
/// can show the same memory as `read` and `write`. A frame a program maps is
/// counted in [`share`], and whoever lets go of it last gives it back.
struct Content {
    /// One for each page, in order. A mapping can ask for more than the length
    /// needs. Every byte past the length is zero.
    frames: Vec<u64>,
    length: usize,
}

impl Content {
    const fn new() -> Self {
        Self {
            frames: Vec::new(),
            length: 0,
        }
    }

    /// Have at least `count` frames, the new ones full of zeros.
    fn reserve(&mut self, count: usize) -> Result<(), i64> {
        let held = self.frames.len();
        self.frames
            .try_reserve(count.saturating_sub(held))
            .map_err(|_| ENOMEM)?;
        while self.frames.len() < count {
            // A large file takes long, with interrupts off: another processor
            // that waits for this one to drop a translation is answered.
            crate::tlb::service_pending();
            // Not from the reserve of the kernel: the store is full before that.
            let Some(frame) = memory::with(|manager| manager.alloc_user_zeroed_frame()).flatten()
            else {
                for frame in self.frames.drain(held..) {
                    let _ = memory::with(|manager| manager.free_frame(frame));
                }
                return Err(ENOSPC);
            };
            self.frames.push(frame);
        }
        Ok(())
    }

    /// Run `body` over the pieces of `[offset, offset + length)`, one for each
    /// frame: where it is, how far into the range and how long. The caller has
    /// the frames for all of it.
    fn pieces(&self, offset: usize, length: usize, mut body: impl FnMut(*mut u8, usize, usize)) {
        let mut done = 0;
        while done < length {
            let at = offset + done;
            let count = (PAGE - at % PAGE).min(length - done);
            let start = phys_to_virt(self.frames[at / PAGE]) as *mut u8;
            // SAFETY: the offset stays inside the frame, which this file holds.
            body(unsafe { start.add(at % PAGE) }, done, count);
            done += count;
        }
    }

    fn read(&self, offset: usize, out: &mut [u8]) -> usize {
        let count = self.length.saturating_sub(offset).min(out.len());
        self.pieces(offset, count, |from, done, length| {
            // SAFETY: the piece is inside one frame and `out` has `count` bytes.
            // A program that maps the frame may write while it is read, which
            // changes what is copied and nothing else.
            unsafe { core::ptr::copy(from, out[done..].as_mut_ptr(), length) }
        });
        count
    }

    fn write(&mut self, offset: usize, bytes: &[u8]) -> Result<(), i64> {
        let end = offset + bytes.len();
        self.reserve(end.div_ceil(PAGE))?;
        self.pieces(offset, bytes.len(), |to, done, length| {
            // SAFETY: as in `read`, the other way round.
            unsafe { core::ptr::copy(bytes[done..].as_ptr(), to, length) }
        });
        self.length = self.length.max(end);
        Ok(())
    }

    /// Change the length. What is cut off is zeroed, and its frames go back
    /// unless a program still maps them.
    fn resize(&mut self, length: usize) -> Result<(), i64> {
        if length >= self.length {
            self.reserve(length.div_ceil(PAGE))?;
        } else {
            let held = self.frames.len() * PAGE;
            // SAFETY: the bytes are zeroed through the frames this file holds.
            self.pieces(length, held - length, |to, _, count| unsafe {
                core::ptr::write_bytes(to, 0, count)
            });
            while self.frames.len() > length.div_ceil(PAGE) {
                match self.frames.last() {
                    Some(&frame) if !share::is_shared(frame) => {
                        let _ = memory::with(|manager| manager.free_frame(frame));
                        self.frames.pop();
                    }
                    _ => break,
                }
            }
        }
        self.length = length;
        Ok(())
    }

    /// Whether a program has one of the frames mapped. The file then stays in
    /// its slot after its name and descriptors are gone, so that its inode
    /// number is not given to another: musl tells semaphores apart by it.
    fn is_mapped(&self) -> bool {
        self.frames.iter().any(|&frame| share::is_shared(frame))
    }

    /// Bytes of frames it would take to hold `end` bytes.
    fn growth(&self, end: usize) -> usize {
        end.div_ceil(PAGE).saturating_sub(self.frames.len()) * PAGE
    }

    fn bytes(&self) -> Vec<u8> {
        let mut bytes = alloc::vec![0; self.length];
        self.read(0, &mut bytes);
        bytes
    }
}

impl Drop for Content {
    fn drop(&mut self) {
        for &frame in &self.frames {
            if share::release(frame) {
                let _ = memory::with(|manager| manager.free_frame(frame));
            }
        }
    }
}

/// Who a file belongs to and what each may do with it. Every program runs as
/// root, so the bits are kept and reported, and deny nothing.
#[derive(Clone, Copy)]
pub struct Owner {
    /// The permission bits, with set-user-id, set-group-id and sticky.
    pub mode: u32,
    pub user: u32,
    pub group: u32,
}

impl RamFile {
    /// The contents are about to differ.
    fn wrote(&mut self) {
        self.times.modified = crate::clock::wall_now();
        self.times.changed = self.times.modified;
    }
}

/// The files, by slot. A removed file leaves `None`, so the slot of the others
/// does not move.
struct Store {
    files: Vec<Option<RamFile>>,
}

impl Store {
    /// Drop the removed files that nothing maps any more. Called before a slot
    /// or room for one is looked for.
    fn sweep(&mut self) {
        for entry in &mut self.files {
            if entry.as_ref().is_some_and(|file| {
                file.names.is_empty() && file.open == 0 && !file.data.is_mapped()
            }) {
                *entry = None;
            }
        }
    }

    /// Bytes of frames all the files hold.
    fn held(&self) -> usize {
        self.files
            .iter()
            .flatten()
            .map(|file| file.data.frames.len() * PAGE)
            .sum()
    }
}

impl RamFile {
    fn is_named(&self, key: &[u8]) -> bool {
        self.names.iter().any(|name| name == key)
    }
}

struct Storage(UnsafeCell<Store>);

// SAFETY: every access takes `LOCK` first.
unsafe impl Sync for Storage {}

static STORE: Storage = Storage(UnsafeCell::new(Store { files: Vec::new() }));
static LOCK: IrqSpinLock = IrqSpinLock::new("user ramfs");

/// Held by whoever looks a name up and then acts on the answer: the names do
/// not change in between, and no slot goes to another file. It is taken before
/// the descriptor table and the store, never while either is held.
static NAMES: IrqSpinLock = IrqSpinLock::new("user names");

/// Keep the names as they are until the guard is dropped.
pub fn lock_names() -> IrqLockGuard<'static> {
    NAMES.lock()
}

/// Run `body` on the store with the lock held.
fn with_store<R>(body: impl FnOnce(&mut Store) -> R) -> R {
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held, so this is the only borrow of the cell.
    body(unsafe { &mut *STORE.0.get() })
}

/// Reduce `path` to its components joined by `/`: empty components and `.` go,
/// `..` removes the one before it, and one that climbs above the root is an
/// error. The result has no leading or trailing slash, and the root is empty.
pub fn key(path: &[u8]) -> Result<Vec<u8>, i64> {
    let mut parts: Vec<&[u8]> = Vec::new();
    for part in path.split(|&byte| byte == b'/') {
        match part {
            b"" | b"." => {}
            b".." => {
                if parts.pop().is_none() {
                    return Err(EINVAL);
                }
            }
            other => parts.push(other),
        }
    }
    let mut joined = Vec::new();
    for (index, part) in parts.iter().enumerate() {
        if index != 0 {
            joined.push(b'/');
        }
        joined.extend_from_slice(part);
    }
    if joined.len() > MAX_NAME {
        return Err(ENAMETOOLONG);
    }
    Ok(joined)
}

/// The parent of a key: everything before the last `/`, and empty for a name at
/// the root.
pub fn parent(key: &[u8]) -> &[u8] {
    match key.iter().rposition(|&byte| byte == b'/') {
        Some(position) => &key[..position],
        None => &[],
    }
}

/// The slot of the file named `key`.
pub fn find(key: &[u8]) -> Option<usize> {
    with_store(|store| {
        store.files.iter().position(|file| {
            file.as_ref()
                .is_some_and(|file| !file.directory && !file.link && file.is_named(key))
        })
    })
}

/// Create an empty file named `key` and return its slot. A name that exists is
/// not created again: the caller looked it up first.
pub fn create(key: &[u8], mode: u32) -> Result<usize, i64> {
    add(key, false, mode)
}

/// A file or a directory named `key`, in a free slot.
fn add(key: &[u8], directory: bool, mode: u32) -> Result<usize, i64> {
    if key.is_empty() {
        return Err(EINVAL);
    }
    let now = crate::clock::wall_now();
    with_store(|store| {
        let file = RamFile {
            names: alloc::vec![key.to_vec()],
            data: Content::new(),
            directory,
            open: 0,
            link: false,
            socket: false,
            owner: Owner {
                mode,
                user: 0,
                group: 0,
            },
            times: Times {
                accessed: now,
                modified: now,
                changed: now,
            },
        };
        store.sweep();
        if let Some(slot) = store.files.iter().position(Option::is_none) {
            store.files[slot] = Some(file);
            return Ok(slot);
        }
        if store.files.len() >= MAX_FILES {
            return Err(ENOSPC);
        }
        store.files.push(Some(file));
        Ok(store.files.len() - 1)
    })
}

/// The frames of `count` pages of the file in `slot` from page `first`, each
/// counted once more for the mapping that is to show it. Pages past the end of
/// the file are made, full of zeros.
pub fn share_frames(slot: usize, first: usize, count: usize) -> Result<Vec<u64>, i64> {
    with_store(|store| {
        store.sweep();
        let total = store.held();
        let Some(Some(file)) = store.files.get_mut(slot) else {
            return Err(EINVAL);
        };
        let end = first.checked_add(count).ok_or(EINVAL)?;
        if end > MAX_FILE_BYTES / PAGE {
            return Err(ENOMEM);
        }
        if total + file.data.growth(end * PAGE) > MAX_TOTAL_BYTES {
            return Err(ENOMEM);
        }
        file.data.reserve(end)?;
        let mut frames = Vec::new();
        frames.try_reserve_exact(count).map_err(|_| ENOMEM)?;
        for &frame in &file.data.frames[first..end] {
            if share::add(frame).is_none() {
                for &counted in &frames {
                    // Never the last: the file still holds it.
                    let _ = share::release(counted);
                }
                return Err(ENOMEM);
            }
            frames.push(frame);
        }
        Ok(frames)
    })
}

/// Bytes of frames all the files hold.
pub fn held_bytes() -> usize {
    with_store(|store| store.held())
}

/// Empty the file in `slot`.
pub fn truncate(slot: usize) {
    with_store(|store| {
        if let Some(Some(file)) = store.files.get_mut(slot) {
            // Cannot fail: nothing is asked for.
            let _ = file.data.resize(0);
            file.wrote();
        }
    });
}

/// Give the file in `slot` the length `length`: what is past it goes, and what
/// is added reads as zeros.
pub fn resize(slot: usize, length: usize) -> Result<(), i64> {
    let shorter = with_store(|store| match store.files.get_mut(slot) {
        Some(Some(file)) if length <= file.data.length => {
            let _ = file.data.resize(length);
            file.wrote();
            true
        }
        _ => false,
    });
    if shorter {
        return Ok(());
    }
    write_at(slot, length, &[]).map(|_| ())
}

/// The length of the file in `slot`.
pub fn size(slot: usize) -> usize {
    with_store(|store| match store.files.get(slot) {
        Some(Some(file)) => file.data.length,
        _ => 0,
    })
}

/// The owner and permissions of the file or made directory in `slot`.
pub fn owner(slot: usize) -> Option<Owner> {
    with_store(|store| match store.files.get(slot) {
        Some(Some(file)) => Some(file.owner),
        _ => None,
    })
}

/// Set the permission bits of `slot`.
pub fn set_mode(slot: usize, mode: u32) {
    let now = crate::clock::wall_now();
    with_store(|store| {
        if let Some(Some(file)) = store.files.get_mut(slot) {
            file.owner.mode = mode & 0o7777;
            file.times.changed = now;
        }
    });
}

/// Set who `slot` belongs to; `None` keeps the one there. As on Linux, a file
/// that changes hands stops running as its owner or group.
pub fn set_owner(slot: usize, user: Option<u32>, group: Option<u32>) {
    let now = crate::clock::wall_now();
    with_store(|store| {
        if let Some(Some(file)) = store.files.get_mut(slot) {
            file.owner.user = user.unwrap_or(file.owner.user);
            file.owner.group = group.unwrap_or(file.owner.group);
            if !file.directory {
                file.owner.mode &= !0o4000;
                if file.owner.mode & 0o010 != 0 {
                    file.owner.mode &= !0o2000;
                }
            }
            file.times.changed = now;
        }
    });
}

/// The times of the file in `slot`.
pub fn times(slot: usize) -> Option<Times> {
    with_store(|store| match store.files.get(slot) {
        Some(Some(file)) => Some(file.times),
        _ => None,
    })
}

/// The slot of the file or made directory named `key`.
pub fn slot_of(key: &[u8]) -> Option<usize> {
    with_store(|store| {
        store
            .files
            .iter()
            .position(|file| file.as_ref().is_some_and(|file| file.is_named(key)))
    })
}

/// Set the access and modification times of `slot`; `None` keeps the one there.
pub fn set_times(slot: usize, accessed: Option<Time>, modified: Option<Time>) {
    let now = crate::clock::wall_now();
    with_store(|store| {
        if let Some(Some(file)) = store.files.get_mut(slot) {
            file.times.accessed = accessed.unwrap_or(file.times.accessed);
            file.times.modified = modified.unwrap_or(file.times.modified);
            file.times.changed = now;
        }
    });
}

/// Copy up to `out.len()` bytes of the file in `slot` from `offset`, and say how
/// many.
pub fn read_at(slot: usize, offset: usize, out: &mut [u8]) -> usize {
    with_store(|store| {
        let Some(Some(file)) = store.files.get(slot) else {
            return 0;
        };
        file.data.read(offset, out)
    })
}

/// Write `bytes` at `offset` of the file in `slot`, growing it (the gap, if
/// `offset` is past the end, reads as zeros). Returns how many bytes were
/// written, which is all of them or an error.
pub fn write_at(slot: usize, offset: usize, bytes: &[u8]) -> Result<usize, i64> {
    with_store(|store| {
        store.sweep();
        let total = store.held();
        let Some(Some(file)) = store.files.get_mut(slot) else {
            return Err(EINVAL);
        };
        let end = offset.checked_add(bytes.len()).ok_or(EFBIG)?;
        if end > MAX_FILE_BYTES {
            return Err(EFBIG);
        }
        if total + file.data.growth(end) > MAX_TOTAL_BYTES {
            return Err(ENOSPC);
        }
        file.data.write(offset, bytes)?;
        // An empty write past the end grows the file too.
        if end > file.data.length {
            file.data.resize(end)?;
        }
        file.wrote();
        Ok(bytes.len())
    })
}

/// One more open file names the file in `slot`.
pub fn opened(slot: usize) {
    with_store(|store| {
        if let Some(Some(file)) = store.files.get_mut(slot) {
            file.open += 1;
        }
    });
}

/// An open file that named the file in `slot` is gone.
pub fn closed(slot: usize) {
    with_store(|store| {
        if let Some(entry) = store.files.get_mut(slot) {
            let gone = entry.as_mut().is_some_and(|file| {
                file.open = file.open.saturating_sub(1);
                file.names.is_empty() && file.open == 0 && !file.data.is_mapped()
            });
            if gone {
                *entry = None;
            }
        }
    });
}

/// Make the directory `key`. The caller checked that the name is free and that
/// its parent is a directory.
pub fn make_directory(key: &[u8], mode: u32) -> Result<(), i64> {
    add(key, true, mode).map(|_| ())
}

/// Make `key` the name of a local socket. The caller checked the name.
pub fn make_socket(key: &[u8], mode: u32) -> Result<(), i64> {
    let slot = add(key, false, mode)?;
    with_store(|store| {
        if let Some(Some(file)) = store.files.get_mut(slot) {
            file.socket = true;
        }
    });
    Ok(())
}

/// Whether `key` names a local socket.
pub fn is_socket(key: &[u8]) -> bool {
    with_store(|store| {
        store
            .files
            .iter()
            .flatten()
            .any(|file| file.socket && file.is_named(key))
    })
}

/// Make `key` a symbolic link to `target`. The caller checked the name.
pub fn make_link(key: &[u8], target: &[u8]) -> Result<(), i64> {
    let mut data = Content::new();
    data.write(0, target)?;
    let slot = add(key, false, 0o777)?;
    with_store(|store| {
        if let Some(Some(file)) = store.files.get_mut(slot) {
            file.link = true;
            file.data = data;
        }
    });
    Ok(())
}

/// Where the link `key` leads, if it is one.
pub fn link_of(key: &[u8]) -> Option<Vec<u8>> {
    with_store(|store| {
        store
            .files
            .iter()
            .flatten()
            .find(|file| file.link && file.is_named(key))
            .map(|file| file.data.bytes())
    })
}

/// Links followed in one path before it counts as a loop, as on Linux.
const MAX_FOLLOWED: usize = 40;

/// `path`, from the root, with the links of the store on the way replaced by
/// where they lead; the last name too when `last` says so. `None` when the path
/// meets no link and stays as it is.
pub fn follow(path: &[u8], last: bool) -> Result<Option<Vec<u8>>, i64> {
    // Most programs make no link, and this is on the way of every path.
    let any = with_store(|store| store.files.iter().flatten().any(|file| file.link));
    if !any {
        return Ok(None);
    }
    let trailing = path.len() > 1 && path.ends_with(b"/");
    // Names still to walk, the next one at the end.
    let mut pending: Vec<Vec<u8>> = path
        .split(|&byte| byte == b'/')
        .rev()
        .map(<[u8]>::to_vec)
        .collect();
    let mut walked: Vec<Vec<u8>> = Vec::new();
    let mut followed = 0;
    while let Some(name) = pending.pop() {
        match name.as_slice() {
            b"" | b"." => continue,
            b".." => {
                walked.pop();
                continue;
            }
            _ => walked.push(name),
        }
        let more = trailing || pending.iter().any(|name| !name.is_empty() && name != b".");
        if !(more || last) {
            continue;
        }
        let Some(target) = link_of(&walked.join(&b'/')) else {
            continue;
        };
        followed += 1;
        if followed > MAX_FOLLOWED {
            return Err(ELOOP);
        }
        walked.pop();
        if target.first() == Some(&b'/') {
            walked.clear();
        }
        pending.extend(target.split(|&byte| byte == b'/').rev().map(<[u8]>::to_vec));
    }
    if followed == 0 {
        return Ok(None);
    }
    let mut result = alloc::vec![b'/'];
    result.extend_from_slice(&walked.join(&b'/'));
    if trailing && !walked.is_empty() {
        result.push(b'/');
    }
    Ok(Some(result))
}

/// Whether the store holds `key`: a file (`false`) or a made directory.
pub fn kind(key: &[u8]) -> Option<bool> {
    with_store(|store| {
        store
            .files
            .iter()
            .flatten()
            .find(|file| file.is_named(key))
            .map(|file| file.directory)
    })
}

/// Remove the name `key` of the store. The file goes with its last name, once
/// no open file has it.
pub fn remove(key: &[u8]) {
    with_store(|store| {
        for entry in &mut store.files {
            let Some(file) = entry else { continue };
            if !file.is_named(key) {
                continue;
            }
            file.names.retain(|name| name != key);
            file.times.changed = crate::clock::wall_now();
            if file.names.is_empty() && file.open == 0 && !file.data.is_mapped() {
                *entry = None;
            }
        }
    });
}

/// Give the file or directory `from` the name `to`, which the caller removed.
pub fn rename(from: &[u8], to: &[u8]) {
    with_store(|store| {
        for file in store.files.iter_mut().flatten() {
            for name in &mut file.names {
                if name == from {
                    *name = to.to_vec();
                }
            }
        }
    });
}

/// Give the file named `from` the name `to` as well, which is free.
pub fn add_name(from: &[u8], to: &[u8]) -> Result<(), i64> {
    with_store(|store| {
        let names: usize = store.files.iter().flatten().map(|f| f.names.len()).sum();
        if names >= MAX_FILES {
            return Err(ENOSPC);
        }
        let file = store
            .files
            .iter_mut()
            .flatten()
            .find(|file| file.is_named(from))
            .ok_or(ENOENT)?;
        file.names.try_reserve(1).map_err(|_| ENOMEM)?;
        file.names.push(to.to_vec());
        file.times.changed = crate::clock::wall_now();
        Ok(())
    })
}

/// How many names the file in `slot` has.
pub fn links(slot: usize) -> u64 {
    with_store(|store| match store.files.get(slot) {
        Some(Some(file)) => file.names.len() as u64,
        _ => 0,
    })
}

/// The names of the files and made directories, for a directory listing: each
/// normalized path, with whether it is a directory.
pub fn names() -> Vec<(Vec<u8>, bool)> {
    with_store(|store| {
        store
            .files
            .iter()
            .flatten()
            .flat_map(|file| {
                file.names
                    .iter()
                    .map(move |name| (name.clone(), file.directory))
            })
            .collect()
    })
}

/// The entries that are directly under the directory `prefix` (a key; empty for
/// the root), from the archive and from the store, each with whether it is a
/// directory. A name appears once.
pub fn children(prefix: &[u8]) -> Vec<(Vec<u8>, bool)> {
    let mut found: Vec<(Vec<u8>, bool)> = Vec::new();
    let mut consider = |name: &[u8], is_directory: bool| {
        let rest = if prefix.is_empty() {
            name
        } else {
            match name
                .strip_prefix(prefix)
                .and_then(|rest| rest.strip_prefix(b"/"))
            {
                Some(rest) => rest,
                None => return,
            }
        };
        if rest.is_empty() {
            return;
        }
        let (component, deeper) = match rest.iter().position(|&byte| byte == b'/') {
            Some(position) => (&rest[..position], true),
            None => (rest, false),
        };
        let directory = deeper || is_directory;
        match found.iter_mut().find(|(known, _)| known == component) {
            Some(entry) => entry.1 |= directory,
            None => found.push((component.to_vec(), directory)),
        }
    };
    for entry in super::initramfs::entries() {
        let Some(name) = entry.normalized_name() else {
            continue;
        };
        let name = name.trim_end_matches('/');
        if name.is_empty() || name == "." {
            continue;
        }
        consider(name.as_bytes(), entry.is_directory());
    }
    for (name, directory) in names() {
        consider(&name, directory);
    }
    found
}

/// Whether `key` names a directory: the root, a directory of the archive, or a
/// name that some file lives under.
pub fn is_directory(key: &[u8]) -> bool {
    // Where `shm_open` and `sem_open` make what processes share.
    if key.is_empty() || key == b"dev/shm" {
        return true;
    }
    for entry in super::initramfs::entries() {
        let Some(name) = entry.normalized_name() else {
            continue;
        };
        let name = name.trim_end_matches('/').as_bytes();
        if name == key && entry.is_directory() {
            return true;
        }
        if name
            .strip_prefix(key)
            .is_some_and(|rest| rest.starts_with(b"/"))
        {
            return true;
        }
    }
    names().iter().any(|(name, directory)| {
        (*directory && name == key)
            || name
                .strip_prefix(key)
                .is_some_and(|rest| rest.starts_with(b"/"))
    })
}
