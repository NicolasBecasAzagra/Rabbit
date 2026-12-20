// SPDX-License-Identifier: GPL-2.0-only
//! The disk as a read only file system, mounted at `/disk`.
//!
//! The archive starts at byte zero of the disk when the disk has no partition table,
//! and at the start of the partition named `rabbit-models` when it has a GUID
//! partition table ([`rabbit_gpt`]): a disk that also holds other things keeps them
//! apart from the models. A table that fails its checksums, or has no such partition,
//! leaves the mount empty: the kernel does not take a byte range from a table it
//! cannot trust.
//!
//! The format on the disk is the one of the initramfs: a `newc` `cpio` archive
//! that starts at byte zero of the first namespace. Using the same format
//! means one tool builds both, and the parser of `rabbit_initramfs` is the one
//! that reads the headers. The difference is where the bytes live: the
//! initramfs is in RAM, while the disk can be larger than RAM, so nothing is
//! copied here. A lookup walks the headers with small reads, one per entry,
//! and skips the data; a read of an open file goes to the driver at the
//! offset of the data.
//!
//! There is no write path: opening a file for writing reports `EROFS`, as the
//! initramfs does. The mount has no directories to list: a name is a path in
//! the archive and `/disk` itself is not a directory a program can open.

use alloc::vec::Vec;

use rabbit_initramfs::{next_entry, parse_header, HEADER_SIZE, TRAILER_NAME};

use core::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use crate::nvme;

/// What is known about where the archive is on the disk.
static EXTENT_STATE: AtomicU8 = AtomicU8::new(EXTENT_UNKNOWN);
static EXTENT_START: AtomicU64 = AtomicU64::new(0);
static EXTENT_LENGTH: AtomicU64 = AtomicU64::new(0);
const EXTENT_UNKNOWN: u8 = 0;
const EXTENT_READY: u8 = 1;
const EXTENT_NONE: u8 = 2;

/// The name of the partition that holds the archive.
const PARTITION: &str = "rabbit-models";

/// Where the archive is, as (first byte, bytes), found once.
fn extent() -> Option<(u64, u64)> {
    match EXTENT_STATE.load(Ordering::Acquire) {
        EXTENT_READY => {
            return Some((
                EXTENT_START.load(Ordering::Relaxed),
                EXTENT_LENGTH.load(Ordering::Relaxed),
            ))
        }
        EXTENT_NONE => return None,
        _ => {}
    }
    let found = locate();
    if let Some((start, length)) = found {
        EXTENT_START.store(start, Ordering::Relaxed);
        EXTENT_LENGTH.store(length, Ordering::Relaxed);
        EXTENT_STATE.store(EXTENT_READY, Ordering::Release);
    } else {
        EXTENT_STATE.store(EXTENT_NONE, Ordering::Release);
    }
    found
}

fn locate() -> Option<(u64, u64)> {
    let capacity = nvme::capacity()?;
    match rabbit_gpt::find(PARTITION, nvme::read) {
        // No table: the disk is one archive from its first byte.
        Err(rabbit_gpt::FindError::Table(rabbit_gpt::Error::BadSignature)) => {
            crate::kprintln!("[disk] no partition table: the archive starts at byte 0");
            Some((0, capacity))
        }
        Ok(Some(entry)) => {
            let start = entry.start_bytes();
            let length = entry.length_bytes().min(capacity.saturating_sub(start));
            if length == 0 {
                crate::kprintln!("[disk] the partition {PARTITION} is empty");
                return None;
            }
            crate::kprintln!("[disk] partition {PARTITION}: byte {start}, {length} bytes");
            Some((start, length))
        }
        Ok(None) => {
            crate::kprintln!("[disk] the table has no partition named {PARTITION}");
            None
        }
        Err(error) => {
            crate::kprintln!("[disk] the partition table is not used: {error:?}");
            None
        }
    }
}

/// The mount point.
pub const MOUNT: &[u8] = b"/disk";

/// Longest name the walk compares; a longer name never matches.
const NAME_LIMIT: usize = 256;

/// Entries the walk visits before it gives up, so a damaged archive ends.
const ENTRY_LIMIT: usize = 1 << 20;

/// File type bits of `mode`.
const S_IFMT: u32 = 0o170000;
/// Regular file.
const S_IFREG: u32 = 0o100000;
/// Directory.
const S_IFDIR: u32 = 0o040000;

/// A file found on the disk.
#[derive(Clone, Copy)]
pub struct DiskFile {
    /// Byte of the disk where the data starts.
    pub start: u64,
    /// Length of the file.
    pub size: u64,
    /// File type and permission bits.
    pub mode: u32,
}

/// Why a path did not resolve to a file.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lookup {
    /// The path is not under the mount point.
    NotMounted,
    /// There is no disk, or the archive does not name this file.
    Missing,
    /// The path climbs above the mount point.
    Escapes,
    /// The disk failed while it was read.
    Io,
}

/// The part of `path` after the mount point, when it is under it.
fn relative(path: &[u8]) -> Option<&[u8]> {
    let rest = path.strip_prefix(MOUNT)?;
    if rest.is_empty() || rest[0] == b'/' {
        Some(rest)
    } else {
        None
    }
}

/// `true` when `path` is the mount point or something under it.
pub fn is_mounted_path(path: &[u8]) -> bool {
    relative(path).is_some()
}

/// Components of a path with the empty ones and `.` dropped, or `None` when a
/// `..` would climb out.
fn same_name(wanted: &[u8], found: &[u8]) -> bool {
    let mut left = wanted
        .split(|byte| *byte == b'/')
        .filter(|part| !part.is_empty() && *part != b".");
    let mut right = found
        .split(|byte| *byte == b'/')
        .filter(|part| !part.is_empty() && *part != b".");
    loop {
        match (left.next(), right.next()) {
            (None, None) => return true,
            (Some(a), Some(b)) if a == b => {}
            _ => return false,
        }
    }
}

/// `true` when a path has a `..` component.
fn climbs(path: &[u8]) -> bool {
    path.split(|byte| *byte == b'/').any(|part| part == b"..")
}

/// Find the regular file `path` names on the disk.
pub fn lookup(path: &[u8]) -> Result<DiskFile, Lookup> {
    let Some(wanted) = relative(path) else {
        return Err(Lookup::NotMounted);
    };
    if climbs(wanted) {
        return Err(Lookup::Escapes);
    }
    let Some((base, length)) = extent() else {
        return Err(Lookup::Missing);
    };
    let mut offset = 0u64;
    for _ in 0..ENTRY_LIMIT {
        // An entry that does not fit in the partition is the end of what can be read.
        if offset + HEADER_SIZE as u64 > length {
            return Err(Lookup::Missing);
        }
        let mut fixed = [0u8; HEADER_SIZE];
        nvme::read(base + offset, &mut fixed).map_err(|_| Lookup::Io)?;
        let Ok(header) = parse_header(&fixed, offset as usize) else {
            return Err(Lookup::Missing);
        };
        let Some((data_start, next)) = next_entry(offset, &header) else {
            return Err(Lookup::Missing);
        };
        let name_size = header.name_size as usize;
        if name_size == 0 {
            return Err(Lookup::Missing);
        }
        if name_size <= NAME_LIMIT {
            let mut name = [0u8; NAME_LIMIT];
            nvme::read(base + offset + HEADER_SIZE as u64, &mut name[..name_size])
                .map_err(|_| Lookup::Io)?;
            let name = &name[..name_size - 1];
            if name == TRAILER_NAME {
                return Err(Lookup::Missing);
            }
            if header.mode & S_IFMT == S_IFREG && same_name(wanted, name) {
                // The data has to be inside the partition.
                if data_start + u64::from(header.file_size) > length {
                    return Err(Lookup::Missing);
                }
                return Ok(DiskFile {
                    start: base + data_start,
                    size: u64::from(header.file_size),
                    mode: header.mode,
                });
            }
        }
        offset = next;
    }
    Err(Lookup::Missing)
}

/// Visit every entry of the archive in order with its name as a key (no leading or
/// trailing slash, no `.` or empty component) and whether it is a directory.
///
/// Returns an error when the disk fails; a damaged header ends the walk, as in a
/// lookup, because what follows it cannot be trusted.
fn walk(mut each: impl FnMut(&[u8], bool)) -> Result<(), Lookup> {
    let Some((base, length)) = extent() else {
        return Err(Lookup::Missing);
    };
    let mut offset = 0u64;
    for _ in 0..ENTRY_LIMIT {
        if offset + HEADER_SIZE as u64 > length {
            return Ok(());
        }
        let mut fixed = [0u8; HEADER_SIZE];
        nvme::read(base + offset, &mut fixed).map_err(|_| Lookup::Io)?;
        let Ok(header) = parse_header(&fixed, offset as usize) else {
            return Ok(());
        };
        let Some((_, next)) = next_entry(offset, &header) else {
            return Ok(());
        };
        let name_size = header.name_size as usize;
        if name_size == 0 {
            return Ok(());
        }
        if name_size <= NAME_LIMIT {
            let mut name = [0u8; NAME_LIMIT];
            nvme::read(base + offset + HEADER_SIZE as u64, &mut name[..name_size])
                .map_err(|_| Lookup::Io)?;
            let name = &name[..name_size - 1];
            if name == TRAILER_NAME {
                return Ok(());
            }
            if let Ok(key) = super::ramfs::key(&[b"/", name].concat()) {
                if !key.is_empty() {
                    each(&key, header.mode & S_IFMT == S_IFDIR);
                }
            }
        }
        offset = next;
    }
    Ok(())
}

/// The names directly under `directory` (a key relative to the mount, empty for the
/// mount itself), each with whether it is a directory. A name appears once, in the
/// order the archive first names it.
pub fn children(directory: &[u8]) -> Vec<(Vec<u8>, bool)> {
    let mut found: Vec<(Vec<u8>, bool)> = Vec::new();
    let _ = walk(|name, is_directory| {
        let rest = if directory.is_empty() {
            name
        } else {
            match name
                .strip_prefix(directory)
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
    });
    found
}

/// Whether `directory` (a key relative to the mount) is a directory of the archive:
/// the mount itself when there is a disk, a directory entry, or the parent of a name.
pub fn is_directory(directory: &[u8]) -> bool {
    if directory.is_empty() {
        return extent().is_some();
    }
    let mut yes = false;
    let _ = walk(|name, is_directory| {
        if name == directory && is_directory {
            yes = true;
        }
        if name
            .strip_prefix(directory)
            .is_some_and(|rest| rest.starts_with(b"/"))
        {
            yes = true;
        }
    });
    yes
}

/// Read from `file` at `offset` into `out`. Returns the bytes read, which is
/// zero at the end of the file.
pub fn read_at(file: &DiskFile, offset: u64, out: &mut [u8]) -> Result<usize, Lookup> {
    if offset >= file.size {
        return Ok(0);
    }
    let count = out.len().min((file.size - offset) as usize);
    nvme::read(file.start + offset, &mut out[..count]).map_err(|_| Lookup::Io)?;
    Ok(count)
}
