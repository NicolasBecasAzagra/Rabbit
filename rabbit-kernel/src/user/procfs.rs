// SPDX-License-Identifier: GPL-2.0-only
//! The part of `/proc` a program can read: files whose bytes are made when they
//! are read. Today that is `meminfo`. It is read only, and the policy sees its
//! paths as it sees any other.

use core::fmt::Write;

/// A file of `/proc`.
#[derive(Clone, Copy)]
pub enum File {
    Meminfo,
}

/// The files at the root of `/proc`, for its listing.
pub const NAMES: [&[u8]; 1] = [b"meminfo"];

/// The longest contents of a file.
pub const CAPACITY: usize = 512;

/// What a key names in `/proc`.
pub enum Lookup {
    /// Not under `/proc`.
    Elsewhere,
    Directory,
    File(File),
    Missing,
}

pub fn lookup(key: &[u8]) -> Lookup {
    match key {
        b"proc" => Lookup::Directory,
        b"proc/meminfo" => Lookup::File(File::Meminfo),
        _ if key.starts_with(b"proc/") => Lookup::Missing,
        _ => Lookup::Elsewhere,
    }
}

/// The bytes of physical memory, and those no program has.
pub fn memory() -> (u64, u64) {
    let (total, free) =
        crate::memory::with(|manager| (manager.managed_frames(), manager.free_frames()))
            .unwrap_or((0, 0));
    let size = rabbit_mm::FRAME_SIZE as u64;
    (
        total as u64 * size,
        (free as u64 + crate::memory::cached_frames()) * size,
    )
}

/// Text in a fixed buffer. What does not fit is left out.
struct Text<'a> {
    bytes: &'a mut [u8; CAPACITY],
    length: usize,
}

impl Write for Text<'_> {
    fn write_str(&mut self, text: &str) -> core::fmt::Result {
        let room = self.bytes.len() - self.length;
        let count = text.len().min(room);
        self.bytes[self.length..self.length + count].copy_from_slice(&text.as_bytes()[..count]);
        self.length += count;
        Ok(())
    }
}

/// Copy the contents of `file` from `offset` into `out` and say how many bytes.
pub fn read(file: File, offset: usize, out: &mut [u8]) -> usize {
    let mut bytes = [0; CAPACITY];
    let mut text = Text {
        bytes: &mut bytes,
        length: 0,
    };
    match file {
        File::Meminfo => {
            let (total, free) = memory();
            // Every number has the same width, so the length does not change
            // between the reads of one file.
            for (name, value) in [
                ("MemTotal:", total),
                ("MemFree:", free),
                ("MemAvailable:", free),
                ("Buffers:", 0),
                ("Cached:", 0),
                ("SwapTotal:", 0),
                ("SwapFree:", 0),
                ("Shmem:", 0),
                ("SReclaimable:", 0),
            ] {
                let _ = writeln!(text, "{name:<16}{:>8} kB", value / 1024);
            }
        }
    }
    let length = text.length;
    let rest = bytes[..length].get(offset..).unwrap_or(&[]);
    let count = rest.len().min(out.len());
    out[..count].copy_from_slice(&rest[..count]);
    count
}
