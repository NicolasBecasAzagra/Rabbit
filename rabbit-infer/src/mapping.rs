// SPDX-License-Identifier: GPL-2.0-only
//! A read only file mapping over the initramfs file descriptor.
//!
//! The model is opened once, mapped with `mmap(PROT_READ, MAP_PRIVATE)` and
//! marked with `madvise(MADV_HUGEPAGE)`. The mapping covers every whole page of
//! the file. The final partial page cannot be mapped on Rabbit, whose file
//! mappings must end inside the file, so those last at most 4095 bytes are read
//! once into a small buffer and the accessors fall back to it.
//!
//! On Rabbit, the first access to each aligned 2 MiB chunk maps a large page
//! over it, read only. When the initramfs holds the chunk on a 2 MiB boundary,
//! as an archive of `bench/mkinitramfs.sh` does, the page names the archive
//! itself; otherwise the kernel copies the chunk into an aligned block. The
//! runtime makes only the one copy of the final partial page. For a model that
//! ends with a tensor, that tensor's final reads come from the buffer; the other
//! weights are read through the mapping.
//!
//! [`Mapping::pin`] asks `mlock` for the mapped range after the model is
//! mapped and before the first token. `mlock` faults every page in, so the
//! weights become resident and pinned instead of merely mapped;
//! [`crate::runtime`] says which time to the first token covers that cost. The
//! final partial page is not part of the mapping and is not pinned.
//!
//! The pin first reads one byte of every 2 MiB block that lies fully inside the
//! mapping, which makes the kernel map the large page that `mlock` then pins. An
//! aligned archive keeps the weights in memory once. When it is not aligned,
//! `mlock` alone would leave them on 4 KiB pages of the archive, and the read is
//! what buys the large pages: **the kernel then copies the weights, and they
//! take twice their size in memory**, because the initramfs keeps the original
//! for the whole boot. A kernel without the memory for a copy leaves that block
//! on 4 KiB pages of the archive.
//!
//! The system calls are the ones of x86-64 Linux. Every other host (aarch64 Linux among them) builds the same
//! [`Mapping`] over bytes it holds in memory ([`Mapping::from_bytes`]), with the
//! same split into whole pages and a final partial page, so the model code and
//! its tests run unchanged there. On such a host [`Mapping::open`] reads the
//! file into memory instead of mapping it.

use std::fs::File;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::os::fd::{AsRawFd, FromRawFd};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::error::{Error, Result};

/// `true` for a path on the disk the kernel mounts at `/disk`.
pub fn is_disk_path(path: &str) -> bool {
    path.starts_with("/disk/")
}

/// Whether a mapping asks for large pages. On unless the config says `huge: false`.
static HUGE_PAGES: AtomicBool = AtomicBool::new(true);

/// Bytes and calls of the copies out of a mapping (`read_bytes`, `copy_bytes`):
/// what the runtime reads through a buffer instead of in place.
static COPIED_BYTES: AtomicU64 = AtomicU64::new(0);
static COPY_CALLS: AtomicU64 = AtomicU64::new(0);

/// Choose, for the mappings made from now on, whether they ask for large pages.
pub fn set_huge_pages(on: bool) {
    HUGE_PAGES.store(on, Ordering::Relaxed);
}

/// Bytes and calls of every copy made out of a mapping so far.
pub fn copy_stats() -> (u64, u64) {
    (
        COPIED_BYTES.load(Ordering::Relaxed),
        COPY_CALLS.load(Ordering::Relaxed),
    )
}

fn count_copy(bytes: usize) {
    COPIED_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
    COPY_CALLS.fetch_add(1, Ordering::Relaxed);
}

/// Page size of the target.
const PAGE_SIZE: usize = 4096;

/// Large page size of the target.
const LARGE_PAGE_SIZE: usize = 2 * 1024 * 1024;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const SYS_OPENAT: u64 = 257;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const SYS_MMAP: u64 = 9;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const SYS_MUNMAP: u64 = 11;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const SYS_MADVISE: u64 = 28;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const SYS_MLOCK: u64 = 149;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const AT_FDCWD: u64 = -100i64 as u64;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const O_RDONLY: u64 = 0;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const PROT_READ: u64 = 1;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const MAP_PRIVATE: u64 = 2;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const MADV_HUGEPAGE: u64 = 14;

/// Open a path from the initramfs read only.
///
/// The standard library opens a file with a path of its own on this target, and
/// Rabbit implements the Linux `openat` entry point instead. The descriptor is
/// wrapped in a [`File`], so reads, seeks and the final close use the same
/// standard library code as everywhere else.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn open_readonly(path: &str) -> Result<File> {
    match open_descriptor(path) {
        Ok(descriptor) => {
            // SAFETY: the kernel returned a fresh descriptor for this process
            // and nothing else owns it.
            Ok(unsafe { File::from_raw_fd(descriptor) })
        }
        Err(error) => Err(Error::new(format!(
            "open {path} failed with error {}",
            -error
        ))),
    }
}

/// Open a path, reporting a missing file as `None`.
///
/// The config file is optional: the runtime falls back to its documented
/// defaults when it is absent. Every other error is still a failure.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn open_readonly_optional(path: &str) -> Result<Option<File>> {
    match open_descriptor(path) {
        Ok(descriptor) => {
            // SAFETY: the kernel returned a fresh descriptor for this process
            // and nothing else owns it.
            Ok(Some(unsafe { File::from_raw_fd(descriptor) }))
        }
        // `ENOENT` is 2 on x86-64 Linux, the value Rabbit returns too.
        Err(2) => Ok(None),
        Err(error) => Err(Error::new(format!(
            "open {path} failed with error {}",
            -error
        ))),
    }
}

/// Open a path read only through the standard library, on every target that
/// is not x86-64 Linux (the host tests of the macOS and arm64 machines).
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
pub fn open_readonly(path: &str) -> Result<File> {
    File::open(path).map_err(|error| Error::new(format!("open {path} failed: {error}")))
}

/// As [`open_readonly`], reporting a missing file as `None`.
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
pub fn open_readonly_optional(path: &str) -> Result<Option<File>> {
    match File::open(path) {
        Ok(file) => Ok(Some(file)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(Error::new(format!("open {path} failed: {error}"))),
    }
}

/// `openat(AT_FDCWD, path, O_RDONLY)`.
///
/// Returns the raw descriptor, or the negative Linux error number.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn open_descriptor(path: &str) -> core::result::Result<i32, i64> {
    let mut terminated = Vec::with_capacity(path.len() + 1);
    terminated.extend_from_slice(path.as_bytes());
    terminated.push(0);
    let descriptor: i64;
    // SAFETY: `terminated` is a live NUL terminated string and AT_FDCWD with a
    // read only flag is the call both kernels implement.
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") SYS_OPENAT as i64 => descriptor,
            in("rdi") AT_FDCWD,
            in("rsi") terminated.as_ptr() as u64,
            in("rdx") O_RDONLY,
            in("r10") 0u64,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack),
        );
    }
    if (-4095..0).contains(&descriptor) {
        Err(-descriptor)
    } else {
        Ok(descriptor as i32)
    }
}

/// Offsets, in a mapping of `length` bytes at `base`, of the 2 MiB blocks that
/// lie fully inside it. Only such a block can be one large page.
fn block_offsets(base: usize, length: usize) -> impl Iterator<Item = usize> {
    let first = base.next_multiple_of(LARGE_PAGE_SIZE) - base;
    (first..length.saturating_sub(LARGE_PAGE_SIZE - 1)).step_by(LARGE_PAGE_SIZE)
}

/// A mapped file plus its final partial page.
pub struct Mapping {
    base: *mut u8,
    mapped_len: usize,
    file_len: usize,
    huge: bool,
    tail: Vec<u8>,
    /// The bytes `base` points into when the mapping is not a kernel mapping.
    memory: Option<Vec<u8>>,
}

impl Mapping {
    /// A mapping over bytes held in memory, laid out as a file mapping is.
    ///
    /// The whole pages are the mapped prefix and the final partial page is the
    /// tail, exactly as [`Mapping::open`] splits a file, so a model read from
    /// memory takes the same paths as one read from the initramfs. Nothing is
    /// copied but the tail.
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        let file_len = bytes.len();
        let mapped_len = file_len / PAGE_SIZE * PAGE_SIZE;
        let tail = bytes[mapped_len..].to_vec();
        let mut mapping = Self {
            base: core::ptr::null_mut(),
            mapped_len,
            file_len,
            huge: false,
            tail,
            memory: Some(bytes),
        };
        if mapped_len != 0 {
            // The pointer comes from the storage as it is kept, after the move.
            if let Some(memory) = mapping.memory.as_mut() {
                mapping.base = memory.as_mut_ptr();
            }
        }
        mapping
    }

    /// Read `path` into memory. Hosts without the Linux system calls map no
    /// file.
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    pub fn open(path: &str) -> Result<Self> {
        let bytes = std::fs::read(path)
            .map_err(|error| Error::new(format!("open {path} failed: {error}")))?;
        Ok(Self::from_bytes(bytes))
    }

    /// Open `path` and map its whole pages read only.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn open(path: &str) -> Result<Self> {
        let mut file = open_readonly(path)?;
        if is_disk_path(path) {
            // A file of the disk cannot be mapped: the kernel reads it from the
            // drive when asked and has no page of it to point a mapping at. The
            // model is read into memory once instead, which is what loading a
            // model from a disk means; the file has to fit in RAM.
            let size = usize::try_from(file.metadata()?.len())
                .map_err(|_| Error::new("mapping: file is too large for this target"))?;
            let mut bytes = Vec::with_capacity(size);
            file.read_to_end(&mut bytes)?;
            return Ok(Self::from_bytes(bytes));
        }
        let file_len = usize::try_from(file.metadata()?.len())
            .map_err(|_| Error::new("mapping: file is too large for this target"))?;
        let mapped_len = file_len / PAGE_SIZE * PAGE_SIZE;

        let (base, huge) = if mapped_len == 0 {
            (core::ptr::null_mut(), false)
        } else {
            // SAFETY: `file` is open read only for the duration of the call and
            // the kernel validates the descriptor and the length. The flags
            // ask for a private, read only mapping of whole pages.
            let base = unsafe { map_read(file.as_raw_fd(), mapped_len)? };
            // The advice is a hint, not a requirement: a kernel that does not
            // implement file large pages reports a failure and the mapping
            // stays correct at 4 KiB.
            let huge = HUGE_PAGES.load(Ordering::Relaxed) && request_huge_pages(base, mapped_len);
            (base, huge)
        };

        let mut tail = Vec::new();
        if mapped_len < file_len {
            tail.resize(file_len - mapped_len, 0);
            file.seek(SeekFrom::Start(mapped_len as u64))?;
            file.read_exact(&mut tail)?;
        }

        Ok(Self {
            base,
            mapped_len,
            file_len,
            huge,
            tail,
            memory: None,
        })
    }

    /// Total size of the file.
    pub fn file_len(&self) -> usize {
        self.file_len
    }

    /// Bytes that are mapped, always a multiple of the page size.
    pub fn mapped_len(&self) -> usize {
        self.mapped_len
    }

    /// `true` when the kernel accepted `madvise(MADV_HUGEPAGE)` for the range.
    pub fn huge_pages_requested(&self) -> bool {
        self.huge
    }

    /// The mapped prefix.
    pub fn prefix(&self) -> &[u8] {
        if self.mapped_len == 0 {
            return &[];
        }
        // SAFETY: `base` points at `mapped_len` bytes the kernel mapped read
        // only, or at the first `mapped_len` bytes of `memory`, which is never
        // written; the mapping lives as long as `self`, and the slice is shared.
        unsafe { core::slice::from_raw_parts(self.base, self.mapped_len) }
    }

    /// The mapped bytes from `offset` to the end of the mapping.
    ///
    /// The blocked matrix kernel needs a contiguous weight range. Everything
    /// before the final partial page is contiguous in the mapping, so a caller
    /// can take these bytes and fall back to the element accessors for the few
    /// rows the tail still holds. An offset past the mapping yields an empty
    /// slice.
    pub fn bytes_from(&self, offset: usize) -> &[u8] {
        if offset >= self.mapped_len {
            return &[];
        }
        &self.prefix()[offset..]
    }

    /// The 2 MiB blocks [`Mapping::pin`] reads before it pins, which is the
    /// most large pages the mapping can get. Zero when the advice was refused.
    ///
    /// It is not the number the kernel gave: Rabbit reports that one in its
    /// own log, when the program exits.
    pub fn large_blocks(&self) -> usize {
        self.touched_blocks().count()
    }

    fn touched_blocks(&self) -> impl Iterator<Item = usize> {
        let length = if self.huge { self.mapped_len } else { 0 };
        block_offsets(self.base as usize, length)
    }

    /// Make every mapped page resident and pin it.
    ///
    /// One byte of each of the [`Mapping::large_blocks`] is read first, so a
    /// block gets its large page before `mlock` sees it. `mlock` faults the
    /// range in and records a pin per page or per large block, so the weights
    /// are no longer merely mapped: the kernel will not reclaim them until the
    /// process exits or unlocks them. The address and the length are page
    /// aligned by construction, which is what the call requires. Returns the
    /// positive error number on failure.
    pub fn pin(&self) -> core::result::Result<(), i64> {
        if self.mapped_len == 0 || self.memory.is_some() {
            return Ok(());
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            for offset in self.touched_blocks() {
                // SAFETY: the offset is inside the mapped prefix, which is
                // readable for as long as `self` lives.
                let _ = unsafe { core::ptr::read_volatile(self.base.add(offset)) };
            }
            let result: i64;
            // SAFETY: the range is the successful `mmap` result, it is page
            // aligned and non-empty, and `mlock` only marks pages the process
            // already mapped.
            unsafe {
                core::arch::asm!(
                    "syscall",
                    inlateout("rax") SYS_MLOCK as i64 => result,
                    in("rdi") self.base as u64,
                    in("rsi") self.mapped_len as u64,
                    lateout("rcx") _,
                    lateout("r11") _,
                    options(nostack),
                );
            }
            if (-4095..0).contains(&result) {
                Err(-result)
            } else {
                Ok(())
            }
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            Ok(())
        }
    }

    /// Read a byte range into a new buffer.
    ///
    /// Used for the header, which is metadata rather than weights.
    pub fn read_bytes(&self, offset: usize, length: usize) -> Result<Vec<u8>> {
        let end = offset
            .checked_add(length)
            .ok_or_else(|| Error::new("mapping: byte range overflow"))?;
        if end > self.file_len {
            return Err(Error::new("mapping: byte range past the end of the file"));
        }
        let mapped_end = end.min(self.mapped_len);
        count_copy(length);
        let mut out = Vec::with_capacity(length);
        if offset < mapped_end {
            out.extend_from_slice(&self.prefix()[offset..mapped_end]);
        }
        if end > self.mapped_len {
            let tail_start = offset.max(self.mapped_len) - self.mapped_len;
            let tail_end = end - self.mapped_len;
            out.extend_from_slice(&self.tail[tail_start..tail_end]);
        }
        Ok(out)
    }

    /// Copy a byte range into `out`.
    ///
    /// The range may straddle the end of the mapping, which is where a block of
    /// a quantized tensor can land: the packed block is bytes, not an aligned
    /// element, so the element accessors cannot read it.
    pub fn copy_bytes(&self, offset: usize, out: &mut [u8]) -> Result<()> {
        let end = offset
            .checked_add(out.len())
            .ok_or_else(|| Error::new("mapping: byte range overflow"))?;
        if end > self.file_len {
            return Err(Error::new("mapping: byte range past the end of the file"));
        }
        count_copy(out.len());
        self.copy_from_file(offset, out);
        Ok(())
    }

    /// Little endian `u16` at a file offset.
    pub fn u16_at(&self, offset: usize) -> u16 {
        if offset + 2 <= self.mapped_len {
            // SAFETY: the range is inside the mapped prefix and the read is
            // unaligned, which is what a tensor offset allows.
            unsafe {
                u16::from_le(core::ptr::read_unaligned(
                    self.base.add(offset) as *const u16
                ))
            }
        } else {
            let mut bytes = [0u8; 2];
            self.copy_from_file(offset, &mut bytes);
            u16::from_le_bytes(bytes)
        }
    }

    /// Little endian `u32` at a file offset.
    pub fn u32_at(&self, offset: usize) -> u32 {
        if offset + 4 <= self.mapped_len {
            // SAFETY: the range is inside the mapped prefix and the read is
            // unaligned.
            unsafe {
                u32::from_le(core::ptr::read_unaligned(
                    self.base.add(offset) as *const u32
                ))
            }
        } else {
            let mut bytes = [0u8; 4];
            self.copy_from_file(offset, &mut bytes);
            u32::from_le_bytes(bytes)
        }
    }

    /// Copy a few bytes that can straddle the end of the mapping.
    fn copy_from_file(&self, offset: usize, out: &mut [u8]) {
        let end = offset + out.len();
        let prefix_end = end.min(self.mapped_len);
        let from_prefix = prefix_end.saturating_sub(offset);
        if from_prefix != 0 {
            out[..from_prefix].copy_from_slice(&self.prefix()[offset..prefix_end]);
        }
        if end > self.mapped_len {
            let tail_start = offset.max(self.mapped_len) - self.mapped_len;
            let tail_end = end - self.mapped_len;
            out[from_prefix..].copy_from_slice(&self.tail[tail_start..tail_end]);
        }
    }
}

impl Drop for Mapping {
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    fn drop(&mut self) {}

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn drop(&mut self) {
        if self.mapped_len == 0 || self.memory.is_some() {
            return;
        }
        // SAFETY: `base` and `mapped_len` are the exact values a successful
        // `mmap` returned and nothing else in the program unmapped them.
        unsafe {
            unmap(self.base, self.mapped_len);
        }
    }
}

/// Map `length` bytes of `descriptor` read only.
///
/// # Safety
///
/// The caller must keep `descriptor` open for the duration of the mapping and
/// must not touch the returned range except through the mapping.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
unsafe fn map_read(descriptor: i32, length: usize) -> Result<*mut u8> {
    let address: i64;
    // SAFETY: the caller upholds the descriptor contract; the instruction only
    // performs the system call the kernel validates.
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") SYS_MMAP as i64 => address,
            in("rdi") 0u64,
            in("rsi") length as u64,
            in("rdx") PROT_READ,
            in("r10") MAP_PRIVATE,
            in("r8") descriptor as u64,
            in("r9") 0u64,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack),
        );
    }
    if (-4095..0).contains(&address) {
        Err(Error::new(format!(
            "mapping: mmap failed with error {}",
            -address
        )))
    } else {
        Ok(address as *mut u8)
    }
}

/// Ask the kernel to back `[base, base + length)` with 2 MiB pages.
///
/// Returns `true` when the kernel accepted the advice. The mapping is already
/// valid without it, so a refusal only means the range stays on 4 KiB pages.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn request_huge_pages(base: *mut u8, length: usize) -> bool {
    let result: i64;
    // SAFETY: `base` and `length` are the values a successful `mmap` returned,
    // and `madvise` only marks the range; the kernel validates the whole range.
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") SYS_MADVISE as i64 => result,
            in("rdi") base as u64,
            in("rsi") length as u64,
            in("rdx") MADV_HUGEPAGE,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack),
        );
    }
    result == 0
}

/// Remove a mapping.
///
/// # Safety
///
/// `address` and `length` must be the values a successful `mmap` returned.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
unsafe fn unmap(address: *mut u8, length: usize) {
    let result: i64;
    // SAFETY: the caller upholds the mapping contract above.
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") SYS_MUNMAP as i64 => result,
            in("rdi") address as u64,
            in("rsi") length as u64,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack),
        );
    }
    let _ = result;
}

#[cfg(test)]
mod tests {
    use super::{block_offsets, LARGE_PAGE_SIZE, PAGE_SIZE};

    #[test]
    fn only_blocks_fully_inside_the_mapping_are_touched() {
        let aligned = 4 << 30;
        let offsets = |base, length| block_offsets(base, length).collect::<Vec<_>>();
        assert!(offsets(0, 0).is_empty());
        assert!(offsets(aligned, LARGE_PAGE_SIZE - PAGE_SIZE).is_empty());
        assert_eq!(offsets(aligned, LARGE_PAGE_SIZE), [0]);
        assert!(offsets(aligned + PAGE_SIZE, LARGE_PAGE_SIZE).is_empty());
        let head = LARGE_PAGE_SIZE - PAGE_SIZE;
        assert_eq!(
            offsets(aligned + PAGE_SIZE, head + 2 * LARGE_PAGE_SIZE + PAGE_SIZE),
            [head, head + LARGE_PAGE_SIZE]
        );
    }
}
