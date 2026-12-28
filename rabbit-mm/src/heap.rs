// SPDX-License-Identifier: GPL-2.0-only
//! Size-class kernel heap on top of the physical frame allocator.
//!
//! Requests up to [`MAX_SMALL`] bytes are served from the size classes in
//! [`SIZE_CLASSES`]; larger requests take `2^n` whole frames. The slab
//! descriptors live in a table the owner of the heap provides, never in the
//! memory the heap hands out.
//!
//! A slab is one frame carved into blocks of one class, with a bit per block.
//! The descriptors of the table are shared by all classes, so a class grows
//! for as long as there are frames and descriptors. A slab goes back to the
//! frame allocator when its last block is freed, so an idle heap holds no
//! frames at all.
//!
//! A frame index is not a virtual address: the kernel runs from the higher
//! half, so every frame is turned into a pointer with [`crate::phys_to_virt`]
//! and every large block is turned back into an index with
//! [`crate::virt_to_phys`]. Frame 0 is the low reserved memory that holds the
//! real-mode structures, so the frame source must never hand it out; should it
//! happen anyway, the heap gives the frame back and reports a failed allocation
//! instead of handing out that page.

use core::ptr::NonNull;

use crate::{phys_to_virt, virt_to_phys, FrameError, FrameSource, FRAME_SIZE, MAX_ORDER};

/// Block sizes served by the small allocator.
pub const SIZE_CLASSES: [usize; 7] = [16, 32, 64, 128, 256, 512, 1024];

/// Largest request served from a size class.
pub const MAX_SMALL: usize = SIZE_CLASSES[SIZE_CLASSES.len() - 1];

/// Minimum alignment of every returned pointer.
pub const MIN_ALIGN: usize = 16;

/// Number of size classes.
pub const CLASS_COUNT: usize = SIZE_CLASSES.len();

/// Buckets of the table that finds the slab of a frame.
const BUCKETS: usize = 1024;

/// Words of the block bitmap: the smallest class has the most blocks.
const BITMAP_WORDS: usize = (FRAME_SIZE / SIZE_CLASSES[0]).div_ceil(64);

/// A link to a slab descriptor: its index plus one, so that zero means none
/// and an empty heap is all zeros, which keeps it out of the kernel image.
type Link = u16;

/// The descriptor of one slab.
#[derive(Clone, Copy)]
pub struct Slab {
    /// Frame the blocks are carved from: 32 bits reach 16 TiB.
    frame: u32,
    /// One bit per block, set while the block is handed out.
    used: [u64; BITMAP_WORDS],
    /// Blocks handed out.
    live: u16,
    /// Class of the blocks.
    class: u8,
    /// Neighbours in the list of slabs of the class that have a free block.
    /// `next` also chains the descriptors that are not in use.
    next: Link,
    previous: Link,
    /// Next slab in the same bucket.
    hash_next: Link,
}

impl Slab {
    /// A descriptor no slab has taken yet: what a new table is filled with.
    pub const UNUSED: Self = Self {
        frame: 0,
        used: [0; BITMAP_WORDS],
        live: 0,
        class: 0,
        next: 0,
        previous: 0,
        hash_next: 0,
    };
}

/// Reason why a heap operation was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeapError {
    /// The heap is out of blocks or out of frames.
    OutOfMemory,
    /// A zero-byte request or release.
    ZeroSize,
    /// The pointer is not aligned to [`MIN_ALIGN`] or, for a large block, not
    /// aligned to a frame.
    Misaligned,
    /// The block is not handed out, so it was already released.
    DoubleFree,
    /// The frame allocator rejected the block.
    Frame(FrameError),
}

/// A size-class heap whose bookkeeping is outside the memory it hands out.
pub struct SizeClassHeap {
    /// Slab descriptors, none until [`SizeClassHeap::set_slab_table`].
    slabs: &'static mut [Slab],
    /// Slabs with a free block, per class.
    partial: [Link; CLASS_COUNT],
    /// The slab of a frame, found through the frame number.
    buckets: [Link; BUCKETS],
    /// Descriptors given back.
    unused: Link,
    /// Descriptors never used yet are the ones from this index on.
    fresh: usize,
}

impl SizeClassHeap {
    /// Create an empty heap. The caller has to provide a table of descriptors
    /// before the first small block, and frames to grow it.
    pub const fn new() -> Self {
        Self {
            slabs: &mut [],
            partial: [0; CLASS_COUNT],
            buckets: [0; BUCKETS],
            unused: 0,
            fresh: 0,
        }
    }

    /// Give the heap its descriptors: each one is a frame of small blocks, so
    /// the length bounds the small blocks of all classes together. A heap takes
    /// one table, before its first small block; a second one is ignored.
    pub fn set_slab_table(&mut self, table: &'static mut [Slab]) {
        if self.slabs.is_empty() {
            let usable = table.len().min(usize::from(Link::MAX));
            self.slabs = &mut table[..usable];
        }
    }

    /// Allocate `size` bytes.
    ///
    /// Returns a pointer aligned to at least [`MIN_ALIGN`] bytes, or `None`
    /// when the heap cannot satisfy the request.
    pub fn alloc<F: FrameSource>(&mut self, frames: &mut F, size: usize) -> Option<NonNull<u8>> {
        if size == 0 {
            return None;
        }
        let class = match class_for(size) {
            Some(class) => class,
            None => return self.alloc_large(frames, size),
        };

        if self.partial[class] == 0 {
            self.grow(frames, class).ok()?;
        }
        let link = self.partial[class];
        let slab = self.slab_mut(link)?;
        let (word, bits) = slab
            .used
            .iter()
            .enumerate()
            .find(|(_, bits)| **bits != u64::MAX)?;
        let bit = bits.trailing_ones() as usize;
        slab.used[word] |= 1 << bit;
        slab.live += 1;
        let full = usize::from(slab.live) == FRAME_SIZE / SIZE_CLASSES[class];
        let address =
            frame_address(slab.frame as usize) as usize + (word * 64 + bit) * SIZE_CLASSES[class];
        if full {
            self.unlink(link, class);
        }

        NonNull::new(address as *mut u8)
    }

    /// Release a block obtained from [`SizeClassHeap::alloc`].
    ///
    /// The caller must pass the same `size` that was used to allocate the
    /// block, and must not use the block afterwards.
    pub fn dealloc<F: FrameSource>(
        &mut self,
        frames: &mut F,
        ptr: NonNull<u8>,
        size: usize,
    ) -> Result<(), HeapError> {
        if size == 0 {
            return Err(HeapError::ZeroSize);
        }
        let addr = ptr.as_ptr() as usize;
        if !addr.is_multiple_of(MIN_ALIGN) {
            return Err(HeapError::Misaligned);
        }
        let class = match class_for(size) {
            Some(class) => class,
            None => return self.dealloc_large(frames, addr, size),
        };

        let physical = virt_to_phys(addr as u64).ok_or(HeapError::Misaligned)?;
        let frame = (physical / FRAME_SIZE as u64) as usize;
        // A frame with no slab was given back when its last block was freed.
        let link = self.find(frame).ok_or(HeapError::DoubleFree)?;
        let offset = addr % FRAME_SIZE;
        let slab = self.slab_mut(link).ok_or(HeapError::DoubleFree)?;
        if usize::from(slab.class) != class || !offset.is_multiple_of(SIZE_CLASSES[class]) {
            return Err(HeapError::Misaligned);
        }
        let index = offset / SIZE_CLASSES[class];
        let (word, mask) = (index / 64, 1u64 << (index % 64));
        if slab.used[word] & mask == 0 {
            return Err(HeapError::DoubleFree);
        }
        let was_full = usize::from(slab.live) == FRAME_SIZE / SIZE_CLASSES[class];
        slab.used[word] &= !mask;
        slab.live -= 1;
        let empty = slab.live == 0;

        if empty {
            if !was_full {
                self.unlink(link, class);
            }
            self.forget(link, frame);
            frames.free_frames(frame, 0).map_err(HeapError::Frame)?;
        } else if was_full {
            self.link_partial(link, class);
        }
        Ok(())
    }

    /// Allocate `size` bytes as a power-of-two run of frames.
    fn alloc_large<F: FrameSource>(&mut self, frames: &mut F, size: usize) -> Option<NonNull<u8>> {
        let order = pages_order(size)?;
        let frame = frames.alloc_frames(order)?;
        if frame == 0 {
            // Frame 0 holds the low reserved memory, which is never a valid
            // block. Hand it back instead of leaking the block.
            let _ = frames.free_frames(frame, order);
            return None;
        }
        NonNull::new(frame_address(frame) as *mut u8)
    }

    /// Release a block obtained from [`SizeClassHeap::alloc_large`].
    fn dealloc_large<F: FrameSource>(
        &mut self,
        frames: &mut F,
        addr: usize,
        size: usize,
    ) -> Result<(), HeapError> {
        let physical = virt_to_phys(addr as u64).ok_or(HeapError::Misaligned)?;
        if physical % FRAME_SIZE as u64 != 0 {
            return Err(HeapError::Misaligned);
        }
        let order = pages_order(size).ok_or(HeapError::OutOfMemory)?;
        frames
            .free_frames((physical / FRAME_SIZE as u64) as usize, order)
            .map_err(HeapError::Frame)
    }

    /// Add one empty slab to `class`.
    fn grow<F: FrameSource>(&mut self, frames: &mut F, class: usize) -> Result<(), HeapError> {
        if self.unused == 0 && self.fresh == self.slabs.len() {
            return Err(HeapError::OutOfMemory);
        }
        let frame = frames.alloc_frames(0).ok_or(HeapError::OutOfMemory)?;
        if frame == 0 {
            let _ = frames.free_frames(frame, 0);
            return Err(HeapError::OutOfMemory);
        }
        let link = if self.unused != 0 {
            let link = self.unused;
            self.unused = self.slab_mut(link).map_or(0, |slab| slab.next);
            link
        } else {
            self.fresh += 1;
            self.fresh as Link
        };

        let bucket = frame % BUCKETS;
        let hash_next = self.buckets[bucket];
        if let Some(slab) = self.slab_mut(link) {
            *slab = Slab::UNUSED;
            slab.frame = frame as u32;
            slab.class = class as u8;
            slab.hash_next = hash_next;
            // The bits past the last block are never free.
            for block in FRAME_SIZE / SIZE_CLASSES[class]..BITMAP_WORDS * 64 {
                slab.used[block / 64] |= 1 << (block % 64);
            }
        }
        self.buckets[bucket] = link;
        self.link_partial(link, class);
        Ok(())
    }

    fn slab_mut(&mut self, link: Link) -> Option<&mut Slab> {
        self.slabs.get_mut(usize::from(link).checked_sub(1)?)
    }

    /// The slab carved from `frame`.
    fn find(&mut self, frame: usize) -> Option<Link> {
        let mut link = self.buckets[frame % BUCKETS];
        while link != 0 {
            let slab = self.slab_mut(link)?;
            if slab.frame as usize == frame {
                return Some(link);
            }
            link = slab.hash_next;
        }
        None
    }

    /// Put a slab at the head of the list of its class.
    fn link_partial(&mut self, link: Link, class: usize) {
        let head = self.partial[class];
        if let Some(slab) = self.slab_mut(link) {
            slab.next = head;
            slab.previous = 0;
        }
        if let Some(slab) = self.slab_mut(head) {
            slab.previous = link;
        }
        self.partial[class] = link;
    }

    /// Take a slab out of the list of its class.
    fn unlink(&mut self, link: Link, class: usize) {
        let Some(&mut Slab { next, previous, .. }) = self.slab_mut(link) else {
            return;
        };
        match self.slab_mut(previous) {
            Some(slab) => slab.next = next,
            None => self.partial[class] = next,
        }
        if let Some(slab) = self.slab_mut(next) {
            slab.previous = previous;
        }
    }

    /// Take a slab out of its bucket and keep its descriptor for later.
    fn forget(&mut self, link: Link, frame: usize) {
        let bucket = frame % BUCKETS;
        let after = self.slab_mut(link).map_or(0, |slab| slab.hash_next);
        if self.buckets[bucket] == link {
            self.buckets[bucket] = after;
        } else {
            let mut previous = self.buckets[bucket];
            while let Some(slab) = self.slab_mut(previous) {
                if slab.hash_next == link {
                    slab.hash_next = after;
                    break;
                }
                previous = slab.hash_next;
            }
        }
        let unused = self.unused;
        if let Some(slab) = self.slab_mut(link) {
            *slab = Slab::UNUSED;
            slab.next = unused;
        }
        self.unused = link;
    }
}

impl Default for SizeClassHeap {
    fn default() -> Self {
        Self::new()
    }
}

/// Virtual address of the first byte of `frame`.
///
/// The kernel runs from the higher half, so a frame index only becomes a usable
/// pointer once it goes through the direct map.
fn frame_address(frame: usize) -> u64 {
    phys_to_virt(frame as u64 * FRAME_SIZE as u64)
}

/// Size class that serves `size`, or `None` for a large request.
fn class_for(size: usize) -> Option<usize> {
    let mut class = 0;
    while class < CLASS_COUNT {
        if size <= SIZE_CLASSES[class] {
            return Some(class);
        }
        class += 1;
    }
    None
}

/// Buddy order needed for `size` bytes rounded up to whole frames.
fn pages_order(size: usize) -> Option<u8> {
    let pages = size.checked_add(FRAME_SIZE - 1)? / FRAME_SIZE;
    let rounded = pages.checked_next_power_of_two()?;
    let order = rounded.trailing_zeros() as u8;
    if order > MAX_ORDER {
        None
    } else {
        Some(order)
    }
}
