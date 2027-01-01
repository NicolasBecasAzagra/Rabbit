// SPDX-License-Identifier: GPL-2.0-only
//! Buddy allocator over 4 KiB physical frames.
//!
//! The allocator manages a contiguous range of frame indices `0..managed`.
//! Frame index `i` describes the physical frame at `i * FRAME_SIZE`, so the
//! kernel's frame indices are physical frame numbers.
//!
//! One metadata byte per frame records the state of that frame:
//!
//! - `0x00..=0x0f`: head of a free block, the low bits hold its order;
//! - `0x80..=0x8f`: head of an allocated block, the low bits hold its order;
//! - `0xfe`: the frame is covered by a larger block and is not a head;
//! - `0xff`: the frame was never released to the allocator.
//!
//! Storing the order of allocated blocks is what makes a double free and a
//! free with the wrong order detectable instead of corrupting the free lists.

use crate::store::BlockStore;
use crate::{FrameError, FrameSource, MAX_ORDER};

/// Metadata byte of a free block head; the order is stored in the low bits.
const FREE: u8 = 0x00;
/// Metadata byte of an allocated block head; the order is stored in the low
/// bits and the high bit is always set.
const OWNED: u8 = 0x80;
/// Frame covered by a larger block.
const COVERED: u8 = 0xFE;
/// Frame that was never released to the allocator.
const RESERVED: u8 = 0xFF;
/// Mask that extracts the order from a metadata byte.
const ORDER_MASK: u8 = 0x7F;

/// Number of buddy orders, including order 0.
const ORDERS: usize = MAX_ORDER as usize + 1;

/// Frames of one chunk of the search summary, as an order: 1 GiB.
const CHUNK_ORDER: usize = 18;
/// Words of the summary of one order: 512 chunks, one bit each.
const SUMMARY_WORDS: usize = 8;

/// A buddy allocator over a contiguous range of 4 KiB frames.
#[derive(Debug)]
pub struct BuddyAllocator<S> {
    store: S,
    managed_frames: usize,
    free_frames: usize,
    free_per_order: [usize; ORDERS],
    /// Lower bound for the next search at each order. It only ever moves
    /// forward while allocating and is pulled back when a block is freed, so a
    /// search rarely rescans the whole metadata.
    hint: [usize; ORDERS],
    /// The chunks that may hold a free block of each order, one bit each. A
    /// chunk is marked when a block is freed into it and unmarked by a search
    /// that read all of it in vain, so a search does not walk the metadata of
    /// hundreds of GiB to reach one block. Chunks past the last bit are always
    /// searched.
    free_chunks: [[u64; SUMMARY_WORDS]; ORDERS],
}

impl<S: BlockStore> BuddyAllocator<S> {
    /// Create an allocator that manages `managed_frames` frames.
    ///
    /// Every frame starts reserved: [`BuddyAllocator::release_range`] hands
    /// ranges of usable RAM to the allocator. The store must be able to
    /// describe every managed frame, so a store shorter than `managed_frames`
    /// is rejected instead of silently ignoring the tail.
    pub fn new(mut store: S, managed_frames: usize) -> Result<Self, FrameError> {
        if managed_frames > store.len() {
            return Err(FrameError::MetadataTooSmall {
                required: managed_frames,
                available: store.len(),
            });
        }

        store.fill(0..managed_frames, RESERVED);

        Ok(Self {
            store,
            managed_frames,
            free_frames: 0,
            free_per_order: [0; ORDERS],
            hint: [0; ORDERS],
            free_chunks: [[0; SUMMARY_WORDS]; ORDERS],
        })
    }

    /// Number of frames the allocator manages.
    pub fn managed_frames(&self) -> usize {
        self.managed_frames
    }

    /// Number of frames that are currently free, across all orders.
    pub fn free_frames(&self) -> usize {
        self.free_frames
    }

    /// Number of free blocks of `order`, or `None` when the order is invalid.
    pub fn free_blocks_at(&self, order: u8) -> Option<usize> {
        self.free_per_order.get(usize::from(order)).copied()
    }

    /// Number of free frames that live in blocks of `order`.
    pub fn free_frames_at(&self, order: u8) -> Option<usize> {
        let blocks = self.free_blocks_at(order)?;
        Some(blocks << order)
    }

    /// Release `count` reserved frames starting at `start` to the allocator.
    ///
    /// The range is cut into aligned power-of-two blocks so that every free
    /// block can be merged with its buddy later. Releasing a frame twice is
    /// rejected.
    pub fn release_range(&mut self, start: usize, count: usize) -> Result<(), FrameError> {
        let end = start
            .checked_add(count)
            .ok_or(FrameError::OutOfRange { frame: start })?;
        if end > self.managed_frames {
            return Err(FrameError::OutOfRange { frame: end - 1 });
        }

        for index in start..end {
            if self.store.get(index) != RESERVED {
                return Err(FrameError::AlreadyManaged { frame: index });
            }
        }

        let mut cursor = start;
        let mut remaining = count;
        while remaining > 0 {
            let order = fitting_order(cursor, remaining);
            self.mark_free(cursor, order);
            let size = 1usize << order;
            cursor += size;
            remaining -= size;
        }

        Ok(())
    }

    /// Allocate a block of `1 << order` frames and return its head frame.
    pub fn allocate(&mut self, order: u8) -> Result<usize, FrameError> {
        if order > MAX_ORDER {
            return Err(FrameError::OrderTooLarge {
                requested: order,
                max: MAX_ORDER,
            });
        }

        let mut level = usize::from(order);
        while level < ORDERS && self.free_per_order[level] == 0 {
            level += 1;
        }
        if level == ORDERS {
            return Err(FrameError::OutOfMemory);
        }

        // `free_per_order` said a block exists, so the scan must find it.
        let base = self.find_free(level as u8).ok_or(FrameError::OutOfMemory)?;

        Ok(self.take(base, level as u8, order))
    }

    /// [`BuddyAllocator::allocate`] for a block that ends at or before frame
    /// `end`, for a device that cannot reach higher.
    pub fn allocate_below(&mut self, order: u8, end: usize) -> Result<usize, FrameError> {
        if order > MAX_ORDER {
            return Err(FrameError::OrderTooLarge {
                requested: order,
                max: MAX_ORDER,
            });
        }
        // A block of any larger order starts where one of `order` may.
        let end = end.min(self.managed_frames) & !((1usize << order) - 1);
        for level in order..=MAX_ORDER {
            if self.free_per_order[usize::from(level)] == 0 {
                continue;
            }
            if let Some(base) = self.scan(level, 0, end) {
                return Ok(self.take(base, level, order));
            }
        }
        Err(FrameError::OutOfMemory)
    }

    /// Take a block of `order` from the start of the free block of `level` at
    /// `base`.
    fn take(&mut self, base: usize, level: u8, order: u8) -> usize {
        // Split the block down to the requested order, keeping the lower half.
        let current = base;
        let mut current_order = level;
        while current_order > order {
            self.free_per_order[usize::from(current_order)] -= 1;
            current_order -= 1;
            let half = 1usize << current_order;
            self.store.set(current, FREE | current_order);
            self.store.set(current + half, FREE | current_order);
            self.note_free(current + half, current_order);
            self.free_per_order[usize::from(current_order)] += 2;
            self.hint[usize::from(current_order)] =
                self.hint[usize::from(current_order)].min(current + half);
            // Frames that are not block heads keep their `COVERED` marker.
        }

        self.store.set(current, OWNED | order);
        self.free_per_order[usize::from(order)] -= 1;
        self.free_frames -= 1 << order;
        let size = 1usize << order;
        self.hint[usize::from(order)] = (current + size).min(self.managed_frames);

        current
    }

    /// Allocate a block of `1 << order` frames and hand it out as that many
    /// separate order 0 frames. Returns the first frame; the rest follow it.
    ///
    /// One search and one split chain pay for the whole run instead of one per
    /// frame, which is what a caller that takes frames one at a time, such as
    /// the page fault handler, needs. Every frame of the run is then owned on
    /// its own, so it can be freed with `deallocate(frame, 0)` and merges with
    /// its buddy exactly like a frame taken by `allocate(0)`. The run as a whole
    /// cannot be freed at `order`: the allocator no longer knows it as a block.
    pub fn allocate_split(&mut self, order: u8) -> Result<usize, FrameError> {
        let head = self.allocate(order)?;
        self.split_allocated(head, order)?;
        Ok(head)
    }

    /// Turn the allocated block of `order` at `frame` into separate order 0
    /// frames, each freed on its own from then on.
    pub fn split_allocated(&mut self, frame: usize, order: u8) -> Result<(), FrameError> {
        if frame >= self.managed_frames || self.store.get(frame) != OWNED | order {
            return Err(FrameError::NotAllocated { frame });
        }
        for offset in 0..(1usize << order) {
            self.store.set(frame + offset, OWNED);
        }
        Ok(())
    }

    /// Free a block of `1 << order` frames that starts at `frame`.
    ///
    /// The block must come from [`BuddyAllocator::allocate`] with the same
    /// order. A frame that is not the head of an allocated block, a double
    /// free and a mismatched order are reported as errors.
    pub fn deallocate(&mut self, frame: usize, order: u8) -> Result<(), FrameError> {
        if order > MAX_ORDER {
            return Err(FrameError::OrderTooLarge {
                requested: order,
                max: MAX_ORDER,
            });
        }
        let size = 1usize << order;
        if frame >= self.managed_frames || frame + size > self.managed_frames {
            return Err(FrameError::OutOfRange { frame });
        }
        if !frame.is_multiple_of(size) {
            return Err(FrameError::NotAllocated { frame });
        }

        let state = self.store.get(frame);
        if state != OWNED | order {
            let stored_order = state & ORDER_MASK;
            if state & OWNED != 0 && stored_order <= MAX_ORDER {
                return Err(FrameError::OrderMismatch {
                    frame,
                    stored: stored_order,
                    requested: order,
                });
            }
            return Err(FrameError::NotAllocated { frame });
        }

        let mut head = frame;
        let mut level = order;
        self.store.set(head, FREE | level);
        self.note_free(head, level);
        self.free_per_order[usize::from(level)] += 1;
        self.free_frames += size;
        self.hint[usize::from(level)] = self.hint[usize::from(level)].min(head);

        // Merge with the buddy for as long as both halves are free.
        while level < MAX_ORDER {
            let buddy = head ^ (1usize << level);
            if buddy >= self.managed_frames || self.store.get(buddy) != FREE | level {
                break;
            }
            self.free_per_order[usize::from(level)] -= 2;
            self.store.set(head, COVERED);
            self.store.set(buddy, COVERED);
            level += 1;
            head = head.min(buddy);
            self.store.set(head, FREE | level);
            self.note_free(head, level);
            self.free_per_order[usize::from(level)] += 1;
            self.hint[usize::from(level)] = self.hint[usize::from(level)].min(head);
        }

        Ok(())
    }

    /// Record that the chunk of `base` holds a free block of `order`.
    fn note_free(&mut self, base: usize, order: u8) {
        let chunk = base >> CHUNK_ORDER;
        if let Some(word) = self.free_chunks[usize::from(order)].get_mut(chunk / 64) {
            *word |= 1 << (chunk % 64);
        }
    }

    /// Find a free block of `order`, starting from the order hint.
    fn find_free(&mut self, order: u8) -> Option<usize> {
        let size = 1usize << order;
        // A block is aligned to its size, so no other index can head one.
        let start = self.hint[usize::from(order)].min(self.managed_frames) & !(size - 1);

        let found = self
            .scan(order, start, self.managed_frames)
            .or_else(|| self.scan(order, 0, start));
        self.hint[usize::from(order)] = match found {
            Some(index) => (index + size).min(self.managed_frames),
            None => 0,
        };
        found
    }

    /// The first free block of `order` in `[from, to)`, both aligned to it,
    /// reading only the chunks the summary names.
    fn scan(&mut self, order: u8, from: usize, to: usize) -> Option<usize> {
        let size = 1usize << order;
        let level = usize::from(order);
        let mut index = from;
        while index < to {
            let chunk = index >> CHUNK_ORDER;
            let chunk_end = (chunk + 1) << CHUNK_ORDER;
            let bit = 1u64 << (chunk % 64);
            let marked = self.free_chunks[level]
                .get(chunk / 64)
                .is_none_or(|word| word & bit != 0);
            if marked {
                let mut at = index;
                while at < chunk_end.min(to) {
                    if self.store.get(at) == FREE | order {
                        return Some(at);
                    }
                    at += size;
                }
                // Only a chunk read from its first frame is known to be empty.
                let whole = index == chunk << CHUNK_ORDER && chunk_end <= to;
                if let Some(word) = self.free_chunks[level].get_mut(chunk / 64) {
                    if whole {
                        *word &= !bit;
                    }
                }
            }
            // A block larger than a chunk takes the next aligned index.
            index = chunk_end.next_multiple_of(size);
        }
        None
    }

    /// Mark the block at `base` as free and account for it.
    fn mark_free(&mut self, base: usize, order: u8) {
        let size = 1usize << order;
        self.store.set(base, FREE | order);
        self.note_free(base, order);
        self.store.fill(base + 1..base + size, COVERED);
        self.free_per_order[usize::from(order)] += 1;
        self.free_frames += size;
        self.hint[usize::from(order)] = self.hint[usize::from(order)].min(base);
    }
}

impl<S: BlockStore> FrameSource for BuddyAllocator<S> {
    fn alloc_frames(&mut self, order: u8) -> Option<usize> {
        self.allocate(order).ok()
    }

    fn free_frames(&mut self, frame: usize, order: u8) -> Result<(), FrameError> {
        self.deallocate(frame, order)
    }
}

/// Largest order that fits `count` frames starting at an aligned `base`.
fn fitting_order(base: usize, count: usize) -> u8 {
    if count == 0 {
        return 0;
    }
    let alignment = if base == 0 {
        MAX_ORDER
    } else {
        base.trailing_zeros().min(u32::from(MAX_ORDER)) as u8
    };
    let capacity = (usize::BITS - 1 - count.leading_zeros()) as u8;
    alignment.min(capacity).min(MAX_ORDER)
}
