// SPDX-License-Identifier: GPL-2.0-only
//! Frames that more than one address space maps.
//!
//! `fork` does not copy the memory of a program: parent and child map the same
//! frames, read only, and the first one to write gets a frame of its own. This
//! table counts, for each frame, the mappings beyond the first. A frame that
//! counts none has one owner, so whoever gives back a frame of user memory asks
//! [`release`] first.
//!
//! The counts are two bytes for each frame, in blocks that are taken from the
//! frame allocator the first time a frame of their range is shared and are kept.

use core::sync::atomic::{AtomicU64, Ordering};

use rabbit_mm::{phys_to_virt, FRAME_SIZE};

use crate::memory;
use crate::sync::IrqSpinLock;

/// Buddy order of one block of counts: 64 KiB.
const CHUNK_ORDER: u8 = 4;
/// Frames whose counts one block holds: 128 MiB of memory.
const PER_CHUNK: usize = (FRAME_SIZE << CHUNK_ORDER) / 2;
/// Blocks for all the frames the allocator can describe.
const CHUNKS: usize = memory::MAX_FRAMES.div_ceil(PER_CHUNK);

/// Physical address of each block, zero while there is none.
static BLOCKS: [AtomicU64; CHUNKS] = [const { AtomicU64::new(0) }; CHUNKS];

/// Guards the counts. Taken after the user memory lock and before the one of the
/// allocator.
static LOCK: IrqSpinLock = IrqSpinLock::new("shared frames");

/// The count of `frame`, if its block exists. The caller holds [`LOCK`].
fn count(frame: u64) -> Option<*mut u16> {
    let index = usize::try_from(frame).ok()? / FRAME_SIZE;
    let block = BLOCKS.get(index / PER_CHUNK)?.load(Ordering::Relaxed);
    if block == 0 {
        return None;
    }
    // SAFETY: the block has `PER_CHUNK` counts and the index is below that.
    Some(unsafe { (phys_to_virt(block) as *mut u16).add(index % PER_CHUNK) })
}

/// One more mapping of `frame`. `None` when there is no memory to count it.
#[must_use]
pub fn add(frame: u64) -> Option<()> {
    let _guard = LOCK.lock();
    let index = usize::try_from(frame).ok()? / FRAME_SIZE;
    let slot = BLOCKS.get(index / PER_CHUNK)?;
    if slot.load(Ordering::Relaxed) == 0 {
        let block = memory::with(|manager| manager.alloc_user_zeroed_block(CHUNK_ORDER))??;
        slot.store(block, Ordering::Relaxed);
    }
    let count = count(frame)?;
    // SAFETY: the pointer is into a live block and the lock is held.
    unsafe { *count = (*count).checked_add(1)? };
    Some(())
}

/// `true` when another mapping of `frame` exists.
pub fn is_shared(frame: u64) -> bool {
    let _guard = LOCK.lock();
    // SAFETY: as in `add`.
    count(frame).is_some_and(|count| unsafe { *count } != 0)
}

/// A mapping of `frame` goes away. `true` when it was the last one and the frame
/// is for the caller to give back.
#[must_use]
pub fn release(frame: u64) -> bool {
    let _guard = LOCK.lock();
    let Some(count) = count(frame) else {
        return true;
    };
    // SAFETY: as in `add`.
    unsafe {
        if *count == 0 {
            return true;
        }
        *count -= 1;
    }
    false
}
