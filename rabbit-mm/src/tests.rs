// SPDX-License-Identifier: GPL-2.0-only
//! Host unit tests for the buddy allocator and the size-class heap.

use crate::buddy::BuddyAllocator;
use crate::heap::{HeapError, SizeClassHeap, Slab, MAX_SMALL, SIZE_CLASSES};
use crate::paging::{
    directories_for, entry, large_page_entry, large_pages_for, user_large_page_entry,
    user_page_entry, user_table_entry, Indices, ACCESSED, DIRECTORY_SPAN, DIRTY, LARGE_PAGE,
    LARGE_PAGE_SIZE, PAGE_SIZE, PRESENT, USER, WRITABLE,
};
use crate::store::{SliceStore, VecStore};
use crate::{
    phys_to_virt, virt_to_phys, FrameError, DIRECT_MAP_BASE, DIRECT_MAP_LIMIT, FRAME_SIZE,
    LARGE_PAGE_ORDER, MAX_ORDER,
};

/// Virtual address the linker script links the kernel image at.
const KERNEL_VIRTUAL_BASE: u64 = 0xffff_ffff_8000_0000;

/// Physical address the linker script loads the kernel image at.
const KERNEL_PHYSICAL_BASE: u64 = 0x10_0000;

/// Allocator of `frames` frames with every frame released to it.
fn released(frames: usize) -> BuddyAllocator<VecStore> {
    let mut allocator = BuddyAllocator::new(VecStore::new(frames), frames).expect("store is large");
    allocator
        .release_range(0, frames)
        .expect("release the whole range");
    allocator
}

#[test]
fn reports_managed_and_free_frames() {
    let allocator = released(64);
    assert_eq!(allocator.managed_frames(), 64);
    assert_eq!(allocator.free_frames(), 64);
    assert_eq!(allocator.free_frames_at(6), Some(64));
    assert_eq!(allocator.free_frames_at(0), Some(0));
}

#[test]
fn allocates_and_frees_a_single_frame() {
    let mut allocator = released(8);
    let frame = allocator.allocate(0).expect("frame available");
    assert!(frame < 8);
    assert_eq!(allocator.free_frames(), 7);
    allocator.deallocate(frame, 0).expect("frame was allocated");
    assert_eq!(allocator.free_frames(), 8);
}

#[test]
fn splitting_creates_aligned_buddies() {
    let mut allocator = released(8);
    assert_eq!(allocator.allocate(0), Ok(0));
    assert_eq!(allocator.free_blocks_at(0), Some(1));
    assert_eq!(allocator.free_blocks_at(1), Some(1));
    assert_eq!(allocator.free_blocks_at(2), Some(1));
    assert_eq!(allocator.free_blocks_at(3), Some(0));
    assert_eq!(allocator.free_frames(), 7);
}

#[test]
fn merging_buddies_rebuilds_a_larger_block() {
    let mut allocator = released(8);
    let first = allocator.allocate(0).expect("frame available");
    let second = allocator.allocate(0).expect("frame available");
    assert_eq!(first ^ 1, second);

    allocator.deallocate(first, 0).expect("frame was allocated");
    // The buddy is still allocated, so nothing can merge yet.
    assert_eq!(allocator.free_blocks_at(0), Some(1));
    assert_eq!(allocator.free_blocks_at(1), Some(1));

    allocator
        .deallocate(second, 0)
        .expect("frame was allocated");
    assert_eq!(allocator.free_blocks_at(0), Some(0));
    assert_eq!(allocator.free_blocks_at(3), Some(1));
    assert_eq!(allocator.free_frames(), 8);
}

#[test]
fn allocates_and_frees_a_run_of_frames() {
    let mut allocator = released(64);
    let base = allocator.allocate(3).expect("order 3 block available");
    assert_eq!(base % 8, 0);
    assert_eq!(allocator.free_frames(), 56);
    allocator.deallocate(base, 3).expect("block was allocated");
    assert_eq!(allocator.free_frames(), 64);
    assert_eq!(allocator.free_blocks_at(6), Some(1));
}

#[test]
fn exhaustion_returns_out_of_memory() {
    let mut allocator = released(4);
    for _ in 0..4 {
        assert!(allocator.allocate(0).is_ok());
    }
    assert_eq!(allocator.free_frames(), 0);
    assert_eq!(allocator.allocate(0), Err(FrameError::OutOfMemory));
}

#[test]
fn supports_the_largest_order() {
    let frames = 1usize << MAX_ORDER;
    let mut allocator = released(frames);
    assert_eq!(allocator.free_blocks_at(MAX_ORDER), Some(1));

    let base = allocator
        .allocate(MAX_ORDER)
        .expect("largest block available");
    assert_eq!(base, 0);
    assert_eq!(allocator.free_frames(), 0);

    // The order sits in the low seven bits, so it still decodes next to OWNED.
    assert_eq!(
        allocator.deallocate(base, 0),
        Err(FrameError::OrderMismatch {
            frame: 0,
            stored: MAX_ORDER,
            requested: 0
        })
    );

    allocator
        .deallocate(base, MAX_ORDER)
        .expect("block was allocated");
    assert_eq!(allocator.free_blocks_at(MAX_ORDER), Some(1));
    assert_eq!(allocator.free_frames(), frames);
}

#[test]
fn a_slice_store_drives_the_allocator() {
    let memory: &'static mut [u8] = Box::leak(vec![0u8; 64].into_boxed_slice());
    let mut allocator = BuddyAllocator::new(SliceStore::new(memory), 64).expect("store is large");
    allocator
        .release_range(0, 64)
        .expect("release the whole range");
    let frame = allocator.allocate(0).expect("frame available");
    allocator.deallocate(frame, 0).expect("frame was allocated");
    assert_eq!(allocator.free_frames(), 64);
}

#[test]
fn rejects_requests_outside_the_managed_range() {
    let mut allocator = released(8);
    assert_eq!(
        allocator.allocate(MAX_ORDER + 1),
        Err(FrameError::OrderTooLarge {
            requested: MAX_ORDER + 1,
            max: MAX_ORDER
        })
    );
    assert_eq!(
        allocator.release_range(4, 8),
        Err(FrameError::OutOfRange { frame: 11 })
    );
    assert_eq!(
        allocator.deallocate(8, 0),
        Err(FrameError::OutOfRange { frame: 8 })
    );
}

#[test]
fn detects_a_double_free() {
    let mut allocator = released(4);
    let frame = allocator.allocate(0).expect("frame available");
    allocator.deallocate(frame, 0).expect("frame was allocated");
    assert_eq!(
        allocator.deallocate(frame, 0),
        Err(FrameError::NotAllocated { frame })
    );
}

#[test]
fn detects_a_free_with_the_wrong_order() {
    let mut allocator = released(4);
    let base = allocator.allocate(1).expect("order 1 block available");
    assert_eq!(
        allocator.deallocate(base, 0),
        Err(FrameError::OrderMismatch {
            frame: base,
            stored: 1,
            requested: 0
        })
    );
    assert_eq!(allocator.free_frames(), 2);
}

#[test]
fn detects_a_free_of_a_non_head_frame() {
    let mut allocator = released(8);
    let base = allocator.allocate(2).expect("order 2 block available");
    assert_eq!(
        allocator.deallocate(base + 1, 0),
        Err(FrameError::NotAllocated { frame: base + 1 })
    );
}

#[test]
fn rejects_a_free_of_a_reserved_frame() {
    let mut allocator = BuddyAllocator::new(VecStore::new(1024), 1024).expect("store is large");
    allocator.release_range(0, 512).expect("release half");
    for order in [0, LARGE_PAGE_ORDER] {
        assert_eq!(
            allocator.deallocate(512, order),
            Err(FrameError::NotAllocated { frame: 512 })
        );
    }
    assert_eq!(
        allocator.split_allocated(512, LARGE_PAGE_ORDER),
        Err(FrameError::NotAllocated { frame: 512 })
    );
    assert_eq!(allocator.free_frames(), 512);
}

#[test]
fn detects_a_repeated_release() {
    let mut allocator = released(8);
    assert_eq!(
        allocator.release_range(0, 4),
        Err(FrameError::AlreadyManaged { frame: 0 })
    );
}

#[test]
fn rejects_metadata_smaller_than_the_managed_frames() {
    let error = BuddyAllocator::new(VecStore::new(8), 16).expect_err("store is too small");
    assert_eq!(
        error,
        FrameError::MetadataTooSmall {
            required: 16,
            available: 8
        }
    );
}

#[test]
fn free_frame_count_returns_to_the_baseline() {
    let mut allocator = released(256);
    let baseline = allocator.free_frames();

    let mut held = Vec::new();
    let mut order = 0;
    while held.len() < 64 {
        match allocator.allocate(order) {
            Ok(frame) => held.push((frame, order)),
            Err(FrameError::OutOfMemory) => break,
            Err(error) => panic!("unexpected error: {error:?}"),
        }
        order = (order + 1) % 4;
    }
    assert_eq!(
        allocator.free_frames(),
        baseline - held.iter().map(|(_, o)| 1 << o).sum::<usize>()
    );

    for (frame, order) in held.into_iter().rev() {
        allocator
            .deallocate(frame, order)
            .expect("block was allocated");
    }
    assert_eq!(allocator.free_frames(), baseline);
    assert_eq!(allocator.free_frames_at(8), Some(256));
}

#[test]
fn a_run_never_leaves_the_managed_range() {
    let mut allocator = released(12);
    // 12 frames cannot form an aligned run of 16, so order 4 is unavailable.
    assert_eq!(allocator.allocate(4), Err(FrameError::OutOfMemory));
    for _ in 0..3 {
        let base = allocator.allocate(2).expect("order 2 block available");
        assert!(base + 4 <= 12);
    }
}

fn heap(frames: usize) -> (SizeClassHeap, BuddyAllocator<VecStore>) {
    // Frame 0 is the null page: release the range starting at frame 1, the way
    // the kernel reserves its low memory.
    let mut frames_allocator =
        BuddyAllocator::new(VecStore::new(frames + 1), frames + 1).expect("store is large");
    frames_allocator
        .release_range(1, frames)
        .expect("release the frame range");
    (heap_with_slabs(64), frames_allocator)
}

fn heap_with_slabs(slabs: usize) -> SizeClassHeap {
    let mut heap = SizeClassHeap::new();
    heap.set_slab_table(vec![Slab::UNUSED; slabs].leak());
    heap
}

#[test]
fn the_slab_table_bounds_the_small_blocks() {
    let (_, mut frames) = heap(8);
    let mut heap = heap_with_slabs(2);
    let blocks: Vec<_> = (0..(2 * FRAME_SIZE / 1024))
        .map(|_| heap.alloc(&mut frames, 1024).expect("two slabs"))
        .collect();
    assert!(heap.alloc(&mut frames, 1024).is_none());
    assert!(heap.alloc(&mut frames, 16).is_none());
    // A descriptor given back serves any class.
    for ptr in &blocks[..FRAME_SIZE / 1024] {
        heap.dealloc(&mut frames, *ptr, 1024)
            .expect("block was allocated");
    }
    assert!(heap.alloc(&mut frames, 16).is_some());
}

#[test]
fn size_classes_return_aligned_blocks() {
    let (mut heap, mut frames) = heap(32);
    let mut blocks = Vec::new();
    for size in SIZE_CLASSES {
        let ptr = heap.alloc(&mut frames, size).expect("class has a slab");
        let address = ptr.as_ptr() as usize;
        assert_eq!(address % 16, 0, "size {size} is not 16-byte aligned");
        blocks.push((address, size));
    }
    blocks.sort_unstable();
    for pair in blocks.windows(2) {
        assert!(pair[0].0 + pair[0].1 <= pair[1].0, "blocks overlap");
    }
}

#[test]
fn freeing_the_last_block_returns_its_frame() {
    let (mut heap, mut frames) = heap(8);
    let baseline = frames.free_frames();
    let ptr = heap.alloc(&mut frames, 16).expect("heap has a frame");
    assert_eq!(frames.free_frames(), baseline - 1);
    heap.dealloc(&mut frames, ptr, 16)
        .expect("block was allocated");
    assert_eq!(frames.free_frames(), baseline);
}

#[test]
fn large_requests_take_whole_frames() {
    let (mut heap, mut frames) = heap(16);
    let baseline = frames.free_frames();

    let page = heap.alloc(&mut frames, 4096).expect("frame available");
    assert_eq!((page.as_ptr() as usize) % FRAME_SIZE, 0);
    assert_eq!(frames.free_frames(), baseline - 1);

    let two_pages = heap.alloc(&mut frames, 8192).expect("two frames available");
    assert_eq!((two_pages.as_ptr() as usize) % (2 * FRAME_SIZE), 0);
    assert_eq!(frames.free_frames(), baseline - 3);

    heap.dealloc(&mut frames, page, 4096)
        .expect("block was allocated");
    heap.dealloc(&mut frames, two_pages, 8192)
        .expect("block was allocated");
    assert_eq!(frames.free_frames(), baseline);
}

#[test]
fn blocks_are_reused_after_a_free() {
    let (mut heap, mut frames) = heap(8);
    let first = heap.alloc(&mut frames, 64).expect("heap has a frame");
    heap.dealloc(&mut frames, first, 64)
        .expect("block was allocated");
    let second = heap.alloc(&mut frames, 64).expect("heap has a frame");
    assert_eq!(first, second);
}

#[test]
fn a_class_is_bounded_by_memory_and_not_by_a_fixed_count() {
    let (mut heap, mut frames) = heap(64);
    let baseline = frames.free_frames();
    let blocks: Vec<_> = (0..600)
        .map(|index| {
            heap.alloc(&mut frames, 256)
                .unwrap_or_else(|| panic!("block {index} with memory to spare"))
        })
        .collect();

    let mut addresses: Vec<_> = blocks.iter().map(|ptr| ptr.as_ptr() as usize).collect();
    addresses.sort_unstable();
    for pair in addresses.windows(2) {
        assert!(pair[0] + 256 <= pair[1], "blocks overlap");
    }

    // Free every other block first, so that slabs empty in the second pass.
    for ptr in blocks
        .iter()
        .step_by(2)
        .chain(blocks.iter().skip(1).step_by(2))
    {
        heap.dealloc(&mut frames, *ptr, 256)
            .expect("block was allocated");
    }
    assert_eq!(frames.free_frames(), baseline);
}

#[test]
fn an_empty_slab_goes_back_while_its_class_is_still_in_use() {
    let (mut heap, mut frames) = heap(8);
    let baseline = frames.free_frames();
    let blocks: Vec<_> = (0..(2 * FRAME_SIZE / 1024))
        .map(|_| heap.alloc(&mut frames, 1024).expect("heap has a frame"))
        .collect();
    assert_eq!(frames.free_frames(), baseline - 2);
    for ptr in &blocks[..FRAME_SIZE / 1024] {
        heap.dealloc(&mut frames, *ptr, 1024)
            .expect("block was allocated");
    }
    assert_eq!(frames.free_frames(), baseline - 1);
    for ptr in &blocks[FRAME_SIZE / 1024..] {
        heap.dealloc(&mut frames, *ptr, 1024)
            .expect("block was allocated");
    }
}

#[test]
fn a_double_free_is_seen_while_other_blocks_live() {
    let (mut heap, mut frames) = heap(8);
    let first = heap.alloc(&mut frames, 32).expect("heap has a frame");
    let _second = heap.alloc(&mut frames, 32).expect("heap has a frame");
    heap.dealloc(&mut frames, first, 32)
        .expect("block was allocated");
    assert_eq!(
        heap.dealloc(&mut frames, first, 32),
        Err(HeapError::DoubleFree)
    );
}

#[test]
fn detects_a_heap_double_free() {
    let (mut heap, mut frames) = heap(8);
    let ptr = heap.alloc(&mut frames, 32).expect("heap has a frame");
    heap.dealloc(&mut frames, ptr, 32)
        .expect("block was allocated");
    assert_eq!(
        heap.dealloc(&mut frames, ptr, 32),
        Err(HeapError::DoubleFree)
    );
}

#[test]
fn reports_out_of_memory_when_frames_run_out() {
    let (mut heap, mut frames) = heap(1);
    let ptr = heap.alloc(&mut frames, 4096).expect("single frame");
    assert!(heap.alloc(&mut frames, 4096).is_none());
    heap.dealloc(&mut frames, ptr, 4096)
        .expect("block was allocated");

    // One frame gives exactly one 16-byte slab: 256 blocks, then no more.
    let mut seen = Vec::new();
    for _ in 0..(FRAME_SIZE / 16) {
        seen.push(heap.alloc(&mut frames, 16).expect("slab has a block"));
    }
    assert!(heap.alloc(&mut frames, 16).is_none());
    for ptr in seen {
        heap.dealloc(&mut frames, ptr, 16)
            .expect("block was allocated");
    }
    assert_eq!(frames.free_frames(), 1);
}

#[test]
fn rejects_zero_sized_requests() {
    let (mut heap, mut frames) = heap(4);
    assert!(heap.alloc(&mut frames, 0).is_none());
    let ptr = heap
        .alloc(&mut frames, MAX_SMALL)
        .expect("heap has a frame");
    assert_eq!(heap.dealloc(&mut frames, ptr, 0), Err(HeapError::ZeroSize));
    heap.dealloc(&mut frames, ptr, MAX_SMALL)
        .expect("block was allocated");
}

#[test]
fn direct_map_translates_physical_addresses() {
    assert_eq!(phys_to_virt(0), DIRECT_MAP_BASE);
    assert_eq!(phys_to_virt(0x1000), DIRECT_MAP_BASE + 0x1000);
    assert_eq!(
        phys_to_virt(KERNEL_PHYSICAL_BASE),
        DIRECT_MAP_BASE + KERNEL_PHYSICAL_BASE
    );
    // The kernel half and the direct map never overlap.
    assert!(phys_to_virt(u32::MAX as u64) < KERNEL_VIRTUAL_BASE);
}

#[test]
fn virt_to_phys_round_trips_within_the_direct_map() {
    for physical in [
        0,
        1,
        FRAME_SIZE as u64,
        0xff00_0000,
        0x1ffd_f000,
        DIRECT_MAP_LIMIT - 1,
    ] {
        assert_eq!(virt_to_phys(phys_to_virt(physical)), Some(physical));
    }
}

#[test]
fn virt_to_phys_rejects_addresses_outside_the_direct_map() {
    assert_eq!(virt_to_phys(DIRECT_MAP_BASE - 1), None);
    assert_eq!(virt_to_phys(0), None);
    assert_eq!(virt_to_phys(KERNEL_VIRTUAL_BASE), None);
    // The direct map stops at 512 GiB of physical memory.
    assert_eq!(virt_to_phys(DIRECT_MAP_BASE + DIRECT_MAP_LIMIT), None);
    assert_eq!(
        virt_to_phys(DIRECT_MAP_BASE + DIRECT_MAP_LIMIT - 1),
        Some(DIRECT_MAP_LIMIT - 1)
    );
}

#[test]
fn frame_addresses_are_direct_map_addresses() {
    let (mut heap, mut frames) = heap(8);
    let page = heap
        .alloc(&mut frames, FRAME_SIZE)
        .expect("frame available");
    let address = page.as_ptr() as u64;
    assert!(address >= DIRECT_MAP_BASE);
    let physical = virt_to_phys(address).expect("block is in the direct map");
    assert_eq!(physical % FRAME_SIZE as u64, 0);
    heap.dealloc(&mut frames, page, FRAME_SIZE)
        .expect("block was allocated");
}

#[test]
fn index_extraction_matches_the_paging_hierarchy() {
    assert_eq!(
        Indices::of(KERNEL_VIRTUAL_BASE),
        Indices {
            pml4: 511,
            pdpt: 510,
            directory: 0,
            table: 0,
        }
    );
    assert_eq!(
        Indices::of(DIRECT_MAP_BASE),
        Indices {
            pml4: 273,
            pdpt: 0,
            directory: 0,
            table: 0,
        }
    );
    // 2 MiB later in the direct map is the next page directory entry.
    let next = Indices::of(DIRECT_MAP_BASE + LARGE_PAGE_SIZE);
    assert_eq!(next.directory, 1);
    assert_eq!(next.pdpt, 0);
    // 1 GiB later moves to the next page directory pointer entry.
    assert_eq!(Indices::of(DIRECT_MAP_BASE + DIRECTORY_SPAN).pdpt, 1);
    // The kernel image and the direct map live in different PML4 entries.
    assert_ne!(
        Indices::of(KERNEL_VIRTUAL_BASE).pml4,
        Indices::of(DIRECT_MAP_BASE).pml4
    );
}

#[test]
fn entries_carry_the_address_and_the_flags() {
    assert_eq!(entry(0x1234_5000), 0x1234_5000 | PRESENT | WRITABLE);
    // The low bits of the address never leak into the flags.
    assert_eq!(
        entry(0x1000_0fff),
        (0x1000_0fff & !0xfff) | PRESENT | WRITABLE
    );
}

#[test]
fn large_pages_require_two_mib_alignment() {
    assert_eq!(
        large_page_entry(0x20_0000),
        Some(0x20_0000 | PRESENT | WRITABLE | LARGE_PAGE)
    );
    assert_eq!(large_page_entry(KERNEL_PHYSICAL_BASE), None);
    assert_eq!(large_page_entry(0x20_1000), None);
}

#[test]
fn a_user_page_is_installed_already_used() {
    // The access that raised the fault runs again at once: with the flags
    // already set, the CPU has no entry to update behind it.
    assert_eq!(
        user_page_entry(0x1000, true),
        0x1000 | PRESENT | WRITABLE | USER | ACCESSED | DIRTY
    );
    // A read only page is never written, so it never gets the dirty flag.
    assert_eq!(
        user_page_entry(0x1000, false),
        0x1000 | PRESENT | USER | ACCESSED
    );
    assert_eq!(
        user_table_entry(0x2000),
        0x2000 | PRESENT | WRITABLE | USER | ACCESSED
    );
}

#[test]
fn a_user_large_page_is_reachable_from_ring_three() {
    assert_eq!(
        user_large_page_entry(0x40_0000, true),
        Some(0x40_0000 | PRESENT | WRITABLE | USER | ACCESSED | DIRTY | LARGE_PAGE)
    );
    assert_eq!(
        user_large_page_entry(0x40_0000, false),
        Some(0x40_0000 | PRESENT | USER | ACCESSED | LARGE_PAGE)
    );
    assert_eq!(user_large_page_entry(0x40_1000, true), None);
}

#[test]
fn the_allocator_serves_a_two_mib_block() {
    let frames = 1usize << LARGE_PAGE_ORDER;
    let mut allocator = released(frames);
    let base = allocator
        .allocate(LARGE_PAGE_ORDER)
        .expect("one large block available");
    assert_eq!(base, 0);
    assert_eq!(allocator.free_frames(), 0);
    allocator
        .deallocate(base, LARGE_PAGE_ORDER)
        .expect("block was allocated");
    assert_eq!(allocator.free_frames(), frames);
}

#[test]
fn spans_are_rounded_up_to_whole_pages() {
    assert_eq!(large_pages_for(0, 0), 0);
    assert_eq!(large_pages_for(0, 1), 1);
    assert_eq!(large_pages_for(0, LARGE_PAGE_SIZE), 1);
    assert_eq!(large_pages_for(0x100000, 0x15d000), 1);
    assert_eq!(large_pages_for(0x200000, 0x400000), 1);

    assert_eq!(directories_for(0), 0);
    assert_eq!(directories_for(0x1ffd_f000), 1);
    assert_eq!(directories_for(DIRECTORY_SPAN), 1);
    assert_eq!(directories_for(DIRECTORY_SPAN + 1), 2);
    // QEMU is started with 512 MiB, which fits in one page directory.
    assert_eq!(directories_for(512 * 1024 * 1024), 1);
    // The page table sizes the boot code uses.
    assert_eq!(PAGE_SIZE * 512, LARGE_PAGE_SIZE);
}

#[test]
fn a_split_run_gives_every_frame_its_own_owner() {
    let mut allocator = released(64);
    let base = allocator.allocate_split(5).expect("a run of 32 frames");
    assert_eq!(allocator.free_frames(), 32);
    // The run as a whole is no longer a block, so freeing it at its order is
    // refused instead of corrupting the free lists.
    assert!(allocator.deallocate(base, 5).is_err());
    // Every frame frees on its own, at order 0.
    for offset in 0..32 {
        allocator
            .deallocate(base + offset, 0)
            .expect("each frame of the run is owned");
    }
    assert_eq!(allocator.free_frames(), 64);
}

#[test]
fn the_frames_of_a_split_run_merge_back_into_blocks() {
    let mut allocator = released(64);
    let before = (0..=MAX_ORDER)
        .map(|order| allocator.free_blocks_at(order))
        .collect::<Vec<_>>();
    let base = allocator.allocate_split(5).expect("a run of 32 frames");
    for offset in 0..32 {
        allocator.deallocate(base + offset, 0).expect("owned");
    }
    let after = (0..=MAX_ORDER)
        .map(|order| allocator.free_blocks_at(order))
        .collect::<Vec<_>>();
    // The same free blocks as before: nothing was left fragmented.
    assert_eq!(before, after);
}

#[test]
fn a_frame_of_a_split_run_cannot_be_freed_twice() {
    let mut allocator = released(64);
    let base = allocator.allocate_split(3).expect("a run of 8 frames");
    allocator.deallocate(base + 2, 0).expect("first free");
    assert!(allocator.deallocate(base + 2, 0).is_err());
    assert_eq!(allocator.free_frames(), 64 - 7);
}

#[test]
fn a_split_run_fails_when_no_block_is_large_enough() {
    let mut allocator = released(4);
    assert!(allocator.allocate_split(3).is_err());
    assert_eq!(allocator.free_frames(), 4);
}

#[test]
fn only_an_allocated_block_can_be_split() {
    let mut allocator = released(64);
    let base = allocator.allocate(3).expect("a block of 8 frames");
    assert!(allocator.split_allocated(base, 2).is_err());
    assert!(allocator.split_allocated(base + 1, 3).is_err());
    allocator
        .split_allocated(base, 3)
        .expect("the block is owned");
    allocator
        .deallocate(base + 5, 0)
        .expect("a frame of its own");
    assert_eq!(allocator.free_frames(), 64 - 7);
}

#[test]
fn a_device_page_is_uncached_writable_and_marked() {
    let entry = crate::paging::device_page_entry(0xfea0_0000);
    assert_eq!(entry & crate::paging::ADDRESS_MASK, 0xfea0_0000);
    for flag in [
        crate::paging::PRESENT,
        crate::paging::WRITABLE,
        crate::paging::DEVICE,
        crate::paging::UNCACHED,
    ] {
        assert_eq!(entry & flag, flag);
    }
    // It is not taken for a frame of a split large page, which would be freed.
    assert_eq!(entry & crate::paging::SPLIT, 0);
}

#[test]
fn the_first_fit_is_the_lowest_room() {
    let mut table = crate::mapping::MappingTable::<4>::new();
    // Out of order, as removals and reuse leave them.
    for (base, length) in [
        (0x10_8000, 0x1000),
        (0x10_0000, 0x3000),
        (0x10_4000, 0x2000),
    ] {
        table
            .insert(crate::mapping::Mapping::anonymous(base, length, 3))
            .expect("room");
    }
    let fit = |from, length| table.first_fit(from, length, |at| at);
    assert_eq!(fit(0xf_0000, 0x1000), 0xf_0000);
    assert_eq!(fit(0x10_0000, 0x1000), 0x10_3000);
    assert_eq!(fit(0x10_0000, 0x2000), 0x10_6000);
    assert_eq!(fit(0x10_0000, 0x3000), 0x10_9000);
    assert_eq!(fit(0x10_4800, 0x1000), 0x10_6000);
    let aligned = table.first_fit(0x10_0000, 0x1000, |at| at.next_multiple_of(0x8000));
    assert_eq!(aligned, 0x11_0000);
}

#[test]
fn a_search_finds_blocks_chunks_apart() {
    const CHUNK: usize = 1 << 18;
    let frames = 4 * CHUNK;
    let mut allocator = BuddyAllocator::new(VecStore::new(frames), frames).expect("a store");
    // One frame far above and one low, then the high one is the only one left.
    allocator.release_range(3 * CHUNK + 5, 1).expect("release");
    allocator.release_range(7, 1).expect("release");
    assert_eq!(allocator.allocate(0), Ok(7));
    assert_eq!(allocator.allocate(0), Ok(3 * CHUNK + 5));
    assert_eq!(allocator.allocate(0), Err(FrameError::OutOfMemory));
    // A chunk a search gave up on is searched again once a frame returns.
    allocator.deallocate(3 * CHUNK + 5, 0).expect("free");
    allocator.deallocate(7, 0).expect("free");
    assert_eq!(allocator.allocate(0), Ok(7));
    assert_eq!(allocator.allocate(0), Ok(3 * CHUNK + 5));
    // A block larger than a chunk.
    allocator.release_range(2 * CHUNK, CHUNK).expect("release");
    allocator.release_range(0, 7).expect("release");
    assert_eq!(allocator.allocate(18), Ok(2 * CHUNK));
}

#[test]
fn a_block_below_a_limit_comes_from_below_it() {
    let mut allocator = BuddyAllocator::new(VecStore::new(64), 64).expect("a store");
    allocator.release_range(32, 32).expect("release");
    assert_eq!(
        allocator.allocate_below(0, 32),
        Err(FrameError::OutOfMemory)
    );
    allocator.release_range(8, 8).expect("release");
    // The larger block above is left alone, the one below is split.
    assert_eq!(allocator.allocate_below(0, 32), Ok(8));
    // A block that would cross the limit is passed over.
    assert_eq!(
        allocator.allocate_below(2, 14),
        Err(FrameError::OutOfMemory)
    );
    assert_eq!(allocator.allocate_below(1, 14), Ok(10));
    assert_eq!(allocator.free_frames(), 32 + 8 - 1 - 2);
    assert_eq!(
        allocator.allocate_below(3, 32),
        Err(FrameError::OutOfMemory)
    );
    assert_eq!(allocator.allocate(5), Ok(32));
}
