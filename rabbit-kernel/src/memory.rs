// SPDX-License-Identifier: GPL-2.0-only
//! Physical memory manager and kernel heap (milestone M2c).
//!
//! The manager is built from the PVH memory map: only RAM entries are usable.
//! The kernel image and the first MiB are taken out before the rest is released
//! to the buddy allocator.
//!
//! The buddy metadata is one byte per frame, so the store is sized from the
//! memory map at boot and carved from the top of the highest RAM region that
//! can hold it. The region is reserved before the first frame is released and
//! reached through the direct map, which covers the whole physical memory the
//! boot code mapped.
//!
//! The kernel runs from the higher half, so a physical address is no longer a
//! pointer: the frame allocator stays index based and every access to a frame
//! goes through the direct map with [`rabbit_mm::phys_to_virt`].

use core::alloc::{GlobalAlloc, Layout};
use core::cell::UnsafeCell;
use core::fmt;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicU64, Ordering};

use rabbit_bootinfo::{BootInfo, HvmMemmapEntry, HvmModule, HvmStartInfo};
use rabbit_mm::buddy::BuddyAllocator;
use rabbit_mm::heap::{HeapError, SizeClassHeap, Slab, MIN_ALIGN, SIZE_CLASSES};
use rabbit_mm::paging::{DIRECTORY_SPAN, LARGE_PAGE_SIZE};
use rabbit_mm::store::SliceStore;
use rabbit_mm::{phys_to_virt, FrameError, DIRECT_MAP_LIMIT, DIRECT_MAP_SPAN, FRAME_SIZE};

use crate::percpu;
use crate::sync::{self, IrqSpinLock};

/// Largest number of frames the kernel can describe.
///
/// One metadata byte per 4 KiB frame. What a machine has above
/// [`DIRECT_MAP_LIMIT`] is left alone.
pub const MAX_FRAMES: usize = (DIRECT_MAP_LIMIT / FRAME_SIZE as u64) as usize;

/// Number of blocks the boot self test allocates and frees.
pub const SELF_TEST_BLOCKS: usize = 10_000;

/// End of the reserved low memory: real-mode structures, firmware data and the
/// PVH boot structures live below 1 MiB.
const LOW_MEMORY_END: u64 = 0x10_0000;
/// Physical load address of the kernel image, from the linker script.
const KERNEL_PHYSICAL_BASE: u64 = 0x10_0000;

/// Modules whose bytes are kept out of the frame allocator.
///
/// The benchmark rig passes one initramfs module. The bound keeps the reserved
/// range list a fixed size array, so the memory manager never allocates while
/// it is building itself.
pub const MAX_MODULES: usize = 8;

/// Reserved ranges: low memory, the kernel image, the modules, the tables of the
/// direct map above what the boot code mapped, and the metadata.
const MAX_RESERVED: usize = 4 + MAX_MODULES;

/// First and one past the last byte of the frames of each module, written by
/// [`init`]. An unused slot is an empty range.
static MODULE_FRAMES: [(AtomicU64, AtomicU64); MAX_MODULES] =
    [const { (AtomicU64::new(0), AtomicU64::new(0)) }; MAX_MODULES];

extern "C" {
    static __kernel_start__: u8;
    static __kernel_physical_start__: u8;
    static __kernel_physical_end__: u8;
    static mm_pdpt_direct: u8;
    static mm_pd_direct: u8;
    static mm_pml4: u8;
}

/// Order of the run of frames that holds the slab descriptors of the heap: 512 KiB,
/// enough for more small blocks than the reserve of [`MemoryManager::kernel_reserve`].
const SLAB_TABLE_ORDER: u8 = 7;

/// The heap bookkeeping. Its slab descriptors are frames of their own, taken by
/// [`init`]: as a static they would not fit in the kernel image.
struct HeapCell(UnsafeCell<SizeClassHeap>);

// SAFETY: the cell is only reached through the global manager, which grants
// exclusive access for the duration of a [`with`] call.
unsafe impl Sync for HeapCell {}

static HEAP: HeapCell = HeapCell(UnsafeCell::new(SizeClassHeap::new()));

/// Physical memory manager and heap, once [`init`] has built the frames.
pub struct MemoryManager {
    frames: BuddyAllocator<SliceStore>,
    heap: &'static mut SizeClassHeap,
    /// Frames of RAM there are below the span of the direct map. The frames
    /// managed also count the holes of the memory map.
    ram: usize,
}

struct ManagerCell(UnsafeCell<Option<MemoryManager>>);

// SAFETY: the manager is written once during single-threaded boot and is only
// reached through [`with`], which holds [`MANAGER_LOCK`] while a caller has the
// exclusive borrow.
unsafe impl Sync for ManagerCell {}

static MANAGER: ManagerCell = ManagerCell(UnsafeCell::new(None));

/// Guards the manager so that the global allocator can be called from anywhere.
///
/// The lock disables interrupts while it is held: a thread that is allocating
/// cannot be preempted by the timer handler, and the recursion guard rejects a
/// second take from the same thread (for example a nested [`with`] call).
static MANAGER_LOCK: IrqSpinLock = IrqSpinLock::new("memory manager");

/// Reason why the memory manager could not be built or the self test failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryError {
    /// The memory map does not contain a single usable RAM entry.
    NoUsableRam,
    /// No RAM region can hold the frame metadata.
    MetadataRegionUnavailable { size: usize, highest: u64 },
    /// The frame allocator rejected an operation.
    Frames(FrameError),
    /// The heap rejected an operation.
    Heap(HeapError),
    /// The manager was used before [`init`] succeeded.
    NotInitialised,
    /// The self test could not allocate a block.
    AllocationFailed { size: usize, iteration: usize },
    /// The self test received a pointer below the documented alignment.
    MisalignedBlock { iteration: usize },
    /// The self test read back a different pattern than it wrote.
    BlockCorrupted { iteration: usize, offset: usize },
    /// The self test did not return the frame count to its baseline.
    LeakedFrames { expected: usize, found: usize },
    /// A `Vec` or `String` allocated through the global allocator is wrong.
    GlobalAllocatorFailed,
    /// The loader passed more modules than the reserved range list holds.
    TooManyModules { found: usize, capacity: usize },
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoUsableRam => write!(f, "the memory map has no usable RAM"),
            Self::MetadataRegionUnavailable { size, highest } => write!(
                f,
                "no RAM region can hold the {size} byte frame metadata below 0x{highest:x}"
            ),
            _ => write!(f, "{self:?}"),
        }
    }
}

impl MemoryManager {
    /// Allocate `size` bytes from the kernel heap.
    pub fn alloc(&mut self, size: usize) -> Option<NonNull<u8>> {
        self.heap.alloc(&mut self.frames, size)
    }

    /// Release a block obtained from [`MemoryManager::alloc`].
    pub fn dealloc(&mut self, block: NonNull<u8>, size: usize) -> Result<(), HeapError> {
        self.heap.dealloc(&mut self.frames, block, size)
    }

    /// Allocate one 4 KiB frame and return its physical address.
    ///
    /// Used by the user address space builder: a user page table page and a
    /// user data page are both plain frames, reached through the direct map
    /// until they are installed in the user half.
    pub fn alloc_frame(&mut self) -> Option<u64> {
        self.frames
            .allocate(0)
            .ok()
            .map(|frame| frame as u64 * FRAME_SIZE as u64)
    }

    /// [`MemoryManager::alloc_zeroed_frame`] below physical address `end`, for a
    /// device that cannot reach higher.
    pub fn alloc_zeroed_frame_below(&mut self, end: u64) -> Option<u64> {
        let end = usize::try_from(end / FRAME_SIZE as u64).unwrap_or(usize::MAX);
        let frame = self.frames.allocate_below(0, end).ok()?;
        let physical = frame as u64 * FRAME_SIZE as u64;
        // SAFETY: as in `alloc_zeroed_frame`.
        unsafe { core::ptr::write_bytes(phys_to_virt(physical) as *mut u8, 0, FRAME_SIZE) };
        Some(physical)
    }

    /// Take `1 << order` frames at once, owned one by one, and return the first.
    ///
    /// The frames are not zeroed. See [`BuddyAllocator::allocate_split`].
    pub fn alloc_frame_run(&mut self, order: u8) -> Option<u64> {
        self.frames
            .allocate_split(order)
            .ok()
            .map(|frame| frame as u64 * FRAME_SIZE as u64)
    }

    /// Allocate one 4 KiB frame that reads back as zero.
    ///
    /// Every frame the allocator hands out holds whatever the previous owner
    /// left behind, so a mapping that requires zeroed memory uses this helper.
    pub fn alloc_zeroed_frame(&mut self) -> Option<u64> {
        let frame = self.alloc_frame()?;
        let mut lap = crate::profile::Lap::start();
        // SAFETY: the allocator just removed the frame from its free lists and
        // nothing else references it, so the zero fill is exclusive. The
        // direct map translates the physical address.
        unsafe {
            core::ptr::write_bytes(phys_to_virt(frame) as *mut u8, 0, FRAME_SIZE);
        }
        lap.mark(crate::profile::Phase::Zero);
        Some(frame)
    }

    /// Frames no program is given. What the kernel allocates for a program (the data of a file
    /// in memory, a pipe, its own records) comes from the heap, which panics when there is
    /// nothing left, so a program that takes all it can must not take everything. An eighth of
    /// the memory, at most 32 MiB.
    fn kernel_reserve(&self) -> usize {
        (self.managed_frames() / 8).min(32 << (20 - 12))
    }

    /// Whether `frames` frames can go to a program without eating into the reserve.
    fn spare_for_user(&self, frames: usize) -> bool {
        self.free_frames() >= self.kernel_reserve() + frames
    }

    /// [`MemoryManager::alloc_frame`] for a program: not from the reserve.
    pub fn alloc_user_frame(&mut self) -> Option<u64> {
        self.spare_for_user(1).then(|| self.alloc_frame()).flatten()
    }

    /// [`MemoryManager::alloc_zeroed_frame`] for a program.
    pub fn alloc_user_zeroed_frame(&mut self) -> Option<u64> {
        self.spare_for_user(1)
            .then(|| self.alloc_zeroed_frame())
            .flatten()
    }

    /// [`MemoryManager::alloc_block`] for a program.
    pub fn alloc_user_block(&mut self, order: u8) -> Option<u64> {
        self.spare_for_user(1 << order)
            .then(|| self.alloc_block(order))
            .flatten()
    }

    /// [`MemoryManager::alloc_zeroed_block`] for a program.
    pub fn alloc_user_zeroed_block(&mut self, order: u8) -> Option<u64> {
        self.spare_for_user(1 << order)
            .then(|| self.alloc_zeroed_block(order))
            .flatten()
    }

    /// [`MemoryManager::alloc_frame_run`] for a program.
    pub fn alloc_user_frame_run(&mut self, order: u8) -> Option<u64> {
        self.spare_for_user(1 << order)
            .then(|| self.alloc_frame_run(order))
            .flatten()
    }

    /// Return a frame obtained from [`MemoryManager::alloc_frame`].
    pub fn free_frame(&mut self, physical: u64) -> Result<(), FrameError> {
        let frame = usize::try_from(physical / FRAME_SIZE as u64)
            .map_err(|_| FrameError::OutOfRange { frame: usize::MAX })?;
        self.frames.deallocate(frame, 0)
    }

    /// Allocate one block of `1 << order` frames and return its physical base.
    ///
    /// The buddy allocator returns a block aligned to its own size, which is
    /// what a 2 MiB page table entry needs.
    pub fn alloc_block(&mut self, order: u8) -> Option<u64> {
        self.frames
            .allocate(order)
            .ok()
            .map(|frame| frame as u64 * FRAME_SIZE as u64)
    }

    /// Allocate one block of `1 << order` frames that reads back as zero.
    pub fn alloc_zeroed_block(&mut self, order: u8) -> Option<u64> {
        let physical = self.alloc_block(order)?;
        let size = (1usize << order) * FRAME_SIZE;
        // SAFETY: the allocator just removed the whole block from its free
        // lists and nothing else references it, so the zero fill is exclusive.
        // The direct map translates the physical base.
        unsafe {
            core::ptr::write_bytes(phys_to_virt(physical) as *mut u8, 0, size);
        }
        Some(physical)
    }

    /// Return a block obtained from [`MemoryManager::alloc_block`].
    pub fn free_block(&mut self, physical: u64, order: u8) -> Result<(), FrameError> {
        let frame = usize::try_from(physical / FRAME_SIZE as u64)
            .map_err(|_| FrameError::OutOfRange { frame: usize::MAX })?;
        self.frames.deallocate(frame, order)
    }

    /// Turn a block obtained from [`MemoryManager::alloc_block`] into frames
    /// that are returned one by one with [`MemoryManager::free_frame`].
    pub fn split_block(&mut self, physical: u64, order: u8) -> Result<(), FrameError> {
        let frame = usize::try_from(physical / FRAME_SIZE as u64)
            .map_err(|_| FrameError::OutOfRange { frame: usize::MAX })?;
        self.frames.split_allocated(frame, order)
    }

    /// Number of free physical frames.
    pub fn free_frames(&self) -> usize {
        self.frames.free_frames()
    }

    /// Number of frames the buddy allocator manages.
    pub fn managed_frames(&self) -> usize {
        self.frames.managed_frames()
    }

    /// Frames of RAM the manager looks after, the holes of the map not counted.
    pub fn ram_frames(&self) -> usize {
        self.ram
    }
}

/// Move the initramfs down to a 2 MiB boundary and update its module record.
///
/// The archive starts its large files on a 2 MiB boundary of itself, so their
/// physical addresses are aligned only when the archive is, and QEMU aligns a
/// module to a page. The archive stays where it is when it cannot move, and the
/// kernel then copies a file into its large pages.
///
/// Call it before [`init`], which reserves the module where its record says, and
/// before anything borrows the bytes of the archive.
pub fn align_initramfs(
    start_info_physical: u64,
    start: &HvmStartInfo,
    memmap: &[HvmMemmapEntry],
    modules: &mut [HvmModule],
) {
    let starts_an_archive = |module: &HvmModule| {
        // SAFETY: the loader points `paddr` at `size` bytes of RAM, and the
        // direct map translates them.
        module.size >= 6
            && crate::user::initramfs::is_cpio(unsafe {
                &*(phys_to_virt(module.paddr) as *const [u8; 6])
            })
    };
    let Some(index) = modules.iter().position(starts_an_archive) else {
        return;
    };
    let module = modules[index];
    let target = module.paddr & !(LARGE_PAGE_SIZE - 1);
    if target == module.paddr {
        return;
    }

    let layout = KernelLayout::read();
    let page = FRAME_SIZE as u64;
    let span = |start: u64, length: u64| Range {
        start,
        end: start.saturating_add(length),
    };
    // Everything the kernel still reads from RAM. A command line has no length
    // in the record, so a page stands for it.
    let mut used = [
        span(0, LOW_MEMORY_END),
        span(
            layout.physical_start,
            layout.physical_end - layout.physical_start,
        ),
        span(start_info_physical, size_of_val(start) as u64),
        span(start.memmap_paddr, size_of_val(memmap) as u64),
        span(start.modlist_paddr, size_of_val(modules) as u64),
        span(start.cmdline_paddr, page),
        span(start.rsdp_paddr, page),
    ]
    .into_iter()
    .chain(modules.iter().map(|other| span(other.cmdline_paddr, page)))
    .chain(
        modules
            .iter()
            .enumerate()
            .filter(|(other, _)| *other != index)
            .map(|(_, other)| span(other.paddr, other.size)),
    );

    let in_ram = memmap
        .iter()
        .any(|region| region.is_ram() && region.addr <= target && module.end() <= region.end());
    if !in_ram || used.any(|range| target < range.end && module.paddr > range.start) {
        crate::kprintln!(
            "[mem] initramfs stays at 0x{:x}: the memory below is not free, large files are copied",
            module.paddr
        );
        return;
    }

    // SAFETY: the checks above leave `[target, paddr)` as RAM that holds nothing
    // the kernel reads, the rest of the destination is the archive itself, and
    // nothing borrows those bytes yet. `copy` allows the ranges to overlap.
    unsafe {
        core::ptr::copy(
            phys_to_virt(module.paddr) as *const u8,
            phys_to_virt(target) as *mut u8,
            module.size as usize,
        );
    }
    crate::kprintln!(
        "[mem] initramfs moved from 0x{:x} to 0x{:x}, a 2 MiB boundary",
        module.paddr,
        target
    );
    modules[index].paddr = target;
}

/// `true` when `physical` lies in a frame of a module, such as the initramfs
/// archive.
///
/// Such a frame is reserved for the whole boot. A page table may name it, and it
/// must never be given to the allocator.
pub fn is_archive(physical: u64) -> bool {
    MODULE_FRAMES.iter().any(|(start, end)| {
        physical >= start.load(Ordering::Relaxed) && physical < end.load(Ordering::Relaxed)
    })
}

/// Build the physical manager from the boot memory map.
///
/// The frame metadata is carved from RAM: its size follows from the highest RAM
/// end, one byte per frame, and it is reserved before any frame is released.
pub fn init(boot_info: &BootInfo<'_>) -> Result<(), MemoryError> {
    let highest = boot_info
        .ram_regions()
        .map(HvmMemmapEntry::end)
        .max()
        .unwrap_or(0);
    if highest == 0 {
        return Err(MemoryError::NoUsableRam);
    }

    let layout = KernelLayout::read();

    let modules = boot_info.modules();
    if modules.len() > MAX_MODULES {
        return Err(MemoryError::TooManyModules {
            found: modules.len(),
            capacity: MAX_MODULES,
        });
    }

    let mut reserved = [Range { start: 0, end: 0 }; MAX_RESERVED];
    let mut reserved_count = 0;
    reserved[reserved_count] = Range {
        start: 0,
        end: LOW_MEMORY_END,
    };
    reserved_count += 1;
    /*
     * The whole image, including `.bss`: the boot stack, the boot page tables
     * and the final page tables all live there, so one range covers every
     * kernel owned page.
     */
    reserved[reserved_count] = Range {
        start: layout.physical_start,
        end: layout.physical_end,
    };
    reserved_count += 1;
    // The loader leaves the initramfs in RAM. Its bytes are the program image,
    // so no frame the heap hands out may overlap them.
    for (module, (start, end)) in modules
        .iter()
        .filter(|module| module.size != 0)
        .zip(&MODULE_FRAMES)
    {
        let page = FRAME_SIZE as u64;
        start.store(module.paddr / page * page, Ordering::Relaxed);
        end.store(div_ceil(module.end(), page) * page, Ordering::Relaxed);
        reserved[reserved_count] = Range {
            start: module.paddr,
            end: module.end(),
        };
        reserved_count += 1;
    }
    reserved[..reserved_count].sort_unstable_by_key(|range| range.start);

    // The boot code mapped the first `DIRECT_MAP_SPAN` bytes. The rest is
    // mapped now, before anything is put there. Without room for the page
    // directories below the span, the memory above it is left alone.
    let mut limit = highest.min(DIRECT_MAP_LIMIT);
    if limit > DIRECT_MAP_SPAN {
        match extend_direct_map(boot_info, &reserved[..reserved_count], limit) {
            Some(tables) => {
                reserved[reserved_count] = tables;
                reserved_count += 1;
                reserved[..reserved_count].sort_unstable_by_key(|range| range.start);
            }
            None => limit = DIRECT_MAP_SPAN,
        }
    }
    let managed = div_ceil(limit, FRAME_SIZE as u64) as usize;

    // One metadata byte per frame, rounded up to whole pages. The region comes
    // from the top of the highest RAM region that can hold it and never
    // overlaps low memory, the image or a module.
    let metadata_size = managed;
    let metadata = place_below(boot_info, &reserved[..reserved_count], metadata_size, limit)
        .ok_or(MemoryError::MetadataRegionUnavailable {
            size: metadata_size,
            highest,
        })?;
    reserved[reserved_count] = metadata;
    reserved_count += 1;
    reserved[..reserved_count].sort_unstable_by_key(|range| range.start);

    /*
     * SAFETY: `metadata` lies inside a RAM region that the boot information
     * reports and below `limit`, so the direct map translates every
     * page of it. The region is recorded in `reserved` and therefore never
     * released to the buddy allocator, no other code takes a reference to it,
     * and this is the only slice built over it. The allocator keeps that slice
     * exclusively for the rest of the boot, which is why `'static` is sound.
     */
    let store = unsafe {
        SliceStore::new(core::slice::from_raw_parts_mut(
            phys_to_virt(metadata.start) as *mut u8,
            metadata_size,
        ))
    };
    let mut frames = BuddyAllocator::new(store, managed).map_err(MemoryError::Frames)?;

    for region in boot_info.ram_regions() {
        release_usable(&mut frames, region, &reserved[..reserved_count], limit)?;
    }

    // SAFETY: the heap cell is aliased here for the first and only time, and
    // the manager keeps that exclusive reference for the rest of the boot.
    let heap = unsafe { &mut *HEAP.0.get() };
    let table = frames
        .allocate(SLAB_TABLE_ORDER)
        .map_err(MemoryError::Frames)?;
    let table = phys_to_virt(table as u64 * FRAME_SIZE as u64) as *mut Slab;
    let slabs = (FRAME_SIZE << SLAB_TABLE_ORDER) / core::mem::size_of::<Slab>();
    // SAFETY: the run was just removed from the free lists and is never given
    // back, the direct map translates it, it is aligned to its own size, and
    // every descriptor is written before the slice is made.
    let table = unsafe {
        for index in 0..slabs {
            table.add(index).write(Slab::UNUSED);
        }
        core::slice::from_raw_parts_mut(table, slabs)
    };
    heap.set_slab_table(table);
    let ram = boot_info
        .ram_regions()
        .map(|region| {
            let size = region.end().min(limit).saturating_sub(region.addr);
            (size / FRAME_SIZE as u64) as usize
        })
        .sum();
    let manager = MemoryManager { frames, heap, ram };

    // SAFETY: the manager slot is empty during boot and is written once, after
    // the single-threaded init path. No other reference to the slot exists.
    unsafe {
        *MANAGER.0.get() = Some(manager);
    }

    Ok(())
}

/// Run `f` with the global memory manager.
///
/// Returns `None` before [`init`] succeeded. The closure must not call [`with`]
/// again: the manager is behind an interrupt safe spin lock, and the recursion
/// guard reports the second take as a lock violation instead of deadlocking.
pub fn with<R>(f: impl FnOnce(&mut MemoryManager) -> R) -> Option<R> {
    let _guard = MANAGER_LOCK.lock();
    // SAFETY: the manager is created once during single-threaded boot and this
    // function is the only way to reach it. The lock excludes every other
    // caller, so the exclusive borrow cannot overlap.
    let slot = unsafe { &mut *MANAGER.0.get() };
    slot.as_mut().map(f)
}

/// Order of the run of frames a processor takes from the allocator at once.
///
/// 32 frames, 128 KiB. A page fault then takes the lock and walks the allocator
/// once per 32 faults instead of once per fault.
const CACHE_ORDER: u8 = 5;

/// The unused part of the last run one processor took.
struct FrameCache {
    /// Physical address of the next frame to hand out.
    next: u64,
    /// Frames left in the run.
    remaining: u32,
}

struct Caches([UnsafeCell<FrameCache>; percpu::MAX_CPUS]);

// SAFETY: each processor only touches its own entry, and only with interrupts
// disabled, so neither another processor nor an interrupt handler on the same
// one can hold a reference to it at the same time.
unsafe impl Sync for Caches {}

static CACHES: Caches = Caches(
    [const {
        UnsafeCell::new(FrameCache {
            next: 0,
            remaining: 0,
        })
    }; percpu::MAX_CPUS],
);

/// Allocate one zeroed 4 KiB frame for a page fault, without the global lock
/// on most calls.
///
/// A processor takes a run of [`CACHE_ORDER`] frames from the allocator under
/// the lock and hands them out one by one from its own cache. A frame freed
/// later goes straight back to the allocator, so the frames still in a cache
/// are the only ones that are held and not in use, which is one run less one
/// frame per processor. When the allocator has no run of that size left, the
/// call falls back to a single frame, so a nearly full machine behaves as it
/// did without the cache.
pub fn alloc_zeroed_frame_cached() -> Option<u64> {
    let flags = sync::interrupt_save_disable();
    let index = percpu::this().index;
    // SAFETY: the entry belongs to this processor and interrupts are disabled,
    // so no other reference to it exists.
    let cache = unsafe { &mut *CACHES.0[index].get() };
    if cache.remaining == 0 {
        match with(|manager| manager.alloc_user_frame_run(CACHE_ORDER)).flatten() {
            Some(base) => {
                cache.next = base;
                cache.remaining = 1 << CACHE_ORDER;
            }
            None => {
                sync::interrupt_restore(flags);
                return with(|manager| manager.alloc_user_zeroed_frame()).flatten();
            }
        }
    }
    let frame = cache.next;
    cache.next += FRAME_SIZE as u64;
    cache.remaining -= 1;
    sync::interrupt_restore(flags);

    let mut lap = crate::profile::Lap::start();
    // SAFETY: the frame came out of the allocator and nothing else references
    // it, so the zero fill is exclusive. The direct map translates it.
    unsafe {
        core::ptr::write_bytes(phys_to_virt(frame) as *mut u8, 0, FRAME_SIZE);
    }
    lap.mark(crate::profile::Phase::Zero);
    Some(frame)
}

/// Frames the processors hold in their caches: taken from the allocator, not
/// yet handed out. A diagnostic, read without stopping the other processors.
pub fn cached_frames() -> u64 {
    let mut total = 0;
    for entry in &CACHES.0 {
        // SAFETY: a racy read of a counter that only its own processor writes;
        // the value is a diagnostic and a stale one does no harm.
        total += u64::from(unsafe { (*entry.get()).remaining });
    }
    total
}

/// Boot self test for the frame allocator and the heap.
///
/// Allocates and frees [`SELF_TEST_BLOCKS`] blocks in a round robin over the
/// size classes, with one 4096-byte and one 8192-byte request in the middle,
/// checks that the frame count returns to its baseline, and finally exercises
/// the global allocator with a `Vec` and a `String`.
pub fn self_test() -> Result<(), MemoryError> {
    let baseline = with(|manager| manager.free_frames()).ok_or(MemoryError::NotInitialised)?;

    with(|manager| {
        for iteration in 0..SELF_TEST_BLOCKS {
            let size = match iteration {
                4_000 => FRAME_SIZE,
                8_000 => 2 * FRAME_SIZE,
                _ => SIZE_CLASSES[iteration % SIZE_CLASSES.len()],
            };

            let block = manager
                .alloc(size)
                .ok_or(MemoryError::AllocationFailed { size, iteration })?;
            if !(block.as_ptr() as usize).is_multiple_of(MIN_ALIGN) {
                return Err(MemoryError::MisalignedBlock { iteration });
            }

            // Touch every byte: a frame that is not mapped and writable would
            // fault here instead of corrupting a later allocation.
            let pattern = iteration as u8;
            for offset in 0..size {
                // SAFETY: `alloc` returned a block of at least `size` bytes,
                // identity mapped and not aliased by any other allocation.
                unsafe { block.as_ptr().add(offset).write_volatile(pattern) };
            }
            for offset in 0..size {
                // SAFETY: same block and range, just written above.
                if unsafe { block.as_ptr().add(offset).read_volatile() } != pattern {
                    return Err(MemoryError::BlockCorrupted { iteration, offset });
                }
            }

            manager.dealloc(block, size).map_err(MemoryError::Heap)?;
        }

        let after = manager.free_frames();
        if after != baseline {
            return Err(MemoryError::LeakedFrames {
                expected: baseline,
                found: after,
            });
        }
        Ok(())
    })
    .ok_or(MemoryError::NotInitialised)??;

    global_allocator_test()
}

/// Exercise the global allocator that the `alloc` crate uses.
///
/// Runs outside [`with`] on purpose: the global allocator takes the manager
/// lock itself, and the recursion guard would report a second take.
fn global_allocator_test() -> Result<(), MemoryError> {
    use alloc::string::String;
    use alloc::vec::Vec;
    use core::fmt::Write as _;

    let mut numbers: Vec<u32> = Vec::new();
    for value in 0..64u32 {
        numbers.push(value);
    }
    if numbers.len() != 64 || numbers[63] != 63 {
        return Err(MemoryError::GlobalAllocatorFailed);
    }

    let mut text = String::new();
    let _ = write!(text, "Rabbit heap {}", numbers.len());
    if text.as_str() != "Rabbit heap 64" {
        return Err(MemoryError::GlobalAllocatorFailed);
    }

    // Dropping both releases their blocks back to the heap.
    Ok(())
}

/// Addresses the linker script defines for the kernel image.
///
/// Both values are physical: the image is linked at a higher-half virtual
/// address and loaded at 0x100000, and the memory manager works on physical
/// frames.
struct KernelLayout {
    physical_start: u64,
    physical_end: u64,
}

impl KernelLayout {
    fn read() -> Self {
        // Linker symbols are never dereferenced: only their addresses are
        // taken, and those are defined for the whole kernel lifetime.
        Self {
            physical_start: core::ptr::addr_of!(__kernel_physical_start__) as u64,
            physical_end: core::ptr::addr_of!(__kernel_physical_end__) as u64,
        }
    }
}

/// Virtual address the kernel is linked at, as the linker script defines it.
pub fn kernel_virtual_base() -> u64 {
    core::ptr::addr_of!(__kernel_start__) as u64
}

/// Map one 2 MiB window of physical memory into the direct map.
///
/// The boot trampoline maps the RAM the memory map describes, not the holes in
/// the physical address space. The local APIC and the input output APIC live in
/// such a hole, so their windows are installed here with the same large page
/// the direct map uses for RAM.
pub fn map_mmio(physical: u64) -> bool {
    map_window(physical, 0x83 | crate::wx::data_bits())
}

/// Map one 2 MiB window of device registers: like [`map_mmio`], but with write
/// through and cache disable set, so a read of a register reaches the device
/// and a write is not held back (PCI Express devices need it; the interrupt
/// controllers of the machine are on the older path).
pub fn map_mmio_uncached(physical: u64) -> bool {
    map_window(
        physical,
        0x83 | (1 << 3) | (1 << 4) | crate::wx::data_bits(),
    )
}

/// Map one 2 MiB window of a framebuffer write combining: stores gather into
/// bursts, which is many times faster than uncached ones. `PWT` alone selects
/// entry 1 of the attribute table that every processor sets for this.
pub fn map_mmio_write_combining(physical: u64) -> bool {
    map_window(physical, 0x83 | (1 << 3) | crate::wx::data_bits())
}

/// Top level entries of the page table the direct map and its extension take: the entry of the
/// direct map itself (273) and the ones after it, each of 512 GiB.
const MMIO_SLOTS: usize = 16;

/// Index of the top level entry of the direct map.
const DIRECT_MAP_SLOT: usize = ((rabbit_mm::DIRECT_MAP_BASE >> 39) & 0x1ff) as usize;

/// Physical addresses a window can be mapped for: 8 TiB. `phys_to_virt` is linear, so the
/// addresses above 512 GiB (where firmware puts the 64-bit regions of a graphics card) fall in the
/// entries after the one of the direct map.
pub const MMIO_SPAN: u64 = (MMIO_SLOTS as u64) << 39;

/// Mask of the address in an entry of a table.
const ENTRY_ADDRESS: u64 = 0x000f_ffff_ffff_f000;

/// Give the entries after the direct map a table of their own, empty.
///
/// Every address space copies the upper half of the top level table when it is made, so these
/// entries have to be there before the first space is: the page directories are added later, under
/// tables all spaces share. Call it once, early, after the allocator works. Returns `false`, with
/// the extension unavailable, when there is no memory.
pub fn reserve_mmio_tables() -> bool {
    let pml4 = core::ptr::addr_of!(mm_pml4) as *mut u64;
    for slot in 1..MMIO_SLOTS {
        let Some(frame) = with(|manager| manager.alloc_zeroed_frame()).flatten() else {
            return false;
        };
        // SAFETY: `mm_pml4` is the 512 entry top level table of the boot code and `slot` is below
        // 16, so the entry is inside it and in the upper half; the frame is zeroed.
        unsafe { pml4.add(DIRECT_MAP_SLOT + slot).write_volatile(frame | 0x3) };
    }
    true
}

fn map_window(physical: u64, flags: u64) -> bool {
    if physical >= MMIO_SPAN {
        return false;
    }
    let top = (physical >> 39) as usize;
    let directory = ((physical >> 30) & 0x1ff) as usize;
    let entry = ((physical >> 21) & 0x1ff) as usize;
    let window = physical & !0x1f_ffff;
    let pdpt = if top == 0 {
        core::ptr::addr_of!(mm_pdpt_direct) as *mut u64
    } else {
        let pml4 = core::ptr::addr_of!(mm_pml4) as *const u64;
        // SAFETY: `top` is below 16, so the entry is in the upper half of the top level table.
        let present = unsafe { pml4.add(DIRECT_MAP_SLOT + top).read_volatile() };
        if present & 1 == 0 {
            return false;
        }
        phys_to_virt(present & ENTRY_ADDRESS) as *mut u64
    };
    if physical >= DIRECT_MAP_SPAN {
        // SAFETY: the table has 512 entries and `directory` is below that. Callers map windows
        // one at a time (the device calls hold their lock), so two do not create the same
        // directory together.
        let present = unsafe { pdpt.add(directory).read() };
        let page_physical = if present & 1 != 0 {
            present & ENTRY_ADDRESS
        } else {
            let Some(frame) = with(|manager| manager.alloc_zeroed_frame()).flatten() else {
                return false;
            };
            // SAFETY: as above; the frame is zeroed, so every window of it starts unmapped.
            unsafe { pdpt.add(directory).write(frame | 0x3) };
            frame
        };
        let page = phys_to_virt(page_physical) as *mut u64;
        // SAFETY: `page` is a zeroed or already used page directory reached through the direct
        // map, and `entry` is below 512.
        unsafe {
            page.add(entry).write(window | flags);
            rabbit_arch::cpu::flush_tlb();
        }
        return true;
    }
    let directories = core::ptr::addr_of!(mm_pd_direct) as *mut u64;
    let page = directories.wrapping_add(directory * 512);
    let page_physical = page as u64 - kernel_virtual_base() + KERNEL_PHYSICAL_BASE;
    // SAFETY: `mm_pdpt_direct` and `mm_pd_direct` are the direct map tables the
    // trampoline reserves in `.bss`; the memory manager reserves the image. The
    // window is below the direct map span and aligned to the large page size.
    unsafe {
        pdpt.add(directory).write(page_physical | 0x3);
        page.add(entry).write(window | flags);
        rabbit_arch::cpu::flush_tlb();
    }
    true
}

/// Check that one physical address reads the same through the direct map as it
/// did through the identity map before the switch.
///
/// The trampoline reads `identity_value` from `physical` while the image is
/// still identity mapped; this compares it with the same word read back through
/// the direct map, so a wrong translation, a missing table entry or a stale
/// address space all show up as a mismatch or as a page fault.
pub fn direct_map_probe_matches(physical: u64, identity_value: u64) -> bool {
    // SAFETY: `physical` was read by the trampoline before the switch, so it is
    // inside RAM that the memory map reports; the direct map translates it and
    // the volatile 64-bit load matches the one the trampoline made.
    let mapped = unsafe { (phys_to_virt(physical) as *const u64).read_volatile() };
    mapped == identity_value
}

/// A half-open range of physical addresses.
#[derive(Clone, Copy)]
struct Range {
    start: u64,
    end: u64,
}

/// Map the RAM between [`DIRECT_MAP_SPAN`] and `limit` into the direct map,
/// with 2 MiB pages.
///
/// The page directories, one for each GiB that holds RAM, are carved from the
/// RAM the boot code mapped, and the range they take is returned. Windows with
/// no RAM stay unmapped, for [`map_mmio`] and its kind to fill. Returns `None`,
/// with nothing changed, when there is no room for the directories.
fn extend_direct_map(boot_info: &BootInfo<'_>, reserved: &[Range], limit: u64) -> Option<Range> {
    let holds_ram = |start: u64, length: u64| {
        boot_info
            .ram_regions()
            .any(|region| region.addr < start + length && region.end() > start)
    };
    let gib = DIRECT_MAP_SPAN / DIRECTORY_SPAN..div_ceil(limit, DIRECTORY_SPAN);
    let count = gib
        .clone()
        .filter(|&gib| holds_ram(gib * DIRECTORY_SPAN, DIRECTORY_SPAN))
        .count();
    let tables = place_below(boot_info, reserved, count * FRAME_SIZE, DIRECT_MAP_SPAN)?;
    let pdpt = core::ptr::addr_of!(mm_pdpt_direct) as *mut u64;
    let flags = 0x83 | crate::wx::data_bits();
    let mut table = tables.start;
    for gib in gib {
        let base = gib * DIRECTORY_SPAN;
        if !holds_ram(base, DIRECTORY_SPAN) {
            continue;
        }
        let directory = phys_to_virt(table) as *mut u64;
        for index in 0..FRAME_SIZE / 8 {
            let window = base + index as u64 * LARGE_PAGE_SIZE;
            let entry = match holds_ram(window, LARGE_PAGE_SIZE) {
                true => window | flags,
                false => 0,
            };
            // SAFETY: the page is RAM the boot code mapped, which nothing else
            // uses, and it holds 512 entries.
            unsafe { directory.add(index).write(entry) };
        }
        // SAFETY: `gib` is below 512, and one processor runs. The entry was not
        // present, so no translation of it is cached.
        unsafe { pdpt.add(gib as usize).write_volatile(table | 0x3) };
        table += FRAME_SIZE as u64;
    }
    Some(tables)
}

/// Carve `size` bytes from the top of the highest RAM region that can hold them
/// below `limit`, page aligned and clear of every reserved range.
///
/// Trying every region keeps the kernel working when the highest region is too
/// small, for example when the loader puts a tiny RAM entry above the bulk of
/// memory.
fn place_below(
    boot_info: &BootInfo<'_>,
    reserved: &[Range],
    size: usize,
    limit: u64,
) -> Option<Range> {
    boot_info
        .ram_regions()
        .filter_map(|region| carve_top(region, size as u64, reserved, limit))
        .max_by_key(|range| range.start)
}

/// Highest `size` bytes of `region` that overlap no reserved range.
///
/// Returns `None` when the region cannot hold the region at all.
fn carve_top(region: &HvmMemmapEntry, size: u64, reserved: &[Range], limit: u64) -> Option<Range> {
    let page = FRAME_SIZE as u64;
    let size = size.next_multiple_of(page);
    let floor = div_ceil(region.addr, page) * page;
    let mut end = region.end().min(limit) / page * page;

    loop {
        if end < floor.saturating_add(size) {
            return None;
        }
        let start = end - size;
        match reserved
            .iter()
            .find(|range| start < range.end && end > range.start)
        {
            // Slide the candidate below the range it hit. Every step lowers
            // `end`, so the loop terminates.
            Some(range) => end = range.start / page * page,
            None => return Some(Range { start, end }),
        }
    }
}

/// Release the part of one RAM region that no reserved range covers.
fn release_usable(
    frames: &mut BuddyAllocator<SliceStore>,
    region: &HvmMemmapEntry,
    reserved: &[Range],
    limit: u64,
) -> Result<(), MemoryError> {
    let page = FRAME_SIZE as u64;
    let first = div_ceil(region.addr, page);
    let end = region.end().min(limit) / page;
    if end <= first {
        return Ok(());
    }
    let end = end as usize;
    let mut cursor = first as usize;

    for range in reserved {
        // A frame that is only partially reserved stays reserved, hence the
        // floor at the start and the ceiling at the end.
        let start = (range.start / page) as usize;
        let stop = div_ceil(range.end, page) as usize;
        if stop <= cursor || start >= end {
            continue;
        }
        if start > cursor {
            let stop = start.min(end);
            frames
                .release_range(cursor, stop - cursor)
                .map_err(MemoryError::Frames)?;
        }
        cursor = cursor.max(stop);
        if cursor >= end {
            break;
        }
    }

    if cursor < end {
        frames
            .release_range(cursor, end - cursor)
            .map_err(MemoryError::Frames)?;
    }
    Ok(())
}

/// `value / divisor` rounded up, without overflowing on the addition.
fn div_ceil(value: u64, divisor: u64) -> u64 {
    value / divisor + u64::from(!value.is_multiple_of(divisor))
}

/// Global allocator that forwards the `alloc` crate to the kernel heap.
struct GlobalHeap;

// SAFETY: every method goes through `with`, which holds the manager lock, so
// concurrent calls are serialised. A request whose alignment exceeds the heap
// guarantee reports failure instead of returning a misaligned block.
unsafe impl GlobalAlloc for GlobalHeap {
    // SAFETY: the caller guarantees a valid `layout`. The heap returns a block
    // of at least `layout.size()` bytes or null, as the trait requires.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.align() > MIN_ALIGN {
            return core::ptr::null_mut();
        }
        match with(|manager| manager.alloc(layout.size())) {
            Some(Some(block)) => block.as_ptr(),
            _ => core::ptr::null_mut(),
        }
    }

    // SAFETY: `ptr` comes from `alloc` with the same `layout`, as the
    // `GlobalAlloc` contract requires, so the size matches the block.
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let Some(block) = NonNull::new(ptr) else {
            return;
        };
        let _ = with(|manager| manager.dealloc(block, layout.size()));
    }
}

#[global_allocator]
static GLOBAL_HEAP: GlobalHeap = GlobalHeap;

/// Called by the `alloc` crate when the heap cannot satisfy a request.
#[alloc_error_handler]
fn allocation_error(layout: Layout) -> ! {
    crate::console::fatal(format_args!(
        "\r\nRabbit: allocation FAILED: {} bytes, align {}\r\n",
        layout.size(),
        layout.align()
    ));
    crate::debug_exit::exit(crate::debug_exit::EXIT_MEMORY_FAILED)
}
