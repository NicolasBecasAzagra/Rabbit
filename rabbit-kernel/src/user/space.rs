// SPDX-License-Identifier: GPL-2.0-only
//! The state of one user address space, held as a value.
//!
//! Issue 16, step P0.1 of `docs/PROCESSES.md`. Until now the mapping table, the
//! pin table, the program break and the next free mapping address were four
//! separate statics, so the kernel could only have one address space. They are
//! one [`AddressSpace`] now, and [`current`] says which one the running program
//! uses. There is still exactly one, [`INITIAL`], so nothing a program can see
//! has changed: the later steps give each process its own value, its own
//! lock and its own page table root, and switch [`current`] with `CR3`.
//!
//! The locks are not part of the value yet. The mapping table and the pin table
//! keep the locks they had, and the order stays as `vm.rs` documents it.

use core::cell::UnsafeCell;
use core::ptr::addr_of;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use rabbit_mm::mapping::MappingTable;
use rabbit_mm::pin::PinTable;

use rabbit_arch::cpu;
use rabbit_mm::{phys_to_virt, FRAME_SIZE};

use super::{mappings, pins};
use crate::memory;
use crate::sync::{IrqLockGuard, IrqSpinLock};

/// First address handed out by `mmap`, 4 GiB.
///
/// It is above the image, the break, the program header page and the stack.
pub const MMAP_BASE: u64 = 0x0000_0001_0000_0000;

extern "C" {
    /// Top level page table built by the boot trampoline.
    static mm_pml4: u8;
}

/// Everything the kernel keeps for the memory of one user program.
pub struct AddressSpace {
    /// Records of the mappings, guarded by the lock of [`mappings`].
    mappings: UnsafeCell<MappingTable<{ mappings::CAPACITY }>>,
    /// Pins of `mlock`, guarded by the lock of [`pins`].
    pins: UnsafeCell<PinTable<{ pins::CAPACITY }>>,
    /// Guards the user half of this space: its page tables, its records and its
    /// frames. It is the outermost lock; the two below it, and the memory
    /// manager under them, are taken after it and never before.
    memory_lock: IrqSpinLock,
    /// Guards [`Self::mappings`].
    mappings_lock: IrqSpinLock,
    /// Guards [`Self::pins`].
    pins_lock: IrqSpinLock,
    /// Virtual address of the top level page table of this space, through the
    /// direct map or the kernel image; zero means the table the boot code built.
    root: AtomicU64,
    /// Physical address of the root above, or zero while it is the boot table.
    root_physical: AtomicU64,
    /// Threads that run in this space, of one process or of several that share
    /// it. The last one to let go gives the memory back. Not counted for the
    /// initial space, which stays.
    users: AtomicUsize,
    /// Next address the bump allocator of anonymous mappings hands out.
    pub next_mapping: AtomicU64,
    /// Current program break, set by the loader before the program starts.
    pub program_break: AtomicU64,
    /// The break the loader handed over: `brk` does not go below it.
    pub break_start: AtomicU64,
}

// SAFETY: the two tables are only reached through [`mappings`] and [`pins`],
// which hold their locks for the whole access; the other fields are atomic.
unsafe impl Sync for AddressSpace {}

impl AddressSpace {
    const fn new() -> Self {
        Self {
            mappings: UnsafeCell::new(MappingTable::new()),
            pins: UnsafeCell::new(PinTable::new()),
            memory_lock: IrqSpinLock::new("user memory"),
            mappings_lock: IrqSpinLock::new("user mappings"),
            pins_lock: IrqSpinLock::new("user pins"),
            root: AtomicU64::new(0),
            root_physical: AtomicU64::new(0),
            users: AtomicUsize::new(1),
            next_mapping: AtomicU64::new(MMAP_BASE),
            program_break: AtomicU64::new(0),
            break_start: AtomicU64::new(0),
        }
    }

    /// One more thread runs in this space. [`release`] takes it off again.
    pub(crate) fn retain(&self) {
        self.users.fetch_add(1, Ordering::AcqRel);
    }

    /// Take back a [`Self::retain`] for a thread that never came to be. The
    /// caller runs in the space, so its own use is left.
    pub(crate) fn cancel_retain(&self) {
        self.users.fetch_sub(1, Ordering::AcqRel);
    }

    /// The top level page table of this space, as the kernel reaches it.
    ///
    /// Every walk of the user half starts here and nowhere else, so a second
    /// space only has to give a second root.
    pub(super) fn root(&self) -> *mut u64 {
        match self.root.load(Ordering::Acquire) {
            0 => addr_of!(mm_pml4) as *mut u64,
            root => root as *mut u64,
        }
    }

    /// Physical address of the root this space's threads load into `CR3`, or
    /// zero when they keep the one the boot code built.
    pub(super) fn cr3(&self) -> u64 {
        self.root_physical.load(Ordering::Acquire)
    }

    /// Take the lock of the whole space.
    pub(super) fn lock_memory(&self) -> IrqLockGuard<'_> {
        self.memory_lock.lock()
    }

    /// Take the lock of the mapping table.
    pub(super) fn lock_mappings(&self) -> IrqLockGuard<'_> {
        self.mappings_lock.lock()
    }

    /// Take the lock of the pin table.
    pub(super) fn lock_pins(&self) -> IrqLockGuard<'_> {
        self.pins_lock.lock()
    }

    /// The mapping table. The caller holds the lock of [`mappings`].
    pub(super) fn mappings(&self) -> *mut MappingTable<{ mappings::CAPACITY }> {
        self.mappings.get()
    }

    /// The pin table. The caller holds the lock of [`pins`].
    pub(super) fn pins(&self) -> *mut PinTable<{ pins::CAPACITY }> {
        self.pins.get()
    }
}

impl AddressSpace {
    /// A space with a page table root of its own: the kernel half of the boot
    /// table and an empty user half. `None` when there is no memory for it.
    ///
    /// The value lives on the heap and is never moved, so threads may hold its
    /// address. [`destroy`] gives it back.
    pub(crate) fn create() -> Option<&'static AddressSpace> {
        // A constant, so the block is copied from static memory and the 16 KiB
        // stack of a thread never holds the tables.
        #[allow(clippy::declare_interior_mutable_const, clippy::large_const_arrays)]
        const EMPTY: AddressSpace = AddressSpace::new();
        let frame = memory::with(|manager| manager.alloc_user_zeroed_frame()).flatten()?;
        let root = phys_to_virt(frame) as *mut u64;
        let boot = INITIAL.root();
        // SAFETY: `frame` just came out of the allocator and the direct map
        // translates it; `boot` is the live root, 512 entries long. The upper
        // half is the kernel's and is complete (the plan fills it at boot); the
        // lower half stays empty.
        unsafe {
            for index in FRAME_SIZE / 16..FRAME_SIZE / 8 {
                root.add(index).write(boot.add(index).read_volatile());
            }
        }
        // The value is large (its tables), so the heap may have no run of pages for it: that is
        // an error for the caller, not a panic. `release` gives it back as a `Box`.
        let layout = core::alloc::Layout::new::<AddressSpace>();
        // SAFETY: the layout is not zero sized.
        let block = unsafe { alloc::alloc::alloc(layout) }.cast::<AddressSpace>();
        if block.is_null() {
            let _ = memory::with(|manager| manager.free_frame(frame));
            return None;
        }
        // SAFETY: the block is new, sized and aligned for the value, and the constant is copied
        // into it from static memory.
        let space = unsafe {
            block.write(EMPTY);
            &mut *block
        };
        space.root.store(root as u64, Ordering::Release);
        space.root_physical.store(frame, Ordering::Release);
        Some(space)
    }

    /// Make the calling thread run in this space from now on.
    ///
    /// Interrupts stay off between the three writes, so a switch never sees the
    /// thread half moved.
    pub(crate) fn enter(&'static self) {
        let flags = crate::sync::interrupt_save_disable();
        if let Some(id) = crate::sched::current_id() {
            crate::thread::set_space(id, self as *const Self as usize, self.cr3());
        }
        crate::percpu::this()
            .space
            .store(self as *const Self as usize, Ordering::Release);
        crate::percpu::this()
            .root
            .store(self.cr3(), Ordering::SeqCst);
        // SAFETY: the root has the kernel half of the one that is loaded.
        unsafe { cpu::write_cr3(self.cr3()) };
        crate::sync::interrupt_restore(flags);
    }
}

/// A copy of the current space for a new process: the records, the break, and
/// the frames shared until one side writes. `None` when memory runs out.
pub(crate) fn fork() -> Option<&'static AddressSpace> {
    let child = AddressSpace::create()?;
    let parent = current();
    let copied = {
        let _guard = parent.lock_memory();
        {
            let _records = parent.lock_mappings();
            // SAFETY: the parent table is held, and nobody else has the child.
            unsafe { core::ptr::copy_nonoverlapping(parent.mappings(), child.mappings(), 1) };
        }
        child.next_mapping.store(
            parent.next_mapping.load(Ordering::Acquire),
            Ordering::Release,
        );
        child.break_start.store(
            parent.break_start.load(Ordering::Acquire),
            Ordering::Release,
        );
        child.program_break.store(
            parent.program_break.load(Ordering::Acquire),
            Ordering::Release,
        );
        let copied =
            super::vm::settle_shared().and_then(|()| super::paging::share_into(child.root()));
        // Threads of the parent on other processors may still write.
        crate::tlb::shootdown(0, rabbit_elf::USER_SPACE_END);
        copied
    };
    if copied.is_none() {
        // SAFETY: nobody runs in it and no thread has its address.
        unsafe { release(child) };
        return None;
    }
    Some(child)
}

/// Make the calling thread run in the initial space again.
pub(crate) fn leave() {
    INITIAL.enter();
}

/// Let go of one use of a space. The last one gives back its memory and then the
/// space: every page the program mapped, loaded or touched, the tables, the
/// root and the value. The initial space is never given back.
///
/// A calling thread that runs in the space leaves it for the initial one first:
/// once its use is gone another processor may free the root. For the unmapping
/// the thread goes into the space and then comes back.
///
/// # Safety
///
/// The use being let go is the caller's to give up, and it does not touch the
/// space afterwards.
pub(crate) unsafe fn release(space: &'static AddressSpace) {
    if core::ptr::eq(space, &INITIAL) {
        return;
    }
    if core::ptr::eq(space, current()) {
        INITIAL.enter();
    }
    if space.users.fetch_sub(1, Ordering::AcqRel) != 1 {
        return;
    }
    let back = current_address();
    space.enter();
    // What `mlock` still holds goes first, or its frames would stay taken.
    // `MAP_FIXED` reaches the whole user half, so all of it.
    let page = FRAME_SIZE as u64;
    let _ = super::vm::munlock(page, rabbit_elf::USER_SPACE_END - page);
    // The records go first: nothing faults here again, and with a full table
    // the unmapping of a span inside one of them would be refused.
    super::mappings::clear();
    unmap_all();
    if back == 0 {
        INITIAL.enter();
    } else {
        // SAFETY: `back` is the address of a live space, the one the thread
        // was in before.
        unsafe { &*(back as *const AddressSpace) }.enter();
    }
    // SAFETY: the caller promises nobody runs in it.
    unsafe { destroy(space) };
}

/// Spans [`unmap_all`] takes in one walk.
const SPANS: usize = 64;

/// Unmap all the page tables of the current space hold. The spans are found
/// first and unmapped after, since the walk must not run while the tables
/// change under it, and in batches: a space can have as many as it has pages,
/// and a list of all of them could be more than there is memory for.
fn unmap_all() {
    let mut before = None;
    loop {
        let mut spans = [(0u64, 0u64); SPANS];
        let mut count = 0;
        // The walk ends at the first span that does not fit: going on over the
        // rest of the space in every batch would take as long as it has pages
        // times the batches, with interrupts masked.
        super::paging::walk_leaves(|address, size, _| {
            match spans[..count].last_mut() {
                Some((start, length)) if *start + *length == address => *length += size,
                _ if count < SPANS => {
                    spans[count] = (address, size);
                    count += 1;
                }
                _ => return false,
            }
            true
        });
        // Nothing left, or an unmapping was refused and going on would not end.
        if count == 0 || before == Some(spans[0]) {
            return;
        }
        before = Some(spans[0]);
        for &(start, length) in &spans[..count] {
            let mut done = 0;
            while done < length {
                let chunk = (length - done).min(super::vm::MMAP_LIMIT);
                let _ = super::vm::munmap(start + done, chunk);
                done += chunk;
            }
        }
    }
}

/// Give back a space made by [`AddressSpace::create`]: its page table pages and
/// its root.
///
/// # Safety
///
/// No thread runs in it and no thread keeps its address, and every mapping of
/// it was removed, so no leaf is left holding memory.
pub(crate) unsafe fn destroy(space: &'static AddressSpace) {
    let root = space.root();
    // A processor that idles since it ran a thread of this space still has the
    // root loaded.
    crate::tlb::retire_root(space.cr3(), INITIAL.cr3());
    // SAFETY: the caller promises nobody runs under this root.
    unsafe { super::paging::release_tables(root) };
    let _ = memory::with(|manager| manager.free_frame(space.cr3()));
    // SAFETY: made by `create` as a leaked box, and nothing refers to it.
    drop(unsafe { alloc::boxed::Box::from_raw(space as *const AddressSpace as *mut AddressSpace) });
}

/// The only address space there is for now.
static INITIAL: AddressSpace = AddressSpace::new();

/// The address space of the program that is running.
pub fn current() -> &'static AddressSpace {
    match crate::percpu::this().space.load(Ordering::Acquire) {
        0 => &INITIAL,
        // SAFETY: only `current_address` of a live space writes a non zero
        // value, and a space outlives every thread that runs in it.
        address => unsafe { &*(address as *const AddressSpace) },
    }
}

/// The value a new thread stores to run in the space of its creator.
pub(crate) fn current_address() -> usize {
    crate::percpu::this().space.load(Ordering::Acquire)
}

/// Give the initial address space a top level page table of its own, a copy of
/// the one the boot code built, and load it on this processor.
///
/// The copy holds the same entries, so the kernel half is complete and the user
/// half points at the same lower tables: nothing a program can see changes. It
/// is the first time the kernel loads a `CR3` of its own, and it is done once;
/// later calls do nothing. Threads started afterwards carry the value in their
/// context, so the switch loads it on the processor that runs them.
///
/// Returns `false` when there is no frame for the copy, and the space keeps the
/// boot table.
pub fn use_private_root() -> bool {
    let space = &INITIAL;
    if space.cr3() != 0 {
        return true;
    }
    let Some(frame) = memory::with(|manager| manager.alloc_user_frame()).flatten() else {
        return false;
    };
    let copy = phys_to_virt(frame) as *mut u64;
    let boot = space.root();
    // SAFETY: `frame` is a frame the allocator just handed out and the direct
    // map translates it; `boot` is the live root, 512 entries long. Entries
    // are read one by one because the CPU updates accessed bits in them.
    unsafe {
        for index in 0..FRAME_SIZE / 8 {
            copy.add(index).write(boot.add(index).read_volatile());
        }
    }
    space.root.store(copy as u64, Ordering::Release);
    space.root_physical.store(frame, Ordering::Release);
    // SAFETY: the copy has every entry of the table that is loaded now, so the
    // code, the stack and the direct map are mapped in it.
    unsafe { cpu::write_cr3(frame) };
    crate::percpu::this().root.store(frame, Ordering::SeqCst);
    // The calling thread names the root too: a thread that names none keeps the
    // one that is loaded, which after a switch is the one of another process.
    if let Some(id) = crate::sched::current_id() {
        crate::thread::set_space(id, 0, frame);
    }
    true
}

/// Physical address of the root that new threads of the current address space
/// load, or zero to keep the one that is loaded.
pub(crate) fn cr3() -> u64 {
    current().cr3()
}
