// SPDX-License-Identifier: GPL-2.0-only
//! The calls a program uses to drive a PCI device: open it, size its registers, read and write
//! them (issue 34, groundwork for an accelerator).
//!
//! One private system call, number 501, takes an operation and its arguments. The policy decides
//! first: a program opens a device only when its policy grants `Device` and lists the identifier.
//! Unlike the other capabilities, **a program without a policy gets nothing**: a device that can
//! read memory is too strong to hand out to a program nobody described.
//!
//! Two functions are never handed out: one that a driver of the kernel owns, and a bridge (its
//! registers where an endpoint has regions are bus numbers, which sizing would overwrite).
//! Without an IOMMU a program gets the registers and nothing else: bus mastering stays off, so
//! there is no DMA and no interrupt, because the device could reach all memory.
//!
//! The kernel does the parts that need the machine and not the program:
//!
//! - It decodes the base address registers by writing all ones and reading the size back (with the
//!   memory decode off, so the device never answers at a half written address), and places a
//!   register that has no address in a window of its own. The firmware that places them on a real
//!   board is not assumed, and a region the firmware placed is kept.
//! - It turns on memory decoding and bus mastering.
//! - It gives the device a domain of the IOMMU that maps nothing, so the device reaches no memory
//!   until the program asks for some: [`OP_DMA_ALLOC`] takes pinned, contiguous memory, maps it for
//!   that device and no other, and answers the address the device must use (the same as the
//!   physical one: the IOMMU maps one to one for now). The program copies to and from it with
//!   [`OP_DMA_WRITE`] and [`OP_DMA_READ`], and [`OP_FAULTS`] says how many accesses of the device
//!   the IOMMU refused.
//! - It maps the region uncached in the direct map. The program never sees an address: it passes a
//!   register number and an offset, and the kernel checks both. That costs a system call per
//!   access, which is fine for setting a device up. For the rest, [`OP_MAP`] maps a piece of a
//!   region into the program, uncached and never freed as memory, so it reads and writes the
//!   registers itself; closing the device takes the mapping away.
//!
//! ## Not done
//!
//! - Regions larger than 16 GiB, or placed by the firmware above 512 GiB (the part of the address
//!   space the direct map reaches), and regions that the kernel itself would have to place above
//!   4 GiB: it places only what fits below, and a graphics card relies on the firmware for the
//!   rest. The firmware also sets the windows of the bridges, which the kernel does not touch.
//! - Interrupts other than one message interrupt per device (MSI-X entry zero when the device has
//!   it, MSI otherwise; no legacy line), and any width but 32 bits through the call.
//!
//! The table of MSI-X lives in a region of the device and says where its interrupts are written.
//! A program that could write it could raise any vector on any processor, so the pages that hold
//! it are never read, written or mapped for a program; only the kernel writes them.
//! - A wait that lasts more than a minute: [`OP_IRQ_WAIT`] takes a time limit, so a thread never
//!   sleeps for good on a device that stays silent.
//! - More than [`MAX_OPEN`] devices open at once, shared across the programs.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::vectors::DEVICE_VECTOR_BASE;

use rabbit_mm::{phys_to_virt, FRAME_SIZE};

use crate::iommu;
use crate::memory::{self, MMIO_SPAN};
use crate::pci::{read_register, read_register_raw, write_register};
use crate::pit;
use crate::sched;
use crate::sync::{self, IrqSpinLock};

use super::errno::{
    EACCES, EBADF, EBUSY, EEXIST, EFAULT, EINTR, EINVAL, ENODEV, ENOMEM, ENOSPC, ETIMEDOUT,
};

/// Operations of the call.
const OP_OPEN: u64 = 1;
const OP_BAR_SIZE: u64 = 2;
const OP_READ32: u64 = 3;
const OP_WRITE32: u64 = 4;
const OP_CLOSE: u64 = 5;
const OP_DMA_ALLOC: u64 = 6;
const OP_DMA_ADDR: u64 = 7;
const OP_DMA_WRITE: u64 = 8;
const OP_DMA_READ: u64 = 9;
const OP_DMA_FREE: u64 = 10;
const OP_FAULTS: u64 = 11;
const OP_IRQ_ENABLE: u64 = 12;
const OP_IRQ_COUNT: u64 = 13;
const OP_IRQ_WAIT: u64 = 14;
const OP_MAP: u64 = 15;

/// Window of the user half where the regions of devices are mapped, far above the stack and what
/// `mmap` hands out: 16 GiB for each region of each slot, so no two overlap.
const USER_WINDOW: u64 = 0x0000_7000_0000_0000;
const USER_WINDOW_REGION: u64 = 16 << 30;

/// Largest piece one call maps.
const MAX_MAP: u64 = 16 << 20;

/// Longest time limit of a wait, in milliseconds.
const MAX_WAIT_MS: u64 = 60_000;

/// Buffers one open device can hold, and the largest one (1 MiB, so an order of at most 8).
const MAX_BUFFERS: usize = 8;
const MAX_BUFFER: u64 = 1 << 20;

/// Devices open at once.
pub const MAX_OPEN: usize = 4;

/// Base address registers of a function.
const BARS: usize = 6;

/// Configuration registers.
const COMMAND_REGISTER: u8 = 0x04;
const HEADER_REGISTER: u8 = 0x0c;
const BAR_REGISTER: u8 = 0x10;
const COMMAND_MEMORY: u32 = 1 << 1;
const COMMAND_BUS_MASTER: u32 = 1 << 2;

/// Bits of a base address register: port (bit 0), the width of a memory one (bits 2:1) and flags.
const BAR_IO: u32 = 1;
const BAR_TYPE_MASK: u32 = 0b110;
const BAR_TYPE_64: u32 = 0b100;
const BAR_FLAGS: u32 = 0xf;

/// Window of addresses the kernel gives a region the firmware left without one: below the window
/// of the NVMe controller (`0xfe000000`), above the RAM of a small guest.
const WINDOW_START: u64 = 0xf800_0000;
const WINDOW_END: u64 = 0xfe00_0000;
static WINDOW_NEXT: AtomicU64 = AtomicU64::new(WINDOW_START);

/// Largest region the kernel maps for a program, and the size of one mapping window.
const MAX_REGION: u64 = 16 << 30;
const WINDOW: u64 = 2 << 20;

/// One decoded region.
#[derive(Clone, Copy)]
struct Region {
    base: u64,
    size: u64,
    /// Offsets of the pages of this region the program may not touch (the MSI-X table), from the
    /// first to one past the last; both zero when there is none.
    kernel_only: (u64, u64),
}

/// Where the MSI-X table of a device is.
#[derive(Clone, Copy)]
struct Msix {
    /// Offset of the capability in the configuration space.
    at: u8,
    bar: usize,
    offset: u64,
    entries: u64,
}

impl Region {
    /// Whether `length` bytes from `offset` touch the pages reserved for the kernel.
    fn reserved(&self, offset: u64, length: u64) -> bool {
        offset < self.kernel_only.1 && offset.saturating_add(length) > self.kernel_only.0
    }
}

/// Memory the device may reach: a block of `1 << order` pages.
#[derive(Clone, Copy)]
struct Buffer {
    physical: u64,
    order: u8,
    bytes: u64,
}

/// Numbers the openings, so a call that let go of the lock can tell its own from a later one.
static OPENINGS: AtomicU64 = AtomicU64::new(0);

/// Bytes one step of a copy moves while the lock is held.
const COPY_STEP: usize = 512;

/// A device a program has open.
#[derive(Clone, Copy)]
struct Open {
    /// Which opening this is.
    serial: u64,
    /// PCI identifier.
    id: u16,
    /// Process that opened it.
    owner: usize,
    regions: [Option<Region>; BARS],
    buffers: [Option<Buffer>; MAX_BUFFERS],
    /// What each region has mapped into the program: the first address and the length.
    mapped: [Option<(u64, u64)>; BARS],
    /// The MSI-X table, when the device has one in a region the kernel mapped.
    msix: Option<Msix>,
    /// I/O page faults of this device the kernel has taken from the log.
    faults: u64,
}

struct Table(UnsafeCell<[Option<Open>; MAX_OPEN]>);

// SAFETY: only reached with `LOCK` held.
unsafe impl Sync for Table {}

static TABLE: Table = Table(UnsafeCell::new([None; MAX_OPEN]));
static LOCK: IrqSpinLock = IrqSpinLock::new("devices");

/// The device `handle` of the process `owner`. The caller holds [`LOCK`], and keeps holding it for
/// as long as it uses what this answers: another thread may close the device or free a buffer.
fn held(handle: u64, owner: usize) -> Result<&'static mut Open, i64> {
    let slot = usize::try_from(handle).map_err(|_| EBADF)?;
    // SAFETY: the caller holds `LOCK`.
    let table = unsafe { &mut *TABLE.0.get() };
    match table.get_mut(slot) {
        Some(Some(open)) if open.owner == owner => Ok(open),
        _ => Err(EBADF),
    }
}

/// The call itself: `op` and up to four arguments.
pub fn call(op: u64, a: u64, b: u64, c: u64, d: u64, e: u64) -> i64 {
    match op {
        OP_OPEN => open(a),
        OP_BAR_SIZE => bar_size(a, b),
        OP_READ32 => read32(a, b, c),
        OP_WRITE32 => write32(a, b, c, d),
        OP_CLOSE => close(a),
        OP_DMA_ALLOC => dma_alloc(a, b),
        OP_DMA_ADDR => dma_address(a, b),
        OP_DMA_WRITE => dma_copy(a, b, c, d, e, true),
        OP_DMA_READ => dma_copy(a, b, c, d, e, false),
        OP_DMA_FREE => dma_free(a, b),
        OP_FAULTS => faults(a),
        OP_IRQ_ENABLE => irq_enable(a),
        OP_IRQ_COUNT => irq_count(a),
        OP_IRQ_WAIT => irq_wait(a, b, c),
        OP_MAP => map(a, b, c, d),
        _ => EINVAL,
    }
}

/// Split an identifier into the bus, the device and the function.
fn parts(id: u16) -> (u8, u8, u8) {
    ((id >> 8) as u8, ((id >> 3) & 0x1f) as u8, (id & 7) as u8)
}

/// Decode the region of the register `index`: its address, its size, and how many registers it
/// takes (two for a 64-bit one). `None` for a port, an absent region or an unusable one.
fn decode(bus: u8, device: u8, function: u8, index: usize) -> Option<(Region, usize, bool)> {
    let offset = BAR_REGISTER + 4 * index as u8;
    let low = read_register(bus, device, function, offset).ok()?;
    if low & BAR_IO != 0 {
        return None;
    }
    let wide = low & BAR_TYPE_MASK == BAR_TYPE_64;
    let high = if wide {
        read_register(bus, device, function, offset + 4).ok()?
    } else {
        0
    };
    // Size: all ones in, read back, restore. The decode is off while this happens.
    write_register(bus, device, function, offset, u32::MAX);
    let low_back = read_register_raw(bus, device, function, offset);
    write_register(bus, device, function, offset, low);
    let size = if wide {
        write_register(bus, device, function, offset + 4, u32::MAX);
        let high_back = read_register_raw(bus, device, function, offset + 4);
        write_register(bus, device, function, offset + 4, high);
        let mask = (u64::from(high_back) << 32) | u64::from(low_back & !BAR_FLAGS);
        if mask == 0 {
            return None;
        }
        (!mask).wrapping_add(1)
    } else {
        let mask = low_back & !BAR_FLAGS;
        if mask == 0 {
            return None;
        }
        u64::from((!mask).wrapping_add(1))
    };
    if size == 0 || !size.is_power_of_two() {
        return None;
    }
    let base = (u64::from(high) << 32) | u64::from(low & !BAR_FLAGS);
    Some((
        Region {
            base,
            size,
            kernel_only: (0, 0),
        },
        if wide { 2 } else { 1 },
        wide,
    ))
}

/// Give a region without an address one from the window, and write it into the register.
fn place(bus: u8, device: u8, function: u8, index: usize, wide: bool, size: u64) -> Option<u64> {
    // A bridge forwards only the window the firmware gave it, so a region
    // behind one cannot go to the window of the kernel.
    if bus != 0 {
        return None;
    }
    let mut next = WINDOW_NEXT.load(Ordering::Relaxed);
    loop {
        let base = next.div_ceil(size) * size;
        if base + size > WINDOW_END {
            return None;
        }
        match WINDOW_NEXT.compare_exchange(next, base + size, Ordering::SeqCst, Ordering::Relaxed) {
            Ok(_) => {
                let offset = BAR_REGISTER + 4 * index as u8;
                write_register(bus, device, function, offset, base as u32);
                if wide {
                    write_register(bus, device, function, offset + 4, 0);
                }
                return Some(base);
            }
            Err(current) => next = current,
        }
    }
}

fn open(id: u64) -> i64 {
    let Ok(id) = u16::try_from(id) else {
        return EINVAL;
    };
    if let Err(error) = super::policy::check_device(id) {
        return error;
    }
    let (bus, device, function) = parts(id);
    if read_register(bus, device, function, 0).is_err() {
        return ENODEV;
    }
    if crate::pci::claimed(id) {
        return EBUSY;
    }
    // Nor one the IOMMU cannot tell from another: its limits would be the other's too.
    if iommu::shares_identifier(id) {
        crate::kprintln!("DEVICE open id={id:04x} refused: it shares its requester identifier");
        return ENODEV;
    }
    // Only an endpoint (header type 0).
    match read_register(bus, device, function, HEADER_REGISTER) {
        Ok(header) if (header >> 16) & 0x7f == 0 => {}
        _ => return ENODEV,
    }
    let owner = super::process::current_pid();

    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let table = unsafe { &mut *TABLE.0.get() };
    if table.iter().flatten().any(|open| open.id == id) {
        return EACCES;
    }
    let Some(slot) = table.iter().position(Option::is_none) else {
        return ENOSPC;
    };

    // Decode off while the sizes are probed.
    let command = read_register(bus, device, function, COMMAND_REGISTER).unwrap_or(0);
    write_register(
        bus,
        device,
        function,
        COMMAND_REGISTER,
        command & 0xffff & !(COMMAND_MEMORY | COMMAND_BUS_MASTER),
    );
    let mut regions = [None; BARS];
    let mut index = 0;
    while index < BARS {
        let Some((mut region, width, wide)) = decode(bus, device, function, index) else {
            index += 1;
            continue;
        };
        if region.size > MAX_REGION {
            crate::kprintln!(
                "DEVICE open id={:02x}:{:02x}.{} bar{} size=0x{:x} is larger than the kernel maps",
                bus,
                device,
                function,
                index,
                region.size
            );
            index += width;
            continue;
        }
        if region.base == 0 {
            match place(bus, device, function, index, wide, region.size) {
                Some(base) => region.base = base,
                None => {
                    index += width;
                    continue;
                }
            }
        }
        let mut window = region.base & !(WINDOW - 1);
        let mut mapped = region.base + region.size <= MMIO_SPAN;
        while mapped && window < region.base + region.size {
            mapped = memory::map_mmio_uncached(window);
            window += WINDOW;
        }
        if mapped {
            regions[index] = Some(region);
        } else {
            crate::kprintln!(
                "DEVICE open id={:02x}:{:02x}.{} bar{} base=0x{:x} size=0x{:x} cannot be mapped (above 512 GiB or no memory for a table)",
                bus,
                device,
                function,
                index,
                region.base,
                region.size
            );
        }
        index += width;
    }
    if regions.iter().all(Option::is_none) {
        write_register(bus, device, function, COMMAND_REGISTER, command & 0xffff);
        return ENODEV;
    }

    // The IOMMU first, then the bus master bit: the device reaches nothing until memory is mapped
    // for it.
    if iommu::enabled() && iommu::attach(id).is_err() {
        write_register(bus, device, function, COMMAND_REGISTER, command & 0xffff);
        return ENOMEM;
    }
    write_register(
        bus,
        device,
        function,
        COMMAND_REGISTER,
        (command & 0xffff & !COMMAND_BUS_MASTER)
            | COMMAND_MEMORY
            | if iommu::enabled() {
                COMMAND_BUS_MASTER
            } else {
                0
            },
    );
    if !iommu::enabled() {
        crate::kprintln!(
            "DEVICE open id={:02x}:{:02x}.{} without an IOMMU: registers only",
            bus,
            device,
            function
        );
    }
    for (number, region) in regions.iter().enumerate() {
        if let Some(region) = region {
            crate::kprintln!(
                "DEVICE open id={:02x}:{:02x}.{} bar{} base=0x{:x} size=0x{:x}",
                bus,
                device,
                function,
                number,
                region.base,
                region.size
            );
        }
    }
    // The table of MSI-X is kept from the program: its pages are reserved for the kernel.
    let msix = msix_of(bus, device, function, &regions);
    if let Some(msix) = msix {
        if let Some(region) = regions[msix.bar].as_mut() {
            let page = FRAME_SIZE as u64;
            region.kernel_only = (
                msix.offset / page * page,
                (msix.offset + msix.entries * 16).div_ceil(page) * page,
            );
        }
    }
    table[slot] = Some(Open {
        serial: OPENINGS.fetch_add(1, Ordering::Relaxed),
        id,
        owner,
        regions,
        buffers: [None; MAX_BUFFERS],
        mapped: [None; BARS],
        msix,
        faults: 0,
    });
    slot as i64
}

/// The region `bar` of an open device.
fn region_in(open: &Open, bar: u64) -> Result<Region, i64> {
    let bar = usize::try_from(bar).map_err(|_| EINVAL)?;
    open.regions.get(bar).copied().flatten().ok_or(EINVAL)
}

fn bar_size(handle: u64, bar: u64) -> i64 {
    let owner = super::process::current_pid();
    let _guard = LOCK.lock();
    match held(handle, owner).and_then(|open| region_in(open, bar)) {
        Ok(region) => region.size as i64,
        Err(error) => error,
    }
}

/// Make one access to the register at `offset` of the region `bar`. The lock is held over it, so
/// a device that another thread closed, and another program opened, is not touched.
fn register(handle: u64, bar: u64, offset: u64, access: impl FnOnce(u64) -> i64) -> i64 {
    let owner = super::process::current_pid();
    let _guard = LOCK.lock();
    let region = match held(handle, owner).and_then(|open| region_in(open, bar)) {
        Ok(region) => region,
        Err(error) => return error,
    };
    if offset % 4 != 0 || offset.checked_add(4).is_none_or(|end| end > region.size) {
        return EINVAL;
    }
    if region.reserved(offset, 4) {
        return EACCES;
    }
    access(rabbit_mm::phys_to_virt(region.base) + offset)
}

fn read32(handle: u64, bar: u64, offset: u64) -> i64 {
    // SAFETY: the address is inside a region this module mapped uncached for this program,
    // aligned to four bytes and with four bytes left in the region.
    register(handle, bar, offset, |address| {
        i64::from(unsafe { (address as *const u32).read_volatile() })
    })
}

fn write32(handle: u64, bar: u64, offset: u64, value: u64) -> i64 {
    let Ok(value) = u32::try_from(value) else {
        return EINVAL;
    };
    register(handle, bar, offset, |address| {
        // SAFETY: as in `read32`.
        unsafe { (address as *mut u32).write_volatile(value) };
        0
    })
}

fn close(handle: u64) -> i64 {
    let Ok(slot) = usize::try_from(handle) else {
        return EBADF;
    };
    let owner = super::process::current_pid();
    let guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let table = unsafe { &mut *TABLE.0.get() };
    match table.get_mut(slot) {
        Some(entry) if entry.is_some_and(|open| open.owner == owner) => {
            // The device keeps its domain, which maps nothing it was given, and the decode stays
            // on: closing is not a reset. What it could reach is taken away and returned.
            let closed = entry.take();
            if let Some(open) = &closed {
                quiesce(slot, open);
            }
            drop(guard);
            // The registers leave the program with the handle.
            if let Some(open) = closed {
                for (address, length) in open.mapped.iter().flatten() {
                    let _ = super::vm::munmap(*address, *length);
                }
            }
            // A thread asleep on this device looks again and finds the handle gone. Outside the
            // lock, because waking a thread may switch to it.
            wake(slot);
            0
        }
        _ => EBADF,
    }
}

/// Stop what the device may still be doing for its program: no interrupt, no access to memory,
/// and the memory it was given goes back.
fn quiesce(slot: usize, open: &Open) {
    irq_disable(slot, open);
    let (bus, device, function) = parts(open.id);
    if let Ok(command) = read_register(bus, device, function, COMMAND_REGISTER) {
        write_register(
            bus,
            device,
            function,
            COMMAND_REGISTER,
            command & 0xffff & !COMMAND_BUS_MASTER,
        );
    }
    free_buffers(open);
}

/// Stop every device a program has open, because the machine is going away.
pub fn stop_all() {
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let table = unsafe { &mut *TABLE.0.get() };
    for (slot, entry) in table.iter_mut().enumerate() {
        if let Some(open) = entry.take() {
            quiesce(slot, &open);
        }
    }
}

/// Close every device the process had open, when it ends.
pub fn release_all(owner: usize) {
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let table = unsafe { &mut *TABLE.0.get() };
    for (slot, entry) in table.iter_mut().enumerate() {
        if entry.is_some_and(|open| open.owner == owner) {
            if let Some(open) = entry.take() {
                quiesce(slot, &open);
            }
        }
    }
}

/// Interrupts each open slot has received.
static IRQS: [AtomicU64; MAX_OPEN] = [const { AtomicU64::new(0) }; MAX_OPEN];

/// Called from the interrupt handler: the device of the slot behind `vector` signalled.
pub fn on_interrupt(vector: u8) {
    let slot = usize::from(vector.wrapping_sub(DEVICE_VECTOR_BASE));
    if let Some(count) = IRQS.get(slot) {
        if GRANTED.load(Ordering::SeqCst) & (1 << slot) == 0 {
            crate::kprintln!("[device] interrupt on vector 0x{vector:02x}, which no device holds");
            return;
        }
        // The count first, then the waiter under its lock: a thread that is about to sleep either
        // sees the new count or is already registered here.
        count.fetch_add(1, Ordering::SeqCst);
        wake(slot);
    }
}

/// A bit for each slot whose device was given its vector.
static GRANTED: AtomicU64 = AtomicU64::new(0);

/// A thread asleep in [`irq_wait`], one per slot: its token (zero for none) and the tick at which
/// it gives up.
static WAITERS: [AtomicU64; MAX_OPEN] = [const { AtomicU64::new(0) }; MAX_OPEN];
static DEADLINES: [AtomicU64; MAX_OPEN] = [const { AtomicU64::new(0) }; MAX_OPEN];
static WAIT_LOCK: IrqSpinLock = IrqSpinLock::new("device-wait");

/// Make the thread that waits on `slot`, if there is one, runnable.
fn wake(slot: usize) {
    let token = {
        let _guard = WAIT_LOCK.lock();
        WAITERS[slot].swap(0, Ordering::SeqCst)
    };
    if token != 0 {
        sched::wake_thread(token);
    }
}

/// Timer hook: wake the waiters whose time is up.
pub fn on_tick() {
    for slot in 0..MAX_OPEN {
        if WAITERS[slot].load(Ordering::SeqCst) != 0
            && pit::ticks() >= DEADLINES[slot].load(Ordering::SeqCst)
        {
            wake(slot);
        }
    }
}

/// Wake every waiter, so each one looks again at whether its program is exiting.
pub fn wake_all() {
    for slot in 0..MAX_OPEN {
        wake(slot);
    }
}

/// Map `length` bytes from `offset` of the region `bar` into the program, and answer the address.
///
/// The piece is page aligned, lies inside the region and is at most 16 MiB; a region has one piece
/// mapped at a time.
fn map(handle: u64, bar: u64, offset: u64, length: u64) -> i64 {
    let owner = super::process::current_pid();
    let (region, address, serial) = {
        let _guard = LOCK.lock();
        let open = match held(handle, owner) {
            Ok(open) => open,
            Err(error) => return error,
        };
        let region = match region_in(open, bar) {
            Ok(region) => region,
            Err(error) => return error,
        };
        let page = FRAME_SIZE as u64;
        if length == 0
            || length > MAX_MAP
            || !offset.is_multiple_of(page)
            || !length.is_multiple_of(page)
            || offset
                .checked_add(length)
                .is_none_or(|end| end > region.size)
            || !region.base.is_multiple_of(page)
        {
            return EINVAL;
        }
        if region.reserved(offset, length) {
            return EACCES;
        }
        let address = USER_WINDOW + (handle * BARS as u64 + bar) * USER_WINDOW_REGION + offset;
        let mapped = &mut open.mapped[bar as usize];
        if mapped.is_some() {
            return EEXIST;
        }
        *mapped = Some((address, length));
        (region, address, open.serial)
    };
    // Outside the device lock: mapping takes the lock of the address space.
    let mapped = super::vm::map_device(address, region.base + offset, length);
    let still_open = {
        let _guard = LOCK.lock();
        match held(handle, owner) {
            Ok(open) if open.serial == serial => {
                if mapped.is_err() {
                    open.mapped[bar as usize] = None;
                }
                true
            }
            _ => false,
        }
    };
    match mapped {
        Ok(()) if still_open => address as i64,
        // Another thread closed the device meanwhile, and could not take away a mapping that
        // was not there yet.
        Ok(()) => {
            let _ = super::vm::munmap(address, length);
            EBADF
        }
        Err(error) => error,
    }
}

/// Sleep until the device has sent more than `seen` interrupts, and answer the count.
///
/// The thread leaves the run queue; the interrupt, the time limit, the exit of the program or
/// closing the device bring it back. `ETIMEDOUT` when `milliseconds` pass, `EINTR` for a signal or
/// an exit, `EBUSY` when another thread already waits on the device.
fn irq_wait(handle: u64, seen: u64, milliseconds: u64) -> i64 {
    if milliseconds == 0 || milliseconds > MAX_WAIT_MS {
        return EINVAL;
    }
    let caller_flags = sync::interrupt_save_disable();
    let token = sched::current_token();
    let deadline = pit::ticks() + (milliseconds * pit::TICK_HZ).div_ceil(1000);
    loop {
        // Interrupts stay off from here to the block, so neither the interrupt of the device nor
        // the tick can run on this processor between the check and the sleep.
        let _flags = sync::interrupt_save_disable();
        // The handle is looked up each time: another thread may have closed the device.
        let finished = match irq_count(handle) {
            error if error < 0 => Some(error),
            count if count as u64 > seen => Some(count),
            _ if super::syscall::interrupted() => Some(EINTR),
            _ if pit::ticks() >= deadline => Some(ETIMEDOUT),
            _ => {
                let slot = handle as usize;
                let _guard = WAIT_LOCK.lock();
                let holder = WAITERS[slot].load(Ordering::SeqCst);
                if holder != 0 && holder != token {
                    Some(EBUSY)
                } else if IRQS[slot].load(Ordering::SeqCst) > seen {
                    None
                } else {
                    sched::block_current();
                    DEADLINES[slot].store(deadline, Ordering::SeqCst);
                    WAITERS[slot].store(token, Ordering::SeqCst);
                    None
                }
            }
        };
        if let Some(result) = finished {
            if let Some(waiter) = WAITERS.get(handle as usize) {
                let _ = waiter.compare_exchange(token, 0, Ordering::SeqCst, Ordering::SeqCst);
            }
            sched::resume_current();
            sync::interrupt_restore(caller_flags);
            return result;
        }
        sched::yield_now();
        // Sleep until the next tick or a wakeup; the loop looks again.
        rabbit_arch::cpu::enable_interrupts();
        rabbit_arch::cpu::hlt();
    }
}

/// The MSI-X table of a function, when it has one inside a region the kernel mapped.
fn msix_of(bus: u8, device: u8, function: u8, regions: &[Option<Region>; BARS]) -> Option<Msix> {
    let at = capability(bus, device, function, 0x11)?;
    let header = read_register(bus, device, function, at).ok()?;
    let place = read_register(bus, device, function, at + 4).ok()?;
    let entries = u64::from((header >> 16) & 0x7ff) + 1;
    let bar = (place & 7) as usize;
    let offset = u64::from(place & !7);
    let region = regions.get(bar).copied().flatten()?;
    (offset + entries * 16 <= region.size).then_some(Msix {
        at,
        bar,
        offset,
        entries,
    })
}

/// Turn the message interrupts of a device off, so a slot that is reused does not count them.
fn irq_disable(slot: usize, open: &Open) {
    let (bus, device, function) = parts(open.id);
    GRANTED.fetch_and(!(1 << slot), Ordering::SeqCst);
    if iommu::enabled() {
        // It cannot be interrupted for failing: the entry goes with the device.
        let _ = iommu::block_interrupts(open.id);
    }
    if let Some(msix) = open.msix {
        if let Ok(header) = read_register(bus, device, function, msix.at) {
            write_register(bus, device, function, msix.at, header & !(1 << 31));
        }
    }
    if let Some(at) = capability(bus, device, function, 0x05) {
        if let Ok(header) = read_register(bus, device, function, at) {
            write_register(bus, device, function, at, header & !(1 << 16));
        }
    }
}

/// Capability of a function in its configuration space, as its offset, or `None`.
fn capability(bus: u8, device: u8, function: u8, wanted: u32) -> Option<u8> {
    let status = read_register(bus, device, function, COMMAND_REGISTER).ok()? >> 16;
    if status & (1 << 4) == 0 {
        return None;
    }
    let mut at = (read_register(bus, device, function, 0x34).ok()? & 0xfc) as u8;
    for _ in 0..48 {
        if at < 0x40 {
            return None;
        }
        let header = read_register(bus, device, function, at).ok()?;
        if header & 0xff == wanted {
            return Some(at);
        }
        at = ((header >> 8) & 0xfc) as u8;
    }
    None
}

/// Point the message interrupt of the device at a vector of the kernel and turn it on.
///
/// The address is the local APIC of the processor that asks, the data the vector of the slot, one
/// vector, edge triggered. The interrupt does not go through the translation of memory: the
/// IOMMU remaps it through a table of its own, which lets this device raise this vector only.
fn irq_enable(handle: u64) -> i64 {
    let owner = super::process::current_pid();
    // Held to the end: a close in the middle would leave a device that nobody has open with a
    // vector, and the slot may be another device's by then.
    let _guard = LOCK.lock();
    let open = match held(handle, owner) {
        Ok(open) => *open,
        Err(error) => return error,
    };
    if !iommu::enabled() {
        return ENODEV;
    }
    let slot = handle as usize;
    let (bus, device, function) = parts(open.id);
    let vector = u32::from(DEVICE_VECTOR_BASE) + slot as u32;
    let address = 0xfee0_0000 | (crate::lapic::id() << 12);
    // Behind an IOMMU the device may raise this vector and no other.
    if iommu::allow_interrupt(open.id, vector as u8, crate::lapic::id() as u8).is_err() {
        return ENOMEM;
    }
    GRANTED.fetch_or(1 << slot, Ordering::SeqCst);
    if let Some(msix) = open.msix {
        let Some(region) = open.regions[msix.bar] else {
            return ENODEV;
        };
        IRQS[slot].store(0, Ordering::Relaxed);
        let table = phys_to_virt(region.base) + msix.offset;
        // SAFETY: the table lies inside a region the kernel mapped uncached (`msix_of` checked
        // that it fits), and no program can reach its pages.
        unsafe {
            for entry in 0..msix.entries {
                ((table + entry * 16 + 12) as *mut u32).write_volatile(1);
            }
            (table as *mut u32).write_volatile(address);
            ((table + 4) as *mut u32).write_volatile(0);
            ((table + 8) as *mut u32).write_volatile(vector);
            ((table + 12) as *mut u32).write_volatile(0);
        }
        let header = read_register(bus, device, function, msix.at).unwrap_or(0);
        // Enable (bit 31) with the function not masked (bit 30).
        write_register(
            bus,
            device,
            function,
            msix.at,
            (header | (1 << 31)) & !(1 << 30),
        );
        return i64::from(vector);
    }
    let Some(at) = capability(bus, device, function, 0x05) else {
        return ENODEV;
    };
    let header = read_register(bus, device, function, at).unwrap_or(0);
    let wide = header & (1 << 23) != 0;
    IRQS[slot].store(0, Ordering::Relaxed);
    write_register(bus, device, function, at + 4, address);
    if wide {
        write_register(bus, device, function, at + 8, 0);
        write_register(bus, device, function, at + 12, vector);
    } else {
        write_register(bus, device, function, at + 8, vector);
    }
    // The enable bit, with one vector (the "multiple message enable" field cleared).
    write_register(
        bus,
        device,
        function,
        at,
        (header & !(0x7 << 20)) | (1 << 16),
    );
    vector as i64
}

/// How many message interrupts the device has sent since [`irq_enable`].
fn irq_count(handle: u64) -> i64 {
    let Ok(slot) = usize::try_from(handle) else {
        return EBADF;
    };
    let owner = super::process::current_pid();
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let table = unsafe { &*TABLE.0.get() };
    match table.get(slot) {
        Some(Some(open)) if open.owner == owner => IRQS[slot].load(Ordering::Relaxed) as i64,
        _ => EBADF,
    }
}

/// Take every buffer of `open` away from the device and give the memory back.
fn free_buffers(open: &Open) {
    for buffer in open.buffers.iter().flatten() {
        release(open.id, buffer);
    }
}

/// Take a buffer away from the device and give the memory back. Memory the unit could not be
/// told about stays with nobody: the device might still reach it.
fn release(id: u16, buffer: &Buffer) {
    if iommu::unmap(id, buffer.physical, FRAME_SIZE << buffer.order).is_ok() {
        let _ = memory::with(|manager| manager.free_block(buffer.physical, buffer.order));
    } else {
        crate::kprintln!("[device] a buffer of {id:04x} is kept: the IOMMU did not forget it");
    }
}

/// The buffer `index` of an open device.
fn buffer_in(open: &Open, index: u64) -> Result<Buffer, i64> {
    let index = usize::try_from(index).map_err(|_| EINVAL)?;
    open.buffers.get(index).copied().flatten().ok_or(EINVAL)
}

fn dma_address(handle: u64, index: u64) -> i64 {
    let owner = super::process::current_pid();
    let _guard = LOCK.lock();
    match held(handle, owner).and_then(|open| buffer_in(open, index)) {
        Ok(buffer) => buffer.physical as i64,
        Err(error) => error,
    }
}

/// Take `bytes` bytes of pinned memory and map it for the device, and nothing else.
fn dma_alloc(handle: u64, bytes: u64) -> i64 {
    if bytes == 0 || bytes > MAX_BUFFER {
        return EINVAL;
    }
    let owner = super::process::current_pid();
    let pages = bytes.div_ceil(FRAME_SIZE as u64).next_power_of_two();
    let order = pages.trailing_zeros() as u8;

    if !iommu::enabled() {
        return ENODEV;
    }

    let _guard = LOCK.lock();
    let open = match held(handle, owner) {
        Ok(open) => open,
        Err(error) => return error,
    };
    let Some(index) = open.buffers.iter().position(Option::is_none) else {
        return ENOSPC;
    };
    let Some(physical) = memory::with(|manager| manager.alloc_user_zeroed_block(order)).flatten()
    else {
        return ENOMEM;
    };
    if iommu::map(open.id, physical, FRAME_SIZE << order).is_err() {
        let _ = memory::with(|manager| manager.free_block(physical, order));
        return ENOMEM;
    }
    open.buffers[index] = Some(Buffer {
        physical,
        order,
        bytes,
    });
    index as i64
}

/// Copy between the program and a buffer of the device, `into` the buffer or out of it.
///
/// The memory of the program may fault, which cannot happen under the lock, and the buffer may be
/// freed by another thread at any time the lock is not held. So the copy goes in steps through
/// the stack, and the buffer is looked up again for each one.
fn dma_copy(handle: u64, index: u64, offset: u64, address: u64, length: u64, into: bool) -> i64 {
    let owner = super::process::current_pid();
    let lookup = || held(handle, owner).map(|open| (open.serial, buffer_in(open, index)));
    let (serial, buffer) = {
        let _guard = LOCK.lock();
        match lookup() {
            Ok((serial, Ok(buffer))) => (serial, buffer),
            Ok((_, Err(error))) | Err(error) => return error,
        }
    };
    if offset
        .checked_add(length)
        .is_none_or(|end| end > buffer.bytes)
        || length == 0
    {
        return EINVAL;
    }
    let Some(length) = super::syscall::user_range_faulted(address, length) else {
        return EFAULT;
    };
    let mut step = [0u8; COPY_STEP];
    let mut done = 0;
    while done < length {
        let size = COPY_STEP.min(length - done);
        let step = &mut step[..size];
        let user = address + done as u64;
        if into && !super::syscall::copy_in(user, step) {
            return EFAULT;
        }
        {
            let _guard = LOCK.lock();
            let current = match lookup() {
                Ok((now, Ok(current))) if now == serial && current.physical == buffer.physical => {
                    current
                }
                _ => return EBADF,
            };
            // SAFETY: the range is inside a block this module allocated, which stays while the
            // lock is held, and the direct map translates it.
            let kernel = unsafe {
                core::slice::from_raw_parts_mut(
                    (phys_to_virt(current.physical) + offset + done as u64) as *mut u8,
                    size,
                )
            };
            if into {
                kernel.copy_from_slice(step);
            } else {
                step.copy_from_slice(kernel);
            }
        }
        if !into && !super::syscall::copy_out(user, step) {
            return EFAULT;
        }
        done += size;
    }
    length as i64
}

fn dma_free(handle: u64, index: u64) -> i64 {
    let Ok(index) = usize::try_from(index) else {
        return EINVAL;
    };
    let owner = super::process::current_pid();
    let _guard = LOCK.lock();
    let open = match held(handle, owner) {
        Ok(open) => open,
        Err(error) => return error,
    };
    let Some(buffer) = open.buffers.get_mut(index).and_then(Option::take) else {
        return EINVAL;
    };
    release(open.id, &buffer);
    0
}

/// How many accesses of this device the IOMMU has refused since it was opened.
///
/// The kernel takes the entries of the event log into the count of the device they name, so one
/// program does not see another's. An entry of a device nobody has open is dropped.
fn faults(handle: u64) -> i64 {
    let Ok(slot) = usize::try_from(handle) else {
        return EBADF;
    };
    let owner = super::process::current_pid();
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let table = unsafe { &mut *TABLE.0.get() };
    while let Some(event) = iommu::take_event() {
        if event.kind != iommu::EVENT_IO_PAGE_FAULT {
            continue;
        }
        if let Some(open) = table
            .iter_mut()
            .flatten()
            .find(|open| open.id == event.device)
        {
            open.faults += 1;
        }
    }
    match table.get(slot) {
        Some(Some(open)) if open.owner == owner => open.faults as i64,
        _ => EBADF,
    }
}
