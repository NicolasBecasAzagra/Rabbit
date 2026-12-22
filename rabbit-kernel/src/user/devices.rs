// SPDX-License-Identifier: GPL-2.0-only
//! The calls a program uses to drive a PCI device: open it, size its registers, read and write
//! them (issue 34, groundwork for an accelerator).
//!
//! One private system call, number 501, takes an operation and its arguments. The policy decides
//! first: a program opens a device only when its policy grants `Device` and lists the identifier.
//! Unlike the other capabilities, **a program without a policy gets nothing**: a device that can
//! read memory is too strong to hand out to a program nobody described.
//!
//! The kernel does the parts that need the machine and not the program:
//!
//! - It decodes the base address registers by writing all ones and reading the size back (with the
//!   memory decode off, so the device never answers at a half written address), and places a
//!   register that has no address in a window of its own. The firmware that places them on a real
//!   board is not assumed, and a region the firmware placed is kept.
//! - It turns on memory decoding and bus mastering.
//! - It gives the device a domain of the IOMMU that maps nothing, so the device reaches no memory
//!   until a later call maps some for it.
//! - It maps the region uncached in the direct map. The program never sees an address: it passes a
//!   register number and an offset, and the kernel checks both. This costs a system call per
//!   access, which is fine for the setup of a device; a mapping of the region into the program is
//!   the optimisation for later.
//!
//! ## Not done
//!
//! - Regions larger than 64 MiB, or that need an address above the 4 GiB the placement window
//!   covers, when the firmware did not place them. A graphics card places its large regions
//!   through the firmware, and the mapping of the kernel stops at what the direct map covers.
//! - Interrupts, DMA memory, and any width but 32 bits.
//! - More than [`MAX_OPEN`] devices open at once, shared across the programs.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU64, Ordering};

use rabbit_mm::DIRECT_MAP_SPAN;

use crate::iommu;
use crate::memory;
use crate::pci::{read_register, write_register};
use crate::sync::IrqSpinLock;

use super::errno::{EACCES, EBADF, EINVAL, ENODEV, ENOMEM, ENOSPC};

/// Operations of the call.
const OP_OPEN: u64 = 1;
const OP_BAR_SIZE: u64 = 2;
const OP_READ32: u64 = 3;
const OP_WRITE32: u64 = 4;
const OP_CLOSE: u64 = 5;

/// Devices open at once.
pub const MAX_OPEN: usize = 4;

/// Base address registers of a function.
const BARS: usize = 6;

/// Configuration registers.
const COMMAND_REGISTER: u8 = 0x04;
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
const MAX_REGION: u64 = 64 << 20;
const WINDOW: u64 = 2 << 20;

/// One decoded region.
#[derive(Clone, Copy)]
struct Region {
    base: u64,
    size: u64,
}

/// A device a program has open.
#[derive(Clone, Copy)]
struct Open {
    /// PCI identifier.
    id: u16,
    /// Process that opened it.
    owner: usize,
    regions: [Option<Region>; BARS],
}

struct Table(UnsafeCell<[Option<Open>; MAX_OPEN]>);

// SAFETY: only reached with `LOCK` held.
unsafe impl Sync for Table {}

static TABLE: Table = Table(UnsafeCell::new([None; MAX_OPEN]));
static LOCK: IrqSpinLock = IrqSpinLock::new("devices");

/// The call itself: `op` and up to four arguments.
pub fn call(op: u64, a: u64, b: u64, c: u64, d: u64) -> i64 {
    match op {
        OP_OPEN => open(a),
        OP_BAR_SIZE => bar_size(a, b),
        OP_READ32 => read32(a, b, c),
        OP_WRITE32 => write32(a, b, c, d),
        OP_CLOSE => close(a),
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
    let low_back = read_register(bus, device, function, offset).ok()?;
    write_register(bus, device, function, offset, low);
    let size = if wide {
        write_register(bus, device, function, offset + 4, u32::MAX);
        let high_back = read_register(bus, device, function, offset + 4).ok()?;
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
    Some((Region { base, size }, if wide { 2 } else { 1 }, wide))
}

/// Give a region without an address one from the window, and write it into the register.
fn place(bus: u8, device: u8, function: u8, index: usize, wide: bool, size: u64) -> Option<u64> {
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
        let mut mapped = region.base < DIRECT_MAP_SPAN;
        while mapped && window < region.base + region.size {
            mapped = memory::map_mmio_uncached(window);
            window += WINDOW;
        }
        if mapped {
            regions[index] = Some(region);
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
        (command & 0xffff) | COMMAND_MEMORY | COMMAND_BUS_MASTER,
    );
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
    table[slot] = Some(Open { id, owner, regions });
    slot as i64
}

/// The region `bar` of the device `handle`, when the calling process opened it.
fn region_of(handle: u64, bar: u64) -> Result<Region, i64> {
    let slot = usize::try_from(handle).map_err(|_| EBADF)?;
    let bar = usize::try_from(bar).map_err(|_| EINVAL)?;
    let owner = super::process::current_pid();
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let table = unsafe { &*TABLE.0.get() };
    let open = table.get(slot).copied().flatten().ok_or(EBADF)?;
    if open.owner != owner {
        return Err(EBADF);
    }
    open.regions.get(bar).copied().flatten().ok_or(EINVAL)
}

fn bar_size(handle: u64, bar: u64) -> i64 {
    match region_of(handle, bar) {
        Ok(region) => region.size as i64,
        Err(error) => error,
    }
}

fn register(handle: u64, bar: u64, offset: u64) -> Result<u64, i64> {
    let region = region_of(handle, bar)?;
    if offset % 4 != 0 || offset.checked_add(4).is_none_or(|end| end > region.size) {
        return Err(EINVAL);
    }
    Ok(rabbit_mm::phys_to_virt(region.base) + offset)
}

fn read32(handle: u64, bar: u64, offset: u64) -> i64 {
    match register(handle, bar, offset) {
        // SAFETY: the address is inside a region this module mapped uncached for this program,
        // aligned to four bytes and with four bytes left in the region.
        Ok(address) => i64::from(unsafe { (address as *const u32).read_volatile() }),
        Err(error) => error,
    }
}

fn write32(handle: u64, bar: u64, offset: u64, value: u64) -> i64 {
    let Ok(value) = u32::try_from(value) else {
        return EINVAL;
    };
    match register(handle, bar, offset) {
        Ok(address) => {
            // SAFETY: as in `read32`.
            unsafe { (address as *mut u32).write_volatile(value) };
            0
        }
        Err(error) => error,
    }
}

fn close(handle: u64) -> i64 {
    let Ok(slot) = usize::try_from(handle) else {
        return EBADF;
    };
    let owner = super::process::current_pid();
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let table = unsafe { &mut *TABLE.0.get() };
    match table.get_mut(slot) {
        Some(entry) if entry.is_some_and(|open| open.owner == owner) => {
            // The device keeps its domain, which maps nothing it was given, and the decode stays
            // on: closing is not a reset.
            *entry = None;
            0
        }
        _ => EBADF,
    }
}

/// Close every device the process had open, when it ends.
pub fn release_all(owner: usize) {
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let table = unsafe { &mut *TABLE.0.get() };
    for entry in table.iter_mut() {
        if entry.is_some_and(|open| open.owner == owner) {
            *entry = None;
        }
    }
}
