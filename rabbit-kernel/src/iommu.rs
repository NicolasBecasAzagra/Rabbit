// SPDX-License-Identifier: GPL-2.0-only
//! AMD IOMMU (AMD-Vi): discovery, and translation turned on with every device mapped one to one.
//!
//! A device that does DMA reads and writes memory without the processor. An accelerator
//! has to, so the kernel needs a way to say which memory a device may reach; the IOMMU is
//! the hardware for that. This module finds the unit the firmware describes in the IVRS
//! table, reads its registers, builds the three structures the unit works from (the device
//! table, the command buffer and the event log) and turns translation on.
//!
//! In this step every device keeps the memory it could reach before: all 65536 entries of the
//! device table are "valid, translation valid, mode 0, read and write allowed", which the
//! specification and the Linux driver call pass-through. What changes is that every DMA now goes
//! through the unit, so the next step (a domain per device) only has to change entries.
//!
//! ## Not done here
//!
//! - No page tables: a device cannot be limited yet.
//! - The unity map ranges (`IVMD`) of the IVRS table are not read. They matter once an entry stops
//!   being pass-through, because the firmware of a real board uses them for the memory a device
//!   keeps using after boot.
//! - Interrupt remapping, the I/O page fault log and the peripheral page request log.
//! - The event log is allocated and enabled but its entries are not decoded yet.
//!
//! The register offsets are the ones of the AMD I/O Virtualization Technology (IOMMU)
//! specification, section "MMIO registers": the device table base at `0x00`, the command
//! buffer base at `0x08`, the event log base at `0x10`, the control register at `0x18`, the
//! extended feature register at `0x30` and the status register at `0x2020`.

use rabbit_mm::phys_to_virt;

use crate::acpi;
use crate::memory;

/// Device table base address register.
const REG_DEVICE_TABLE: u64 = 0x00;
/// Command buffer base address register.
const REG_COMMAND_BASE: u64 = 0x08;
/// Event log base address register.
const REG_EVENT_BASE: u64 = 0x10;
/// Control register.
const REG_CONTROL: u64 = 0x18;
/// Command buffer head and tail pointers (byte offsets into the buffer).
const REG_COMMAND_HEAD: u64 = 0x2000;
const REG_COMMAND_TAIL: u64 = 0x2008;
/// Event log head and tail pointers.
const REG_EVENT_HEAD: u64 = 0x2010;
const REG_EVENT_TAIL: u64 = 0x2018;
/// Extended feature register.
const REG_EXTENDED_FEATURE: u64 = 0x30;
/// Status register.
const REG_STATUS: u64 = 0x2020;

/// What the first IOMMU of the machine reports, for the boot log and for the next steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Found {
    /// Where the firmware says its registers are.
    pub mmio_base: u64,
    /// The extended feature register the unit reports.
    pub features: u64,
    /// The control register at boot: translation is off until the kernel turns it on.
    pub control: u64,
}

/// Control register bits.
const CONTROL_IOMMU_EN: u64 = 1 << 0;
const CONTROL_EVENT_LOG_EN: u64 = 1 << 2;
const CONTROL_COMMAND_BUFFER_EN: u64 = 1 << 12;

/// The device table covers every PCI identifier: 65536 entries of 32 bytes, 2 MiB, which the
/// buddy allocator hands out as one aligned block of order 9. The size field of the base register
/// holds the number of 4 KiB pages minus one.
const TABLE_ORDER: u8 = 9;
const TABLE_ENTRIES: usize = 65536;
const TABLE_SIZE_FIELD: u64 = 511;
/// The command buffer and the event log are 8 KiB (order 1): 512 entries of 16 bytes, the length
/// code 9 in bits 59:56 of their base registers.
const QUEUE_ORDER: u8 = 1;
const QUEUE_BYTES: u64 = 8192;
const QUEUE_LENGTH_512: u64 = 9 << 56;
/// Address bits 51:12 of a base register.
const BASE_ADDRESS_MASK: u64 = 0x000f_ffff_ffff_f000;

/// First word of an entry that lets the device reach all memory: valid (bit 0), translation valid
/// (bit 1), page table mode 0, read and write allowed (bits 61 and 62).
const DTE_PASS_THROUGH: u64 = 1 | (1 << 1) | (1 << 61) | (1 << 62);
/// Domain identifier of the pass-through domain; zero is not used.
const DOMAIN_PASS_THROUGH: u64 = 1;

/// Command types (bits 31:28 of the second word) and the completion wait store flag.
const COMMAND_COMPLETION_WAIT: u32 = 0x01;
const COMMAND_INVALIDATE_ALL: u32 = 0x08;
const COMPLETION_STORE: u32 = 1;

/// Spins to wait for the unit before giving up.
const WAIT_SPINS: u32 = 5_000_000;

fn write64(base: u64, offset: u64, value: u64) {
    // SAFETY: as in `read64`.
    unsafe { ((phys_to_virt(base) + offset) as *mut u64).write_volatile(value) }
}

fn read64(base: u64, offset: u64) -> u64 {
    // SAFETY: the caller mapped the window that holds `base + offset` uncached, and the
    // registers are 64 bit aligned.
    unsafe { ((phys_to_virt(base) + offset) as *const u64).read_volatile() }
}

/// Look for an IOMMU and print what it reports. A machine without one boots as before.
pub fn init(rsdp_paddr: u64) -> Option<Found> {
    let unit = match acpi::iommu(rsdp_paddr) {
        Ok(Some(unit)) => unit,
        Ok(None) => {
            crate::kprintln!("[iommu] none described by the firmware");
            return None;
        }
        Err(error) => {
            crate::kprintln!("[iommu] the IVRS table could not be read: {:?}", error);
            return None;
        }
    };
    if !memory::map_mmio_uncached(unit.mmio_base) {
        crate::kprintln!(
            "[iommu] registers at 0x{:x} are outside the direct map",
            unit.mmio_base
        );
        return None;
    }
    let features = read64(unit.mmio_base, REG_EXTENDED_FEATURE);
    let control = read64(unit.mmio_base, REG_CONTROL);
    let table = read64(unit.mmio_base, REG_DEVICE_TABLE);
    let status = read64(unit.mmio_base, REG_STATUS);
    crate::kprintln!(
        "[iommu] AMD-Vi block=0x{:x} device={:02x}:{:02x}.{} registers=0x{:x} table_efr=0x{:x}",
        unit.block_type,
        unit.device_id >> 8,
        (unit.device_id >> 3) & 0x1f,
        unit.device_id & 7,
        unit.mmio_base,
        unit.efr
    );
    crate::kprintln!(
        "[iommu] features=0x{:x} control=0x{:x} device_table=0x{:x} status=0x{:x}",
        features,
        control,
        table,
        status
    );
    // Bit 0 of the control register is IommuEn: the unit translates nothing while it is clear.
    crate::kprintln!(
        "IOMMU found registers=0x{:x} enabled={}",
        unit.mmio_base,
        control & 1
    );
    let found = Found {
        mmio_base: unit.mmio_base,
        features,
        control,
    };
    match enable(&found) {
        Ok(()) => Some(found),
        Err(reason) => {
            crate::kprintln!("[iommu] translation not enabled: {}", reason);
            Some(found)
        }
    }
}

/// A zeroed block of `1 << order` pages, as a physical address.
fn alloc(order: u8) -> Result<u64, &'static str> {
    memory::with(|manager| manager.alloc_zeroed_block(order))
        .flatten()
        .ok_or("out of memory")
}

/// Append one command to the buffer and tell the unit.
fn submit(base: u64, buffer: u64, tail: &mut u64, words: [u32; 4]) {
    // SAFETY: `buffer` is the zeroed block this module allocated for the command buffer; `tail`
    // is a multiple of 16 below its 8 KiB length.
    unsafe {
        let slot = (phys_to_virt(buffer) + *tail) as *mut u32;
        for (index, word) in words.iter().enumerate() {
            slot.add(index).write_volatile(*word);
        }
    }
    *tail = (*tail + 16) % QUEUE_BYTES;
    write64(base, REG_COMMAND_TAIL, *tail);
}

/// Build the structures, point the unit at them and turn translation on with every device
/// mapped one to one.
fn enable(found: &Found) -> Result<(), &'static str> {
    let base = found.mmio_base;
    if found.control & CONTROL_IOMMU_EN != 0 {
        return Err("the firmware left the unit enabled");
    }
    let table = alloc(TABLE_ORDER)?;
    let commands = alloc(QUEUE_ORDER)?;
    let events = alloc(QUEUE_ORDER)?;
    let semaphore = alloc(0)?;

    // Every entry: pass-through in the first word, the domain in the second.
    // SAFETY: `table` is the zeroed 2 MiB block just allocated; the loop writes 65536 entries of
    // four 64 bit words inside it.
    unsafe {
        let entries = phys_to_virt(table) as *mut u64;
        for index in 0..TABLE_ENTRIES {
            entries.add(index * 4).write(DTE_PASS_THROUGH);
            entries.add(index * 4 + 1).write(DOMAIN_PASS_THROUGH);
        }
    }

    write64(
        base,
        REG_DEVICE_TABLE,
        (table & BASE_ADDRESS_MASK) | TABLE_SIZE_FIELD,
    );
    write64(base, REG_COMMAND_HEAD, 0);
    write64(base, REG_COMMAND_TAIL, 0);
    write64(
        base,
        REG_COMMAND_BASE,
        (commands & BASE_ADDRESS_MASK) | QUEUE_LENGTH_512,
    );
    write64(base, REG_EVENT_HEAD, 0);
    write64(base, REG_EVENT_TAIL, 0);
    write64(
        base,
        REG_EVENT_BASE,
        (events & BASE_ADDRESS_MASK) | QUEUE_LENGTH_512,
    );

    // Buffers first, translation second, as the Linux driver does.
    let control = read64(base, REG_CONTROL);
    write64(
        base,
        REG_CONTROL,
        control | CONTROL_COMMAND_BUFFER_EN | CONTROL_EVENT_LOG_EN,
    );
    write64(
        base,
        REG_CONTROL,
        control | CONTROL_COMMAND_BUFFER_EN | CONTROL_EVENT_LOG_EN | CONTROL_IOMMU_EN,
    );

    // Drop whatever the unit cached, then wait until it says it is done: the completion wait
    // writes a value to the semaphore word when every command before it has finished.
    let mut tail = 0u64;
    submit(
        base,
        commands,
        &mut tail,
        [0, COMMAND_INVALIDATE_ALL << 28, 0, 0],
    );
    let token = 0x5261_6262_6974_0001u64;
    submit(
        base,
        commands,
        &mut tail,
        [
            (semaphore as u32 & !7) | COMPLETION_STORE,
            ((semaphore >> 32) as u32) | (COMMAND_COMPLETION_WAIT << 28),
            token as u32,
            (token >> 32) as u32,
        ],
    );
    let mut spins = 0;
    // SAFETY: `semaphore` is the frame allocated above, read through the direct map.
    while unsafe { (phys_to_virt(semaphore) as *const u64).read_volatile() } != token {
        spins += 1;
        if spins > WAIT_SPINS {
            return Err("the unit did not finish the invalidation");
        }
        core::hint::spin_loop();
    }

    let status = read64(base, REG_STATUS);
    let head = read64(base, REG_EVENT_HEAD);
    let event_tail = read64(base, REG_EVENT_TAIL);
    crate::kprintln!(
        "[iommu] device table 0x{:x} ({} KiB), commands 0x{:x}, events 0x{:x}, status=0x{:x}",
        table,
        (TABLE_ENTRIES * 32) / 1024,
        commands,
        events,
        status
    );
    if head != event_tail {
        return Err("the unit logged an event while it was being enabled");
    }
    crate::kprintln!(
        "IOMMU translation on devices={} pass-through",
        TABLE_ENTRIES
    );
    Ok(())
}
