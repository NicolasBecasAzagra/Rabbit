// SPDX-License-Identifier: GPL-2.0-only
//! Input output APIC (milestone E3b).
//!
//! The input output APIC carries the device interrupts that do not go to a
//! local APIC directly. The kernel uses none of its lines: devices signal with
//! messages and the local APIC timer counts the time. It only masks them all,
//! the PIT line of the firmware among them.
//!
//! The register window is memory mapped; the direct map covers it, so the
//! controller is reached without a page table change.

use core::sync::atomic::{AtomicU64, Ordering};

use rabbit_mm::{phys_to_virt, DIRECT_MAP_SPAN};

/// Offset of the register selector inside the window.
const IOREGSEL: u64 = 0x00;
/// Offset of the register window.
const IOWIN: u64 = 0x10;
/// First redirection entry.
const REDIRECTION_BASE: u32 = 0x10;
/// Mask bit of a redirection entry.
const REDIRECTION_MASK: u32 = 1 << 16;
/// Number of redirection entries the controller may implement.
const MAX_ENTRIES: u32 = 24;
/// Version register, whose high half holds one less than the entry count.
const REG_VERSION: u32 = 0x01;

/// Physical base of the input output APIC window.
static BASE: AtomicU64 = AtomicU64::new(0);

/// Read one 32-bit register of the controller.
fn read(register: u32) -> u32 {
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: `base` is a register window below the direct map span and the
    // selector value selects a 32-bit register.
    unsafe {
        let select = phys_to_virt(base + IOREGSEL) as *mut u32;
        let window = phys_to_virt(base + IOWIN) as *const u32;
        core::ptr::write_volatile(select, register);
        core::ptr::read_volatile(window)
    }
}

/// Write one 32-bit register of the controller.
fn write(register: u32, value: u32) {
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: same window and register selection as [`read`].
    unsafe {
        let select = phys_to_virt(base + IOREGSEL) as *mut u32;
        let window = phys_to_virt(base + IOWIN) as *mut u32;
        core::ptr::write_volatile(select, register);
        core::ptr::write_volatile(window, value);
    }
}

/// Write one redirection entry.
fn write_entry(index: u32, low: u32, high: u32) {
    let register = REDIRECTION_BASE + index * 2;
    write(register, low);
    write(register + 1, high);
}

/// Mask every redirection entry.
///
/// The reset state is not defined for every controller, so the boot path masks
/// the whole table.
pub fn init(address: u64) -> bool {
    if address == 0 || address + 0x20 > DIRECT_MAP_SPAN {
        return false;
    }
    BASE.store(address, Ordering::Release);

    let version = read(REG_VERSION);
    let entries = ((version >> 16) & 0xff).min(MAX_ENTRIES);
    for entry in 0..entries {
        write_entry(entry, REDIRECTION_MASK, 0);
    }
    true
}
