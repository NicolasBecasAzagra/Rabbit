// SPDX-License-Identifier: GPL-2.0-only
//! No page of the kernel is both writable and executable.
//!
//! The trampoline maps the image and the direct map of all memory writable and
//! executable, because it cannot tell code from data. [`protect`] does: the
//! code of the kernel is made read only, and everything else in the kernel half
//! stops being executable. `CR0.WP` is set, so ring 0 obeys the read only bit.
//!
//! The direct map still reaches the frames of the code, writable: what this
//! stops is running data and writing to code through the addresses the code
//! runs at, not a kernel that already writes where it likes.

use core::sync::atomic::{AtomicU64, Ordering};

use rabbit_arch::cpu;
use rabbit_mm::paging::{ADDRESS_MASK, ENTRIES, LARGE_PAGE, NO_EXECUTE, PRESENT, WRITABLE};
use rabbit_mm::phys_to_virt;

extern "C" {
    static __kernel_start__: u8;
    static __text_end__: u8;
    static __data_start__: u8;
}

/// [`NO_EXECUTE`] once the processor honours it, zero until then.
static DATA: AtomicU64 = AtomicU64::new(0);

/// The bit a kernel mapping of data carries.
pub fn data_bits() -> u64 {
    DATA.load(Ordering::Acquire)
}

/// Call `visit` with the address and the entry of every leaf of the kernel half.
///
/// # Safety
///
/// No other code changes the kernel tables meanwhile.
unsafe fn leaves(visit: &mut impl FnMut(u64, *mut u64)) {
    // Level 4 is the top table, level 1 the last one.
    unsafe fn walk(table: u64, level: u32, base: u64, visit: &mut impl FnMut(u64, *mut u64)) {
        let first = if level == 4 { ENTRIES / 2 } else { 0 };
        for index in first..ENTRIES {
            // SAFETY: `table` is a page table page, reached through the direct
            // map, and `index` is below its length.
            let pointer = unsafe { (phys_to_virt(table) as *mut u64).add(index) };
            // SAFETY: as above.
            let entry = unsafe { pointer.read_volatile() };
            if entry & PRESENT == 0 {
                continue;
            }
            let mut address = base | (index as u64) << (12 + 9 * (level - 1));
            if level == 4 {
                address |= 0xffff_0000_0000_0000;
            }
            if level == 1 || entry & LARGE_PAGE != 0 {
                visit(address, pointer);
            } else {
                // SAFETY: a present entry that is no leaf points at a table.
                unsafe { walk(entry & ADDRESS_MASK, level - 1, address, visit) };
            }
        }
    }
    // SAFETY: CR3 names the top table of the kernel.
    unsafe { walk(cpu::read_cr3() & ADDRESS_MASK, 4, 0, visit) };
}

/// Make the code of the kernel read only and, with `no_execute`, the rest of
/// the kernel half not executable.
///
/// Called once on the boot processor, before the others start: they load these
/// tables with `EFER.NXE` already set by their trampoline.
pub fn protect(no_execute: bool) {
    if no_execute {
        DATA.store(NO_EXECUTE, Ordering::Release);
    }
    let (start, text_end, data) = (
        core::ptr::addr_of!(__kernel_start__) as u64,
        core::ptr::addr_of!(__text_end__) as u64,
        core::ptr::addr_of!(__data_start__) as u64,
    );
    // SAFETY: one processor runs, so nothing else changes the tables. The code
    // that runs stays executable, and nothing writes to it or to the read only
    // data.
    unsafe {
        leaves(&mut |address, pointer| {
            let mut entry = pointer.read_volatile();
            if address >= start && address < data {
                entry &= !WRITABLE;
            }
            if address < start || address >= text_end {
                entry |= data_bits();
            }
            pointer.write_volatile(entry);
        });
        cpu::flush_tlb();
    }
}

/// Leaves of the kernel half that are writable and executable, and leaves that
/// can be executed at all.
pub fn count() -> (u64, u64) {
    let (mut both, mut executable) = (0, 0);
    // SAFETY: the entries are only read.
    unsafe {
        leaves(&mut |_, pointer| {
            let entry = pointer.read_volatile();
            if entry & NO_EXECUTE == 0 {
                executable += 1;
                both += u64::from(entry & WRITABLE != 0);
            }
        });
    }
    (both, executable)
}
