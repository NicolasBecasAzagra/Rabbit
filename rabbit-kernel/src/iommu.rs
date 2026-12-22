// SPDX-License-Identifier: GPL-2.0-only
//! AMD IOMMU (AMD-Vi): discovery.
//!
//! A device that does DMA reads and writes memory without the processor. An accelerator
//! has to, so the kernel needs a way to say which memory a device may reach; the IOMMU is
//! the hardware for that. This module finds the unit the firmware describes in the IVRS
//! table and reads its registers. It changes nothing yet: translation is the next step.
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
/// Control register.
const REG_CONTROL: u64 = 0x18;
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
    Some(Found {
        mmio_base: unit.mmio_base,
        features,
        control,
    })
}
