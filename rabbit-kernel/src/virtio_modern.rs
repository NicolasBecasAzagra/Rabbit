// SPDX-License-Identifier: GPL-2.0-only
//! The modern transport of a virtio PCI device: the registers in a memory
//! region, found through the vendor capabilities of the configuration space.
//!
//! The legacy transport cannot say `VIRTIO_F_ACCESS_PLATFORM`, so a device
//! behind an IOMMU keeps using physical addresses with it, and QEMU does not
//! translate its DMA at all. This one negotiates the feature, and the IOMMU
//! then limits the device like any other.
//!
//! The layout is the one of the Virtual I/O Device specification, version 1.2,
//! sections 4.1.4 (the capabilities) and 4.1.4.3 (the common configuration).

use rabbit_mm::phys_to_virt;

use crate::memory;
use crate::pci::{read_register, Function};

/// Capability identifier of a vendor specific capability.
const CAPABILITY_VENDOR: u32 = 0x09;
/// `cfg_type` of the common configuration, of the notification area and of the
/// configuration of the device.
const CFG_COMMON: u8 = 1;
const CFG_NOTIFY: u8 = 2;
const CFG_DEVICE: u8 = 4;

/// Offsets in the common configuration.
const DEVICE_FEATURE_SELECT: u64 = 0x00;
const DEVICE_FEATURE: u64 = 0x04;
const DRIVER_FEATURE_SELECT: u64 = 0x08;
const DRIVER_FEATURE: u64 = 0x0c;
const DEVICE_STATUS: u64 = 0x14;
const QUEUE_SELECT: u64 = 0x16;
const QUEUE_SIZE: u64 = 0x18;
const QUEUE_ENABLE: u64 = 0x1c;
const QUEUE_NOTIFY_OFF: u64 = 0x1e;
const QUEUE_DESC: u64 = 0x20;
const QUEUE_DRIVER: u64 = 0x28;
const QUEUE_DEVICE: u64 = 0x30;

/// `VIRTIO_F_VERSION_1` and `VIRTIO_F_ACCESS_PLATFORM`, bits 32 and 33.
pub const FEATURE_VERSION_1: u64 = 1 << 32;
pub const FEATURE_ACCESS_PLATFORM: u64 = 1 << 33;

/// Where the parts of the device are, as physical addresses.
#[derive(Clone, Copy, Debug)]
pub struct Modern {
    common: u64,
    notify: u64,
    notify_multiplier: u32,
    device: u64,
}

fn config(at: Function, offset: u8) -> Option<u32> {
    read_register(at.bus, at.device, at.function, offset).ok()
}

/// The physical address the memory region of base address register `bar` was
/// given by the firmware.
fn region(at: Function, bar: u8) -> Option<u64> {
    if bar > 5 {
        return None;
    }
    let low = config(at, 0x10 + 4 * bar)?;
    if low & 1 != 0 {
        return None;
    }
    let high = if low & 0b110 == 0b100 && bar < 5 {
        // All ones is a legal half of an address, so this read is the raw one.
        crate::pci::read_register_raw(at.bus, at.device, at.function, 0x14 + 4 * bar)
    } else {
        0
    };
    let base = u64::from(high) << 32 | u64::from(low & !0xf);
    (base != 0).then_some(base)
}

/// Map `length` bytes of registers at `physical`, uncached.
fn map(physical: u64, length: u64) -> Option<u64> {
    let last = physical.checked_add(length.max(1) - 1)?;
    (memory::map_mmio_uncached(physical) && memory::map_mmio_uncached(last)).then_some(physical)
}

/// The modern transport of the function at `at`, or `None` when it has none or
/// the firmware gave its regions no address.
pub fn find(at: Function) -> Option<Modern> {
    // Bit 4 of the status register: there is a capability list.
    if config(at, 0x04)? & (1 << 20) == 0 {
        return None;
    }
    let mut pointer = (config(at, 0x34)? & 0xfc) as u8;
    let (mut common, mut notify, mut device) = (None, None, None);
    // A list cannot be longer than the space has room for.
    for _ in 0..48 {
        if pointer < 0x40 {
            break;
        }
        let header = config(at, pointer)?;
        let kind = (header >> 24) as u8;
        if header & 0xff == CAPABILITY_VENDOR
            && matches!(kind, CFG_COMMON | CFG_NOTIFY | CFG_DEVICE)
        {
            let bar = config(at, pointer.checked_add(4)?)? as u8;
            let offset = u64::from(config(at, pointer.checked_add(8)?)?);
            let length = u64::from(config(at, pointer.checked_add(12)?)?);
            // The first capability of a type is the one to use.
            let place = || map(region(at, bar)?.checked_add(offset)?, length);
            match kind {
                CFG_COMMON if common.is_none() => common = place(),
                CFG_NOTIFY if notify.is_none() => {
                    let multiplier = config(at, pointer.checked_add(16)?)?;
                    notify = place().map(|address| (address, multiplier));
                }
                CFG_DEVICE if device.is_none() => device = place(),
                _ => {}
            }
        }
        pointer = ((header >> 8) & 0xfc) as u8;
    }
    let (notify, notify_multiplier) = notify?;
    Some(Modern {
        common: common?,
        notify,
        notify_multiplier,
        device: device?,
    })
}

/// Read a register of type `T` at `physical`.
fn read<T: Copy>(physical: u64) -> T {
    // SAFETY: the address is inside a region `find` mapped, aligned for `T`.
    unsafe { (phys_to_virt(physical) as *const T).read_volatile() }
}

fn write<T: Copy>(physical: u64, value: T) {
    // SAFETY: as in `read`.
    unsafe { (phys_to_virt(physical) as *mut T).write_volatile(value) };
}

impl Modern {
    pub fn status(&self) -> u8 {
        read(self.common + DEVICE_STATUS)
    }

    pub fn set_status(&self, status: u8) {
        write(self.common + DEVICE_STATUS, status);
    }

    /// The 64 feature bits the device offers.
    pub fn features(&self) -> u64 {
        let half = |index: u32| {
            write(self.common + DEVICE_FEATURE_SELECT, index);
            u64::from(read::<u32>(self.common + DEVICE_FEATURE))
        };
        half(0) | half(1) << 32
    }

    pub fn accept(&self, features: u64) {
        for (index, half) in [features as u32, (features >> 32) as u32]
            .into_iter()
            .enumerate()
        {
            write(self.common + DRIVER_FEATURE_SELECT, index as u32);
            write(self.common + DRIVER_FEATURE, half);
        }
    }

    /// Byte `index` of the configuration of the device.
    pub fn config_byte(&self, index: u64) -> u8 {
        read(self.device + index)
    }

    /// The size of queue `index`, zero when there is none.
    pub fn queue_size(&self, index: u16) -> u16 {
        write(self.common + QUEUE_SELECT, index);
        read(self.common + QUEUE_SIZE)
    }

    /// Give queue `index` its three parts, turn it on, and say where to notify it.
    pub fn enable_queue(&self, index: u16, descriptors: u64, available: u64, used: u64) -> u64 {
        write(self.common + QUEUE_SELECT, index);
        let off: u16 = read(self.common + QUEUE_NOTIFY_OFF);
        for (register, address) in [
            (QUEUE_DESC, descriptors),
            (QUEUE_DRIVER, available),
            (QUEUE_DEVICE, used),
        ] {
            write(self.common + register, address as u32);
            write(self.common + register + 4, (address >> 32) as u32);
        }
        write(self.common + QUEUE_ENABLE, 1u16);
        self.notify + u64::from(off) * u64::from(self.notify_multiplier)
    }

    /// Tell the device that queue `index`, whose notification word is `address`,
    /// has work.
    pub fn notify(address: u64, index: u16) {
        write(address, index);
    }
}
