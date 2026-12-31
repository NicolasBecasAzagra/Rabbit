// SPDX-License-Identifier: GPL-2.0-only
//! Enumeration of the PCI configuration space.
//!
//! Nothing hands the kernel a list of the devices of the machine: it walks bus
//! zero and the buses behind its bridges itself, reads the vendor id of
//! every function through the pair of ports of the host bridge, and reports
//! what answers. The configuration space needs no interrupt, so the bus is
//! enumerated before the interrupt controller is programmed.

use rabbit_arch::pci::{self, CONFIG_ADDRESS, CONFIG_DATA};
use rabbit_arch::port::{inl, outl};

/// Slots of one bus.
const SLOTS: u8 = 32;

/// Functions of one slot.
const FUNCTIONS: u8 = 8;

/// Configuration register that holds the vendor and device id.
const VENDOR_REGISTER: u8 = 0x00;

/// Configuration register whose third byte says what the header describes, and
/// the value of a PCI to PCI bridge.
const HEADER_REGISTER: u8 = 0x0c;
const HEADER_BRIDGE: u32 = 1;

/// Configuration register of a bridge with its bus numbers.
const BUS_REGISTER: u8 = 0x18;

/// Configuration register that holds the revision and the class code.
const CLASS_REGISTER: u8 = 0x08;

/// Why a register of the configuration space could not be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// No function answers at this address: the register reads all ones.
    NoDevice,
}

/// Read one 32-bit register of the configuration space of a function.
///
/// A read only fails when the function is absent, which is the normal answer
/// for most of the space; the caller decides whether that is a problem.
pub fn read_register(bus: u8, device: u8, function: u8, offset: u8) -> Result<u32, Error> {
    outl(
        CONFIG_ADDRESS,
        pci::config_address(bus, device, function, offset),
    );
    let value = inl(CONFIG_DATA);
    if value == u32::MAX {
        Err(Error::NoDevice)
    } else {
        Ok(value)
    }
}

/// Read one 32-bit register without taking all ones for an absent function.
///
/// The size of a base address register is read back after writing all ones to it, and the upper
/// half of a 64-bit one legitimately answers all ones when the region is smaller than 4 GiB. The
/// caller has already proved the function is there.
pub fn read_register_raw(bus: u8, device: u8, function: u8, offset: u8) -> u32 {
    outl(
        CONFIG_ADDRESS,
        pci::config_address(bus, device, function, offset),
    );
    inl(CONFIG_DATA)
}

/// Write one 32-bit register of the configuration space of a function.
///
/// The caller has already proved the function answers: the enumeration reads
/// the vendor id first. A write aimed at an absent function is ignored by the
/// host bridge and has no effect.
pub fn write_register(bus: u8, device: u8, function: u8, offset: u8, value: u32) {
    outl(
        CONFIG_ADDRESS,
        pci::config_address(bus, device, function, offset),
    );
    outl(CONFIG_DATA, value);
}

/// The functions a driver of the kernel owns, as PCI identifiers plus one (zero is a free slot).
static CLAIMED: [core::sync::atomic::AtomicU32; 16] =
    [const { core::sync::atomic::AtomicU32::new(0) }; 16];

/// A driver of the kernel takes the function `id` for itself: no program may open it.
pub fn claim(id: u16) {
    use core::sync::atomic::Ordering;
    let value = u32::from(id) + 1;
    for slot in &CLAIMED {
        let taken = slot.compare_exchange(0, value, Ordering::SeqCst, Ordering::SeqCst);
        if taken.is_ok() || taken == Err(value) {
            return;
        }
    }
    panic!("more drivers than the table of claimed functions holds");
}

/// Whether a driver of the kernel owns the function `id`.
pub fn claimed(id: u16) -> bool {
    let value = u32::from(id) + 1;
    CLAIMED
        .iter()
        .any(|slot| slot.load(core::sync::atomic::Ordering::SeqCst) == value)
}

/// Take bus mastering from every function a driver of the kernel owns, so that
/// none of them reaches memory any more.
pub fn stop_claimed() {
    const COMMAND_REGISTER: u8 = 0x04;
    const BUS_MASTER: u32 = 1 << 2;
    for slot in &CLAIMED {
        let Some(id) = slot
            .load(core::sync::atomic::Ordering::SeqCst)
            .checked_sub(1)
        else {
            continue;
        };
        let (bus, device, function) = ((id >> 8) as u8, (id >> 3) as u8 & 0x1f, id as u8 & 7);
        if let Ok(command) = read_register(bus, device, function, COMMAND_REGISTER) {
            // The upper half is the status, which a written one would clear.
            write_register(
                bus,
                device,
                function,
                COMMAND_REGISTER,
                command & 0xffff & !BUS_MASTER,
            );
        }
    }
}

/// A function of a device: where it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Function {
    pub bus: u8,
    pub device: u8,
    pub function: u8,
}

/// Call `visit` with every function that answers and its vendor and device
/// register, on bus zero and behind every bridge, until it returns `true`: that
/// function is returned.
///
/// The firmware numbered the buses before the kernel started (SeaBIOS and OVMF
/// both do), and each bridge says which bus is behind it.
pub fn find(mut visit: impl FnMut(Function, u32) -> bool) -> Option<Function> {
    walk(0, &mut visit)
}

fn walk(bus: u8, visit: &mut dyn FnMut(Function, u32) -> bool) -> Option<Function> {
    for device in 0..SLOTS {
        for function in 0..FUNCTIONS {
            let register = match read_register(bus, device, function, VENDOR_REGISTER) {
                Ok(value) if pci::vendor_id(value) != pci::NO_VENDOR => value,
                // Function zero of an empty slot means the whole device is
                // absent, so the remaining functions are not worth a port
                // access each.
                _ if function == 0 => break,
                _ => continue,
            };
            let at = Function {
                bus,
                device,
                function,
            };
            if visit(at, register) {
                return Some(at);
            }
            if let Some(behind) = bus_behind(at) {
                if let Some(found) = walk(behind, visit) {
                    return Some(found);
                }
            }
        }
    }
    None
}

/// The bus behind a function that is a PCI to PCI bridge. A bus number only
/// grows with the depth, which bounds the walk whatever a bridge answers.
fn bus_behind(at: Function) -> Option<u8> {
    let header = read_register(at.bus, at.device, at.function, HEADER_REGISTER).ok()?;
    if (header >> 16) & 0x7f != HEADER_BRIDGE {
        return None;
    }
    let buses = read_register(at.bus, at.device, at.function, BUS_REGISTER).ok()?;
    let secondary = (buses >> 8) as u8;
    (secondary > at.bus).then_some(secondary)
}

/// Print one line per function that answers.
///
/// The line is fixed so the boot gate can match it:
/// `[pci] <bus>:<slot>.<function> <vendor>:<device> class <class>`, with the
/// vendor, the device and the class code as hexadecimal digits.
pub fn enumerate() {
    let _ = find(|at, register| {
        // A function that answered the vendor read has a class code; if the
        // second read fails anyway, report the class the kernel cannot know
        // instead of dropping the device from the log.
        let class = match read_register(at.bus, at.device, at.function, CLASS_REGISTER) {
            Ok(value) => pci::class_code(value),
            Err(_) => u32::MAX,
        };
        crate::kprintln!(
            "[pci] {:02x}:{:02x}.{} {:04x}:{:04x} class {:06x}",
            at.bus,
            at.device,
            at.function,
            pci::vendor_id(register),
            pci::device_id(register),
            class
        );
        false
    });
}
