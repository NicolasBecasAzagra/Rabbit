// SPDX-License-Identifier: GPL-2.0-only
//! Turn the machine off and start it again, through what ACPI says of it.

use core::sync::atomic::{AtomicU64, Ordering};

use rabbit_arch::port;

use crate::{acpi, kprintln};

/// Where the ACPI tables start, as the boot was told.
static RSDP: AtomicU64 = AtomicU64::new(0);

/// The bit of a control register that says the kernel has the power registers.
const ACPI_ENABLED: u16 = 1 << 0;
/// Enter the state the sleep type names.
const SLEEP_ENABLE: u16 = 1 << 13;
const SLEEP_TYPE: u16 = 10;

pub fn init(rsdp_paddr: u64) {
    RSDP.store(rsdp_paddr, Ordering::Release);
}

fn tables() -> Option<acpi::Power> {
    acpi::power(RSDP.load(Ordering::Acquire)).ok().flatten()
}

/// Give the machine a while to do what it was asked, answering the other
/// processors meanwhile: interrupts are off.
fn settle() {
    // Without the counter the clock counts ticks, which stand still while
    // interrupts are off.
    if crate::clock::tsc_hz() == 0 {
        for _ in 0..50_000_000 {
            crate::tlb::service_pending();
            core::hint::spin_loop();
        }
        return;
    }
    let end = crate::clock::uptime_nanoseconds() + 500_000_000;
    while crate::clock::uptime_nanoseconds() < end {
        crate::tlb::service_pending();
        core::hint::spin_loop();
    }
}

fn stop(message: &str) -> ! {
    kprintln!("Rabbit: {message}");
    loop {
        // SAFETY: nothing else is to happen on this processor.
        unsafe { core::arch::asm!("cli", "hlt", options(nomem, nostack)) };
    }
}

/// Stop whatever may still write to memory on its own before the machine is given
/// back to the firmware: the drivers first, then bus mastering, and the IOMMU
/// last, when nothing is left for it to hold back.
fn quiesce() {
    crate::usb::stop();
    crate::nvme::stop();
    crate::user::stop_devices();
    crate::pci::stop_claimed();
    crate::iommu::disable();
}

/// The state off of ACPI, S5.
pub fn off() -> ! {
    kprintln!("Rabbit: power off");
    quiesce();
    if let Some(power) = tables() {
        if let Some((command, value)) = power.enable {
            if port::inw(power.control[0]) & ACPI_ENABLED == 0 {
                port::outb(command, value);
                settle();
            }
        }
        for (control, kind) in power.control.into_iter().zip(power.off) {
            if control != 0 {
                port::outw(control, kind << SLEEP_TYPE | SLEEP_ENABLE);
            }
        }
        settle();
    }
    stop("it stayed on; it is safe to turn it off by hand")
}

/// The reset register of ACPI, then the line of the keyboard controller.
pub fn restart() -> ! {
    kprintln!("Rabbit: restart");
    quiesce();
    if let Some((register, value)) = tables().and_then(|power| power.reset) {
        port::outb(register, value);
        settle();
    }
    port::outb(0x64, 0xfe);
    settle();
    stop("it did not restart; it is safe to turn it off by hand")
}
