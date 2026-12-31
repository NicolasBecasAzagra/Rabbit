// SPDX-License-Identifier: GPL-2.0-only
//! 16550A-compatible UART driver.

use core::fmt;
use core::sync::atomic::{AtomicBool, Ordering};

use rabbit_arch::port;

/// I/O base address of the first serial port (COM1).
pub const COM1: u16 = 0x3F8;

/// Divisor latch value for 115200 baud (base clock / (16 * baud)).
const DIVISOR_115200: u16 = 1;

/// Line status register: transmit holding register is empty.
const LSR_THRE: u8 = 1 << 5;
/// Line status register: a received byte is waiting.
const LSR_DR: u8 = 1 << 0;
/// Line status register: transmitter is completely empty.
const LSR_TEMT: u8 = 1 << 6;

/// Register offsets from the UART base address.
const REG_DATA: u16 = 0;
const REG_IER: u16 = 1;
const REG_FCR: u16 = 2;
const REG_LCR: u16 = 3;
const REG_MCR: u16 = 4;
const REG_LSR: u16 = 5;

/// Line control register: divisor latch access bit.
const LCR_DLAB: u8 = 1 << 7;
/// Line control register: 8 bits, no parity, one stop bit.
const LCR_8N1: u8 = 0x03;
/// FIFO control register: enable and clear FIFOs, 14-byte trigger level.
const FCR_ENABLE_CLEAR_14: u8 = 0xC7;
/// Modem control register: data terminal ready and request to send.
const MCR_DTR_RTS: u8 = 0x03;

/// Polls of the line status register before a wait gives up: about a second on
/// real hardware, far more than the 1.4 ms a full FIFO takes to drain.
const TX_SPINS: u32 = 1_000_000;

/// Set when the transmitter did not answer in time. Until it does again, a byte
/// gets one poll and is dropped, so a stuck UART cannot stall the boot.
static STUCK: AtomicBool = AtomicBool::new(false);

/// A 16550A-compatible UART.
#[derive(Clone, Copy, Debug)]
pub struct Uart16550 {
    base: u16,
}

impl Uart16550 {
    /// Create a driver for the UART mapped at `base`.
    pub const fn new(base: u16) -> Self {
        Self { base }
    }

    /// Base I/O port of this UART.
    pub const fn base(&self) -> u16 {
        self.base
    }

    /// Configure the UART: 115200 baud, 8N1, FIFOs on, interrupts disabled.
    pub fn init(&self) {
        port::outb(self.base + REG_IER, 0x00);
        port::outb(self.base + REG_LCR, LCR_DLAB);
        port::outb(self.base + REG_DATA, DIVISOR_115200 as u8);
        port::outb(self.base + REG_IER, (DIVISOR_115200 >> 8) as u8);
        port::outb(self.base + REG_LCR, LCR_8N1);
        port::outb(self.base + REG_FCR, FCR_ENABLE_CLEAR_14);
        port::outb(self.base + REG_MCR, MCR_DTR_RTS);
    }

    /// Poll until `bit` of the line status register is set, `spins` times at
    /// most. Answers whether it was.
    fn wait_for(&self, bit: u8, spins: u32) -> bool {
        for _ in 0..spins {
            if port::inb(self.base + REG_LSR) & bit != 0 {
                return true;
            }
            core::hint::spin_loop();
        }
        false
    }

    /// Wait until the transmitter has drained. The wait is bounded.
    pub fn flush(&self) {
        let spins = if STUCK.load(Ordering::Relaxed) {
            1
        } else {
            TX_SPINS
        };
        self.wait_for(LSR_TEMT, spins);
    }

    /// The next byte that was received, if one waits. A machine with no port
    /// there reads all ones, which would say for ever that one does.
    pub fn read_byte(&self) -> Option<u8> {
        let status = port::inb(self.base + REG_LSR);
        (status != 0xff && status & LSR_DR != 0).then(|| port::inb(self.base + REG_DATA))
    }

    /// Send one byte, waiting while the FIFO is full. The byte is dropped if
    /// the transmitter does not take it in time.
    pub fn write_byte(&mut self, byte: u8) {
        let spins = if STUCK.load(Ordering::Relaxed) {
            1
        } else {
            TX_SPINS
        };
        let ready = self.wait_for(LSR_THRE, spins);
        STUCK.store(!ready, Ordering::Relaxed);
        if ready {
            port::outb(self.base + REG_DATA, byte);
        }
    }

    /// Send a string as-is; no newline translation is performed.
    pub fn write_str(&mut self, text: &str) {
        for byte in text.bytes() {
            self.write_byte(byte);
        }
    }

    /// Send a raw byte slice.
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.write_byte(*byte);
        }
    }
}

impl fmt::Write for Uart16550 {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        Self::write_str(self, text);
        Ok(())
    }
}
