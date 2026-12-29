// SPDX-License-Identifier: GPL-2.0-only
//! Serial console access and kernel print macros.
//!
//! What is printed also goes to the screen, once [`show_on`] has been given the
//! framebuffer of the firmware (issue 26). What was printed before that is on
//! the serial line only.

use core::fmt::{self, Write};

use core::cell::UnsafeCell;

use rabbit_bootinfo::screen::Screen;
use rabbit_drivers::text::{Cell, TextScreen};
use rabbit_drivers::uart::{Uart16550, COM1};
use rabbit_mm::phys_to_virt;

use crate::sync::IrqSpinLock;

/// Serialises whole lines between threads.
///
/// The lock keeps interrupts disabled while it is held, so the timer cannot
/// switch threads in the middle of a formatted line and the serial log stays
/// readable.
static CONSOLE_LOCK: IrqSpinLock = IrqSpinLock::new("console");

struct Shown(UnsafeCell<Option<TextScreen>>);

// SAFETY: only reached with `CONSOLE_LOCK` held.
unsafe impl Sync for Shown {}

static SCREEN: Shown = Shown(UnsafeCell::new(None));

/// Write the console on `screen` too, and answer the columns and lines it has.
///
/// # Safety
///
/// `screen` must describe a framebuffer that the direct map reaches, that is not
/// memory the allocator owns, and that nothing else writes.
pub unsafe fn show_on(screen: Screen) -> Option<(usize, usize)> {
    // What each cell shows, so that the text can move without reading video memory.
    let (columns, rows) = TextScreen::fits(screen.width as usize, screen.height as usize);
    let mut cells = alloc::vec::Vec::new();
    cells.try_reserve_exact(columns * rows).ok()?;
    cells.resize(columns * rows, Cell::BLANK);
    // SAFETY: the caller answers for the range.
    let text = unsafe {
        TextScreen::new(
            phys_to_virt(screen.base) as *mut u32,
            screen.width as usize,
            screen.height as usize,
            screen.stride as usize,
            screen.red_first,
            cells.leak(),
        )
    }?;
    let size = text.size();
    let _guard = CONSOLE_LOCK.lock();
    // SAFETY: `CONSOLE_LOCK` is held.
    unsafe { *SCREEN.0.get() = Some(text) };
    Some(size)
}

/// The columns and lines of the screen, if there is one.
pub fn screen_size() -> Option<(usize, usize)> {
    let _guard = CONSOLE_LOCK.lock();
    screen().map(|screen| screen.size())
}

/// The screen, if there is one. The caller holds `CONSOLE_LOCK`.
fn screen() -> Option<&'static mut TextScreen> {
    // SAFETY: only reached with `CONSOLE_LOCK` held, by one caller at a time.
    unsafe { (*SCREEN.0.get()).as_mut() }
}

struct Both(Uart16550);

impl Write for Both {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if let Some(screen) = screen() {
            screen.write(text.as_bytes());
        }
        Write::write_str(&mut self.0, text)
    }
}

/// The bytes a program wrote to its console.
pub fn write_bytes(bytes: &[u8]) {
    console().write_bytes(bytes);
    let _guard = CONSOLE_LOCK.lock();
    if let Some(screen) = screen() {
        screen.write(bytes);
    }
}

/// Create a handle to the primary serial console.
pub const fn console() -> Uart16550 {
    Uart16550::new(COM1)
}

/// Format and write `args` to the serial console.
pub fn print_args(args: fmt::Arguments<'_>) {
    let _guard = CONSOLE_LOCK.lock();
    let _ = Both(console()).write_fmt(args);
}

/// Print to the serial console without a trailing newline.
#[macro_export]
macro_rules! kprint {
    ($($arg:tt)*) => {
        $crate::console::print_args(core::format_args!($($arg)*))
    };
}

/// Print to the serial console followed by CRLF.
#[macro_export]
macro_rules! kprintln {
    () => {
        $crate::kprint!("\r\n")
    };
    ($($arg:tt)*) => {
        $crate::kprint!("{}\r\n", core::format_args!($($arg)*))
    };
}
