// SPDX-License-Identifier: GPL-2.0-only
//! Serial console access and kernel print macros.
//!
//! What is printed also goes to the screen, once [`show_on`] has been given the
//! framebuffer of the firmware (issue 26). What was printed before that is on
//! the serial line only.

use core::fmt::{self, Write};

use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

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

/// Cells of the largest screen that uses all its lines: 3840 by 2160 pixels.
const MAX_CELLS: usize = 320 * 108;

/// What each cell shows, so that the text can move without reading video memory.
/// Static, so the screen works before there is a heap.
struct Cells(UnsafeCell<MaybeUninit<[Cell; MAX_CELLS]>>);

// SAFETY: only reached with `CONSOLE_LOCK` held, once, by `show_on`.
unsafe impl Sync for Cells {}

static CELLS: Cells = Cells(UnsafeCell::new(MaybeUninit::uninit()));

/// Write the console on `screen` too, and answer the columns and lines it has.
///
/// # Safety
///
/// `screen` must describe a framebuffer that the direct map reaches, that is not
/// memory the allocator owns, and that nothing else writes.
pub unsafe fn show_on(screen: Screen) -> Option<(usize, usize)> {
    let _guard = CONSOLE_LOCK.lock();
    // A second call would borrow the cells twice.
    if self::screen().is_some() {
        return None;
    }
    let first = CELLS.0.get().cast::<Cell>();
    for index in 0..MAX_CELLS {
        // SAFETY: inside the array, and nothing else refers to it yet.
        unsafe { first.add(index).write(Cell::BLANK) };
    }
    // SAFETY: just initialised, and this is the only borrow ever made.
    let cells = unsafe { core::slice::from_raw_parts_mut(first, MAX_CELLS) };
    // SAFETY: the caller answers for the range.
    let text = unsafe {
        TextScreen::new(
            phys_to_virt(screen.base) as *mut u32,
            screen.width as usize,
            screen.height as usize,
            screen.stride as usize,
            screen.red_first,
            cells,
        )
    }?;
    let size = text.size();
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

/// Set by the first fatal error. From then on only its report is drawn, so that
/// the other processors cannot scroll it away.
static FATAL: AtomicBool = AtomicBool::new(false);
/// Reports of a fatal error in progress: one that fails while it is written
/// must not repeat for ever.
static FATAL_REPORTS: AtomicUsize = AtomicUsize::new(0);
/// Attempts to take the console lock for a fatal report: long enough for a
/// line that is being drawn to finish.
const FATAL_LOCK_SPINS: u32 = 10_000_000;

struct OnScreen(&'static mut TextScreen);

impl Write for OnScreen {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.0.write(text.as_bytes());
        Ok(())
    }
}

/// Report a fatal error on the serial line and on the screen. It never blocks:
/// if the console lock does not come free, because this processor or a silent
/// one holds it, the screen is written without it.
#[cold]
pub fn fatal(args: fmt::Arguments<'_>) {
    if FATAL_REPORTS.fetch_add(1, Ordering::Relaxed) >= 4 {
        return;
    }
    let first = !FATAL.swap(true, Ordering::SeqCst);
    // The serial line first: should drawing fault, the report is already out.
    let mut uart = console();
    let _ = uart.write_fmt(args);
    uart.flush();
    if first {
        let _guard = CONSOLE_LOCK.try_lock(FATAL_LOCK_SPINS);
        // Without the guard two writers can meet here: these are the last words
        // of a kernel that stops, and a garbled cell costs less than silence.
        if let Some(screen) = screen() {
            // A program may have left a sequence half sent, or colours that
            // hide the text. What is past the cursor goes, so that nothing is
            // left beside the report.
            screen.reset();
            let _ = OnScreen(screen).write_fmt(format_args!("\x1b[J{args}"));
        }
    }
}

/// The screen for anything but a fatal report.
fn live_screen() -> Option<&'static mut TextScreen> {
    if FATAL.load(Ordering::Relaxed) {
        None
    } else {
        screen()
    }
}

struct Both(Uart16550);

impl Write for Both {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if let Some(screen) = live_screen() {
            screen.write(text.as_bytes());
        }
        Write::write_str(&mut self.0, text)
    }
}

/// The bytes a program wrote to its console.
pub fn write_bytes(bytes: &[u8]) {
    console().write_bytes(bytes);
    let _guard = CONSOLE_LOCK.lock();
    if let Some(screen) = live_screen() {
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
