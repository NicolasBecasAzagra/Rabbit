// SPDX-License-Identifier: GPL-2.0-only
//! Serial console access and kernel print macros.
//!
//! What is printed also goes to the screen, once [`show_on`] has been given the
//! framebuffer of the firmware (issue 26). What was printed before that is on
//! the serial line only. Shift with page up and page down look back at the lines
//! that left the screen.

use core::fmt::{self, Write};

use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use rabbit_bootinfo::screen::Screen;
use rabbit_bootinfo::LogLine;
use rabbit_drivers::ps2::{self, Scroll};
use rabbit_drivers::scrollback::{Line, Scrollback};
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

/// Cells of a screen at most: the text grows with the screen, so 3840 by 2160
/// pixels are 160 by 54 of them, and a wide 5120 by 1440 is 284 by 48. A screen
/// with more uses the lines these hold.
const MAX_CELLS: usize = 24 * 1024;

/// Cells and lines kept of what left the screen: 384 KiB and 32 KiB, a few
/// thousand lines of the usual lengths.
const HISTORY_CELLS: usize = 128 * 1024;
const HISTORY_LINES: usize = 4096;

/// Memory for the screen, static so that it works before there is a heap.
struct Store<T, const N: usize>(UnsafeCell<MaybeUninit<[T; N]>>);

impl<T: Copy, const N: usize> Store<T, N> {
    const fn new() -> Self {
        Self(UnsafeCell::new(MaybeUninit::uninit()))
    }

    /// Fill the store with `value` and borrow it.
    ///
    /// # Safety
    ///
    /// Called at most once for each value.
    #[allow(clippy::mut_from_ref)]
    unsafe fn take(&'static self, value: T) -> &'static mut [T] {
        let first = self.0.get().cast::<T>();
        for index in 0..N {
            // SAFETY: inside the array, and nothing else refers to it.
            unsafe { first.add(index).write(value) };
        }
        // SAFETY: just initialised, and the caller borrows it only here.
        unsafe { core::slice::from_raw_parts_mut(first, N) }
    }
}

// SAFETY: each value is borrowed once: by `show_on` under `CONSOLE_LOCK`, or by
// the one fatal report that takes the screen.
unsafe impl<T, const N: usize> Sync for Store<T, N> {}

/// What each cell shows, so that the text can move without reading video memory.
static CELLS: Store<Cell, MAX_CELLS> = Store::new();
/// The cells of a screen of its own for a fatal report that cannot have the
/// console: enough for the top of any picture.
static LAST_CELLS: Store<Cell, { 16 * 1024 }> = Store::new();
static EARLIER_CELLS: Store<Cell, HISTORY_CELLS> = Store::new();
static EARLIER_LINES: Store<Line, HISTORY_LINES> = Store::new();

/// The picture the console is on, written once.
struct Picture(UnsafeCell<Option<Screen>>);

// SAFETY: written once by `show_on`, on the only processor that runs then.
unsafe impl Sync for Picture {}

static PICTURE: Picture = Picture(UnsafeCell::new(None));
/// Set when a fatal report draws without the console lock: the writer that
/// holds it stops drawing.
static SEIZED: AtomicBool = AtomicBool::new(false);
/// Pauses for a cell that was being drawn at that moment to be finished.
const SEIZE_SPINS: u32 = 100_000;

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
    // SAFETY: the test above lets one call through.
    let cells = unsafe { CELLS.take(Cell::BLANK) };
    // SAFETY: the caller answers for the range.
    let mut text = unsafe { over(screen, cells) }?;
    text.stop_on(&SEIZED);
    // SAFETY: the same test lets one call through.
    let (earlier, lines) = unsafe {
        (
            EARLIER_CELLS.take(Cell::BLANK),
            EARLIER_LINES.take(Line::EMPTY),
        )
    };
    text.keep(Scrollback::new(earlier, lines));
    // SAFETY: written only here, once.
    unsafe { *PICTURE.0.get() = Some(screen) };
    let size = text.size();
    // SAFETY: `CONSOLE_LOCK` is held.
    unsafe { *SCREEN.0.get() = Some(text) };
    ps2::on_scroll(scroll);
    Some(size)
}

/// A key asked to look at earlier lines, or to go back.
fn scroll(how: Scroll) {
    let _guard = CONSOLE_LOCK.lock();
    if let Some(screen) = live_screen() {
        screen.scroll(how);
    }
}

/// A console over the picture `screen` describes, which clears it.
///
/// # Safety
///
/// As [`show_on`].
unsafe fn over(screen: Screen, cells: &'static mut [Cell]) -> Option<TextScreen> {
    // SAFETY: the caller answers for the range.
    unsafe {
        TextScreen::new(
            phys_to_virt(screen.base) as *mut u32,
            screen.width as usize,
            screen.height as usize,
            screen.stride as usize,
            screen.red_first,
            cells,
        )
    }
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

struct OnScreen<'a>(&'a mut TextScreen);

impl Write for OnScreen<'_> {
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
        match CONSOLE_LOCK.try_lock(FATAL_LOCK_SPINS) {
            Some(_guard) => {
                if let Some(screen) = screen() {
                    // A program may have left a sequence half sent, or colours
                    // that hide the text. What is past the cursor goes, so that
                    // nothing is left beside the report.
                    screen.reset();
                    let _ = OnScreen(screen).write_fmt(format_args!("\x1b[J{args}"));
                }
            }
            None => draw_alone(args),
        }
    }
}

/// Draw a fatal report without the console lock. The console of the lock holder,
/// which may be in the middle of a line or of a scroll, is told to stop, and the
/// report gets a cleared screen and a state of its own. Called once.
fn draw_alone(args: fmt::Arguments<'_>) {
    // SAFETY: written at boot, before anything else ran.
    let Some(picture) = (unsafe { *PICTURE.0.get() }) else {
        return;
    };
    SEIZED.store(true, Ordering::SeqCst);
    for _ in 0..SEIZE_SPINS {
        core::hint::spin_loop();
    }
    // SAFETY: only the first fatal report comes here.
    let cells = unsafe { LAST_CELLS.take(Cell::BLANK) };
    // SAFETY: the picture `show_on` accepted, which the console no longer draws.
    if let Some(mut screen) = unsafe { over(picture, cells) } {
        let _ = OnScreen(&mut screen).write_fmt(args);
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

/// The screen shows progress and problems, not the log.
static QUIET: AtomicBool = AtomicBool::new(false);

/// Keep the detail of the log off the screen from here on. The serial line
/// still carries all of it, and so does the screen again after a failure.
pub fn quiet_screen() {
    QUIET.store(true, Ordering::Relaxed);
}

/// The start of a line of the log, to classify it by.
struct Head {
    bytes: [u8; 192],
    length: usize,
}

impl Write for Head {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let count = text.len().min(self.bytes.len() - self.length);
        self.bytes[self.length..self.length + count].copy_from_slice(&text.as_bytes()[..count]);
        self.length += count;
        Ok(())
    }
}

/// Whether the screen shows `args` while it is quiet. A failure ends the quiet.
fn shown(args: fmt::Arguments<'_>) -> bool {
    let mut head = Head {
        bytes: [0; 192],
        length: 0,
    };
    let _ = head.write_fmt(args);
    match rabbit_bootinfo::log_line(&head.bytes[..head.length]) {
        LogLine::Detail => false,
        LogLine::Notice => true,
        LogLine::Failure => {
            QUIET.store(false, Ordering::Relaxed);
            true
        }
    }
}

/// Format and write `args` to the serial console, and to the screen unless it
/// is quiet and they are detail.
pub fn print_args(args: fmt::Arguments<'_>) {
    let _guard = CONSOLE_LOCK.lock();
    if QUIET.load(Ordering::Relaxed) && !shown(args) {
        let _ = console().write_fmt(args);
    } else {
        let _ = Both(console()).write_fmt(args);
    }
}

/// A problem the screen shows even while it is quiet.
pub fn warn_args(args: fmt::Arguments<'_>) {
    let _guard = CONSOLE_LOCK.lock();
    let _ = Both(console()).write_fmt(args);
}

/// One line of the short boot, on a quiet screen only: the serial log already
/// says the same in detail.
pub fn progress(args: fmt::Arguments<'_>) {
    let _guard = CONSOLE_LOCK.lock();
    if !QUIET.load(Ordering::Relaxed) {
        return;
    }
    if let Some(screen) = live_screen() {
        let mut screen = OnScreen(screen);
        let _ = screen.write_fmt(args);
        let _ = screen.write_str("\r\n");
    }
}

/// [`kprintln`] for a problem: a quiet screen shows it too.
#[macro_export]
macro_rules! kwarn {
    ($($arg:tt)*) => {
        $crate::console::warn_args(core::format_args!("{}\r\n", core::format_args!($($arg)*)))
    };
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
