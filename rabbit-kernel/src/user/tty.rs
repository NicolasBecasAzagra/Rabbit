// SPDX-License-Identifier: GPL-2.0-only
//! Input from the serial line and the keyboard, with the part of a Linux terminal a shell needs.
//!
//! It is there only when the command line asks for it with `rabbit.tty`: else
//! the standard input is empty, as the boots that run by themselves expect. Both
//! are read at each tick of the boot processor. In canonical mode a line can
//! be edited and is given out when it ends; `Ctrl+C`, `Ctrl+\` and `Ctrl+Z` send
//! their signal to the group in the foreground, and a group that reads from
//! behind is stopped.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, Ordering};

use rabbit_drivers::keymap::{self, LAYOUTS};
use rabbit_drivers::ps2::{self, Keyboard};

use crate::sync::IrqSpinLock;

use super::errno::{EAGAIN, EINTR, EIO};
use super::process;

/// Bytes of a line being edited, its newline included, as on Linux.
const LINE: usize = 4096;
/// The longest line `Ctrl+U` rubs out. A longer one is left on the screen and
/// a new line is begun: the echo is written inside the tick, with interrupts
/// off, and the serial line takes seconds over thousands of characters.
const RUBBED: usize = 256;
/// Bytes typed and not yet read: room for a line behind another.
const PENDING: usize = 2 * LINE;

/// The bytes of the `struct termios` of the kernel: four words of flags, the line
/// discipline and nineteen characters.
pub const TERMIOS: usize = 36;

const ICRNL: u32 = 0o400;
const ISIG: u32 = 0o1;
const ICANON: u32 = 0o2;
const ECHO: u32 = 0o10;
const ECHOCTL: u32 = 0o1000;
/// Where the characters start, and which is which.
const CC: usize = 17;
const VINTR: usize = 0;
const VQUIT: usize = 1;
const VERASE: usize = 2;
const VKILL: usize = 3;
const VEOF: usize = 4;
const VMIN: usize = 6;
const VSUSP: usize = 10;

const SIGINT: u64 = 2;
const SIGQUIT: u64 = 3;
const SIGTSTP: u64 = 20;
const SIGTTIN: u64 = 21;

/// The settings of a terminal as Linux opens one.
const fn defaults() -> [u8; TERMIOS] {
    let mut block = [0; TERMIOS];
    let words = [
        0o400 | 0o2000,      // ICRNL, IXON
        0o1 | 0o4,           // OPOST, ONLCR
        0o17 | 0o60 | 0o200, // B38400, CS8, CREAD
        // ISIG, ICANON, ECHO, ECHOE, ECHOK, ECHOCTL, ECHOKE, IEXTEN
        0o1 | 0o2 | 0o10 | 0o20 | 0o40 | 0o1000 | 0o4000 | 0o100000,
    ];
    let mut index = 0;
    while index < words.len() {
        let bytes = (words[index] as u32).to_le_bytes();
        let mut at = 0;
        while at < 4 {
            block[index * 4 + at] = bytes[at];
            at += 1;
        }
        index += 1;
    }
    // Interrupt, quit, erase, kill, end of file, time, minimum, switch, start,
    // stop and suspend.
    let characters = [3, 0x1c, 0x7f, 0x15, 4, 0, 1, 0, 0x11, 0x13, 0x1a];
    let mut at = 0;
    while at < characters.len() {
        block[CC + at] = characters[at];
        at += 1;
    }
    block
}

struct State {
    settings: [u8; TERMIOS],
    line: [u8; LINE],
    length: usize,
    /// What a `read` may take, a ring.
    ready: [u8; PENDING],
    start: usize,
    count: usize,
    /// Ends of file typed and not yet read.
    ends: usize,
    /// The process group in the foreground.
    foreground: usize,
    keyboard: Keyboard,
}

impl State {
    fn flag(&self, word: usize, bit: u32) -> bool {
        let mut bytes = [0; 4];
        bytes.copy_from_slice(&self.settings[word * 4..word * 4 + 4]);
        u32::from_le_bytes(bytes) & bit != 0
    }

    fn character(&self, which: usize) -> u8 {
        self.settings[CC + which]
    }

    fn give(&mut self, byte: u8) {
        if self.count < PENDING {
            self.ready[(self.start + self.count) % PENDING] = byte;
            self.count += 1;
        }
    }

    /// Whether `byte` is echoed as `^` and a letter: written as it is, an
    /// arrow would move the cursor over what is above.
    fn shows_as_caret(&self, byte: u8) -> bool {
        self.flag(3, ECHOCTL) && byte.is_ascii_control() && !matches!(byte, b'\t' | b'\n')
    }

    fn echo(&self, byte: u8) {
        if self.shows_as_caret(byte) {
            crate::console::write_bytes(&[b'^', byte ^ 0x40]);
        } else {
            crate::console::write_bytes(&[byte]);
        }
    }

    /// Take the last character off the line, and off the screen with `echo`.
    fn rub_out(&mut self, echo: bool) {
        self.erase();
        if echo {
            let columns = 1 + usize::from(self.shows_as_caret(self.line[self.length]));
            for _ in 0..columns {
                crate::console::write_bytes(b"\x08 \x08");
            }
        }
    }

    fn end_line(&mut self) {
        for index in 0..self.length {
            self.give(self.line[index]);
        }
        self.length = 0;
    }

    /// Take the last character off the line: all the bytes of one of UTF-8.
    fn erase(&mut self) {
        while self.length != 0 {
            self.length -= 1;
            if self.line[self.length] & 0xc0 != 0x80 {
                break;
            }
        }
    }

    /// Take one byte off the line. Returns the signal it asks for.
    fn take(&mut self, mut byte: u8) -> Option<u64> {
        if byte == b'\r' && self.flag(0, ICRNL) {
            byte = b'\n';
        }
        let echo = self.flag(3, ECHO);
        if self.flag(3, ISIG) {
            let signal = if byte == self.character(VINTR) {
                Some(SIGINT)
            } else if byte == self.character(VQUIT) {
                Some(SIGQUIT)
            } else if byte == self.character(VSUSP) {
                Some(SIGTSTP)
            } else {
                None
            };
            if signal.is_some() {
                self.length = 0;
                self.count = 0;
                if echo {
                    crate::console::write_bytes(match signal {
                        Some(SIGTSTP) => b"^Z\n",
                        _ => b"^C\n",
                    });
                }
                return signal;
            }
        }
        if !self.flag(3, ICANON) {
            self.give(byte);
            if echo {
                self.echo(byte);
            }
            return None;
        }
        if byte == self.character(VERASE) || byte == 8 {
            if self.length != 0 {
                self.rub_out(echo);
            }
        } else if byte == self.character(VKILL) {
            if echo && self.length > RUBBED {
                self.length = 0;
                crate::console::write_bytes(b"\n");
            }
            while self.length != 0 {
                self.rub_out(echo);
            }
        } else if byte == self.character(VEOF) {
            // With a line begun it ends it, else it ends the file once.
            if self.length == 0 {
                self.ends += 1;
            } else {
                self.end_line();
            }
        } else if self.length < LINE - usize::from(byte != b'\n') {
            // A full line drops what else is typed, but not the key that
            // sends it.
            self.line[self.length] = byte;
            self.length += 1;
            if echo {
                self.echo(byte);
            }
            if byte == b'\n' {
                self.end_line();
            }
        }
        None
    }
}

struct Cell(UnsafeCell<State>);

// SAFETY: only reached with `LOCK` held.
unsafe impl Sync for Cell {}

static STATE: Cell = Cell(UnsafeCell::new(State {
    settings: defaults(),
    line: [0; LINE],
    length: 0,
    ready: [0; PENDING],
    start: 0,
    count: 0,
    ends: 0,
    foreground: 1,
    keyboard: Keyboard::new(),
}));

/// There is a controller of a keyboard to ask.
static KEYBOARD: AtomicBool = AtomicBool::new(false);

static LOCK: IrqSpinLock = IrqSpinLock::new("terminal");

static ENABLED: AtomicBool = AtomicBool::new(false);

fn with<R>(body: impl FnOnce(&mut State) -> R) -> R {
    let _guard = LOCK.lock();
    // SAFETY: the lock is held.
    body(unsafe { &mut *STATE.0.get() })
}

/// Read the serial line from now on. The kernel then keeps its own notes about
/// the program off the console, where they would be in the way.
pub fn enable() {
    KEYBOARD.store(ps2::init(), Ordering::Release);
    ENABLED.store(true, Ordering::Release);
}

/// Type with the layout of that name from now on, if there is one.
pub fn set_layout(name: &[u8]) -> bool {
    let layout = keymap::named(name);
    if let Some(layout) = layout {
        with(|state| state.keyboard.set_layout(layout));
    }
    layout.is_some()
}

/// Bytes that hold what [`layouts`] writes.
pub const LAYOUT_LIST: usize = 128;

/// The layout in use, a NUL, then every name with a space after each.
pub fn layouts() -> [u8; LAYOUT_LIST] {
    let current = with(|state| state.keyboard.layout().name);
    let mut list = [0; LAYOUT_LIST];
    let mut at = 0;
    let mut add = |bytes: &[u8]| {
        for &byte in bytes {
            if at + 1 < LAYOUT_LIST {
                list[at] = byte;
                at += 1;
            }
        }
    };
    add(current.as_bytes());
    add(b"\0");
    for layout in &LAYOUTS {
        add(layout.name.as_bytes());
        add(b" ");
    }
    list
}

/// Whether there is a terminal.
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Acquire)
}

/// Scan codes of the keyboards on USB that wait for the line discipline. A byte
/// can send a signal, and sending one can switch to another thread: that must
/// not happen inside `usb::poll`, which holds the lock of the controllers. The
/// next tick, on the same processor, would spin on it for ever.
struct Codes {
    ring: [u8; CODES],
    start: usize,
    count: usize,
}

/// More than one round of every keyboard of every controller says.
const CODES: usize = 2048;

struct CodeCell(UnsafeCell<Codes>);

// SAFETY: only reached with `CODES_LOCK` held.
unsafe impl Sync for CodeCell {}

static TYPED: CodeCell = CodeCell(UnsafeCell::new(Codes {
    ring: [0; CODES],
    start: 0,
    count: 0,
}));
static CODES_LOCK: IrqSpinLock = IrqSpinLock::new("scan codes");

fn codes<R>(act: impl FnOnce(&mut Codes) -> R) -> R {
    let _guard = CODES_LOCK.lock();
    // SAFETY: the lock is held for as long as the borrow lasts.
    act(unsafe { &mut *TYPED.0.get() })
}

/// Give the scan codes that wait to the line discipline, one at a time and with
/// no lock held: a thread that this leaves in the middle keeps their order, as
/// the next tick takes from the same place.
fn drain_codes() {
    while let Some(code) = codes(|codes| {
        (codes.count != 0).then(|| {
            let code = codes.ring[codes.start];
            codes.start = (codes.start + 1) % CODES;
            codes.count -= 1;
            code
        })
    }) {
        typed_key(code);
    }
}

/// Fetch what the keyboards on USB typed, and only keep it: see [`Codes`].
fn poll_usb() {
    // What an earlier tick left goes first, so there is room for a whole round.
    drain_codes();
    let mut lost = 0usize;
    crate::usb::poll(|code| {
        codes(|codes| {
            if codes.count == CODES {
                lost += 1;
                return;
            }
            codes.ring[(codes.start + codes.count) % CODES] = code;
            codes.count += 1;
        });
    });
    if lost != 0 {
        crate::kprintln!("[usb] {lost} scan codes lost: more was typed than fits");
    }
    drain_codes();
}

/// Take what arrived since the last tick.
pub fn on_tick() {
    if !enabled() {
        return;
    }
    let line = crate::console::console();
    // As many as the FIFO holds: a line that never stops must not keep the tick.
    for _ in 0..16 {
        let Some(byte) = line.read_byte() else {
            break;
        };
        arrived(byte);
    }
    poll_usb();
    if !KEYBOARD.load(Ordering::Acquire) {
        return;
    }
    for _ in 0..16 {
        let Some(code) = ps2::scan_code() else {
            break;
        };
        typed_key(code);
    }
}

/// One scan code of a keyboard, through the line discipline.
fn typed_key(code: u8) {
    if let Some(typed) = with(|state| state.keyboard.take(code)) {
        typed.bytes().iter().for_each(|&byte| arrived(byte));
    }
}

/// One byte of input, through the line discipline.
fn arrived(byte: u8) {
    let asked = with(|state| state.take(byte).map(|signal| (state.foreground, signal)));
    if let Some((group, signal)) = asked {
        process::raise_group(group, signal);
    }
}

/// Whether a `read` would not wait.
pub fn readable() -> bool {
    with(|state| state.count != 0 || state.ends != 0)
}

/// Bytes a `read` could take now.
pub fn pending() -> usize {
    with(|state| state.count)
}

/// `read` of the terminal: up to the end of a line in canonical mode, what there
/// is otherwise.
pub fn read(buffer: &mut [u8], nonblocking: bool) -> i64 {
    if buffer.is_empty() {
        return 0;
    }
    loop {
        // What is typed is for the group in the foreground: another one that
        // reads is stopped until it is brought there.
        let group = process::group_id(0).unwrap_or(0);
        if group != foreground() {
            if super::signal::held_off(SIGTTIN) {
                return EIO;
            }
            process::raise_group(group, SIGTTIN);
            if super::syscall::interrupted() {
                return EINTR;
            }
            super::syscall::sleep_nanoseconds(10_000_000);
            continue;
        }
        let taken = with(|state| {
            let canonical = state.flag(3, ICANON);
            if state.count == 0 {
                if canonical && state.ends != 0 {
                    state.ends -= 1;
                    return Some(0);
                }
                return (!canonical && state.character(VMIN) == 0).then_some(0);
            }
            let mut taken = 0;
            while taken < buffer.len() && state.count != 0 {
                let byte = state.ready[state.start];
                state.start = (state.start + 1) % PENDING;
                state.count -= 1;
                buffer[taken] = byte;
                taken += 1;
                if canonical && byte == b'\n' {
                    break;
                }
            }
            Some(taken)
        });
        if let Some(taken) = taken {
            return taken as i64;
        }
        if nonblocking {
            return EAGAIN;
        }
        if super::syscall::interrupted() {
            return EINTR;
        }
        super::syscall::sleep_nanoseconds(1_000_000);
    }
}

/// `TCGETS`.
pub fn settings() -> [u8; TERMIOS] {
    with(|state| state.settings)
}

/// `TCSETS`, throwing away what was typed when `flush`.
pub fn set_settings(settings: [u8; TERMIOS], flush: bool) {
    with(|state| {
        let was_canonical = state.flag(3, ICANON);
        state.settings = settings;
        // A line begun is not lost when the editing stops.
        if was_canonical && !state.flag(3, ICANON) {
            state.end_line();
        }
        if flush {
            state.length = 0;
            state.count = 0;
            state.ends = 0;
        }
    });
}

/// The process group in the foreground.
pub fn foreground() -> usize {
    with(|state| state.foreground)
}

/// `TIOCSPGRP`.
pub fn set_foreground(group: usize) {
    with(|state| state.foreground = group);
}
