// SPDX-License-Identifier: GPL-2.0-only
//! A USB keyboard behind an xHCI controller, polled.
//!
//! Only what typing needs: every controller, the keyboards of the boot protocol
//! on their ports or behind hubs, and the reports of their interrupt endpoints,
//! one at a time. They are set up when there is a terminal ([`bus`]), and read
//! at each tick of the boot processor.

use core::cell::UnsafeCell;
use core::sync::atomic::{fence, AtomicBool, Ordering};

use rabbit_drivers::hid;
use rabbit_drivers::usb_hub::Place;
use rabbit_mm::{phys_to_virt, FRAME_SIZE};

use crate::sync::IrqSpinLock;

mod bus;

/// Operational registers.
const USBCMD: usize = 0x00;
const USBSTS: usize = 0x04;
const CRCR: usize = 0x18;
const DCBAAP: usize = 0x30;
const CONFIG: usize = 0x38;
const PORTSC: usize = 0x400;

const CMD_RUN: u32 = 1 << 0;
const CMD_RESET: u32 = 1 << 1;
const STS_HALTED: u32 = 1 << 0;
const STS_NOT_READY: u32 = 1 << 11;
/// Command Abort and Command Ring Running, of `CRCR`.
const CRCR_ABORT: u32 = 1 << 2;
const CRCR_RUNNING: u32 = 1 << 3;

const PORT_CONNECTED: u32 = 1 << 0;
const PORT_ENABLED: u32 = 1 << 1;
const PORT_RESET: u32 = 1 << 4;
const PORT_POWER: u32 = 1 << 9;
/// The change bits, cleared by writing one.
const PORT_CHANGES: u32 = 0x7f << 17;

/// Types of transfer request blocks.
const NORMAL: u32 = 1;
const SETUP: u32 = 2;
const DATA: u32 = 3;
const STATUS: u32 = 4;
const LINK: u32 = 6;
const ENABLE_SLOT: u32 = 9;
const DISABLE_SLOT: u32 = 10;
const ADDRESS_DEVICE: u32 = 11;
const CONFIGURE_ENDPOINT: u32 = 12;
const EVALUATE_CONTEXT: u32 = 13;
const RESET_ENDPOINT: u32 = 14;
const SET_DEQUEUE: u32 = 16;
const TRANSFER_EVENT: u32 = 32;
const COMMAND_EVENT: u32 = 33;

const CYCLE: u32 = 1 << 0;
const TOGGLE: u32 = 1 << 1;
const SHORT_IS_FINE: u32 = 1 << 2;
const INTERRUPT: u32 = 1 << 5;
const IMMEDIATE: u32 = 1 << 6;
const DIRECTION_IN: u32 = 1 << 16;

const SUCCESS: u32 = 1;
const SHORT_PACKET: u32 = 13;
const RING_STOPPED: u32 = 24;

/// Controllers driven: a PC has one in its chipset, more in its processor and
/// its Thunderbolt ports.
const CONTROLLERS: usize = 8;
/// Keyboards read on one controller. The receiver of a mouse can pass for one.
const KEYBOARDS: usize = 8;

/// How long a keyboard is looked for when none answers at once.
const SEARCH: u64 = 2_000_000_000;

/// Errors in a row after which a keyboard is given up.
const RETRIES: u8 = 3;
/// Blocks of a ring, the last of which leads back to the first.
const RING: usize = 64;
/// Ticks before a held key repeats, and between repeats, in nanoseconds.
const REPEAT_AFTER: u64 = 500_000_000;
const REPEAT_EVERY: u64 = 40_000_000;

/// A ring the driver fills and the controller takes from.
#[derive(Clone, Copy)]
struct Ring {
    base: u64,
    next: usize,
    cycle: u32,
}

impl Ring {
    /// Where the next block pushed goes, which is how its events name it.
    fn address(&self) -> u64 {
        self.base + (self.next * 16) as u64
    }

    fn new(base: u64) -> Ring {
        Ring {
            base,
            next: 0,
            cycle: CYCLE,
        }
    }

    fn push(&mut self, parameter: u64, status: u32, control: u32) {
        write_block(
            self.base,
            self.next,
            parameter,
            status,
            control | self.cycle,
        );
        self.next += 1;
        if self.next == RING - 1 {
            write_block(
                self.base,
                self.next,
                self.base,
                0,
                LINK << 10 | TOGGLE | self.cycle,
            );
            self.next = 0;
            self.cycle ^= 1;
        }
    }
}

fn write_block(ring: u64, index: usize, parameter: u64, status: u32, control: u32) {
    let at = (phys_to_virt(ring) as usize + index * 16) as *mut u8;
    // SAFETY: the ring is a frame of this driver and `index` is below its blocks.
    // The control word, with the cycle bit that hands it over, goes last.
    unsafe {
        at.cast::<u64>().write_volatile(parameter);
        at.add(8).cast::<u32>().write_volatile(status);
        fence(Ordering::SeqCst);
        at.add(12).cast::<u32>().write_volatile(control);
    }
}

/// Where a keyboard is: typing, or on its way back from an error, waiting for
/// the event of the block at this address.
#[derive(Clone, Copy)]
enum Step {
    Typing,
    /// The controller resets the endpoint.
    Resetting(u64),
    /// The device is told that its endpoint is not halted.
    Clearing(u64),
    /// The controller is told where to go on in the ring.
    Moving(u64),
    /// Given up after errors. It keeps its slot until it is unplugged.
    Dead,
}

struct Keyboard {
    place: Place,
    /// The frames of its slot, free again once it is unplugged.
    work: Workspace,
    /// Unplugged: the tick lets go of its keys and forgets it.
    gone: bool,
    step: Step,
    /// Errors since the last report.
    errors: u8,
    /// The ring of the first endpoint, and the address of the interrupt one.
    control: Ring,
    address: u8,
    slot: u32,
    /// The device context index of the interrupt endpoint.
    endpoint: u32,
    ring: Ring,
    report: u64,
    /// The bytes asked for each time: a whole packet, at least a boot report. A
    /// device that sends more than was asked for halts the endpoint.
    length: u32,
    last: [u8; 8],
    /// The key that repeats while held, and when it next does.
    held: Option<(u8, u64)>,
}

/// The frames a device is set up with. They stay with a keyboard, and serve the
/// next device after anything else.
#[derive(Clone, Copy)]
struct Workspace {
    output: u64,
    input: u64,
    control: u64,
    buffer: u64,
    interrupt: u64,
}

/// What the thread that sets devices up waits for.
#[derive(Clone, Copy)]
enum Awaited {
    /// The completion of the command at this address.
    Command(u64),
    /// The command ring saying that it stopped.
    RingStopped,
    /// The end of a control transfer of `slot`: its status stage, or an error
    /// at an earlier one.
    Transfer {
        slot: u32,
        first: u64,
        data: u64,
        last: u64,
    },
}

impl Awaited {
    fn is(self, (block, status, control): (u64, u32, u32)) -> bool {
        let kind = control >> 10 & 0x3f;
        match self {
            Awaited::Command(at) => kind == COMMAND_EVENT && block == at,
            Awaited::RingStopped => kind == COMMAND_EVENT && status >> 24 == RING_STOPPED,
            Awaited::Transfer {
                slot,
                first,
                data,
                last,
            } => {
                let failed = !matches!(status >> 24, SUCCESS | SHORT_PACKET);
                kind == TRANSFER_EVENT
                    && control >> 24 == slot
                    && control >> 16 & 0x1f == 1
                    && (block == last || failed && (block == first || block == data))
            }
        }
    }
}

/// What the tick and the thread that sets devices up share of a controller.
struct Controller {
    operational: u64,
    runtime: u64,
    doorbells: u64,
    command: Ring,
    events: u64,
    event_next: usize,
    event_cycle: u32,
    keyboards: [Option<Keyboard>; KEYBOARDS],
    awaited: Option<Awaited>,
    /// Completion code and slot of what was awaited.
    answer: Option<(u32, u32)>,
}

/// Static: the boot stack is not to carry the table.
struct Cell(UnsafeCell<[Option<Controller>; CONTROLLERS]>);

// SAFETY: only reached with `LOCK` held.
unsafe impl Sync for Cell {}

static DRIVEN: Cell = Cell(UnsafeCell::new([const { None }; CONTROLLERS]));
static LOCK: IrqSpinLock = IrqSpinLock::new("usb");
/// The keyboards are read at the tick.
static READY: AtomicBool = AtomicBool::new(false);
/// The controllers were halted: nothing more is asked of them.
static STOPPED: AtomicBool = AtomicBool::new(false);

/// Reach the shared state of a controller. `None` when it is not driven.
fn with<R>(index: usize, body: impl FnOnce(&mut Controller) -> R) -> Option<R> {
    let _guard = LOCK.lock();
    // SAFETY: the lock is held.
    unsafe { (&mut *DRIVEN.0.get())[index].as_mut() }.map(body)
}

fn read32(at: u64) -> u32 {
    // SAFETY: `at` is a register or a word of memory the driver owns.
    unsafe { (at as *const u32).read_volatile() }
}

fn write32(at: u64, value: u32) {
    // SAFETY: as in `read32`.
    unsafe { (at as *mut u32).write_volatile(value) }
}

fn write64(at: u64, value: u64) {
    write32(at, value as u32);
    write32(at + 4, (value >> 32) as u32);
}

impl Controller {
    fn doorbell(&self, slot: u32, target: u32) {
        fence(Ordering::SeqCst);
        write32(self.doorbells + u64::from(slot) * 4, target);
    }

    /// The next event, if the controller wrote one: its words.
    fn event(&mut self) -> Option<(u64, u32, u32)> {
        let at = phys_to_virt(self.events) + (self.event_next * 16) as u64;
        let control = read32(at + 12);
        if control & CYCLE != self.event_cycle {
            return None;
        }
        fence(Ordering::SeqCst);
        let parameter = u64::from(read32(at)) | u64::from(read32(at + 4)) << 32;
        let status = read32(at + 8);
        self.event_next += 1;
        if self.event_next == FRAME_SIZE / 16 {
            self.event_next = 0;
            self.event_cycle ^= 1;
        }
        // The new place of the reader, and the busy bit cleared.
        write64(
            self.runtime + 0x38,
            (self.events + (self.event_next * 16) as u64) | 1 << 3,
        );
        Some((parameter, status, control))
    }

    /// Put a command on the ring: the address its completion will name.
    fn post(&mut self, parameter: u64, control: u32) -> u64 {
        let at = self.command.address();
        self.command.push(parameter, 0, control);
        self.doorbell(0, 0);
        at
    }

    /// Take the events the controller wrote: to the thread that waits for one,
    /// or to the keyboard it is about.
    fn drain(&mut self, now: u64, take: &mut impl FnMut(u8)) {
        while let Some(event) = self.event() {
            if self.awaited.is_some_and(|awaited| awaited.is(event)) {
                self.awaited = None;
                self.answer = Some((event.1 >> 24, event.2 >> 24));
                continue;
            }
            for index in 0..KEYBOARDS {
                if let Some(mut keyboard) = self.keyboards[index].take() {
                    self.advance(&mut keyboard, event, now, take);
                    self.keyboards[index] = Some(keyboard);
                }
            }
        }
    }

    /// Give what the keyboards of this controller typed to `take`.
    fn read(&mut self, now: u64, take: &mut impl FnMut(u8)) {
        self.drain(now, take);
        for slot in self.keyboards.iter_mut() {
            let Some(keyboard) = slot else {
                continue;
            };
            if keyboard.gone {
                // No key stays down.
                hid::changes(&keyboard.last, &[0; 8], &mut *take);
                *slot = None;
                continue;
            }
            let Some((usage, at)) = keyboard.held else {
                continue;
            };
            if now < at {
                continue;
            }
            if let Some((extended, code)) = hid::scan_code(usage) {
                if extended {
                    take(0xe0);
                }
                take(code);
            }
            keyboard.held = Some((usage, now + REPEAT_EVERY));
        }
    }

    /// Take one event to `keyboard`: its report, or the next step back from an
    /// error. Nothing is waited for, as this runs in the tick.
    fn advance(
        &mut self,
        keyboard: &mut Keyboard,
        (block, status, control): (u64, u32, u32),
        now: u64,
        take: &mut impl FnMut(u8),
    ) {
        let kind = control >> 10 & 0x3f;
        let code = status >> 24;
        let ours = control >> 24 == keyboard.slot;
        let endpoint = control >> 16 & 0x1f;
        match keyboard.step {
            Step::Typing if kind == TRANSFER_EVENT && ours && endpoint == keyboard.endpoint => {
                if matches!(code, SUCCESS | SHORT_PACKET) {
                    keyboard.errors = 0;
                    self.report(keyboard, now, take);
                    return;
                }
                // No key stays down.
                hid::changes(&keyboard.last, &[0; 8], &mut *take);
                keyboard.last = [0; 8];
                keyboard.held = None;
                keyboard.errors += 1;
                let place = keyboard.place;
                crate::kprintln!("[usb] keyboard on port {place}: transfer error {code}");
                if keyboard.errors > RETRIES {
                    crate::kprintln!("[usb] keyboard on port {place} given up");
                    keyboard.step = Step::Dead;
                    return;
                }
                let target = keyboard.slot << 24 | keyboard.endpoint << 16;
                keyboard.step = Step::Resetting(self.post(0, RESET_ENDPOINT << 10 | target));
            }
            // An endpoint that did not halt refuses the reset, and goes on all
            // the same.
            Step::Resetting(at) if kind == COMMAND_EVENT && block == at => {
                // CLEAR_FEATURE of ENDPOINT_HALT.
                let setup = [2, 1, 0, 0, keyboard.address, 0, 0, 0];
                keyboard
                    .control
                    .push(u64::from_le_bytes(setup), 8, SETUP << 10 | IMMEDIATE);
                let last = keyboard.control.address();
                keyboard
                    .control
                    .push(0, 0, STATUS << 10 | INTERRUPT | DIRECTION_IN);
                self.doorbell(keyboard.slot, 1);
                keyboard.step = Step::Clearing(last);
            }
            Step::Clearing(at) if kind == TRANSFER_EVENT && ours && endpoint == 1 => {
                if code != SUCCESS {
                    // Refused (QEMU's keyboard does): the typing goes on, and
                    // the first endpoint, halted by that, is brought back.
                    let first = keyboard.slot << 24 | 1 << 16;
                    self.post(0, RESET_ENDPOINT << 10 | first);
                    let next = keyboard.control.address() | u64::from(keyboard.control.cycle);
                    self.post(next, SET_DEQUEUE << 10 | first);
                } else if block != at {
                    return;
                }
                let next = keyboard.ring.address() | u64::from(keyboard.ring.cycle);
                let target = keyboard.slot << 24 | keyboard.endpoint << 16;
                keyboard.step = Step::Moving(self.post(next, SET_DEQUEUE << 10 | target));
            }
            Step::Moving(at) if kind == COMMAND_EVENT && block == at => {
                if code != SUCCESS {
                    crate::kprintln!("[usb] keyboard on port {} given up", keyboard.place);
                    keyboard.step = Step::Dead;
                    return;
                }
                keyboard.step = Step::Typing;
                self.ask(keyboard);
            }
            _ => {}
        }
    }

    /// Give what changed in the report to `take`, and ask for the next.
    fn report(&self, keyboard: &mut Keyboard, now: u64, take: &mut impl FnMut(u8)) {
        let report = read_bytes::<8>(keyboard.report);
        hid::changes(&keyboard.last, &report, &mut *take);
        let pressed = report[2..]
            .iter()
            .copied()
            .find(|usage| *usage > 1 && !keyboard.last[2..].contains(usage));
        if let Some(usage) = pressed {
            keyboard.held = Some((usage, now + REPEAT_AFTER));
        }
        if keyboard
            .held
            .is_some_and(|(usage, _)| !report[2..].contains(&usage))
        {
            keyboard.held = None;
        }
        keyboard.last = report;
        self.ask(keyboard);
    }

    /// Ask for the next report.
    fn ask(&self, keyboard: &mut Keyboard) {
        keyboard.ring.push(
            keyboard.report,
            keyboard.length,
            NORMAL << 10 | INTERRUPT | SHORT_IS_FINE,
        );
        self.doorbell(keyboard.slot, keyboard.endpoint);
    }
}

fn read_bytes<const N: usize>(physical: u64) -> [u8; N] {
    let mut bytes = [0; N];
    // SAFETY: a frame of this driver, which `N` does not go past.
    unsafe {
        core::ptr::copy_nonoverlapping(phys_to_virt(physical) as *const u8, bytes.as_mut_ptr(), N)
    }
    bytes
}

/// Halt every controller: one that runs keeps reading its schedules and writing
/// events to memory, which the firmware of the next boot takes for its own.
pub fn stop() {
    STOPPED.store(true, Ordering::Release);
    READY.store(false, Ordering::Release);
    let _guard = LOCK.lock();
    // SAFETY: the lock is held.
    let controllers = unsafe { &mut *DRIVEN.0.get() };
    for controller in controllers.iter().flatten() {
        write32(controller.operational + USBCMD as u64, 0);
        // A controller halts within 16 ms (xHCI 5.4.1); one that does not is
        // left to the reset of the machine.
        let until = crate::clock::uptime_nanoseconds() + 100_000_000;
        while read32(controller.operational + USBSTS as u64) & STS_HALTED == 0
            && crate::clock::uptime_nanoseconds() < until
        {
            // Interrupts are off here, and another processor may be waiting.
            crate::tlb::service_pending();
            core::hint::spin_loop();
        }
    }
}

pub use bus::{init, watch};

/// Give the scan codes of what was typed since the last time to `take`.
pub fn poll(mut take: impl FnMut(u8)) {
    if !READY.load(Ordering::Acquire) {
        return;
    }
    let _guard = LOCK.lock();
    // SAFETY: the lock is held.
    let controllers = unsafe { &mut *DRIVEN.0.get() };
    let now = crate::clock::uptime_nanoseconds();
    for controller in controllers.iter_mut().flatten() {
        controller.read(now, &mut take);
    }
}
