// SPDX-License-Identifier: GPL-2.0-only
//! A USB keyboard behind an xHCI controller, polled.
//!
//! Only what typing needs: every controller, the keyboards of the boot protocol
//! plugged into their own ports (not behind a hub), and the reports of their
//! interrupt endpoints, one at a time. They are set up when there is a terminal,
//! and read at each tick of the boot processor. One plugged in after that is not
//! seen.

use core::cell::UnsafeCell;
use core::sync::atomic::{fence, AtomicBool, Ordering};

use rabbit_arch::pci as pci_arch;
use rabbit_drivers::hid;
use rabbit_mm::{phys_to_virt, FRAME_SIZE};

use crate::iommu;
use crate::memory;
use crate::pci::{self, read_register, write_register, Function};
use crate::sync::IrqSpinLock;

const CLASS_XHCI: u32 = 0x0c_03_30;
const COMMAND_REGISTER: u8 = 0x04;
const COMMAND_MEMORY: u32 = 1 << 1;
const COMMAND_BUS_MASTER: u32 = 1 << 2;
const BAR0_REGISTER: u8 = 0x10;
const BAR1_REGISTER: u8 = 0x14;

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

/// Controllers driven: a PC has one in its chipset, more in its processor and
/// its Thunderbolt ports.
const CONTROLLERS: usize = 8;
/// Keyboards read on one controller. The receiver of a mouse can pass for one.
const KEYBOARDS: usize = 4;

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
}

struct Keyboard {
    port: u32,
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

/// What a device that answered turned out to be.
enum Device {
    Keyboard(Keyboard),
    Hub,
    Other,
}

struct Controller {
    at: Function,
    operational: u64,
    /// Root hub ports, numbered from one.
    ports: u32,
    /// The ports whose device needs nothing more, a bit each.
    done: [u64; 4],
    /// Hubs found on them.
    hubs: u32,
    runtime: u64,
    doorbells: u64,
    command: Ring,
    events: u64,
    event_next: usize,
    event_cycle: u32,
    keyboards: [Option<Keyboard>; KEYBOARDS],
    /// The device context base address array.
    dcbaa: u64,
    spare: Option<Workspace>,
    /// A command got no answer, so the ones after it would get none either.
    dead: bool,
    /// The identifier the IOMMU knows the controller by, when it limits it.
    device: Option<u16>,
    context: usize,
    /// `HCCPARAMS1.AC64`: it takes addresses above 4 GiB.
    wide: bool,
}

/// Static: the boot stack is not to carry the table.
struct Cell(UnsafeCell<[Option<Controller>; CONTROLLERS]>);

// SAFETY: written by `init` before `READY` is set, then only reached with `LOCK`
// held.
unsafe impl Sync for Cell {}

static DRIVEN: Cell = Cell(UnsafeCell::new([const { None }; CONTROLLERS]));
static LOCK: IrqSpinLock = IrqSpinLock::new("usb");
static READY: AtomicBool = AtomicBool::new(false);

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

/// Wait up to `milliseconds` for `done`.
fn wait(milliseconds: u64, mut done: impl FnMut() -> bool) -> bool {
    let until = crate::clock::uptime_nanoseconds() + milliseconds * 1_000_000;
    loop {
        if done() {
            return true;
        }
        if crate::clock::uptime_nanoseconds() >= until {
            return false;
        }
        core::hint::spin_loop();
    }
}

fn pause(milliseconds: u64) {
    wait(milliseconds, || false);
}

impl Controller {
    /// A zeroed frame the controller can reach.
    fn frame(&self) -> Option<u64> {
        let physical = memory::with(|manager| manager.alloc_zeroed_frame()).flatten()?;
        // Without `AC64` the controller ignores the upper half of an address.
        if !self.wide && physical >> 32 != 0 {
            memory::with(|manager| manager.free_frame(physical));
            return None;
        }
        if let Some(device) = self.device {
            iommu::map(device, physical, FRAME_SIZE).ok()?;
        }
        Some(physical)
    }

    fn ring(&self) -> Option<Ring> {
        Some(Ring::new(self.frame()?))
    }

    /// Zeroed frames for one device.
    fn workspace(&mut self) -> Option<Workspace> {
        let Some(work) = self.spare.take() else {
            return Some(Workspace {
                output: self.frame()?,
                input: self.frame()?,
                control: self.frame()?,
                buffer: self.frame()?,
                interrupt: self.frame()?,
            });
        };
        for frame in [
            work.output,
            work.input,
            work.control,
            work.buffer,
            work.interrupt,
        ] {
            // SAFETY: a frame of this driver, whose slot was disabled.
            unsafe { core::ptr::write_bytes(phys_to_virt(frame) as *mut u8, 0, FRAME_SIZE) }
        }
        Some(work)
    }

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

    /// Wait for the event `wanted` accepts, given its parameter, status and
    /// control words: its completion code and slot.
    fn completion(&mut self, wanted: impl Fn(u64, u32, u32) -> bool) -> Option<(u32, u32)> {
        let until = crate::clock::uptime_nanoseconds() + 1_000_000_000;
        while crate::clock::uptime_nanoseconds() < until {
            let Some((parameter, status, control)) = self.event() else {
                core::hint::spin_loop();
                continue;
            };
            if wanted(parameter, status, control) {
                return Some((status >> 24, control >> 24));
            }
        }
        None
    }

    /// Put a command on the ring: the address its completion will name.
    fn post(&mut self, parameter: u64, control: u32) -> u64 {
        let at = self.command.address();
        self.command.push(parameter, 0, control);
        self.doorbell(0, 0);
        at
    }

    /// A command, and the slot its completion names.
    fn execute(&mut self, parameter: u64, control: u32) -> Option<u32> {
        // The completion names the command by its address.
        let at = self.post(parameter, control);
        let done = self.completion(|command, _, control| {
            control >> 10 & 0x3f == COMMAND_EVENT && command == at
        });
        let Some((code, slot)) = done else {
            self.dead = true;
            return None;
        };
        (code == SUCCESS).then_some(slot)
    }

    /// A control transfer on the first endpoint, with `length` bytes read into
    /// `buffer`.
    fn transfer(
        &mut self,
        slot: u32,
        ring: &mut Ring,
        setup: [u8; 8],
        buffer: u64,
        length: u16,
    ) -> Option<()> {
        let kind = if length != 0 { 3 } else { 0 };
        let first = ring.address();
        ring.push(
            u64::from_le_bytes(setup),
            8,
            SETUP << 10 | IMMEDIATE | kind << 16,
        );
        let mut data = first;
        if length != 0 {
            data = ring.address();
            ring.push(buffer, u32::from(length), DATA << 10 | DIRECTION_IN);
        }
        let direction = if length != 0 { 0 } else { DIRECTION_IN };
        let last = ring.address();
        ring.push(0, 0, STATUS << 10 | INTERRUPT | direction);
        self.doorbell(slot, 1);
        // The status stage ends it, or an error at any stage. A short data
        // stage may be reported too, and is not the end.
        let (code, _) = self.completion(|block, status, control| {
            let failed = !matches!(status >> 24, SUCCESS | SHORT_PACKET);
            control >> 10 & 0x3f == TRANSFER_EVENT
                && control >> 24 == slot
                && control >> 16 & 0x1f == 1
                && (block == last || failed && (block == first || block == data))
        })?;
        (code == SUCCESS || code == SHORT_PACKET).then_some(())
    }

    /// Set up the device on `port`, and keep its slot only if it is a keyboard:
    /// there are few slots. `None` when it did not answer as it should.
    fn attach(&mut self, port: u32, speed: u32) -> Option<Device> {
        let work = self.workspace()?;
        let Some(slot) = self.execute(0, ENABLE_SLOT << 10) else {
            self.spare = Some(work);
            return None;
        };
        let entry = phys_to_virt(self.dcbaa) + u64::from(slot) * 8;
        write64(entry, work.output);
        let device = self.describe(slot, port, speed, work);
        if matches!(device, Some(Device::Keyboard(_))) {
            if self.keyboards.iter().any(Option::is_none) {
                return device;
            }
            crate::kprintln!("[usb] port {port}: one keyboard too many, left alone");
        }
        // Frames of a slot that stays enabled are not used again.
        if !self.dead && self.execute(0, DISABLE_SLOT << 10 | slot << 24).is_some() {
            write64(entry, 0);
            self.spare = Some(work);
        }
        // A keyboard there is no room for needs nothing more, as any other.
        match device {
            Some(Device::Keyboard(_)) => Some(Device::Other),
            other => other,
        }
    }

    /// Address the device of `slot` and set it up if it is a keyboard.
    fn describe(&mut self, slot: u32, port: u32, speed: u32, work: Workspace) -> Option<Device> {
        let Workspace { input, buffer, .. } = work;
        let mut control = Ring::new(work.control);
        let size = self.context as u64;
        let words = phys_to_virt(input);
        let mut packet: u32 = match speed {
            3 => 64,
            4.. => 512,
            _ => 8,
        };
        // The slot and the first endpoint are added.
        write32(words + 4, 0b11);
        write32(words + size, speed << 20 | 1 << 27);
        write32(words + size + 4, port << 16);
        let endpoint = words + 2 * size;
        write32(endpoint + 4, 3 << 1 | 4 << 3 | packet << 16);
        write64(endpoint + 8, control.base | u64::from(CYCLE));
        write32(endpoint + 16, 8);
        self.execute(input, ADDRESS_DEVICE << 10 | slot << 24)?;
        // A device has 2 ms to take its address; some need more.
        pause(10);

        // The device descriptor's first bytes say the size of a packet.
        self.transfer(slot, &mut control, [0x80, 6, 0, 1, 0, 0, 8, 0], buffer, 8)?;
        if read32(phys_to_virt(buffer) + 4) & 0xff == 9 {
            return Some(Device::Hub);
        }
        let said = u32::from((read32(phys_to_virt(buffer) + 4) >> 24) as u8);
        let said = if speed >= 4 { 1 << said.min(10) } else { said };
        if speed == 1 && said != packet && matches!(said, 8 | 16 | 32 | 64) {
            packet = said;
            write32(words + 4, 0b10);
            write32(endpoint + 4, 3 << 1 | 4 << 3 | packet << 16);
            self.execute(input, EVALUATE_CONTEXT << 10 | slot << 24)?;
        }

        // The configuration and what follows it: an interface of a boot keyboard
        // and its interrupt endpoint.
        self.transfer(slot, &mut control, [0x80, 6, 0, 2, 0, 0, 9, 0], buffer, 9)?;
        let head = read_bytes::<9>(buffer);
        let total = u16::from_le_bytes([head[2], head[3]]).min(512);
        let [low, high] = total.to_le_bytes();
        self.transfer(
            slot,
            &mut control,
            [0x80, 6, 0, 2, 0, 0, low, high],
            buffer,
            total,
        )?;
        let all = read_bytes::<512>(buffer);
        let Some(found) = find_keyboard(&all[..usize::from(total)]) else {
            return Some(Device::Other);
        };

        // The configuration, then the boot protocol and no repeats of its own.
        self.transfer(slot, &mut control, [0, 9, head[5], 0, 0, 0, 0, 0], 0, 0)?;
        self.transfer(
            slot,
            &mut control,
            [0x21, 0x0b, 0, 0, found.interface, 0, 0, 0],
            0,
            0,
        )?;
        // A keyboard may refuse to be told of the rate, which changes nothing.
        // The refusal halts the control endpoint, which is needed again after an
        // error: it is brought back.
        let told = self.transfer(
            slot,
            &mut control,
            [0x21, 0x0a, 0, 0, found.interface, 0, 0, 0],
            0,
            0,
        );
        if told.is_none() && !self.dead {
            let first = slot << 24 | 1 << 16;
            let _ = self.execute(0, RESET_ENDPOINT << 10 | first);
            let next = control.address() | u64::from(control.cycle);
            let _ = self.execute(next, SET_DEQUEUE << 10 | first);
        }

        let dci = u32::from(found.address & 0x0f) * 2 + 1;
        let ring = Ring::new(work.interrupt);
        // In microframes, as a power of two.
        let interval = match speed {
            3.. => u32::from(found.interval.clamp(1, 16)) - 1,
            _ => (31 - (u32::from(found.interval.max(1)) * 8).leading_zeros()).clamp(3, 10),
        };
        for offset in (0..(u64::from(dci) + 2) * size).step_by(4) {
            write32(words + offset, 0);
        }
        write32(words + 4, 1 | 1 << dci);
        write32(words + size, speed << 20 | dci << 27);
        write32(words + size + 4, port << 16);
        let endpoint = words + u64::from(dci + 1) * size;
        write32(endpoint, interval << 16);
        write32(
            endpoint + 4,
            3 << 1 | 7 << 3 | u32::from(found.packet) << 16,
        );
        write64(endpoint + 8, ring.base | u64::from(CYCLE));
        // The average transfer is a report; the most in one interval is a whole
        // packet, which a keyboard may make longer than its boot report.
        write32(endpoint + 16, 8 | u32::from(found.packet) << 16);
        self.execute(input, CONFIGURE_ENDPOINT << 10 | slot << 24)?;

        // Its first report is asked for when every device is set up: until then,
        // what is waited for would take the answer.
        Some(Device::Keyboard(Keyboard {
            port,
            step: Step::Typing,
            errors: 0,
            control,
            address: found.address,
            slot,
            endpoint: dci,
            ring,
            report: buffer,
            length: u32::from(found.packet).max(8),
            last: [0; 8],
            held: None,
        }))
    }

    fn port(&self, port: u32) -> u64 {
        self.operational + PORTSC as u64 + u64::from(port - 1) * 0x10
    }

    fn has_keyboard(&self) -> bool {
        self.keyboards.iter().any(Option::is_some)
    }

    fn is_done(&self, port: u32) -> bool {
        self.done[port as usize / 64] & 1 << (port % 64) != 0
    }

    /// Whether every device on the ports has been dealt with.
    fn settled(&self) -> bool {
        self.dead
            || (1..=self.ports)
                .all(|port| read32(self.port(port)) & PORT_CONNECTED == 0 || self.is_done(port))
    }

    /// Reset every port with a device not dealt with yet, and set up those that
    /// are keyboards.
    fn scan(&mut self) {
        for port in 1..=self.ports {
            if self.dead {
                return;
            }
            let at = self.port(port);
            if read32(at) & PORT_CONNECTED == 0 {
                self.done[port as usize / 64] &= !(1 << (port % 64));
                continue;
            }
            if self.is_done(port) {
                continue;
            }
            write32(at, PORT_POWER | PORT_RESET);
            if !wait(500, || {
                read32(at) & (PORT_RESET | PORT_ENABLED) == PORT_ENABLED
            }) {
                continue;
            }
            write32(at, PORT_POWER | (read32(at) & PORT_CHANGES));
            pause(20);
            let speed = read32(at) >> 10 & 0xf;
            match self.attach(port, speed) {
                Some(Device::Keyboard(keyboard)) => {
                    if let Some(free) = self.keyboards.iter_mut().find(|k| k.is_none()) {
                        *free = Some(keyboard);
                        crate::kprintln!(
                            "[usb] keyboard on {:02x}:{:02x}.{} port {port}",
                            self.at.bus,
                            self.at.device,
                            self.at.function
                        );
                    }
                }
                Some(Device::Hub) => self.hubs += 1,
                Some(Device::Other) => {}
                // Not ready, perhaps: it is tried again.
                None => continue,
            }
            self.done[port as usize / 64] |= 1 << (port % 64);
        }
    }

    /// Ask every keyboard for its first report.
    fn start(&mut self) {
        for index in 0..KEYBOARDS {
            if let Some(mut keyboard) = self.keyboards[index].take() {
                self.ask(&mut keyboard);
                self.keyboards[index] = Some(keyboard);
            }
        }
    }

    /// Give what the keyboards of this controller typed to `take`.
    fn read(&mut self, now: u64, take: &mut impl FnMut(u8)) {
        while let Some((block, status, control)) = self.event() {
            for index in 0..KEYBOARDS {
                let Some(mut keyboard) = self.keyboards[index].take() else {
                    continue;
                };
                if self.advance(&mut keyboard, (block, status, control), now, take) {
                    self.keyboards[index] = Some(keyboard);
                }
            }
        }
        for keyboard in self.keyboards.iter_mut().flatten() {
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
    /// error. Nothing is waited for, as this runs in the tick. `false` when the
    /// keyboard is given up.
    fn advance(
        &mut self,
        keyboard: &mut Keyboard,
        (block, status, control): (u64, u32, u32),
        now: u64,
        take: &mut impl FnMut(u8),
    ) -> bool {
        let kind = control >> 10 & 0x3f;
        let code = status >> 24;
        let ours = control >> 24 == keyboard.slot;
        let endpoint = control >> 16 & 0x1f;
        match keyboard.step {
            Step::Typing if kind == TRANSFER_EVENT && ours && endpoint == keyboard.endpoint => {
                if matches!(code, SUCCESS | SHORT_PACKET) {
                    keyboard.errors = 0;
                    self.report(keyboard, now, take);
                    return true;
                }
                // No key stays down.
                hid::changes(&keyboard.last, &[0; 8], &mut *take);
                keyboard.last = [0; 8];
                keyboard.held = None;
                keyboard.errors += 1;
                let port = keyboard.port;
                if read32(self.port(port)) & PORT_CONNECTED == 0 {
                    crate::kprintln!("[usb] keyboard on port {port} unplugged");
                    return false;
                }
                crate::kprintln!("[usb] keyboard on port {port}: transfer error {code}");
                if keyboard.errors > RETRIES {
                    crate::kprintln!("[usb] keyboard on port {port} given up");
                    return false;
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
                    return true;
                }
                let next = keyboard.ring.address() | u64::from(keyboard.ring.cycle);
                let target = keyboard.slot << 24 | keyboard.endpoint << 16;
                keyboard.step = Step::Moving(self.post(next, SET_DEQUEUE << 10 | target));
            }
            Step::Moving(at) if kind == COMMAND_EVENT && block == at => {
                if code != SUCCESS {
                    crate::kprintln!("[usb] keyboard on port {} given up", keyboard.port);
                    return false;
                }
                keyboard.step = Step::Typing;
                self.ask(keyboard);
            }
            _ => {}
        }
        true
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

struct Found {
    interface: u8,
    address: u8,
    packet: u16,
    interval: u8,
}

/// The interrupt endpoint of a keyboard of the boot protocol among the
/// descriptors of a configuration.
fn find_keyboard(mut descriptors: &[u8]) -> Option<Found> {
    let mut interface = None;
    while descriptors.len() >= 2 {
        let length = usize::from(descriptors[0]);
        if length < 2 || length > descriptors.len() {
            break;
        }
        let one = &descriptors[..length];
        match one[1] {
            // An interface: class HID, subclass boot, protocol keyboard.
            4 if length >= 9 => {
                interface = (one[5] == 3 && one[6] == 1 && one[7] == 1).then_some(one[2]);
            }
            // An endpoint that is read, of the interrupt kind.
            5 if length >= 7 && one[2] & 0x80 != 0 && one[3] & 3 == 3 => {
                if let Some(interface) = interface {
                    return Some(Found {
                        interface,
                        address: one[2],
                        packet: u16::from_le_bytes([one[4], one[5]]) & 0x7ff,
                        interval: one[6],
                    });
                }
            }
            _ => {}
        }
        descriptors = &descriptors[length..];
    }
    None
}

/// The xHCI controllers, in the order of the bus, and how many there are.
fn find() -> ([Option<Function>; CONTROLLERS], usize) {
    let mut found = [None; CONTROLLERS];
    let mut count = 0;
    pci::find(|at, _| {
        let class = read_register(at.bus, at.device, at.function, 0x08);
        if class.is_ok_and(|class| pci_arch::class_code(class) == CLASS_XHCI) {
            if let Some(free) = found.get_mut(count) {
                *free = Some(at);
            }
            count += 1;
        }
        false
    });
    (found, count)
}

/// Take the controller from the firmware, which may be typing with it.
fn take_over(registers: u64, capabilities: u32) {
    let mut offset = u64::from(capabilities >> 16) * 4;
    for _ in 0..64 {
        if offset == 0 {
            return;
        }
        let at = registers + offset;
        let header = read32(at);
        if header & 0xff == 1 {
            write32(at, header | 1 << 24);
            let _ = wait(1000, || read32(at) & 1 << 16 == 0);
            // No more system management interrupts for the firmware.
            let control = read32(at + 4);
            write32(at + 4, control & 0x000f_1fee | 7 << 29);
            return;
        }
        let next = header >> 8 & 0xff;
        offset = if next == 0 {
            0
        } else {
            offset + u64::from(next) * 4
        };
    }
}

/// Take a controller for the kernel, then reset and start it. One that cannot
/// be started is not left able to write to memory.
fn setup(at: Function) -> Result<Controller, &'static str> {
    let Function {
        bus,
        device,
        function,
    } = at;
    pci::claim(identifier(at));
    start(at).inspect_err(|_| {
        if let Ok(command) = read_register(bus, device, function, COMMAND_REGISTER) {
            write_register(
                bus,
                device,
                function,
                COMMAND_REGISTER,
                command & 0xffff & !COMMAND_BUS_MASTER,
            );
        }
    })
}

fn identifier(at: Function) -> u16 {
    u16::from(at.bus) << 8 | u16::from(at.device) << 3 | u16::from(at.function)
}

/// Reset a controller and start it, with no device set up yet.
fn start(at: Function) -> Result<Controller, &'static str> {
    let Function {
        bus,
        device,
        function,
    } = at;
    let gone = "its configuration space does not answer";
    let low = read_register(bus, device, function, BAR0_REGISTER).map_err(|_| gone)?;
    if low & 1 != 0 {
        return Err("its registers are not in memory");
    }
    let high = if low >> 1 & 3 == 2 {
        read_register(bus, device, function, BAR1_REGISTER).unwrap_or(u32::MAX)
    } else {
        0
    };
    // Where the firmware put it.
    let base = u64::from(high) << 32 | u64::from(low & !0xf);
    if base == 0 || high == u32::MAX {
        return Err("the firmware gave its registers no address");
    }
    let command = read_register(bus, device, function, COMMAND_REGISTER).map_err(|_| gone)?;
    write_register(
        bus,
        device,
        function,
        COMMAND_REGISTER,
        (command & 0xffff) | COMMAND_MEMORY | COMMAND_BUS_MASTER,
    );
    if !memory::map_mmio_uncached(base) || !memory::map_mmio_uncached(base + 0xf000) {
        return Err("its registers could not be mapped");
    }
    let registers = phys_to_virt(base);
    // A controller that is powered down reads as all ones, which would be taken
    // for 255 ports and registers far outside the region.
    if read32(registers) == u32::MAX {
        return Err("it does not answer (powered down?)");
    }
    let parameters = read32(registers + 4);
    let structural = read32(registers + 8);
    let capabilities = read32(registers + 0x10);
    let operational = registers + u64::from(read32(registers) & 0xff);
    let doorbells = registers + u64::from(read32(registers + 0x14) & !3);
    let runtime = registers + u64::from(read32(registers + 0x18) & !0x1f);
    take_over(registers, capabilities);

    write32(operational + USBCMD as u64, 0);
    if !wait(100, || {
        read32(operational + USBSTS as u64) & STS_HALTED != 0
    }) {
        return Err("it did not halt");
    }
    let identifier = identifier(at);
    let limited = iommu::enabled();
    if limited {
        iommu::attach(identifier).map_err(|_| "the IOMMU would not take it")?;
    }
    write32(operational + USBCMD as u64, CMD_RESET);
    // Intel controllers can hang the machine when a register is read in the
    // millisecond after the reset bit is set.
    pause(1);
    if !wait(1000, || {
        read32(operational + USBCMD as u64) & CMD_RESET == 0
            && read32(operational + USBSTS as u64) & STS_NOT_READY == 0
    }) {
        return Err("its reset did not end");
    }

    let no_memory = "no memory for its rings";
    let mut controller = Controller {
        at,
        operational,
        ports: parameters >> 24,
        done: [0; 4],
        hubs: 0,
        runtime,
        doorbells,
        command: Ring {
            base: 0,
            next: 0,
            cycle: CYCLE,
        },
        events: 0,
        event_next: 0,
        event_cycle: CYCLE,
        keyboards: [const { None }; KEYBOARDS],
        dcbaa: 0,
        spare: None,
        dead: false,
        device: limited.then_some(identifier),
        context: if capabilities & 1 << 2 != 0 { 64 } else { 32 },
        wide: capabilities & 1 != 0,
    };

    // Every slot the controller has: a device keeps one only if it is a keyboard,
    // and the array of 256 pointers is less than a frame.
    let slots = parameters & 0xff;
    write32(operational + CONFIG as u64, slots);
    let dcbaa = controller.frame().ok_or(no_memory)?;
    // Memory the controller keeps for itself, if it asks for any.
    let scratch = (structural >> 27 & 0x1f) | (structural >> 21 & 0x1f) << 5;
    if scratch != 0 {
        if scratch as usize > FRAME_SIZE / 8 {
            return Err("it asks for too much memory");
        }
        let array = controller.frame().ok_or(no_memory)?;
        for index in 0..u64::from(scratch) {
            let page = controller.frame().ok_or(no_memory)?;
            write64(phys_to_virt(array) + index * 8, page);
        }
        write64(phys_to_virt(dcbaa), array);
    }
    write64(operational + DCBAAP as u64, dcbaa);
    controller.dcbaa = dcbaa;
    controller.command = controller.ring().ok_or(no_memory)?;
    write64(
        operational + CRCR as u64,
        controller.command.base | u64::from(CYCLE),
    );
    // One event ring of one segment.
    controller.events = controller.frame().ok_or(no_memory)?;
    let table = controller.frame().ok_or(no_memory)?;
    write64(phys_to_virt(table), controller.events);
    write32(phys_to_virt(table) + 8, (FRAME_SIZE / 16) as u32);
    write32(runtime + 0x28, 1);
    write64(runtime + 0x38, controller.events);
    write64(runtime + 0x30, table);
    write32(operational + USBCMD as u64, CMD_RUN);
    if !wait(100, || {
        read32(operational + USBSTS as u64) & STS_HALTED == 0
    }) {
        return Err("it did not start");
    }

    Ok(controller)
}

/// Find the keyboards of every xHCI controller, and say why when there is none.
pub fn init() {
    // Without the counter, time is told by ticks, which stand still while
    // interrupts are off: every wait below would last for ever. The firmware
    // keeps the controllers.
    if crate::clock::tsc_hz() == 0 {
        crate::kprintln!("[usb] no keyboard: no time stamp counter to wait with");
        return;
    }
    let (found, count) = find();
    if count == 0 {
        crate::kprintln!("[usb] no keyboard: no xHCI controller");
        return;
    }
    if count > CONTROLLERS {
        crate::kprintln!("[usb] {count} xHCI controllers, {CONTROLLERS} driven");
    }
    // SAFETY: nothing else reaches the table before `READY` is set.
    let controllers = unsafe { &mut *DRIVEN.0.get() };
    for (free, at) in controllers.iter_mut().zip(found.into_iter().flatten()) {
        match setup(at) {
            Ok(controller) => *free = Some(controller),
            Err(reason) => crate::kprintln!(
                "[usb] controller {:02x}:{:02x}.{} not driven: {reason}",
                at.bus,
                at.device,
                at.function
            ),
        }
    }
    let driven = controllers.iter().flatten().count();
    if driven == 0 {
        crate::kprintln!("[usb] no keyboard: no controller could be driven");
        return;
    }

    // Devices need a moment after power to be seen, and some need more than
    // that: look again for a while, until a keyboard has answered and no device
    // is left to hear from. The first keyboard may be the receiver of a mouse.
    pause(100);
    let until = crate::clock::uptime_nanoseconds() + SEARCH;
    loop {
        // A whole round each time: a port that takes long on one controller
        // leaves the others their turn.
        for controller in controllers.iter_mut().flatten() {
            controller.scan();
        }
        let done = controllers.iter().flatten().any(Controller::has_keyboard)
            && controllers.iter().flatten().all(Controller::settled);
        if done || crate::clock::uptime_nanoseconds() >= until {
            break;
        }
        pause(100);
    }

    if !controllers.iter().flatten().any(Controller::has_keyboard) {
        let (mut devices, mut silent, mut hubs) = (0, 0, 0);
        for controller in controllers.iter().flatten() {
            hubs += controller.hubs;
            for port in 1..=controller.ports {
                if read32(controller.port(port)) & PORT_CONNECTED != 0 {
                    devices += 1;
                    silent += u32::from(!controller.is_done(port));
                }
            }
        }
        crate::kprintln!(
            "[usb] no keyboard: {driven} controller(s), {devices} device(s) on their ports, \
             {silent} not answering, {hubs} hub(s), behind which nothing is read"
        );
    }
    // A controller with nothing to read is stopped.
    for controller in controllers.iter_mut().flatten() {
        if controller.has_keyboard() {
            controller.start();
        } else {
            write32(controller.operational + USBCMD as u64, 0);
        }
    }
    READY.store(true, Ordering::Release);
}

/// Halt every controller: one that runs keeps reading its schedules and writing
/// events to memory, which the firmware of the next boot takes for its own.
pub fn stop() {
    if !READY.load(Ordering::Acquire) {
        return;
    }
    let _guard = LOCK.lock();
    READY.store(false, Ordering::Release);
    // SAFETY: the lock is held.
    let controllers = unsafe { &mut *DRIVEN.0.get() };
    for controller in controllers.iter().flatten() {
        write32(controller.operational + USBCMD as u64, 0);
        // A controller halts within 16 ms (xHCI 5.4.1); one that does not is
        // left to the reset of the machine.
        let _ = wait(100, || {
            // Interrupts are off here, and another processor may be waiting.
            crate::tlb::service_pending();
            read32(controller.operational + USBSTS as u64) & STS_HALTED != 0
        });
    }
}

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
        if controller.has_keyboard() {
            controller.read(now, &mut take);
        }
    }
}
