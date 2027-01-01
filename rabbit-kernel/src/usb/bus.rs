// SPDX-License-Identifier: GPL-2.0-only
//! Finding the controllers and setting up what is plugged into them: on their
//! own ports and behind hubs, at boot and then by a thread of its own, which
//! sees what is plugged or unplugged later. The tick only reads keyboards: it
//! never waits for a device.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, Ordering};

use rabbit_arch::pci as pci_arch;
use rabbit_drivers::usb_hub::{self as hub, Backoff, Place, PortStatus};
use rabbit_mm::{phys_to_virt, FRAME_SIZE};

use super::*;
use crate::pci::{self, read_register, write_register, Function};
use crate::{iommu, memory, sched, sync};

const CLASS_XHCI: u32 = 0x0c_03_30;
const COMMAND_REGISTER: u8 = 0x04;
const COMMAND_MEMORY: u32 = 1 << 1;
const COMMAND_BUS_MASTER: u32 = 1 << 2;
const BAR0_REGISTER: u8 = 0x10;
const BAR1_REGISTER: u8 = 0x14;

/// Hubs driven on one controller: a dock or a monitor has one or two.
const HUBS: usize = 16;
/// Workspaces kept for the next device: as many as are ever in use, so none is
/// lost however often something is plugged in.
const SPARES: usize = HUBS + KEYBOARDS + 1;
/// Tries at a device that does not answer, once the boot is over, until it is
/// unplugged.
const ATTEMPTS: u8 = 3;
/// Looks in a row at a hub that gets no answer, before it is set up again.
const HUB_FAILURES: u8 = 3;
/// Between two looks at the ports after the boot, in milliseconds.
const LOOK: u64 = 250;
/// A connection has to last this long before the port is reset (USB 2.0,
/// 7.1.7.3), in milliseconds.
const DEBOUNCE: u64 = 100;
/// How long a command may take, and a ring asked to stop, in milliseconds.
/// Addressing a device waits for the device, which is slow to give up.
const COMMAND_WAIT: u64 = 5000;
/// The same for a control transfer.
const TRANSFER_WAIT: u64 = 1000;
/// The change bit of a port that says something was plugged or unplugged.
const PORT_CONNECT_CHANGE: u32 = 1 << 17;

/// The thread that looks at the ports runs: waits hand over the processor, and
/// the tick takes the events.
static THREADED: AtomicBool = AtomicBool::new(false);

/// How setting up a device ended.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Attached {
    /// A keyboard or a hub, which has its slot now.
    Kept,
    /// It answered and nothing is to be done with it.
    Left,
    /// It did not answer as it should.
    Silent,
}

/// What a device that answered turned out to be.
enum Device {
    Keyboard(Keyboard),
    Hub(Hub),
    Other,
}

#[derive(Clone, Copy)]
struct Hub {
    place: Place,
    slot: u32,
    work: Workspace,
    control: Ring,
    ports: u8,
    /// The ports whose device needs nothing more, a bit each.
    done: u16,
    tries: [u8; hub::PORTS as usize + 1],
    backoff: [Backoff; hub::PORTS as usize + 1],
    /// Looks in a row that got no answer.
    failures: u8,
}

/// What only the setup of devices uses of a controller.
struct Bus {
    /// Where its [`Controller`] is in `DRIVEN`.
    index: usize,
    at: Function,
    operational: u64,
    /// Root hub ports, numbered from one.
    ports: u32,
    /// The root ports whose device needs nothing more, a bit each.
    done: [u64; 4],
    tries: [u8; 256],
    backoff: [Backoff; 256],
    hubs: [Option<Hub>; HUBS],
    /// SuperSpeed hubs, which are left alone: see [`Bus::describe`].
    super_speed_hubs: u32,
    /// The device context base address array.
    dcbaa: u64,
    spare: [Option<Workspace>; SPARES],
    /// A command got no answer, so the ones after it would get none either.
    dead: bool,
    /// The identifier the IOMMU knows the controller by, when it limits it.
    device: Option<u16>,
    context: usize,
    /// `HCCPARAMS1.AC64`: it takes addresses above 4 GiB.
    wide: bool,
}

/// Static, and filled in place: the tables are too large for the boot stack.
struct Buses(UnsafeCell<[Bus; CONTROLLERS]>);

// SAFETY: reached by the boot processor in `init`, and after `watch` only by
// the thread it starts.
unsafe impl Sync for Buses {}

static BUSES: Buses = Buses(UnsafeCell::new([Bus::NONE; CONTROLLERS]));

/// Let something else happen while a wait looks again.
fn relax() {
    if THREADED.load(Ordering::Relaxed) {
        let flags = sync::interrupt_save_disable();
        sched::wait_turn(|| true);
        sync::interrupt_restore(flags);
    } else {
        core::hint::spin_loop();
    }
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
        relax();
    }
}

fn seconds() -> u32 {
    (crate::clock::uptime_nanoseconds() / 1_000_000_000) as u32
}

/// Count an arrival on a port, and say so when it now has to wait.
fn arrived(backoff: &mut Backoff, port: core::fmt::Arguments<'_>) {
    backoff.arrived(seconds());
    if backoff.delay() != 0 {
        crate::kprintln!(
            "[usb] port {port}: plugged again and again, waiting {} s",
            backoff.delay()
        );
    }
}

fn pause(milliseconds: u64) {
    wait(milliseconds, || false);
}

impl Bus {
    const NONE: Bus = Bus {
        index: 0,
        at: Function {
            bus: 0,
            device: 0,
            function: 0,
        },
        operational: 0,
        ports: 0,
        done: [0; 4],
        tries: [0; 256],
        backoff: [Backoff::NONE; 256],
        hubs: [None; HUBS],
        super_speed_hubs: 0,
        dcbaa: 0,
        spare: [None; SPARES],
        dead: false,
        device: None,
        context: 32,
        wide: false,
    };

    /// Whether it stands for a controller that is driven.
    fn driven(&self) -> bool {
        self.operational != 0
    }

    /// A zeroed frame the controller can reach.
    fn frame(&self) -> Option<u64> {
        // Without `AC64` the controller ignores the upper half of an address.
        let physical = memory::with(|manager| match self.wide {
            true => manager.alloc_zeroed_frame(),
            false => manager.alloc_zeroed_frame_below(1 << 32),
        })
        .flatten()?;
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
        let Some(work) = self.spare.iter_mut().find_map(Option::take) else {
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

    fn keep(&mut self, work: Workspace) {
        if let Some(free) = self.spare.iter_mut().find(|spare| spare.is_none()) {
            *free = Some(work);
        }
    }

    /// Wait for what the controller was asked: completion code and slot.
    fn answer(&self, milliseconds: u64) -> Option<(u32, u32)> {
        let mut answer = None;
        wait(milliseconds, || {
            answer = with(self.index, |controller| {
                // Until the thread runs, no tick takes the events, and no
                // keyboard has been asked for a report.
                if !THREADED.load(Ordering::Relaxed) {
                    let now = crate::clock::uptime_nanoseconds();
                    controller.drain(now, &mut |_| {});
                }
                controller.answer.take()
            })
            .flatten();
            answer.is_some() || STOPPED.load(Ordering::Acquire)
        });
        if answer.is_none() {
            with(self.index, |controller| controller.awaited = None);
        }
        answer
    }

    /// A command, and the slot its completion names.
    fn execute(&mut self, parameter: u64, control: u32) -> Option<u32> {
        with(self.index, |controller| {
            // The completion names the command by its address.
            let at = controller.post(parameter, control);
            controller.answer = None;
            controller.awaited = Some(Awaited::Command(at));
        })?;
        let Some((code, slot)) = self.answer(COMMAND_WAIT) else {
            if !STOPPED.load(Ordering::Acquire) {
                self.abort(control >> 10 & 0x3f);
            }
            return None;
        };
        (code == SUCCESS).then_some(slot)
    }

    /// Give up the command the controller is stuck on, and have it go on with
    /// the ones after it (xHCI 4.6.1.2). A controller whose ring does not stop
    /// is left alone from then on.
    fn abort(&mut self, kind: u32) {
        let Function {
            bus,
            device,
            function,
        } = self.at;
        crate::kprintln!(
            "[usb] controller {bus:02x}:{device:02x}.{function}: command {kind} \
             not answered, aborting it"
        );
        let register = self.operational + CRCR as u64;
        let stopped = with(self.index, |controller| {
            // A ring that does not run takes what is written for its address.
            if read32(register) & CRCR_RUNNING == 0 {
                return false;
            }
            controller.answer = None;
            controller.awaited = Some(Awaited::RingStopped);
            write32(register, CRCR_ABORT);
            write32(register + 4, 0);
            true
        }) == Some(true);
        if stopped && self.answer(COMMAND_WAIT).is_none() && read32(register) & CRCR_RUNNING != 0 {
            crate::kprintln!(
                "[usb] controller {bus:02x}:{device:02x}.{function}: it does not stop, \
                 nothing more is set up on it"
            );
            self.dead = true;
            return;
        }
        // It goes on after the command it gave up.
        with(self.index, |controller| controller.doorbell(0, 0));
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
        with(self.index, |controller| {
            controller.answer = None;
            controller.awaited = Some(Awaited::Transfer {
                slot,
                first,
                data,
                last,
            });
            controller.doorbell(slot, 1);
        })?;
        let (code, _) = self.answer(TRANSFER_WAIT)?;
        if code == SUCCESS || code == SHORT_PACKET {
            return Some(());
        }
        // A refusal halts the endpoint, which is needed again: bring it back.
        let first_endpoint = slot << 24 | 1 << 16;
        let _ = self.execute(0, RESET_ENDPOINT << 10 | first_endpoint);
        let next = ring.address() | u64::from(ring.cycle);
        let _ = self.execute(next, SET_DEQUEUE << 10 | first_endpoint);
        None
    }

    /// Give back the slot of a device, and its frames.
    fn release(&mut self, slot: u32, work: Workspace) {
        // Frames of a slot that stays enabled are not used again.
        if !self.dead && self.execute(0, DISABLE_SLOT << 10 | slot << 24).is_some() {
            write64(phys_to_virt(self.dcbaa) + u64::from(slot) * 8, 0);
            self.keep(work);
        }
    }

    /// Set up the device at `place`, and keep its slot only if it is a keyboard
    /// or a hub: there are few slots.
    fn attach(&mut self, place: Place) -> Attached {
        let Some(work) = self.workspace() else {
            return Attached::Silent;
        };
        let Some(slot) = self.execute(0, ENABLE_SLOT << 10) else {
            self.keep(work);
            return Attached::Silent;
        };
        write64(phys_to_virt(self.dcbaa) + u64::from(slot) * 8, work.output);
        let device = self.describe(slot, place, work);
        let left = if device.is_some() {
            Attached::Left
        } else {
            Attached::Silent
        };
        match device {
            Some(Device::Keyboard(keyboard)) => {
                if self.add(keyboard) {
                    return Attached::Kept;
                }
                crate::kprintln!("[usb] port {place}: one keyboard too many, left alone");
            }
            Some(Device::Hub(found)) => {
                if let Some(free) = self.hubs.iter_mut().find(|hub| hub.is_none()) {
                    *free = Some(found);
                    crate::kprintln!("[usb] hub on port {place} with {} ports", found.ports);
                    return Attached::Kept;
                }
                crate::kprintln!("[usb] port {place}: one hub too many, left alone");
            }
            Some(Device::Other) | None => {}
        }
        self.release(slot, work);
        left
    }

    /// Give a keyboard to the tick. `false` when there is no room.
    fn add(&self, keyboard: Keyboard) -> bool {
        let place = keyboard.place;
        let added = with(self.index, |controller| {
            let Some(index) = controller.keyboards.iter().position(Option::is_none) else {
                return false;
            };
            let mut keyboard = keyboard;
            // Before the thread runs, reports are asked for when every device
            // is set up: until then no tick reads them.
            if THREADED.load(Ordering::Relaxed) {
                controller.ask(&mut keyboard);
            }
            controller.keyboards[index] = Some(keyboard);
            true
        })
        .unwrap_or(false);
        if added {
            crate::kprintln!(
                "[usb] keyboard on {:02x}:{:02x}.{} port {place}",
                self.at.bus,
                self.at.device,
                self.at.function
            );
        }
        added
    }

    /// Write the input context that names the slot, adding what `flags` says.
    fn write_slot(&self, input: u64, flags: u32, slot_words: [u32; 3]) {
        let words = phys_to_virt(input);
        write32(words, 0);
        write32(words + 4, flags);
        let at = words + self.context as u64;
        for (index, value) in (0u64..).zip(slot_words) {
            write32(at + index * 4, value);
        }
    }

    /// Address the device of `slot` and set it up if it is a keyboard or a hub.
    fn describe(&mut self, slot: u32, place: Place, work: Workspace) -> Option<Device> {
        let Workspace { input, buffer, .. } = work;
        let mut control = Ring::new(work.control);
        let size = self.context as u64;
        let words = phys_to_virt(input);
        let speed = place.speed;
        let mut packet: u32 = match speed {
            hub::HIGH_SPEED => 64,
            hub::SUPER_SPEED.. => 512,
            _ => 8,
        };
        // The slot and the first endpoint are added.
        self.write_slot(input, 0b11, place.slot_context(1));
        let endpoint = words + 2 * size;
        write32(endpoint + 4, 3 << 1 | 4 << 3 | packet << 16);
        write64(endpoint + 8, control.base | u64::from(CYCLE));
        write32(endpoint + 16, 8);
        self.execute(input, ADDRESS_DEVICE << 10 | slot << 24)?;
        // A device has 2 ms to take its address; some need more.
        pause(10);

        // The device descriptor's first bytes say the size of a packet.
        self.transfer(slot, &mut control, [0x80, 6, 0, 1, 0, 0, 8, 0], buffer, 8)?;
        let [.., class, _, _, said] = read_bytes::<8>(buffer);
        let said = u32::from(said);
        let said = if speed >= hub::SUPER_SPEED {
            1 << said.min(10)
        } else {
            said
        };
        if speed == hub::FULL_SPEED && said != packet && matches!(said, 8 | 16 | 32 | 64) {
            packet = said;
            write32(words + 4, 0b10);
            write32(endpoint + 4, 3 << 1 | 4 << 3 | packet << 16);
            self.execute(input, EVALUATE_CONTEXT << 10 | slot << 24)?;
        }
        // A USB 3 hub is two hubs: a keyboard, which is never SuperSpeed, is
        // behind the USB 2 one, which the controller sees on a port of its own.
        if class == hub::CLASS_HUB && speed >= hub::SUPER_SPEED {
            self.super_speed_hubs += 1;
            return Some(Device::Other);
        }

        // The configuration and what follows it.
        self.transfer(slot, &mut control, [0x80, 6, 0, 2, 0, 0, 9, 0], buffer, 9)?;
        let head = read_bytes::<9>(buffer);
        if class == hub::CLASS_HUB {
            self.transfer(slot, &mut control, [0, 9, head[5], 0, 0, 0, 0, 0], 0, 0)?;
            return self.describe_hub(slot, place, work, control);
        }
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
        let _ = self.transfer(
            slot,
            &mut control,
            [0x21, 0x0a, 0, 0, found.interface, 0, 0, 0],
            0,
            0,
        );

        let dci = u32::from(found.address & 0x0f) * 2 + 1;
        let ring = Ring::new(work.interrupt);
        // In microframes, as a power of two.
        let interval = match speed {
            hub::HIGH_SPEED.. => u32::from(found.interval.clamp(1, 16)) - 1,
            _ => (31 - (u32::from(found.interval.max(1)) * 8).leading_zeros()).clamp(3, 10),
        };
        for offset in (0..(u64::from(dci) + 2) * size).step_by(4) {
            write32(words + offset, 0);
        }
        self.write_slot(input, 1 | 1 << dci, place.slot_context(dci));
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

        Some(Device::Keyboard(Keyboard {
            place,
            work,
            gone: false,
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

    /// Tell the controller that `slot` is a hub, and power its ports.
    fn describe_hub(
        &mut self,
        slot: u32,
        place: Place,
        work: Workspace,
        mut control: Ring,
    ) -> Option<Device> {
        let Workspace { input, buffer, .. } = work;
        self.transfer(slot, &mut control, hub::get_hub_descriptor(16), buffer, 16)?;
        let found = hub::Hub::parse(&read_bytes::<16>(buffer))?;
        self.write_slot(input, 1, place.hub_context(found));
        self.execute(input, CONFIGURE_ENDPOINT << 10 | slot << 24)?;
        let ports = found.ports.min(hub::PORTS);
        for port in 1..=ports {
            let power = hub::set_port_feature(hub::PORT_POWER, port);
            self.transfer(slot, &mut control, power, 0, 0)?;
        }
        pause(u64::from(found.power_milliseconds) + DEBOUNCE);
        Some(Device::Hub(Hub {
            place,
            slot,
            work,
            control,
            ports,
            done: 0,
            tries: [0; hub::PORTS as usize + 1],
            backoff: [Backoff::NONE; hub::PORTS as usize + 1],
            failures: 0,
        }))
    }

    /// A request to the hub in `index`, whose ring moves with it.
    fn ask_hub(&mut self, index: usize, setup: [u8; 8], length: u16) -> Option<()> {
        let mut found = self.hubs[index]?;
        let buffer = found.work.buffer;
        let done = self.transfer(found.slot, &mut found.control, setup, buffer, length);
        self.hubs[index] = Some(found);
        done
    }

    fn port_status(&mut self, index: usize, port: u8) -> Option<PortStatus> {
        self.ask_hub(index, hub::get_port_status(port), 4)?;
        Some(PortStatus::parse(read_bytes::<4>(
            self.hubs[index]?.work.buffer,
        )))
    }

    /// Reset a port of a hub: the status of the device on it once it can be
    /// addressed.
    fn reset_hub_port(&mut self, index: usize, port: u8) -> Option<PortStatus> {
        let clear = hub::clear_port_feature(hub::C_PORT_RESET, port);
        self.ask_hub(index, clear, 0)?;
        self.ask_hub(index, hub::set_port_feature(hub::PORT_RESET, port), 0)?;
        let until = crate::clock::uptime_nanoseconds() + 500_000_000;
        let status = loop {
            pause(10);
            let status = self.port_status(index, port)?;
            if status.reset_ended() {
                break status;
            }
            if crate::clock::uptime_nanoseconds() >= until {
                return None;
            }
        };
        self.ask_hub(index, clear, 0)?;
        // The time a device has to recover from a reset.
        pause(10);
        status.enabled().then_some(status)
    }

    /// Look at the ports of the hub in `index`. `false` while one has a device
    /// still to be heard from.
    fn scan_hub(&mut self, index: usize) -> bool {
        let Some(found) = self.hubs[index] else {
            return true;
        };
        let mut settled = true;
        for port in 1..=found.ports {
            if self.dead {
                return true;
            }
            let Some(status) = self.port_status(index, port) else {
                // The hub may be gone: its own port says so. One that is still
                // there is stuck, its endpoint with a request it never ends.
                if let Some(hub) = self.hubs[index].as_mut() {
                    hub.failures += 1;
                    if hub.failures >= HUB_FAILURES && THREADED.load(Ordering::Relaxed) {
                        let place = hub.place;
                        self.set_up_again(place);
                    }
                }
                return false;
            };
            if let Some(hub) = self.hubs[index].as_mut() {
                hub.failures = 0;
            }
            // Gone by now, or replaced by a hub that was found in the round.
            let Some(mut this) = self.hubs[index].filter(|hub| hub.slot == found.slot) else {
                return false;
            };
            let bit = 1u16 << port;
            let Some(place) = this.place.child(this.slot as u8, port, hub::FULL_SPEED) else {
                continue;
            };
            if status.connection_changed() {
                let clear = hub::clear_port_feature(hub::C_PORT_CONNECTION, port);
                let _ = self.ask_hub(index, clear, 0);
            }
            if status.connection_changed() || !status.connected() {
                if this.done & bit != 0 {
                    self.remove(place);
                }
                if let Some(hub) = self.hubs[index].as_mut() {
                    hub.done &= !bit;
                    hub.tries[usize::from(port)] = 0;
                    if status.connection_changed() && status.connected() {
                        arrived(
                            &mut hub.backoff[usize::from(port)],
                            format_args!("{}.{port}", hub.place),
                        );
                    }
                    this = *hub;
                }
            }
            if !status.connected() || this.done & bit != 0 {
                continue;
            }
            if !this.backoff[usize::from(port)].ready(seconds()) {
                settled = false;
                continue;
            }
            if THREADED.load(Ordering::Relaxed) {
                pause(DEBOUNCE);
                // A plug bounces: what changed while it settled is no news.
                let Some(status) = self.port_status(index, port) else {
                    return false;
                };
                if status.connection_changed() {
                    let clear = hub::clear_port_feature(hub::C_PORT_CONNECTION, port);
                    let _ = self.ask_hub(index, clear, 0);
                }
                if !status.connected() {
                    settled = false;
                    continue;
                }
            }
            let attached = match self.reset_hub_port(index, port) {
                Some(status) => this
                    .place
                    .child(this.slot as u8, port, status.speed())
                    .map_or(Attached::Silent, |place| self.attach(place)),
                None => Attached::Silent,
            };
            // A device without a slot still answers at the address it was
            // given, which the next one on this hub may be given too.
            if attached != Attached::Kept {
                let disable = hub::clear_port_feature(hub::PORT_ENABLE, port);
                let _ = self.ask_hub(index, disable, 0);
            }
            let attached = attached != Attached::Silent;
            if let Some(hub) = self.hubs[index].as_mut() {
                let tries = &mut hub.tries[usize::from(port)];
                *tries = tries.saturating_add(1);
                if attached || THREADED.load(Ordering::Relaxed) && *tries >= ATTEMPTS {
                    if !attached {
                        crate::kprintln!(
                            "[usb] port {}.{port}: the device does not answer",
                            hub.place
                        );
                    }
                    hub.done |= bit;
                }
                settled &= attached;
            }
        }
        settled
    }

    /// Forget the device at `place` and everything behind it.
    fn remove(&mut self, place: Place) {
        for index in 0..KEYBOARDS {
            let gone = with(self.index, |controller| {
                let keyboard = controller.keyboards[index].as_mut()?;
                place.holds(keyboard.place).then(|| {
                    keyboard.gone = true;
                    (keyboard.slot, keyboard.work, keyboard.place)
                })
            })
            .flatten();
            let Some((slot, work, at)) = gone else {
                continue;
            };
            // The next tick lets go of its keys. Without one, it is dropped.
            let dropped = THREADED.load(Ordering::Relaxed)
                && wait(100, || {
                    with(self.index, |c| c.keyboards[index].is_none()) == Some(true)
                });
            if !dropped {
                with(self.index, |controller| controller.keyboards[index] = None);
            }
            crate::kprintln!("[usb] keyboard on port {at} unplugged");
            self.release(slot, work);
        }
        for index in 0..HUBS {
            let Some(found) = self.hubs[index].filter(|hub| place.holds(hub.place)) else {
                continue;
            };
            self.hubs[index] = None;
            crate::kprintln!("[usb] hub on port {} unplugged", found.place);
            self.release(found.slot, found.work);
        }
    }

    /// Forget the hub at `place` and what is behind it, and have its port
    /// reset and read as for a new device, in the next look.
    fn set_up_again(&mut self, place: Place) {
        crate::kprintln!("[usb] hub on port {place} does not answer: setting it up again");
        self.remove(place);
        if place.depth == 0 {
            let port = u32::from(place.root_port);
            self.set_done(port, false);
            self.tries[port as usize] = 0;
            return;
        }
        let above = 4 * (u32::from(place.depth) - 1);
        let port = (place.route >> above & 0xf) as u16;
        for hub in self.hubs.iter_mut().flatten() {
            if hub.place.depth + 1 == place.depth && hub.place.holds(place) {
                hub.done &= !(1 << port);
                hub.tries[usize::from(port)] = 0;
            }
        }
    }

    fn port(&self, port: u32) -> u64 {
        self.operational + PORTSC as u64 + u64::from(port - 1) * 0x10
    }

    fn is_done(&self, port: u32) -> bool {
        self.done[port as usize / 64] & 1 << (port % 64) != 0
    }

    fn set_done(&mut self, port: u32, done: bool) {
        let bit = 1 << (port % 64);
        if done {
            self.done[port as usize / 64] |= bit;
        } else {
            self.done[port as usize / 64] &= !bit;
        }
    }

    /// Reset every port with a device not dealt with yet, and set up what is on
    /// it; forget what was unplugged. `false` while a device is still to be
    /// heard from.
    fn scan(&mut self) -> bool {
        let mut settled = true;
        for port in 1..=self.ports {
            if self.dead {
                return true;
            }
            let at = self.port(port);
            let changed = read32(at) & PORT_CONNECT_CHANGE != 0;
            if changed {
                write32(at, PORT_POWER | PORT_CONNECT_CHANGE);
            }
            if changed || read32(at) & PORT_CONNECTED == 0 {
                if self.is_done(port) {
                    self.remove(Place::root(port as u8, 0));
                }
                self.set_done(port, false);
                self.tries[port as usize] = 0;
            }
            if changed && read32(at) & PORT_CONNECTED != 0 {
                arrived(&mut self.backoff[port as usize], format_args!("{port}"));
            }
            if read32(at) & PORT_CONNECTED == 0 || self.is_done(port) {
                continue;
            }
            if !self.backoff[port as usize].ready(seconds()) {
                settled = false;
                continue;
            }
            if THREADED.load(Ordering::Relaxed) {
                pause(DEBOUNCE);
            }
            write32(at, PORT_POWER | PORT_RESET);
            let enabled = wait(500, || {
                read32(at) & (PORT_RESET | PORT_ENABLED) == PORT_ENABLED
            });
            write32(at, PORT_POWER | (read32(at) & PORT_CHANGES));
            let attached = enabled && {
                pause(20);
                let speed = (read32(at) >> 10 & 0xf) as u8;
                self.attach(Place::root(port as u8, speed)) != Attached::Silent
            };
            let tries = &mut self.tries[port as usize];
            *tries = tries.saturating_add(1);
            // Not ready, perhaps: it is tried again.
            if attached || THREADED.load(Ordering::Relaxed) && *tries >= ATTEMPTS {
                if !attached {
                    crate::kprintln!("[usb] port {port}: the device does not answer");
                }
                self.set_done(port, true);
            }
            settled &= attached;
        }
        // One found in this round, behind another, is looked at in it too.
        for index in 0..HUBS {
            settled &= self.scan_hub(index);
        }
        settled
    }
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
fn setup(at: Function, index: usize, set_up: &mut Bus) -> Result<Controller, &'static str> {
    let Function {
        bus,
        device,
        function,
    } = at;
    pci::claim(identifier(at));
    start(at, index, set_up).inspect_err(|_| {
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
fn start(at: Function, index: usize, set_up: &mut Bus) -> Result<Controller, &'static str> {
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
        operational,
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
        awaited: None,
        answer: None,
    };
    set_up.index = index;
    set_up.at = at;
    set_up.operational = operational;
    set_up.ports = parameters >> 24;
    set_up.device = limited.then_some(identifier);
    set_up.context = if capabilities & 1 << 2 != 0 { 64 } else { 32 };
    set_up.wide = capabilities & 1 != 0;

    // Every slot the controller has: a device keeps one only if it is a keyboard
    // or a hub, and the array of 256 pointers is less than a frame.
    let slots = parameters & 0xff;
    write32(operational + CONFIG as u64, slots);
    let dcbaa = set_up.frame().ok_or(no_memory)?;
    // Memory the controller keeps for itself, if it asks for any.
    let scratch = (structural >> 27 & 0x1f) | (structural >> 21 & 0x1f) << 5;
    if scratch != 0 {
        if scratch as usize > FRAME_SIZE / 8 {
            return Err("it asks for too much memory");
        }
        let array = set_up.frame().ok_or(no_memory)?;
        for index in 0..u64::from(scratch) {
            let page = set_up.frame().ok_or(no_memory)?;
            write64(phys_to_virt(array) + index * 8, page);
        }
        write64(phys_to_virt(dcbaa), array);
    }
    write64(operational + DCBAAP as u64, dcbaa);
    set_up.dcbaa = dcbaa;
    controller.command = set_up.ring().ok_or(no_memory)?;
    write64(
        operational + CRCR as u64,
        controller.command.base | u64::from(CYCLE),
    );
    // One event ring of one segment.
    controller.events = set_up.frame().ok_or(no_memory)?;
    let table = set_up.frame().ok_or(no_memory)?;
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
    // SAFETY: the boot processor is alone until `watch`.
    let buses = unsafe { &mut *BUSES.0.get() };
    for (index, at) in found.into_iter().flatten().enumerate() {
        match setup(at, index, &mut buses[index]) {
            Ok(controller) => {
                let _guard = LOCK.lock();
                // SAFETY: the lock is held.
                unsafe { (*DRIVEN.0.get())[index] = Some(controller) };
            }
            Err(reason) => {
                buses[index].operational = 0;
                crate::kprintln!(
                    "[usb] controller {:02x}:{:02x}.{} not driven: {reason}",
                    at.bus,
                    at.device,
                    at.function
                );
            }
        }
    }
    let driven = buses.iter().filter(|bus| bus.driven()).count();
    if driven == 0 {
        crate::kprintln!("[usb] no keyboard: no controller could be driven");
        return;
    }
    let has_keyboard = |bus: &Bus| {
        with(bus.index, |controller| {
            controller.keyboards.iter().any(Option::is_some)
        }) == Some(true)
    };

    // Devices need a moment after power to be seen, and some need more than
    // that: look again for a while, until a keyboard has answered and no device
    // is left to hear from. The first keyboard may be the receiver of a mouse.
    pause(100);
    let until = crate::clock::uptime_nanoseconds() + SEARCH;
    loop {
        // A whole round each time: a port that takes long on one controller
        // leaves the others their turn.
        let mut settled = true;
        for bus in buses.iter_mut().filter(|bus| bus.driven()) {
            settled &= bus.scan();
        }
        let done = settled && buses.iter().filter(|bus| bus.driven()).any(has_keyboard);
        if done || crate::clock::uptime_nanoseconds() >= until {
            break;
        }
        pause(100);
    }

    if !buses.iter().filter(|bus| bus.driven()).any(has_keyboard) {
        let (mut devices, mut silent, mut hubs) = (0, 0, 0);
        for bus in buses.iter().filter(|bus| bus.driven()) {
            hubs += bus.super_speed_hubs + bus.hubs.iter().flatten().count() as u32;
            for port in 1..=bus.ports {
                if read32(bus.port(port)) & PORT_CONNECTED != 0 {
                    devices += 1;
                    silent += u32::from(!bus.is_done(port));
                }
            }
        }
        crate::kprintln!(
            "[usb] no keyboard: {driven} controller(s), {devices} device(s) on their ports, \
             {silent} not answering, {hubs} hub(s)"
        );
    }
    for bus in buses.iter().filter(|bus| bus.driven()) {
        with(bus.index, |controller| {
            for index in 0..KEYBOARDS {
                if let Some(mut keyboard) = controller.keyboards[index].take() {
                    controller.ask(&mut keyboard);
                    controller.keyboards[index] = Some(keyboard);
                }
            }
        });
    }
    READY.store(true, Ordering::Release);
}

/// Start the thread that sees what is plugged or unplugged from now on.
pub fn watch() {
    if !READY.load(Ordering::Acquire) {
        return;
    }
    if sched::spawn("usb", watcher).is_err() {
        crate::kprintln!("[usb] no thread: what is plugged in from now on is not seen");
    }
}

fn watcher(_: &'static str) {
    THREADED.store(true, Ordering::Relaxed);
    // SAFETY: only this thread reaches them from now on.
    let buses = unsafe { &mut *BUSES.0.get() };
    while !STOPPED.load(Ordering::Acquire) {
        pause(LOOK);
        for bus in buses.iter_mut().filter(|bus| bus.driven()) {
            bus.scan();
        }
    }
}
