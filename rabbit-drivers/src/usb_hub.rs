// SPDX-License-Identifier: GPL-2.0-only
//! What the driver of a USB hub computes, apart from the controller: where a
//! device behind hubs is, what its slot context says of that, and the requests
//! and answers of the hub class (USB 2.0, chapter 11; xHCI 1.2, 6.2.2).

use core::fmt;

/// Speeds as the port registers of xHCI number them, and as a slot context does.
pub const FULL_SPEED: u8 = 1;
pub const LOW_SPEED: u8 = 2;
pub const HIGH_SPEED: u8 = 3;
pub const SUPER_SPEED: u8 = 4;

/// Class code of a hub in its device descriptor.
pub const CLASS_HUB: u8 = 9;

/// Hubs a device can be behind: the route string has four bits for each.
pub const DEPTH: u8 = 5;
/// The highest port of a hub that a route string can name.
pub const PORTS: u8 = 15;

/// Port features (USB 2.0, table 11-17).
pub const PORT_ENABLE: u8 = 1;
pub const PORT_RESET: u8 = 4;
pub const PORT_POWER: u8 = 8;
pub const C_PORT_CONNECTION: u8 = 16;
pub const C_PORT_RESET: u8 = 20;

/// GET_DESCRIPTOR of the hub descriptor, type 0x29.
pub fn get_hub_descriptor(length: u16) -> [u8; 8] {
    let [low, high] = length.to_le_bytes();
    [0xa0, 6, 0, 0x29, 0, 0, low, high]
}

/// GET_STATUS of a port: four bytes.
pub fn get_port_status(port: u8) -> [u8; 8] {
    [0xa3, 0, 0, 0, port, 0, 4, 0]
}

pub fn set_port_feature(feature: u8, port: u8) -> [u8; 8] {
    [0x23, 3, feature, 0, port, 0, 0, 0]
}

pub fn clear_port_feature(feature: u8, port: u8) -> [u8; 8] {
    [0x23, 1, feature, 0, port, 0, 0, 0]
}

/// What the driver needs of a hub descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hub {
    /// Downstream ports.
    pub ports: u8,
    /// TT Think Time, bits 6:5 of wHubCharacteristics.
    pub think_time: u8,
    /// From the power of a port being switched on until it is good.
    pub power_milliseconds: u16,
}

impl Hub {
    pub fn parse(bytes: &[u8]) -> Option<Hub> {
        match *bytes {
            [_, 0x29, ports, low, _, power, ..] if ports != 0 => Some(Hub {
                ports,
                think_time: low >> 5 & 3,
                power_milliseconds: u16::from(power) * 2,
            }),
            _ => None,
        }
    }
}

/// The answer to GET_STATUS of a port: wPortStatus and wPortChange.
#[derive(Clone, Copy, Debug)]
pub struct PortStatus {
    status: u16,
    change: u16,
}

impl PortStatus {
    pub fn parse(bytes: [u8; 4]) -> PortStatus {
        PortStatus {
            status: u16::from_le_bytes([bytes[0], bytes[1]]),
            change: u16::from_le_bytes([bytes[2], bytes[3]]),
        }
    }

    pub fn connected(self) -> bool {
        self.status & 1 != 0
    }

    pub fn enabled(self) -> bool {
        self.status & 1 << 1 != 0
    }

    /// Something was plugged or unplugged since the change was last cleared.
    pub fn connection_changed(self) -> bool {
        self.change & 1 != 0
    }

    pub fn reset_ended(self) -> bool {
        self.change & 1 << 4 != 0
    }

    /// The speed of the device, which is known once the port was reset.
    pub fn speed(self) -> u8 {
        if self.status & 1 << 9 != 0 {
            LOW_SPEED
        } else if self.status & 1 << 10 != 0 {
            HIGH_SPEED
        } else {
            FULL_SPEED
        }
    }
}

/// Where a device is: a port of the controller, and the ports of the hubs from
/// there to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub root_port: u8,
    /// Four bits for each hub on the way, the one nearest the controller lowest.
    pub route: u32,
    /// Hubs on the way.
    pub depth: u8,
    pub speed: u8,
    /// For a low or full speed device: the slot of the high speed hub that
    /// translates for it, and the port of that hub the way goes through.
    pub translator: Option<(u8, u8)>,
}

impl Place {
    /// A device on a port of the controller itself.
    pub fn root(port: u8, speed: u8) -> Place {
        Place {
            root_port: port,
            route: 0,
            depth: 0,
            speed,
            translator: None,
        }
    }

    /// The place of a device on `port` of the hub at this place, which has
    /// `slot`. `None` when the route string cannot name it.
    pub fn child(self, slot: u8, port: u8, speed: u8) -> Option<Place> {
        if self.depth >= DEPTH || port == 0 || port > PORTS {
            return None;
        }
        let translator = match speed {
            FULL_SPEED | LOW_SPEED if self.speed == HIGH_SPEED => Some((slot, port)),
            // Behind a full speed hub, the translator is the one of that hub.
            FULL_SPEED | LOW_SPEED => self.translator,
            _ => None,
        };
        Some(Place {
            root_port: self.root_port,
            route: self.route | u32::from(port) << (4 * self.depth),
            depth: self.depth + 1,
            speed,
            translator,
        })
    }

    /// Whether `other` is this place or behind it.
    pub fn holds(self, other: Place) -> bool {
        let mask = (1u32 << (4 * self.depth)) - 1;
        self.root_port == other.root_port
            && other.depth >= self.depth
            && other.route & mask == self.route
    }

    /// The first three words of a slot context whose last endpoint context is
    /// number `entries`.
    pub fn slot_context(self, entries: u32) -> [u32; 3] {
        let (slot, port) = self.translator.unwrap_or((0, 0));
        [
            self.route | u32::from(self.speed) << 20 | entries << 27,
            u32::from(self.root_port) << 16,
            u32::from(slot) | u32::from(port) << 8,
        ]
    }

    /// The same for a hub. Only a high speed one has a think time. Multi-TT
    /// stays off: its interface is never selected.
    pub fn hub_context(self, hub: Hub) -> [u32; 3] {
        let [mut first, mut second, mut third] = self.slot_context(1);
        first |= 1 << 26;
        second |= u32::from(hub.ports) << 24;
        if self.speed == HIGH_SPEED {
            third |= u32::from(hub.think_time) << 16;
        }
        [first, second, third]
    }
}

/// The port of the controller, then the port of each hub: `3.1.2`.
impl fmt::Display for Place {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "{}", self.root_port)?;
        for hub in 0..self.depth {
            write!(out, ".{}", self.route >> (4 * hub) & 0xf)?;
        }
        Ok(())
    }
}

/// Arrivals on a port that are set up at once.
const AT_ONCE: u8 = 4;
/// The longest a device that keeps arriving is made to wait, in seconds.
const LONGEST: u32 = 30;
/// Seconds without an arrival after which a port is forgiven.
const STABLE: u32 = 60;

/// How long a port whose device keeps coming back is left before it is set up:
/// a loose plug or a failing device would take all the time of the setup.
#[derive(Clone, Copy, Debug)]
pub struct Backoff {
    arrivals: u8,
    /// When the last one was, in seconds since the boot.
    last: u32,
}

impl Backoff {
    pub const NONE: Backoff = Backoff {
        arrivals: 0,
        last: 0,
    };

    /// Something arrived on the port at `now`.
    pub fn arrived(&mut self, now: u32) {
        if now.wrapping_sub(self.last) >= STABLE {
            self.arrivals = 0;
        }
        self.arrivals = self.arrivals.saturating_add(1);
        self.last = now;
    }

    /// Seconds from the last arrival until the port is to be set up: none for
    /// the first ones, then 1, 2, 4 and so on.
    pub fn delay(self) -> u32 {
        match self.arrivals.checked_sub(AT_ONCE + 1) {
            Some(over) => (1u32 << over.min(5)).min(LONGEST),
            None => 0,
        }
    }

    pub fn ready(self, now: u32) -> bool {
        now.wrapping_sub(self.last) >= self.delay()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::format;

    #[test]
    fn route_string_and_name() {
        let first = Place::root(3, HIGH_SPEED).child(1, 2, HIGH_SPEED).unwrap();
        let second = first.child(2, 7, FULL_SPEED).unwrap();
        assert_eq!((first.route, second.route), (0x2, 0x72));
        assert_eq!(format!("{second}"), "3.2.7");
    }

    #[test]
    fn no_place_past_five_hubs_or_port_fifteen() {
        let mut place = Place::root(1, FULL_SPEED);
        for _ in 0..DEPTH {
            place = place.child(1, 15, FULL_SPEED).unwrap();
        }
        assert_eq!(place.route, 0xf_ffff);
        assert_eq!(place.child(1, 1, FULL_SPEED), None);
        assert_eq!(Place::root(1, FULL_SPEED).child(1, 16, FULL_SPEED), None);
    }

    #[test]
    fn the_translator_is_the_last_high_speed_hub() {
        let high = Place::root(1, HIGH_SPEED);
        let full = high.child(5, 3, FULL_SPEED).unwrap();
        assert_eq!(full.translator, Some((5, 3)));
        // A low speed keyboard behind that full speed hub.
        let low = full.child(6, 2, LOW_SPEED).unwrap();
        assert_eq!(low.translator, Some((5, 3)));
        assert_eq!(low.slot_context(3)[2], 5 | 3 << 8);
        assert_eq!(high.child(5, 1, HIGH_SPEED).unwrap().translator, None);
        // Without a high speed hub there is nothing to translate.
        let plain = Place::root(1, FULL_SPEED).child(5, 1, LOW_SPEED).unwrap();
        assert_eq!(plain.translator, None);
    }

    #[test]
    fn hub_fields_of_the_slot_context() {
        let hub = Hub::parse(&[9, 0x29, 4, 0x69, 0, 50, 0, 0, 0xff]).unwrap();
        assert_eq!((hub.ports, hub.think_time), (4, 3));
        assert_eq!(hub.power_milliseconds, 100);
        let [first, second, third] = Place::root(2, HIGH_SPEED).hub_context(hub);
        assert_eq!(first, 1 << 27 | 1 << 26 | 3 << 20);
        assert_eq!(second, 4 << 24 | 2 << 16);
        assert_eq!(third, 3 << 16);
        assert_eq!(Place::root(2, FULL_SPEED).hub_context(hub)[2], 0);
        assert_eq!(Hub::parse(&[9, 0x2a, 4, 0, 0, 0]), None);
    }

    #[test]
    fn what_is_behind_a_hub() {
        let hub = Place::root(2, HIGH_SPEED).child(1, 1, HIGH_SPEED).unwrap();
        let below = hub.child(2, 4, FULL_SPEED).unwrap();
        assert!(hub.holds(hub) && hub.holds(below) && !below.holds(hub));
        assert!(!hub.holds(Place::root(2, HIGH_SPEED)));
        assert!(!hub.holds(Place::root(3, HIGH_SPEED)));
        assert!(Place::root(2, HIGH_SPEED).holds(below));
    }

    #[test]
    fn a_device_that_keeps_arriving_waits_longer() {
        let mut port = Backoff::NONE;
        for now in 0..4 {
            port.arrived(now);
            assert!(port.ready(now));
        }
        let mut delays = [0; 7];
        for delay in &mut delays {
            port.arrived(10);
            *delay = port.delay();
        }
        assert_eq!(delays, [1, 2, 4, 8, 16, 30, 30]);
        assert!(!port.ready(39) && port.ready(40));
        // Left alone long enough, it starts over.
        port.arrived(10 + STABLE);
        assert_eq!(port.delay(), 0);
    }

    #[test]
    fn port_status() {
        let status = PortStatus::parse([0x03, 0x02, 0x11, 0]);
        assert!(status.connected() && status.enabled() && status.reset_ended());
        assert!(status.connection_changed());
        assert_eq!(status.speed(), LOW_SPEED);
        assert_eq!(PortStatus::parse([1, 4, 0, 0]).speed(), HIGH_SPEED);
        assert_eq!(PortStatus::parse([1, 1, 0, 0]).speed(), FULL_SPEED);
    }
}
