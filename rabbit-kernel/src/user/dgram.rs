// SPDX-License-Identifier: GPL-2.0-only
//! Local datagram sockets: messages that keep their ends, to a name or to the
//! other socket of a pair. Each socket has room for a few, and a sender waits
//! when it is full.

use core::cell::UnsafeCell;

use alloc::boxed::Box;

use crate::sync::IrqSpinLock;

use super::errno::{EADDRINUSE, ECONNREFUSED, EINVAL, ENFILE, ENOMEM, ENOTCONN};
use super::fd::Name;

/// Sockets over the whole system.
const SOCKETS: usize = 16;
/// Messages that wait on one socket.
const QUEUED: usize = 8;
/// The longest message.
pub const MESSAGE: usize = 4096;

#[derive(Clone, Copy)]
struct Message {
    length: usize,
    from: Option<Name>,
    bytes: [u8; MESSAGE],
}

const EMPTY: Message = Message {
    length: 0,
    from: None,
    bytes: [0; MESSAGE],
};

/// Where `send` goes without an address.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Peer {
    None,
    Named(Name),
    /// The other socket of a pair.
    Socket(usize, u32),
}

struct Socket {
    name: Option<Name>,
    peer: Peer,
    /// Tells this socket from an earlier one in the same place.
    generation: u32,
    queue: Box<[Message]>,
    first: usize,
    count: usize,
}

struct Table {
    sockets: [Option<Socket>; SOCKETS],
    generation: u32,
}

struct Cell(UnsafeCell<Table>);

// SAFETY: only reached with `LOCK` held.
unsafe impl Sync for Cell {}

static TABLE: Cell = Cell(UnsafeCell::new(Table {
    sockets: [const { None }; SOCKETS],
    generation: 0,
}));
static LOCK: IrqSpinLock = IrqSpinLock::new("local datagrams");

fn with<R>(body: impl FnOnce(&mut Table) -> R) -> R {
    let _guard = LOCK.lock();
    // SAFETY: the lock is held.
    body(unsafe { &mut *TABLE.0.get() })
}

/// A new socket. Its queue is asked for outside the lock.
pub fn create() -> Result<usize, i64> {
    let mut queue = alloc::vec::Vec::new();
    queue.try_reserve_exact(QUEUED).map_err(|_| ENOMEM)?;
    queue.resize(QUEUED, EMPTY);
    let queue = queue.into_boxed_slice();
    with(|table| {
        let free = table
            .sockets
            .iter()
            .position(Option::is_none)
            .ok_or(ENFILE)?;
        table.generation = table.generation.wrapping_add(1);
        table.sockets[free] = Some(Socket {
            name: None,
            peer: Peer::None,
            generation: table.generation,
            queue,
            first: 0,
            count: 0,
        });
        Ok(free)
    })
}

/// Make `one` and `other` the two ends of a pair.
pub fn join(one: usize, other: usize) {
    with(|table| {
        let generation =
            |table: &Table, at: usize| table.sockets[at].as_ref().map_or(0, |s| s.generation);
        let (first, second) = (generation(table, one), generation(table, other));
        if let Some(socket) = &mut table.sockets[one] {
            socket.peer = Peer::Socket(other, second);
        }
        if let Some(socket) = &mut table.sockets[other] {
            socket.peer = Peer::Socket(one, first);
        }
    });
}

/// The last descriptor of `socket` is gone.
pub fn destroy(socket: usize) {
    let gone = with(|table| table.sockets[socket].take());
    // Its queue goes back outside the lock.
    drop(gone);
}

/// The name of `socket`.
pub fn name(socket: usize) -> Option<Name> {
    with(|table| table.sockets[socket].as_ref().and_then(|s| s.name))
}

/// Give `socket` a name. A path was made for this call, so whoever had it loses
/// it.
pub fn bind(socket: usize, name: Name) -> i64 {
    with(|table| {
        if table.sockets[socket]
            .as_ref()
            .is_none_or(|s| s.name.is_some())
        {
            return EINVAL;
        }
        for other in table.sockets.iter_mut().flatten() {
            if other.name == Some(name) {
                if name.bytes[0] == 0 {
                    return EADDRINUSE;
                }
                other.name = None;
            }
        }
        if let Some(socket) = &mut table.sockets[socket] {
            socket.name = Some(name);
        }
        0
    })
}

fn named(table: &Table, name: &Name) -> Option<usize> {
    table
        .sockets
        .iter()
        .position(|s| s.as_ref().is_some_and(|s| s.name == Some(*name)))
}

/// `connect`: where `send` goes from now on.
pub fn connect(socket: usize, name: Name) -> i64 {
    with(|table| {
        if named(table, &name).is_none() {
            return ECONNREFUSED;
        }
        if let Some(socket) = &mut table.sockets[socket] {
            socket.peer = Peer::Named(name);
        }
        0
    })
}

/// Queue `bytes` from `socket` to `to`, or to its peer. `None` when the
/// receiver has no room now.
pub fn send(socket: usize, to: Option<Name>, bytes: &[u8]) -> Option<i64> {
    with(|table| {
        let Some(sender) = &table.sockets[socket] else {
            return Some(EINVAL);
        };
        let (from, peer) = (sender.name, sender.peer);
        let target = match to {
            Some(name) => named(table, &name),
            None => match peer {
                Peer::None => return Some(ENOTCONN),
                Peer::Named(name) => named(table, &name),
                Peer::Socket(at, generation) => table.sockets[at]
                    .as_ref()
                    .is_some_and(|s| s.generation == generation)
                    .then_some(at),
            },
        };
        let Some(receiver) = target.and_then(|at| table.sockets[at].as_mut()) else {
            return Some(ECONNREFUSED);
        };
        if receiver.count == QUEUED {
            return None;
        }
        let at = (receiver.first + receiver.count) % QUEUED;
        let message = &mut receiver.queue[at];
        message.length = bytes.len();
        message.from = from;
        message.bytes[..bytes.len()].copy_from_slice(bytes);
        receiver.count += 1;
        Some(bytes.len() as i64)
    })
}

/// Take the oldest message into `buffer`, cut to it: how much was copied, how
/// long the message was and who sent it. `None` when there is none.
pub fn receive(
    socket: usize,
    buffer: &mut [u8],
    keep: bool,
) -> Option<(usize, usize, Option<Name>)> {
    with(|table| {
        let socket = table.sockets[socket].as_mut()?;
        if socket.count == 0 {
            return None;
        }
        let message = &socket.queue[socket.first];
        let count = message.length.min(buffer.len());
        buffer[..count].copy_from_slice(&message.bytes[..count]);
        let answer = (count, message.length, message.from);
        if !keep {
            socket.first = (socket.first + 1) % QUEUED;
            socket.count -= 1;
        }
        Some(answer)
    })
}

/// Whether a `receive` would not wait.
pub fn readable(socket: usize) -> bool {
    with(|table| table.sockets[socket].as_ref().is_some_and(|s| s.count != 0))
}
