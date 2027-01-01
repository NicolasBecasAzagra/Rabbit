// SPDX-License-Identifier: GPL-2.0-only
//! The part of `/proc` a program can read: files whose bytes are made when they
//! are read. `meminfo`, `stat`, `uptime`, `loadavg`, and `stat`, `cmdline` and `comm` of each process. It is
//! read only, and the policy sees its paths as it sees any other.

use core::cell::UnsafeCell;
use core::fmt::Write;
use core::sync::atomic::Ordering;

use alloc::vec::Vec;

use crate::percpu::{self, MAX_CPUS};

use super::cputime;
use super::process::{self, MAX_PROCESSES};
use crate::sync::IrqSpinLock;

/// A file of `/proc`.
#[derive(Clone, Copy)]
pub enum File {
    Meminfo,
    /// `/proc/stat`: the time of each processor.
    Processors,
    Uptime,
    LoadAverage,
    /// Of the process in a slot.
    Stat(usize),
    Cmdline(usize),
    Comm(usize),
}

/// The longest contents of a file.
pub const CAPACITY: usize = 5120;

// A line of `/proc/stat` takes less than 64 bytes.
const _: () = assert!((MAX_CPUS + 2) * 64 <= CAPACITY);

/// Bytes of a name, its NUL not counted, as on Linux.
const NAME: usize = 15;
/// Bytes of a command line that are kept.
const LINE: usize = 256;

/// The program a process runs.
#[derive(Clone, Copy)]
struct Command {
    name: [u8; NAME],
    name_length: usize,
    /// The arguments, each with its NUL.
    line: [u8; LINE],
    line_length: usize,
}

const NO_COMMAND: Command = Command {
    name: [0; NAME],
    name_length: 0,
    line: [0; LINE],
    line_length: 0,
};

struct Commands(UnsafeCell<[Command; MAX_PROCESSES]>);

// SAFETY: only reached through `commands`, which holds `LOCK`.
unsafe impl Sync for Commands {}

static COMMANDS: Commands = Commands(UnsafeCell::new([NO_COMMAND; MAX_PROCESSES]));
static LOCK: IrqSpinLock = IrqSpinLock::new("process commands");

fn commands<R>(body: impl FnOnce(&mut [Command; MAX_PROCESSES]) -> R) -> R {
    let _guard = LOCK.lock();
    // SAFETY: the lock is held for as long as the borrow lives.
    body(unsafe { &mut *COMMANDS.0.get() })
}

/// The running process now runs the program at `path` with `arguments`.
pub fn started(path: &[u8], arguments: &[&[u8]]) {
    let name = path.rsplit(|&byte| byte == b'/').next().unwrap_or(path);
    let mut command = NO_COMMAND;
    command.name_length = name.len().min(NAME);
    command.name[..command.name_length].copy_from_slice(&name[..command.name_length]);
    for argument in arguments {
        for &byte in argument.iter().chain(&[0]) {
            if command.line_length < LINE {
                command.line[command.line_length] = byte;
                command.line_length += 1;
            }
        }
    }
    commands(|all| all[process::current_slot()] = command);
}

/// A new process runs the program of its parent.
pub fn inherit(parent: usize, child: usize) {
    commands(|all| all[child] = all[parent]);
}

/// The names at the root of `/proc` and in the directory of a process, with
/// whether each is a directory.
pub fn entries(key: &[u8]) -> Vec<(Vec<u8>, bool)> {
    let mut found = Vec::new();
    if key == b"proc" {
        for name in [&b"loadavg"[..], b"meminfo", b"stat", b"uptime"] {
            found.push((name.to_vec(), false));
        }
        for slot in 0..MAX_PROCESSES {
            if process::summary(slot).is_some() {
                found.push((alloc::format!("{}", slot + 1).into_bytes(), true));
            }
        }
    } else {
        for name in [&b"stat"[..], b"cmdline", b"comm"] {
            found.push((name.to_vec(), false));
        }
    }
    found
}

/// `key` with `self` replaced by the number of the running process.
pub fn named(key: &[u8]) -> Vec<u8> {
    match key.strip_prefix(b"proc/self") {
        Some(rest) => {
            let mut named = alloc::format!("proc/{}", process::current_pid()).into_bytes();
            named.extend_from_slice(rest);
            named
        }
        None => key.to_vec(),
    }
}

/// What a key names in `/proc`.
pub enum Lookup {
    /// Not under `/proc`.
    Elsewhere,
    Directory,
    File(File),
    Missing,
}

pub fn lookup(key: &[u8]) -> Lookup {
    if key == b"proc" {
        return Lookup::Directory;
    }
    let Some(rest) = key.strip_prefix(b"proc/") else {
        return Lookup::Elsewhere;
    };
    let root = match rest {
        b"meminfo" => Some(File::Meminfo),
        b"stat" => Some(File::Processors),
        b"uptime" => Some(File::Uptime),
        b"loadavg" => Some(File::LoadAverage),
        _ => None,
    };
    if let Some(file) = root {
        return Lookup::File(file);
    }
    let mut parts = rest.split(|&byte| byte == b'/');
    let slot = match parts.next() {
        Some(b"self") => Some(process::current_slot()),
        Some(number) => core::str::from_utf8(number)
            .ok()
            .filter(|text| !text.starts_with(['0', '+']))
            .and_then(|text| text.parse::<usize>().ok())
            .and_then(|pid| pid.checked_sub(1)),
        None => None,
    };
    let Some(slot) = slot.filter(|&slot| process::summary(slot).is_some()) else {
        return Lookup::Missing;
    };
    match (parts.next(), parts.next()) {
        (None, _) => Lookup::Directory,
        (Some(b"stat"), None) => Lookup::File(File::Stat(slot)),
        (Some(b"cmdline"), None) => Lookup::File(File::Cmdline(slot)),
        (Some(b"comm"), None) => Lookup::File(File::Comm(slot)),
        _ => Lookup::Missing,
    }
}

/// The bytes of physical memory, and those no program has.
pub fn memory() -> (u64, u64) {
    let (total, free) =
        crate::memory::with(|manager| (manager.ram_frames(), manager.free_frames()))
            .unwrap_or((0, 0));
    let size = rabbit_mm::FRAME_SIZE as u64;
    (
        total as u64 * size,
        (free as u64 + crate::memory::cached_frames()) * size,
    )
}

/// Text in a fixed buffer. What does not fit is left out.
struct Text<'a> {
    bytes: &'a mut [u8; CAPACITY],
    length: usize,
}

impl Text<'_> {
    fn bytes(&mut self, bytes: &[u8]) {
        let count = bytes.len().min(self.bytes.len() - self.length);
        self.bytes[self.length..self.length + count].copy_from_slice(&bytes[..count]);
        self.length += count;
    }
}

impl Write for Text<'_> {
    fn write_str(&mut self, text: &str) -> core::fmt::Result {
        self.bytes(text.as_bytes());
        Ok(())
    }
}

/// The line of `/proc/<pid>/stat`: 52 fields, zero where Rabbit keeps no
/// figure. A process that is not the caller and has not ended reads as sleeping.
fn stat(text: &mut Text<'_>, slot: usize) {
    let Some(process) = process::summary(slot) else {
        return;
    };
    let state = match () {
        () if process.zombie => 'Z',
        () if process.stopped => 'T',
        () if slot == process::current_slot() => 'R',
        () => 'S',
    };
    let command = commands(|all| all[slot]);
    let pid = slot + 1;
    let _ = write!(text, "{pid} (");
    text.bytes(&command.name[..command.name_length]);
    // Group, session and terminal, then the flags and the fault and time counts.
    let _ = write!(
        text,
        ") {state} {} {} {} 0 -1",
        process.parent, process.group, process.session
    );
    // The faults are not counted. Then the time in hundredths of a second, and
    // that of the children, which is not added up.
    let (user, system) = cputime::process(slot);
    let _ = write!(
        text,
        " 0 0 0 0 0 {} {} 0 0",
        user / cputime::PER_HUNDREDTH,
        system / cputime::PER_HUNDREDTH
    );
    let nice = process::nice_of(slot);
    let _ = write!(text, " {} {nice} {}", 20 + nice, process.threads);
    for _ in 21..=52 {
        text.bytes(b" 0");
    }
    text.bytes(b"\n");
}

/// Hundredths of a second since boot, and of all the processors how many, with
/// what each spent in programs, in the kernel and idle.
fn processors(mut each: impl FnMut(usize, [u64; 3])) -> (u64, [u64; 3]) {
    let elapsed = crate::clock::uptime_nanoseconds() / 10_000_000;
    let mut sum = [0; 3];
    for index in 0..MAX_CPUS {
        let online = percpu::get(index).is_some_and(|cpu| cpu.online.load(Ordering::Acquire));
        if !online {
            continue;
        }
        let (user, system) = cputime::processor(index);
        let (user, system) = (
            user / cputime::PER_HUNDREDTH,
            system / cputime::PER_HUNDREDTH,
        );
        let remainder = elapsed.saturating_sub(user + system);
        let times = [user, system, cputime::idle(index, remainder)];
        for (total, time) in sum.iter_mut().zip(times) {
            *total += time;
        }
        each(index, times);
    }
    (elapsed, sum)
}

/// `/proc/stat`: a line of all the processors, one of each, and when the machine
/// started. What is not counted is left out.
fn processor_stat(text: &mut Text<'_>) {
    let line = |text: &mut Text<'_>, index: usize, [user, system, idle]: [u64; 3]| {
        let _ = write!(text, "cpu{index}");
        let _ = writeln!(text, " {user} 0 {system} {idle} 0 0 0 0 0 0");
    };
    let (_, sum) = processors(|_, _| {});
    // Two spaces after the name of the sum, as Linux writes it.
    text.bytes(b"cpu ");
    let [user, system, idle] = sum;
    let _ = writeln!(text, " {user} 0 {system} {idle} 0 0 0 0 0 0");
    processors(|index, times| line(text, index, times));
    let (seconds, _) = crate::clock::wall_now();
    let up = crate::clock::uptime_nanoseconds() / 1_000_000_000;
    let _ = writeln!(text, "btime {}", seconds.saturating_sub(up));
}

/// Copy the contents of `file` from `offset` into `out` and say how many bytes.
pub fn read(file: File, offset: usize, out: &mut [u8]) -> usize {
    let mut bytes = [0; CAPACITY];
    let mut text = Text {
        bytes: &mut bytes,
        length: 0,
    };
    match file {
        File::Stat(slot) => stat(&mut text, slot),
        File::Processors => processor_stat(&mut text),
        File::LoadAverage => {
            for load in super::load::averages() {
                let _ = write!(
                    text,
                    "{}.{:02} ",
                    load / super::load::ONE,
                    load % super::load::ONE * 100 / super::load::ONE
                );
            }
            // How many run now of how many there are, and the last one made,
            // for which the caller stands: they are not numbered in order.
            let processes = (0..MAX_PROCESSES)
                .filter(|&slot| process::summary(slot).is_some())
                .count();
            let _ = writeln!(
                text,
                "{}/{processes} {}",
                crate::sched::busy_threads(),
                process::current_pid()
            );
        }
        File::Uptime => {
            // Seconds, and the idle time of all the processors together.
            let (elapsed, [_, _, idle]) = processors(|_, _| {});
            let _ = writeln!(
                text,
                "{}.{:02} {}.{:02}",
                elapsed / 100,
                elapsed % 100,
                idle / 100,
                idle % 100
            );
        }
        File::Cmdline(slot) => {
            // A process that ended has no memory left to hold its arguments.
            if process::summary(slot).is_some_and(|process| !process.zombie) {
                let command = commands(|all| all[slot]);
                text.bytes(&command.line[..command.line_length]);
            }
        }
        File::Comm(slot) => {
            if process::summary(slot).is_some() {
                let command = commands(|all| all[slot]);
                text.bytes(&command.name[..command.name_length]);
                text.bytes(b"\n");
            }
        }
        File::Meminfo => {
            let (total, free) = memory();
            // Every number has the same width, so the length does not change
            // between the reads of one file.
            for (name, value) in [
                ("MemTotal:", total),
                ("MemFree:", free),
                ("MemAvailable:", free),
                ("Buffers:", 0),
                ("Cached:", 0),
                ("SwapTotal:", 0),
                ("SwapFree:", 0),
                ("Shmem:", 0),
                ("SReclaimable:", 0),
            ] {
                let _ = writeln!(text, "{name:<16}{:>8} kB", value / 1024);
            }
        }
    }
    let length = text.length;
    let rest = bytes[..length].get(offset..).unwrap_or(&[]);
    let count = rest.len().min(out.len());
    out[..count].copy_from_slice(&rest[..count]);
    count
}
