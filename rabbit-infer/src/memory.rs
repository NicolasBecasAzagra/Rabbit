// SPDX-License-Identifier: GPL-2.0-only
//! Large buffers that can be refused, and the memory that is free for them.
//!
//! The programs are built with `panic = "abort"`, so an allocation that fails
//! inside `vec!` ends the process without a word: [`zeros`] returns an error
//! instead. An allocation that succeeds is no promise either, because the pages
//! are only taken when they are written, so [`Meter`] also compares what a
//! request needs with what `/proc/meminfo` says is free. Linux and the kernel of
//! Rabbit both have that file.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use crate::error::{Error, Result};

/// Left free for everything a session does not count: stacks, the buffers of a
/// request, the page tables.
const RESERVE: u64 = 16 << 20;

/// `len` default values, or an error when the allocator refuses them.
pub fn zeros<T: Clone + Default>(len: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|_| {
        let bytes = (len as u64).saturating_mul(core::mem::size_of::<T>() as u64);
        Error::new(format!(
            "runtime: not enough memory for a buffer of {} MiB",
            bytes >> 20
        ))
    })?;
    values.resize(len, T::default());
    Ok(values)
}

/// The free memory of the machine. The file is opened once, so that a program
/// can still ask after it gave up its right to open files, and what the program
/// keeps for itself beside the sessions.
#[derive(Debug, Default)]
pub struct Meter(Option<File>, u64);

impl Meter {
    /// Open `/proc/meminfo`. Without it nothing is refused.
    pub fn open() -> Self {
        Self(File::open("/proc/meminfo").ok(), 0)
    }

    /// Leave `bytes` more free than a session needs, from now on.
    pub fn keep(&mut self, bytes: u64) {
        self.1 = bytes;
    }

    /// Refuse `need` bytes (`None`: more than can be counted), and what is
    /// kept, when the machine does not have them. `what` names them.
    pub fn fits(&self, need: Option<u64>, what: &str) -> Result<()> {
        let need = need.map(|need| need.saturating_add(self.1));
        fits(need, self.available(), what)
    }

    /// The bytes free for a program, when the system says.
    pub fn available(&self) -> Option<u64> {
        let mut file = self.0.as_ref()?;
        file.seek(SeekFrom::Start(0)).ok()?;
        let mut text = String::new();
        file.read_to_string(&mut text).ok()?;
        parse_available(&text)
    }
}

/// The `MemAvailable` line of `/proc/meminfo`, in bytes.
fn parse_available(text: &str) -> Option<u64> {
    text.lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?
        .trim()
        .strip_suffix(" kB")?
        .trim()
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}

/// Refuse `need` bytes (`None`: more than can be counted) that the machine does
/// not have. `what` names them in the error.
fn fits(need: Option<u64>, available: Option<u64>, what: &str) -> Result<()> {
    let need = need.unwrap_or(u64::MAX);
    match available {
        Some(free) if need.saturating_add(RESERVE) > free => Err(Error::new(format!(
            "runtime: not enough memory: {what} needs {} MiB and {} MiB are free",
            need.saturating_add(RESERVE).div_ceil(1 << 20),
            free >> 20
        ))),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_free_memory_is_the_available_line() {
        let text = "MemTotal:   900 kB\nMemFree:    100 kB\nMemAvailable:    512 kB\n";
        assert_eq!(parse_available(text), Some(512 * 1024));
        assert_eq!(parse_available("MemTotal: 900 kB\n"), None);
    }

    #[test]
    fn what_a_program_keeps_for_itself_is_not_given_to_a_session() {
        let path = std::env::temp_dir().join(format!("meminfo-{}", std::process::id()));
        std::fs::write(&path, "MemAvailable:    102400 kB\n").unwrap();
        let mut meter = Meter(File::open(&path).ok(), 0);
        std::fs::remove_file(&path).unwrap();
        assert!(meter.fits(Some(40 << 20), "x").is_ok());
        meter.keep(48 << 20);
        let error = meter.fits(Some(40 << 20), "x").unwrap_err();
        assert!(error.to_string().contains("needs 104 MiB"), "{error}");
    }

    #[test]
    fn what_does_not_fit_is_refused_with_both_numbers() {
        assert!(fits(Some(1 << 20), Some(64 << 20), "x").is_ok());
        assert!(fits(Some(1 << 40), None, "x").is_ok());
        let error = fits(Some(100 << 20), Some(64 << 20), "a context").unwrap_err();
        assert_eq!(
            error.to_string(),
            "runtime: not enough memory: a context needs 116 MiB and 64 MiB are free"
        );
        assert!(fits(None, Some(64 << 20), "x").is_err());
    }
}
