// SPDX-License-Identifier: GPL-2.0-only
//! The GUID partition table (UEFI specification 2.10, chapter 5), read and not
//! written.
//!
//! A disk that holds more than one thing starts with a protective MBR in sector 0,
//! a header in sector 1 and an array of entries after it. The kernel reads them to
//! find the partition that holds the model store: the one named `rabbit-models`.
//! A disk with no table is still a disk of one thing, which is how the first NVMe
//! disk of the project was made; the caller decides what to do then.
//!
//! The crate works on bytes and allocates nothing. The header and the array are
//! each protected by a CRC32 and both are checked, because a partition table that
//! fails its check is the sign of a disk that was cut short or written over, and
//! the kernel must not take a byte range from it.

#![cfg_attr(not(test), no_std)]
#![deny(unsafe_op_in_unsafe_fn)]

/// Bytes of a sector. A disk with larger blocks is read by sectors of this size.
pub const SECTOR: usize = 512;

/// The signature of the header: `EFI PART`.
pub const SIGNATURE: &[u8; 8] = b"EFI PART";

/// Bytes of the header the specification defines.
pub const HEADER_SIZE: usize = 92;

/// Most entries the reader accepts in an array.
pub const MAX_ENTRIES: u32 = 128;

/// Bytes of an entry the reader accepts (the specification asks for a multiple of 128).
pub const ENTRY_SIZE: usize = 128;

/// Units of the name of an entry.
pub const NAME_UNITS: usize = 36;

/// Why a table was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The sector does not start with `EFI PART`.
    BadSignature,
    /// The size of the header is not one the specification allows.
    BadHeaderSize,
    /// The CRC32 of the header does not match.
    BadHeaderChecksum,
    /// The CRC32 of the array of entries does not match.
    BadEntriesChecksum,
    /// The array has more entries than the reader takes, or entries of another size.
    UnsupportedEntries,
    /// The bytes are fewer than the structure needs.
    Truncated,
}

/// The CRC32 of the specification: the polynomial `0xEDB88320`, reflected, with the
/// start and the end inverted (the one of zlib).
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn le32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn le64(bytes: &[u8], at: usize) -> u64 {
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(raw)
}

/// The header of the table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    /// Sector of this header.
    pub current_lba: u64,
    /// Sector of the other copy of the header.
    pub backup_lba: u64,
    /// First sector that a partition may use.
    pub first_usable: u64,
    /// Last sector that a partition may use.
    pub last_usable: u64,
    /// Sector where the array of entries starts.
    pub entries_lba: u64,
    /// Number of entries in the array.
    pub entry_count: u32,
    /// Bytes of one entry.
    pub entry_size: u32,
    /// The CRC32 the header says the array has.
    pub entries_crc: u32,
}

impl Header {
    /// Parse the header from the sector that holds it, and check it.
    pub fn parse(sector: &[u8]) -> Result<Self, Error> {
        if sector.len() < HEADER_SIZE {
            return Err(Error::Truncated);
        }
        if &sector[..8] != SIGNATURE {
            return Err(Error::BadSignature);
        }
        let size = le32(sector, 12) as usize;
        if !(HEADER_SIZE..=sector.len()).contains(&size) {
            return Err(Error::BadHeaderSize);
        }
        // The checksum covers the header with its own field read as zero.
        let mut copy = [0u8; SECTOR];
        copy[..size].copy_from_slice(&sector[..size]);
        copy[16..20].fill(0);
        if crc32(&copy[..size]) != le32(sector, 16) {
            return Err(Error::BadHeaderChecksum);
        }
        let header = Self {
            current_lba: le64(sector, 24),
            backup_lba: le64(sector, 32),
            first_usable: le64(sector, 40),
            last_usable: le64(sector, 48),
            entries_lba: le64(sector, 72),
            entry_count: le32(sector, 80),
            entry_size: le32(sector, 84),
            entries_crc: le32(sector, 88),
        };
        if header.entry_count == 0
            || header.entry_count > MAX_ENTRIES
            || header.entry_size as usize != ENTRY_SIZE
        {
            return Err(Error::UnsupportedEntries);
        }
        Ok(header)
    }

    /// Bytes of the array of entries.
    pub fn entries_bytes(&self) -> usize {
        self.entry_count as usize * self.entry_size as usize
    }

    /// Check the array of entries against the header.
    pub fn check_entries(&self, entries: &[u8]) -> Result<(), Error> {
        let needed = self.entries_bytes();
        if entries.len() < needed {
            return Err(Error::Truncated);
        }
        if crc32(&entries[..needed]) != self.entries_crc {
            return Err(Error::BadEntriesChecksum);
        }
        Ok(())
    }

    /// The entry at `index` of a checked array, or `None` for a slot that is not
    /// used (a type of all zeros) or an index past the array.
    pub fn entry(&self, entries: &[u8], index: u32) -> Option<Entry> {
        if index >= self.entry_count {
            return None;
        }
        let at = index as usize * self.entry_size as usize;
        let raw = entries.get(at..at + ENTRY_SIZE)?;
        if raw[..16].iter().all(|&byte| byte == 0) {
            return None;
        }
        let mut name = [0u16; NAME_UNITS];
        for (unit, pair) in name
            .iter_mut()
            .zip(raw[56..56 + 2 * NAME_UNITS].chunks_exact(2))
        {
            *unit = u16::from_le_bytes([pair[0], pair[1]]);
        }
        Some(Entry {
            first_lba: le64(raw, 32),
            last_lba: le64(raw, 40),
            name,
        })
    }
}

/// One partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    /// First sector.
    pub first_lba: u64,
    /// Last sector, included.
    pub last_lba: u64,
    /// The name, in UTF-16 units, ended by a zero when it is shorter than the field.
    pub name: [u16; NAME_UNITS],
}

impl Entry {
    /// Whether the name is exactly `wanted` (ASCII).
    pub fn name_is(&self, wanted: &str) -> bool {
        let length = self
            .name
            .iter()
            .position(|&unit| unit == 0)
            .unwrap_or(NAME_UNITS);
        let wanted = wanted.as_bytes();
        length == wanted.len()
            && self.name[..length]
                .iter()
                .zip(wanted)
                .all(|(&unit, &byte)| unit == u16::from(byte))
    }

    /// First byte of the partition on the disk.
    pub fn start_bytes(&self) -> u64 {
        self.first_lba * SECTOR as u64
    }

    /// Bytes in the partition, or zero when the entry ends before it starts.
    pub fn length_bytes(&self) -> u64 {
        if self.last_lba < self.first_lba {
            return 0;
        }
        (self.last_lba - self.first_lba + 1) * SECTOR as u64
    }
}

/// Find the partition called `wanted` in a table, reading sectors through `read`.
///
/// `read(offset, buffer)` fills `buffer` from byte `offset` of the disk. Returns
/// `Ok(None)` when the disk has a table and no partition of that name, and
/// `Err(Error::BadSignature)` when it has no table at all, so the caller can tell a
/// disk of one thing from a disk of several.
pub fn find<E>(
    wanted: &str,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), E>,
) -> Result<Option<Entry>, FindError<E>> {
    let mut sector = [0u8; SECTOR];
    read(SECTOR as u64, &mut sector).map_err(FindError::Read)?;
    let header = Header::parse(&sector).map_err(FindError::Table)?;
    let mut entries = [0u8; MAX_ENTRIES as usize * ENTRY_SIZE];
    let needed = header.entries_bytes();
    read(header.entries_lba * SECTOR as u64, &mut entries[..needed]).map_err(FindError::Read)?;
    header
        .check_entries(&entries[..needed])
        .map_err(FindError::Table)?;
    for index in 0..header.entry_count {
        if let Some(entry) = header.entry(&entries[..needed], index) {
            if entry.name_is(wanted) {
                return Ok(Some(entry));
            }
        }
    }
    Ok(None)
}

/// Why [`find`] did not answer.
#[derive(Debug, PartialEq, Eq)]
pub enum FindError<E> {
    /// The disk could not be read.
    Read(E),
    /// The table is not valid.
    Table(Error),
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table with the partitions of `entries` as (first, last, name).
    fn disk(entries: &[(u64, u64, &str)]) -> Vec<u8> {
        let mut disk = vec![0u8; 40 * SECTOR];
        let mut array = vec![0u8; MAX_ENTRIES as usize * ENTRY_SIZE];
        for (index, (first, last, name)) in entries.iter().enumerate() {
            let at = index * ENTRY_SIZE;
            array[at..at + 16].copy_from_slice(&[0xAA; 16]);
            array[at + 32..at + 40].copy_from_slice(&first.to_le_bytes());
            array[at + 40..at + 48].copy_from_slice(&last.to_le_bytes());
            for (unit, character) in name.chars().enumerate() {
                let at = at + 56 + 2 * unit;
                array[at..at + 2].copy_from_slice(&(character as u16).to_le_bytes());
            }
        }
        let mut header = [0u8; SECTOR];
        header[..8].copy_from_slice(SIGNATURE);
        header[8..12].copy_from_slice(&0x0001_0000u32.to_le_bytes());
        header[12..16].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        header[24..32].copy_from_slice(&1u64.to_le_bytes());
        header[40..48].copy_from_slice(&34u64.to_le_bytes());
        header[48..56].copy_from_slice(&1000u64.to_le_bytes());
        header[72..80].copy_from_slice(&2u64.to_le_bytes());
        header[80..84].copy_from_slice(&MAX_ENTRIES.to_le_bytes());
        header[84..88].copy_from_slice(&(ENTRY_SIZE as u32).to_le_bytes());
        header[88..92].copy_from_slice(&crc32(&array).to_le_bytes());
        let crc = crc32(&header[..HEADER_SIZE]);
        header[16..20].copy_from_slice(&crc.to_le_bytes());
        disk[SECTOR..2 * SECTOR].copy_from_slice(&header);
        let end = 2 * SECTOR + array.len();
        disk.resize(end.max(disk.len()), 0);
        disk[2 * SECTOR..end].copy_from_slice(&array);
        disk
    }

    fn reader(disk: &[u8]) -> impl FnMut(u64, &mut [u8]) -> Result<(), ()> + '_ {
        move |offset, buffer| {
            let offset = offset as usize;
            let slice = disk.get(offset..offset + buffer.len()).ok_or(())?;
            buffer.copy_from_slice(slice);
            Ok(())
        }
    }

    #[test]
    fn the_crc32_is_the_one_of_zlib() {
        // The check value of the CRC-32/ISO-HDLC family.
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn a_partition_is_found_by_its_name() {
        let image = disk(&[(2048, 67_583, "ESP"), (67_584, 200_000, "rabbit-models")]);
        let entry = find("rabbit-models", reader(&image)).unwrap().unwrap();
        assert_eq!(entry.first_lba, 67_584);
        assert_eq!(entry.start_bytes(), 67_584 * 512);
        assert_eq!(entry.length_bytes(), (200_000 - 67_584 + 1) * 512);
        let esp = find("ESP", reader(&image)).unwrap().unwrap();
        assert_eq!(esp.first_lba, 2048);
        // A prefix or a longer name is not the name.
        assert_eq!(find("rabbit", reader(&image)).unwrap(), None);
        assert_eq!(find("rabbit-models-2", reader(&image)).unwrap(), None);
    }

    #[test]
    fn a_disk_without_a_table_says_so() {
        let blank = vec![0u8; 40 * SECTOR];
        assert_eq!(
            find("x", reader(&blank)),
            Err(FindError::Table(Error::BadSignature))
        );
    }

    #[test]
    fn a_table_that_fails_a_checksum_is_refused() {
        let mut image = disk(&[(2048, 4096, "rabbit-models")]);
        // A byte of the header.
        image[SECTOR + 50] ^= 1;
        assert_eq!(
            find("rabbit-models", reader(&image)),
            Err(FindError::Table(Error::BadHeaderChecksum))
        );
        // A byte of the array.
        let mut image = disk(&[(2048, 4096, "rabbit-models")]);
        image[2 * SECTOR + 32] ^= 1;
        assert_eq!(
            find("rabbit-models", reader(&image)),
            Err(FindError::Table(Error::BadEntriesChecksum))
        );
    }

    #[test]
    fn a_header_with_a_size_or_an_entry_size_it_does_not_take_is_refused() {
        let image = disk(&[(1, 2, "x")]);
        let mut header = image[SECTOR..2 * SECTOR].to_vec();
        header[12..16].copy_from_slice(&40u32.to_le_bytes());
        let crc = {
            let mut copy = header.clone();
            copy[16..20].fill(0);
            crc32(&copy[..40])
        };
        header[16..20].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(Header::parse(&header), Err(Error::BadHeaderSize));
        assert_eq!(Header::parse(&header[..50]), Err(Error::Truncated));
    }

    #[test]
    fn an_entry_that_ends_before_it_starts_has_no_bytes() {
        let entry = Entry {
            first_lba: 10,
            last_lba: 9,
            name: [0; NAME_UNITS],
        };
        assert_eq!(entry.length_bytes(), 0);
    }
}
