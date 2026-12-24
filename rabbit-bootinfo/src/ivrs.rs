// SPDX-License-Identifier: GPL-2.0-only
//! What the ACPI IVRS table of an AMD IOMMU says about particular devices: the
//! memory the firmware asks to keep reachable (the `IVMD` blocks), and the devices
//! whose accesses carry the identifier of another (the alias entries of the `IVHD`
//! blocks).
//!
//! The layout is the one of the AMD I/O Virtualization Technology (IOMMU)
//! specification and of the Linux driver (`struct ivmd_header`): type, flags,
//! length, the identifier of a device, an auxiliary identifier, eight reserved
//! bytes, the start of the range and its length.

/// Offset of the first block of the table: the ACPI header, `IVinfo` and eight
/// reserved bytes.
pub const BLOCKS: usize = 48;

/// Length of an `IVMD` block.
const IVMD_LENGTH: usize = 32;

/// Block types: every device, one device, a range of devices.
const IVMD_ALL: u8 = 0x20;
const IVMD_ONE: u8 = 0x21;
const IVMD_RANGE: u8 = 0x22;

/// Flags: identity map, may be read, may be written, exclusion range.
const FLAG_UNITY: u8 = 1 << 0;
const FLAG_READ: u8 = 1 << 1;
const FLAG_WRITE: u8 = 1 << 2;
const FLAG_EXCLUSION: u8 = 1 << 3;

/// A range of memory some devices must keep reaching at its own address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unity {
    /// First and last PCI identifier it is for.
    pub first: u16,
    pub last: u16,
    pub start: u64,
    pub length: u64,
    pub read: bool,
    pub write: bool,
}

impl Unity {
    /// `true` when the range is for `device`.
    pub const fn covers(&self, device: u16) -> bool {
        device >= self.first && device <= self.last
    }

    /// `true` when the range is for every device there can be.
    pub const fn is_for_all(&self) -> bool {
        self.first == 0 && self.last == u16::MAX
    }
}

fn word16(bytes: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        bytes.get(offset..offset + 2)?.try_into().ok()?,
    ))
}

fn word64(bytes: &[u8], offset: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        bytes.get(offset..offset + 8)?.try_into().ok()?,
    ))
}

/// The range one block describes, or `None` for a block that is none: another
/// type, too short, or one that asks for nothing.
fn unity(block: &[u8]) -> Option<Unity> {
    if block.len() < IVMD_LENGTH {
        return None;
    }
    let id = word16(block, 4)?;
    let (first, last) = match block[0] {
        IVMD_ALL => (0, u16::MAX),
        IVMD_ONE => (id, id),
        IVMD_RANGE => (id, word16(block, 6)?),
        _ => return None,
    };
    let flags = block[1];
    let exclusion = flags & FLAG_EXCLUSION != 0;
    if flags & FLAG_UNITY == 0 && !exclusion {
        return None;
    }
    let length = word64(block, 24)?;
    if length == 0 {
        return None;
    }
    Some(Unity {
        first,
        last,
        start: word64(block, 16)?,
        length,
        // An exclusion range is not translated at all, so it reads and writes.
        read: exclusion || flags & FLAG_READ != 0,
        write: exclusion || flags & FLAG_WRITE != 0,
    })
}

/// Devices whose accesses reach the unit with the identifier `source`: one behind a bridge
/// that signs its requests itself, for one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Alias {
    /// First and last PCI identifier it is about.
    pub first: u16,
    pub last: u16,
    /// Identifier the accesses carry.
    pub source: u16,
}

/// `IVHD` block types, and the length of the header of each before its entries.
const IVHD_HEADERS: [(u8, usize); 3] = [(0x10, 24), (0x11, 40), (0x40, 40)];
/// Device entries: the end of a range, one alias, the start of a range of aliases,
/// and the one whose length is in the entry.
const ENTRY_RANGE_END: u8 = 0x04;
const ENTRY_ALIAS: u8 = 0x42;
const ENTRY_ALIAS_RANGE: u8 = 0x43;
const ENTRY_ACPI_DEVICE: u8 = 0xf0;

/// Bytes of the device entry that starts `entries`, or `None` when it cannot be told: the two
/// top bits of the type give it, but for the entry of an ACPI device.
fn entry_length(entries: &[u8]) -> Option<usize> {
    let kind = *entries.first()?;
    match kind {
        ENTRY_ACPI_DEVICE => Some(22 + usize::from(*entries.get(21)?)),
        0..0xc0 => Some(4 << (kind >> 6)),
        _ => None,
    }
}

/// The aliases one block holds. `visit` is not called for a block that is not an `IVHD`.
fn block_aliases(block: &[u8], visit: &mut impl FnMut(Alias)) {
    let Some(&(_, header)) = IVHD_HEADERS
        .iter()
        .find(|(kind, _)| block.first() == Some(kind))
    else {
        return;
    };
    let mut entries = block.get(header..).unwrap_or(&[]);
    // A range of aliases is open: its first identifier and its source.
    let mut range: Option<(u16, u16)> = None;
    while let Some(length) = entry_length(entries) {
        let Some(entry) = entries.get(..length) else {
            return;
        };
        let device = word16(entry, 1);
        match (entry[0], device, word16(entry, 5)) {
            (ENTRY_ALIAS, Some(device), Some(source)) => visit(Alias {
                first: device,
                last: device,
                source,
            }),
            (ENTRY_ALIAS_RANGE, Some(device), Some(source)) => range = Some((device, source)),
            (ENTRY_RANGE_END, Some(last), _) => {
                if let Some((first, source)) = range.take() {
                    visit(Alias {
                        first,
                        last,
                        source,
                    });
                }
            }
            _ => {}
        }
        entries = &entries[length..];
    }
}

/// Call `visit` with every alias of an IVRS `table`. A block whose length does not make sense
/// ends the walk.
pub fn aliases(table: &[u8], mut visit: impl FnMut(Alias)) {
    let mut offset = BLOCKS;
    while let Some(length) = word16(table, offset + 2).map(usize::from) {
        let Some(block) = table.get(offset..offset + length).filter(|_| length >= 4) else {
            return;
        };
        block_aliases(block, &mut visit);
        offset += length;
    }
}

/// The unity ranges of an IVRS `table`, in order. A block whose length does not
/// make sense ends the list.
pub fn unity_ranges(table: &[u8]) -> impl Iterator<Item = Unity> + '_ {
    let mut offset = BLOCKS;
    core::iter::from_fn(move || {
        let length = usize::from(word16(table, offset + 2)?);
        if length < 4 {
            return None;
        }
        let block = table.get(offset..offset + length)?;
        offset += length;
        Some(unity(block))
    })
    .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ivmd(kind: u8, flags: u8, id: u16, aux: u16, start: u64, length: u64) -> Vec<u8> {
        let mut block = vec![kind, flags, 32, 0];
        block.extend_from_slice(&id.to_le_bytes());
        block.extend_from_slice(&aux.to_le_bytes());
        block.extend_from_slice(&[0; 8]);
        block.extend_from_slice(&start.to_le_bytes());
        block.extend_from_slice(&length.to_le_bytes());
        block
    }

    fn table(blocks: &[Vec<u8>]) -> Vec<u8> {
        let mut table = vec![0; BLOCKS];
        for block in blocks {
            table.extend_from_slice(block);
        }
        table
    }

    #[test]
    fn reads_the_ranges_and_who_they_are_for() {
        // An IVHD block before them is skipped by its length.
        let mut ivhd = vec![0x10, 0, 24, 0];
        ivhd.resize(24, 0);
        let bytes = table(&[
            ivhd,
            ivmd(0x20, 0x7, 0, 0, 0x1000, 0x2000),
            ivmd(0x21, 0x3, 0x28, 0, 0x8000, 0x1000),
            ivmd(0x22, 0x8, 0x100, 0x1ff, 0x9000, 0x1000),
        ]);
        let found: Vec<Unity> = unity_ranges(&bytes).collect();
        assert_eq!(found.len(), 3);
        assert!(found[0].is_for_all() && found[0].read && found[0].write);
        assert!(found[1].covers(0x28) && !found[1].covers(0x29));
        assert!(found[1].read && !found[1].write);
        assert!(found[2].covers(0x150) && !found[2].covers(0x200));
        assert!(found[2].read && found[2].write);
    }

    #[test]
    fn a_broken_or_empty_block_gives_nothing() {
        assert_eq!(unity_ranges(&table(&[vec![0x21, 1, 2, 0]])).count(), 0);
        assert_eq!(unity_ranges(&table(&[vec![0x21, 1, 200, 0]])).count(), 0);
        let no_flags = ivmd(0x21, 0, 8, 0, 0x1000, 0x1000);
        let no_length = ivmd(0x21, 7, 8, 0, 0x1000, 0);
        assert_eq!(unity_ranges(&table(&[no_flags, no_length])).count(), 0);
        assert_eq!(unity_ranges(&[0; 10]).count(), 0);
    }

    fn ivhd(entries: &[u8]) -> Vec<u8> {
        let mut block = vec![0x10, 0, 0, 0];
        block.resize(24, 0);
        block.extend_from_slice(entries);
        let length = (block.len() as u16).to_le_bytes();
        block[2..4].copy_from_slice(&length);
        block
    }

    fn found(bytes: &[u8]) -> Vec<Alias> {
        let mut found = Vec::new();
        aliases(bytes, |alias| found.push(alias));
        found
    }

    #[test]
    fn reads_the_aliases_of_one_device_and_of_a_range() {
        let entries = [
            // All devices, one selected: four bytes each, skipped.
            0x01, 0, 0, 0, 0x02, 0x08, 0, 0, // Device 0x0128 signs as 0x0100.
            0x42, 0x28, 0x01, 0, 0, 0x00, 0x01, 0,
            // Devices 0x0200 to 0x02ff sign as 0x0300.
            0x43, 0x00, 0x02, 0, 0, 0x00, 0x03, 0, 0x04, 0xff, 0x02, 0,
        ];
        let all = found(&table(&[
            ivmd(0x21, 3, 8, 0, 0x1000, 0x1000),
            ivhd(&entries),
        ]));
        assert_eq!(
            all,
            [
                Alias {
                    first: 0x0128,
                    last: 0x0128,
                    source: 0x0100
                },
                Alias {
                    first: 0x0200,
                    last: 0x02ff,
                    source: 0x0300
                },
            ]
        );
    }

    #[test]
    fn a_broken_entry_ends_its_block() {
        // Cut short, and an entry whose length cannot be told.
        assert!(found(&table(&[ivhd(&[0x42, 0x28, 0x01])])).is_empty());
        assert!(found(&table(&[ivhd(&[0xc8, 0, 0, 0, 0x42, 1, 0, 0, 0, 2, 0, 0])])).is_empty());
        assert!(found(&table(&[vec![0x10, 0, 0, 0]])).is_empty());
        assert!(found(&[0; 10]).is_empty());
    }
}
