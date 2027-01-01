// SPDX-License-Identifier: GPL-2.0-only
//! Parsing of the Xen PVH `hvm_start_info` structure for Rabbit.
//!
//! This crate is intentionally free of hardware access and `unsafe` so it can
//! be unit-tested on the host.

#![cfg_attr(not(test), no_std)]
#![deny(unsafe_op_in_unsafe_fn)]
#![forbid(unsafe_code)]

pub mod ivrs;
pub mod screen;
pub mod uefi;

/// Magic value of `struct hvm_start_info` (`HVM_START_MAGIC`).
pub const HVM_START_MAGIC: u32 = 0x336e_c578;

/// Only version 1 of the PVH start info ABI is supported.
pub const HVM_START_INFO_VERSION: u32 = 1;

/// Layout of `struct hvm_start_info` from the Xen PVH ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HvmStartInfo {
    pub magic: u32,
    pub version: u32,
    pub flags: u32,
    pub nr_modules: u32,
    pub modlist_paddr: u64,
    pub cmdline_paddr: u64,
    pub rsdp_paddr: u64,
    pub memmap_paddr: u64,
    pub memmap_entries: u32,
    pub reserved: u32,
}

/// One entry of the PVH physical memory map.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HvmMemmapEntry {
    pub addr: u64,
    pub size: u64,
    pub kind: u32,
    pub reserved: u32,
}

/// One entry of the PVH module list.
///
/// A direct kernel boot hands the `-initrd` file over as a module: `paddr` and
/// `size` describe the bytes in RAM and `cmdline_paddr` points at an optional
/// NUL terminated string. QEMU names the initrd module `initrd`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HvmModule {
    pub paddr: u64,
    pub size: u64,
    pub cmdline_paddr: u64,
    pub reserved: u64,
}

impl HvmModule {
    /// End address (exclusive) of the module bytes, saturating on overflow.
    pub const fn end(&self) -> u64 {
        self.paddr.saturating_add(self.size)
    }
}

/// Memory map entry types defined by the PVH ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum MemmapKind {
    Ram = 1,
    Reserved = 2,
    Acpi = 3,
    Nvs = 4,
    Unusable = 5,
    Disabled = 6,
    Pmem = 7,
}

impl MemmapKind {
    /// Convert a raw PVH memory map type into a [`MemmapKind`].
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::Ram),
            2 => Some(Self::Reserved),
            3 => Some(Self::Acpi),
            4 => Some(Self::Nvs),
            5 => Some(Self::Unusable),
            6 => Some(Self::Disabled),
            7 => Some(Self::Pmem),
            _ => None,
        }
    }
}

impl HvmMemmapEntry {
    /// Decoded kind of this entry, or `None` for an unknown type.
    pub const fn kind(&self) -> Option<MemmapKind> {
        MemmapKind::from_raw(self.kind)
    }

    /// `true` when this entry describes usable RAM.
    pub const fn is_ram(&self) -> bool {
        matches!(self.kind(), Some(MemmapKind::Ram))
    }

    /// End address (exclusive) of this entry, saturating on overflow.
    pub const fn end(&self) -> u64 {
        self.addr.saturating_add(self.size)
    }
}

/// The arguments for the first program in a kernel command line: the words
/// after the first `--`, which is what Linux hands to init.
///
/// `cmdline` ends at its first NUL or at the end of the slice.
pub fn program_arguments(cmdline: &[u8]) -> impl Iterator<Item = &[u8]> {
    let end = cmdline.iter().position(|&byte| byte == 0);
    let mut words = cmdline[..end.unwrap_or(cmdline.len())]
        .split(u8::is_ascii_whitespace)
        .filter(|word| !word.is_empty());
    words.by_ref().find(|word| *word == b"--");
    words
}

/// Whether the command line has the word `rabbit.tty` before the arguments of
/// the program.
pub fn asks_for_terminal(cmdline: &[u8]) -> bool {
    let end = cmdline.iter().position(|&byte| byte == 0);
    cmdline[..end.unwrap_or(cmdline.len())]
        .split(u8::is_ascii_whitespace)
        .take_while(|word| *word != b"--")
        .any(|word| word == b"rabbit.tty")
}

/// The layout of the keyboard the word `rabbit.kbd=` names, if it is there
/// before the arguments of the program.
pub fn keyboard_layout(cmdline: &[u8]) -> Option<&[u8]> {
    let end = cmdline.iter().position(|&byte| byte == 0);
    cmdline[..end.unwrap_or(cmdline.len())]
        .split(u8::is_ascii_whitespace)
        .take_while(|word| *word != b"--")
        .find_map(|word| word.strip_prefix(b"rabbit.kbd="))
}

/// Whether the command line has `rabbit.iommu=off` before the arguments of the
/// program: the kernel then leaves the IOMMU as the firmware left it.
pub fn iommu_off(cmdline: &[u8]) -> bool {
    let end = cmdline.iter().position(|&byte| byte == 0);
    cmdline[..end.unwrap_or(cmdline.len())]
        .split(u8::is_ascii_whitespace)
        .take_while(|word| *word != b"--")
        .any(|word| word == b"rabbit.iommu=off")
}

/// Whether the command line has `rabbit.nvme=off` before the arguments of the
/// program: the kernel then leaves NVMe controllers alone.
pub fn nvme_off(cmdline: &[u8]) -> bool {
    let end = cmdline.iter().position(|&byte| byte == 0);
    cmdline[..end.unwrap_or(cmdline.len())]
        .split(u8::is_ascii_whitespace)
        .take_while(|word| *word != b"--")
        .any(|word| word == b"rabbit.nvme=off")
}

/// Whether the command line has `rabbit.log=full` before the arguments of the
/// program: the screen then shows the whole log of a boot into a shell too.
pub fn full_log(cmdline: &[u8]) -> bool {
    let end = cmdline.iter().position(|&byte| byte == 0);
    cmdline[..end.unwrap_or(cmdline.len())]
        .split(u8::is_ascii_whitespace)
        .take_while(|word| *word != b"--")
        .any(|word| word == b"rabbit.log=full")
}

/// What a screen that shows a short boot does with a line of the log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogLine {
    /// Detail for the serial line only.
    Detail,
    /// A problem or a word about the keyboard: shown.
    Notice,
    /// The boot failed: this line and all that follows is shown.
    Failure,
}

/// Classify one line of the log by the words the kernel writes problems with.
pub fn log_line(line: &[u8]) -> LogLine {
    let has = |word: &[u8]| line.windows(word.len()).any(|part| part == word);
    if [&b"FAILED"[..], b"KERNEL BUG", b"PANIC"]
        .iter()
        .any(|word| has(word))
    {
        return LogLine::Failure;
    }
    let notice = line.starts_with(b"[usb]")
        || line.starts_with(b"[tty]")
        || [&b"WARNING"[..], b"did not", b"does not", b"cannot"]
            .iter()
            .any(|word| has(word));
    if notice {
        LogLine::Notice
    } else {
        LogLine::Detail
    }
}

/// Whether the command line has `rabbit.x2apic=on` before the arguments of the
/// program. A switch for tests: the kernel then enters x2APIC mode itself, as
/// some firmware does before it hands over.
pub fn forces_x2apic(cmdline: &[u8]) -> bool {
    let end = cmdline.iter().position(|&byte| byte == 0);
    cmdline[..end.unwrap_or(cmdline.len())]
        .split(u8::is_ascii_whitespace)
        .take_while(|word| *word != b"--")
        .any(|word| word == b"rabbit.x2apic=on")
}

/// The word the UEFI loader gives the rate of the time stamp counter with.
const TSC_KHZ: &[u8] = b"rabbit.tsc_khz=";
/// Rates that are believed, in kHz: 50 MHz to 20 GHz.
const TSC_KHZ_RANGE: core::ops::RangeInclusive<u64> = 50_000..=20_000_000;

/// The rate of the time stamp counter in kHz, from the first `rabbit.tsc_khz=`
/// word before the arguments of the program, when it is a plausible one.
pub fn tsc_khz(cmdline: &[u8]) -> Option<u64> {
    let end = cmdline.iter().position(|&byte| byte == 0);
    let value = cmdline[..end.unwrap_or(cmdline.len())]
        .split(u8::is_ascii_whitespace)
        .take_while(|word| *word != b"--")
        .find_map(|word| word.strip_prefix(TSC_KHZ))?;
    let khz = core::str::from_utf8(value).ok()?.parse().ok()?;
    TSC_KHZ_RANGE.contains(&khz).then_some(khz)
}

/// Write the word [`tsc_khz`] reads, followed by a space, into `out`, and answer
/// its length. `None` when the rate is not plausible or does not fit.
pub fn write_tsc_word(khz: u64, out: &mut [u8]) -> Option<usize> {
    if !TSC_KHZ_RANGE.contains(&khz) {
        return None;
    }
    let mut digits = [0u8; 8];
    let mut first = digits.len();
    let mut left = khz;
    while left != 0 {
        first -= 1;
        digits[first] = b'0' + (left % 10) as u8;
        left /= 10;
    }
    let parts = [TSC_KHZ, &digits[first..], b" "];
    let mut length = 0;
    for part in parts {
        out.get_mut(length..length + part.len())?
            .copy_from_slice(part);
        length += part.len();
    }
    Some(length)
}

/// The word that says in which page the other processors start.
const AP_PAGE: &[u8] = b"rabbit.ap=";
/// The page used when no loader says otherwise.
pub const AP_PAGE_DEFAULT: u64 = 0x8000;

/// The page the other processors start in, from the first `rabbit.ap=` word
/// before the arguments of the program: hexadecimal, page aligned and below
/// 640 KiB. Zero says there is no such page. [`AP_PAGE_DEFAULT`] without the
/// word or with one that cannot be a page.
pub fn ap_page(cmdline: &[u8]) -> u64 {
    let end = cmdline.iter().position(|&byte| byte == 0);
    cmdline[..end.unwrap_or(cmdline.len())]
        .split(u8::is_ascii_whitespace)
        .take_while(|word| *word != b"--")
        .find_map(|word| word.strip_prefix(AP_PAGE))
        .and_then(|value| u64::from_str_radix(core::str::from_utf8(value).ok()?, 16).ok())
        .filter(|page| page.is_multiple_of(0x1000) && *page < 0xA_0000)
        .unwrap_or(AP_PAGE_DEFAULT)
}

/// Write the word [`ap_page`] reads, followed by a space, into `out`, and
/// answer its length. `None` when it does not fit.
pub fn write_ap_word(page: u64, out: &mut [u8]) -> Option<usize> {
    let mut digits = [0u8; 16];
    let mut first = digits.len();
    let mut left = page;
    loop {
        first -= 1;
        digits[first] = b"0123456789abcdef"[(left % 16) as usize];
        left /= 16;
        if left == 0 {
            break;
        }
    }
    let mut length = 0;
    for part in [AP_PAGE, &digits[first..], b" "] {
        out.get_mut(length..length + part.len())?
            .copy_from_slice(part);
        length += part.len();
    }
    Some(length)
}

/// Reasons why a start info block is rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParseError {
    /// The magic field does not contain [`HVM_START_MAGIC`].
    BadMagic { found: u32 },
    /// The PVH ABI version is not supported by this kernel.
    UnsupportedVersion(u32),
    /// The number of provided memory map entries does not match the header.
    MemmapCountMismatch { declared: u32, provided: usize },
    /// The number of provided module list entries does not match the header.
    ModuleCountMismatch { declared: u32, provided: usize },
}

/// A validated view over the PVH boot information.
#[derive(Clone, Copy, Debug)]
pub struct BootInfo<'a> {
    start: &'a HvmStartInfo,
    memmap: &'a [HvmMemmapEntry],
    modules: &'a [HvmModule],
}

impl<'a> BootInfo<'a> {
    /// Validate `start` and pair it with the already-mapped memory map and
    /// module list.
    pub fn parse(
        start: &'a HvmStartInfo,
        memmap: &'a [HvmMemmapEntry],
        modules: &'a [HvmModule],
    ) -> Result<Self, ParseError> {
        if start.magic != HVM_START_MAGIC {
            return Err(ParseError::BadMagic { found: start.magic });
        }
        if start.version != HVM_START_INFO_VERSION {
            return Err(ParseError::UnsupportedVersion(start.version));
        }
        if start.memmap_entries as usize != memmap.len() {
            return Err(ParseError::MemmapCountMismatch {
                declared: start.memmap_entries,
                provided: memmap.len(),
            });
        }
        if start.nr_modules as usize != modules.len() {
            return Err(ParseError::ModuleCountMismatch {
                declared: start.nr_modules,
                provided: modules.len(),
            });
        }
        Ok(Self {
            start,
            memmap,
            modules,
        })
    }

    /// The raw start info header.
    pub const fn start_info(&self) -> &'a HvmStartInfo {
        self.start
    }

    /// The full physical memory map.
    pub const fn memmap(&self) -> &'a [HvmMemmapEntry] {
        self.memmap
    }

    /// The modules the loader passed, in the order it listed them.
    pub const fn modules(&self) -> &'a [HvmModule] {
        self.modules
    }

    /// Iterator over the usable RAM regions.
    pub fn ram_regions(&self) -> impl Iterator<Item = &'a HvmMemmapEntry> + '_ {
        self.memmap.iter().filter(|entry| entry.is_ram())
    }

    /// Total size of usable RAM in bytes.
    pub fn total_ram(&self) -> u64 {
        self.ram_regions().map(|entry| entry.size).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn program_arguments_are_the_words_after_the_separator() {
        let words: std::vec::Vec<&[u8]> =
            program_arguments(b"console=ttyS0 -- 1  mmap+mlock\0 ignored").collect();
        assert_eq!(words, [b"1".as_slice(), b"mmap+mlock"]);
    }

    #[test]
    fn a_terminal_is_asked_for_by_a_word_of_the_kernel() {
        assert!(asks_for_terminal(b"console=ttyS0 rabbit.tty -- shell\0"));
        assert!(!asks_for_terminal(b"console=ttyS0 -- rabbit.tty\0"));
        assert!(!asks_for_terminal(b"rabbit.ttyx\0"));
    }

    #[test]
    fn the_iommu_is_turned_off_by_a_word_of_the_kernel() {
        assert!(iommu_off(b"rabbit.tty rabbit.iommu=off -- shell\0"));
        assert!(!iommu_off(b"rabbit.iommu=offx"));
        assert!(!iommu_off(b"-- rabbit.iommu=off"));
        assert!(full_log(b"rabbit.tty rabbit.log=full -- shell\0"));
        assert!(!full_log(b"rabbit.tty -- rabbit.log=full"));
        assert_eq!(log_line(b"SCHED wakeup FAILED: x"), LogLine::Failure);
        assert_eq!(
            log_line(b"SMP cpu 3 (APIC 3) did not start"),
            LogLine::Notice
        );
        assert_eq!(log_line(b"[usb] keyboard on port 1"), LogLine::Notice);
        assert_eq!(log_line(b"open failed: number=2"), LogLine::Detail);
        assert_eq!(log_line(b"T1 4"), LogLine::Detail);
        assert!(nvme_off(b"rabbit.tty rabbit.nvme=off -- shell\0"));
        assert!(!nvme_off(b"rabbit.nvme=offx -- rabbit.nvme=off"));
    }

    #[test]
    fn the_rate_of_the_counter_is_written_and_read() {
        let mut out = [0u8; 32];
        let length = write_tsc_word(2_995_200, &mut out).unwrap();
        assert_eq!(&out[..length], b"rabbit.tsc_khz=2995200 ");
        assert_eq!(tsc_khz(&out), Some(2_995_200));
        assert_eq!(write_tsc_word(2_995_200, &mut [0; 8]), None);
        assert_eq!(write_tsc_word(7, &mut out), None);
        for line in [
            &b"-- rabbit.tsc_khz=2995200"[..],
            b"rabbit.tsc_khz=0",
            b"rabbit.tsc_khz=99999999999",
            b"rabbit.tsc_khz=fast",
            b"",
        ] {
            assert_eq!(tsc_khz(line), None, "{line:?}");
        }
    }

    #[test]
    fn the_page_of_the_other_processors_is_written_and_read() {
        for page in [0, 0x1000, 0x9_f000] {
            let mut out = [0u8; 24];
            let length = write_ap_word(page, &mut out).unwrap();
            assert_eq!(ap_page(&out[..length]), page);
        }
        assert_eq!(write_ap_word(0x8000, &mut [0; 8]), None);
        for line in [
            &b""[..],
            b"-- rabbit.ap=1000",
            b"rabbit.ap=1001",
            b"rabbit.ap=a0000",
            b"rabbit.ap=low",
        ] {
            assert_eq!(ap_page(line), AP_PAGE_DEFAULT, "{line:?}");
        }
    }

    #[test]
    fn the_layout_of_the_keyboard_is_a_word_of_the_kernel() {
        assert_eq!(
            keyboard_layout(b"rabbit.tty rabbit.kbd=es -- shell\0"),
            Some(&b"es"[..])
        );
        assert_eq!(keyboard_layout(b"rabbit.tty -- rabbit.kbd=es"), None);
    }

    #[test]
    fn a_command_line_without_a_separator_has_no_program_arguments() {
        assert_eq!(program_arguments(b"panic=-1 --x").count(), 0);
        assert_eq!(program_arguments(b"").count(), 0);
    }

    fn start_info(memmap_entries: u32) -> HvmStartInfo {
        HvmStartInfo {
            magic: HVM_START_MAGIC,
            version: HVM_START_INFO_VERSION,
            flags: 0,
            nr_modules: 0,
            modlist_paddr: 0,
            cmdline_paddr: 0,
            rsdp_paddr: 0,
            memmap_paddr: 0x40,
            memmap_entries,
            reserved: 0,
        }
    }

    fn entry(addr: u64, size: u64, kind: u32) -> HvmMemmapEntry {
        HvmMemmapEntry {
            addr,
            size,
            kind,
            reserved: 0,
        }
    }

    fn module(paddr: u64, size: u64, cmdline_paddr: u64) -> HvmModule {
        HvmModule {
            paddr,
            size,
            cmdline_paddr,
            reserved: 0,
        }
    }

    #[test]
    fn layout_matches_pvh_abi() {
        assert_eq!(core::mem::size_of::<HvmStartInfo>(), 56);
        assert_eq!(core::mem::size_of::<HvmMemmapEntry>(), 24);
        assert_eq!(core::mem::size_of::<HvmModule>(), 32);
        assert_eq!(core::mem::align_of::<HvmStartInfo>(), 8);
        assert_eq!(core::mem::align_of::<HvmMemmapEntry>(), 8);
        assert_eq!(core::mem::align_of::<HvmModule>(), 8);
    }

    #[test]
    fn field_offsets_match_pvh_abi() {
        use core::mem::offset_of;
        assert_eq!(offset_of!(HvmStartInfo, magic), 0);
        assert_eq!(offset_of!(HvmStartInfo, version), 4);
        assert_eq!(offset_of!(HvmStartInfo, flags), 8);
        assert_eq!(offset_of!(HvmStartInfo, nr_modules), 12);
        assert_eq!(offset_of!(HvmStartInfo, modlist_paddr), 16);
        assert_eq!(offset_of!(HvmStartInfo, cmdline_paddr), 24);
        assert_eq!(offset_of!(HvmStartInfo, rsdp_paddr), 32);
        assert_eq!(offset_of!(HvmStartInfo, memmap_paddr), 40);
        assert_eq!(offset_of!(HvmStartInfo, memmap_entries), 48);
        assert_eq!(offset_of!(HvmStartInfo, reserved), 52);
        assert_eq!(offset_of!(HvmMemmapEntry, kind), 16);
        assert_eq!(offset_of!(HvmModule, cmdline_paddr), 16);
    }

    #[test]
    fn exposes_the_module_list() {
        let mut start = start_info(0);
        start.nr_modules = 1;
        start.modlist_paddr = 0x80_0000;
        let modules = [module(0x10_0000, 0x400, 0x20_0000)];
        let info = BootInfo::parse(&start, &[], &modules).expect("valid module list");
        assert_eq!(info.modules(), &modules);
        assert_eq!(info.modules()[0].end(), 0x10_0400);
    }

    #[test]
    fn rejects_a_module_count_mismatch() {
        let mut start = start_info(0);
        start.nr_modules = 2;
        let modules = [module(0x10_0000, 0x400, 0)];
        let err = BootInfo::parse(&start, &[], &modules).unwrap_err();
        assert_eq!(
            err,
            ParseError::ModuleCountMismatch {
                declared: 2,
                provided: 1
            }
        );
    }

    #[test]
    fn rejects_bad_magic() {
        let mut start = start_info(0);
        start.magic = 0xdead_beef;
        let err = BootInfo::parse(&start, &[], &[]).unwrap_err();
        assert_eq!(err, ParseError::BadMagic { found: 0xdead_beef });
    }

    #[test]
    fn rejects_unknown_version() {
        let mut start = start_info(0);
        start.version = 2;
        let err = BootInfo::parse(&start, &[], &[]).unwrap_err();
        assert_eq!(err, ParseError::UnsupportedVersion(2));
    }

    #[test]
    fn accepts_empty_memmap() {
        let start = start_info(0);
        let info = BootInfo::parse(&start, &[], &[]).expect("empty memmap is valid");
        assert!(info.memmap().is_empty());
        assert_eq!(info.total_ram(), 0);
    }

    #[test]
    fn parses_memmap_and_totals_ram() {
        let start = start_info(4);
        let entries = [
            entry(0x0, 0x9_fc00, 1),
            entry(0x9_fc00, 0x400, 2),
            entry(0x10_0000, 0x1f0_0000, 1),
            entry(0x1_0000_0000, 0x1000_0000, 3),
        ];
        let info = BootInfo::parse(&start, &entries, &[]).expect("valid memmap");
        assert_eq!(info.memmap(), &entries);
        assert_eq!(info.ram_regions().count(), 2);
        assert_eq!(info.total_ram(), 0x9_fc00 + 0x1f0_0000);
        assert_eq!(info.memmap()[3].kind(), Some(MemmapKind::Acpi));
        assert_eq!(info.memmap()[0].end(), 0x9_fc00);
    }

    #[test]
    fn rejects_memmap_count_mismatch() {
        let start = start_info(2);
        let entries = [entry(0x0, 0x10_0000, 1)];
        let err = BootInfo::parse(&start, &entries, &[]).unwrap_err();
        assert_eq!(
            err,
            ParseError::MemmapCountMismatch {
                declared: 2,
                provided: 1
            }
        );
    }

    #[test]
    fn unknown_memmap_kind_is_not_ram() {
        let weird = entry(0x0, 0x1000, 42);
        assert_eq!(weird.kind(), None);
        assert!(!weird.is_ram());
        assert_eq!(weird.end(), 0x1000);
    }
}
