// SPDX-License-Identifier: GPL-2.0-only
//! Rabbit UEFI loader (first stage).
//!
//! A `no_std`, `no_main` PE32+ EFI application. It embeds the kernel ELF and
//! loads it at its physical addresses, finds the ACPI RSDP in the
//! configuration table, builds a PVH `hvm_start_info` with a memory map below
//! 1 MiB, leaves boot services and checks its own output with the same parser
//! the kernel uses, reporting on COM1. It then jumps to the 32-bit PVH entry
//! the kernel's `Xen` note names, with the state QEMU's PVH loader gives: a
//! small thunk, copied below 1 MiB before boot services end, drops the
//! processor from long mode to flat 32-bit protected mode with paging off.
//!
//! The kernel is linked to run at 0x100000. When the firmware holds some of
//! that range, the image is built somewhere else and the thunk moves it down
//! once paging is off: by then boot services have ended, the last memory map
//! shows that the range is free, and nothing of the firmware is in use.
//!
//! The firmware structures are declared by hand with the layout of the UEFI
//! specification, and every offset this program relies on is asserted at
//! compile time. Each line goes to COM1, with direct port access, and to the
//! console of the firmware while boot services run. The loader asks the
//! firmware where its picture is (the graphics output protocol), so it can
//! still draw an error once the firmware console is gone, and tells the kernel
//! in the command line: a machine with no serial port shows the boot on its
//! screen. It also times the time stamp counter with `Stall`, for a machine
//! whose 8254 timer does not count.

#![no_std]
#![no_main]
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::asm;
use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::fmt::{self, Write};
use core::mem::{align_of, offset_of, size_of};
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

use rabbit_bootinfo::screen::Screen;
use rabbit_bootinfo::uefi::{
    covered_by_ram, low_page, memmap_kind_from_uefi, merge_adjacent, Range, StartInfoWriter,
};
use rabbit_bootinfo::{
    write_ap_word, write_tsc_word, BootInfo, HvmMemmapEntry, HvmModule, HvmStartInfo, MemmapKind,
    AP_PAGE_DEFAULT,
};
use rabbit_drivers::text::{Cell, TextScreen};
use rabbit_uefi::elf;

/// The kernel ELF, embedded at build time. `RABBIT_KERNEL_ELF` is the absolute
/// path of the kernel the `uefi` make target builds first.
static KERNEL_ELF: &[u8] = include_bytes!(env!("RABBIT_KERNEL_ELF"));

/// An opaque firmware handle.
type Handle = *mut c_void;
/// An `EFI_STATUS`: zero is success, errors have the top bit set.
type Status = usize;

const EFI_SUCCESS: Status = 0;
const EFI_BUFFER_TOO_SMALL: Status = 0x8000_0000_0000_0005;

/// A firmware that is in the way, for `make run-uefi-occupied`: it holds the
/// places the loader and the kernel would rather use.
#[cfg(feature = "test-firmware")]
mod test_firmware {
    use super::{alloc_type, allocate_pages, fail_status, BootServices};

    /// `EfiBootServicesData`: free once boot services end.
    const BOOT_SERVICES_DATA: u32 = 4;
    /// `EfiRuntimeServicesData`: never free.
    const RUNTIME_SERVICES_DATA: u32 = 6;

    /// Hold some of the range of the kernel, which has to be staged, and the
    /// page at 0x8000, which the other processors then cannot start in.
    pub fn occupy(bs: &BootServices) {
        for (address, pages, kind) in [
            (0x10_0000, 16, BOOT_SERVICES_DATA),
            (0x20_0000, 16, BOOT_SERVICES_DATA),
            (0x8000, 1, RUNTIME_SERVICES_DATA),
        ] {
            if let Err(status) = allocate_pages(bs, alloc_type::ADDRESS, kind, address, pages) {
                fail_status("test: cannot hold a range", status);
            }
        }
    }
}

/// `EFI_ALLOCATE_TYPE`.
#[allow(dead_code)]
mod alloc_type {
    pub const ANY_PAGES: u32 = 0;
    pub const MAX_ADDRESS: u32 = 1;
    pub const ADDRESS: u32 = 2;
}

/// `EFI_MEMORY_TYPE` of the buffers this program allocates and the kernel reads.
const LOADER_DATA: u32 = 2;
/// `EFI_MEMORY_TYPE` of the page that holds code the processor executes.
const LOADER_CODE: u32 = 1;

/// Vendor GUID of the ACPI 2.0 table in the configuration table.
const ACPI_20_GUID: [u8; 16] = [
    0x71, 0xE8, 0x68, 0x88, 0xF1, 0xE4, 0xD3, 0x11, 0xBC, 0x22, 0x00, 0x80, 0xC7, 0x3C, 0x88, 0x81,
];
/// Vendor GUID of the ACPI 1.0 table in the configuration table.
const ACPI_10_GUID: [u8; 16] = [
    0x30, 0x2D, 0x9D, 0xEB, 0x88, 0x2D, 0xD3, 0x11, 0x9A, 0x16, 0x00, 0x90, 0x27, 0x3F, 0xC1, 0x4D,
];

/// Slack, in descriptors, added to the size the firmware reports: the call
/// that allocates the buffer can itself add entries to the map.
const MAP_SLACK_DESCRIPTORS: usize = 16;
/// Descriptor stride assumed if the firmware reports none in the size query.
const DEFAULT_DESCRIPTOR_SIZE: usize = 48;
/// Attempts to obtain a buffer large enough for the memory map.
const MAP_SIZE_ATTEMPTS: usize = 4;
/// Attempts at `ExitBootServices` before the loader gives up.
const EXIT_ATTEMPTS: usize = 8;

const PAGE_SIZE: usize = elf::PAGE_SIZE as usize;
/// Highest byte the start info area may use: it lives below 1 MiB, where a
/// kernel that follows the PVH contract expects to find it.
const START_INFO_LIMIT: u64 = 0xF_FFFF;
/// Descriptors of headroom over the map size seen before the buffers below are
/// allocated: allocating and merging both change the count.
const MEMMAP_SLACK_ENTRIES: usize = 64;
/// Module slots reserved in the start info area: the initramfs.
const MODULE_SLOTS: usize = 1;
/// Bytes of the command line the loader reads from the ESP and hands to the
/// kernel, with the NUL.
const CMDLINE_BYTES: usize = 512;
/// Bytes asked for in one `Read` of the initramfs, so that a large one shows
/// how far it got.
const READ_CHUNK_BYTES: usize = 4 << 20;
/// Highest byte of memory the kernel reaches: it maps the first 32 GiB
/// (`DIRECT_MAP_SPAN` of `rabbit-mm`).
const KERNEL_LIMIT: u64 = (32 << 30) - 1;
/// `EfiConventionalMemory`: free to allocate.
const CONVENTIONAL_MEMORY: u32 = 7;
/// Room for the words of the loader, about the screen and the time stamp
/// counter, in front of the command line of the file.
const LOADER_WORD_BYTES: usize = 128;
/// One wait of the measure of the time stamp counter, in microseconds.
const TSC_STALL_US: usize = 20_000;
/// The file of the ESP that holds the initramfs, and the one that holds the
/// command line (UCS-2, NUL terminated).
const INITRAMFS_PATH: [u16; 16] = utf16(b"\\initramfs.cpio\0");
const CMDLINE_PATH: [u16; 13] = utf16(b"\\cmdline.txt\0");

/// An ASCII byte string as UCS-2, which is what a path of the firmware is.
const fn utf16<const N: usize>(bytes: &[u8; N]) -> [u16; N] {
    let mut out = [0u16; N];
    let mut index = 0;
    while index < N {
        out[index] = bytes[index] as u16;
        index += 1;
    }
    out
}
/// Offset of the module list in the start info area, right after the header.
const MODLIST_OFFSET: usize = size_of::<HvmStartInfo>();
/// Offset of the memory map array, right after the module slots.
const MEMMAP_OFFSET: usize = MODLIST_OFFSET + MODULE_SLOTS * size_of::<HvmModule>();

// The handover thunk: position independent, so it runs from any copy of it.
// It is entered in 64-bit mode with RDI = physical address of the start info,
// RSI = physical address of the 32-bit entry, RDX = physical address of a
// kernel image to move to 0x100000 and RCX = its length in bytes (zero when it
// is already there), and it never returns.
//
// Long mode part: interrupts off, EFLAGS = 2 (IF = 0, DF = 0), CR4.PCIDE
// cleared (the processor refuses to leave paging with it set), then the GDT
// below is loaded and a far return enters 32-bit compatibility mode. The GDTR
// base is filled in at run time, since the copy can be anywhere.
//
// Compatibility mode part: flat data selectors, paging off, EFER = 0, CR4 = 0,
// CR0 = PE | ET, and a jump through ESI. The code runs from memory the
// firmware identity maps, so EIP stays valid when paging goes off. The move of
// the kernel happens right then: it may overwrite the page tables, the stack
// and the image of the loader, none of which is used after that. The stack is
// not used once paging is gone, and ESP keeps the entry during the move.
// With long mode off the descriptors are 8 bytes again, so the thunk then loads the 32-bit TSS the PVH entry state
// names (base 0, limit 0x67, selector 0x18) and a null IDT: a gate the
// firmware left would be a 64-bit gate, which must not be taken with paging
// off. The kernel loads its own GDT, TSS and IDT before it can take an
// interrupt, so the null IDT only turns an early fault into a reset.
core::arch::global_asm!(
    ".text",
    ".global rabbit_handover_start",
    ".global rabbit_handover_end",
    ".balign 16",
    "rabbit_handover_start:",
    ".code64",
    "cli",
    "cld",
    "pushq $2",
    "popfq",
    "movl %edi, %ebx",
    "movq %cr4, %rax",
    "btrq $17, %rax",
    "movq %rax, %cr4",
    "leaq .Lhandover_idtr(%rip), %rbp",
    "leaq .Lhandover_gdt(%rip), %rax",
    "movq %rax, .Lhandover_gdtr + 2(%rip)",
    "lgdt .Lhandover_gdtr(%rip)",
    "pushq $0x08",
    "leaq .Lhandover_compat(%rip), %rax",
    "pushq %rax",
    "lretq",
    ".code32",
    ".Lhandover_compat:",
    "movw $0x10, %ax",
    "movw %ax, %ds",
    "movw %ax, %es",
    "movw %ax, %ss",
    "movw %ax, %fs",
    "movw %ax, %gs",
    "movl %cr0, %eax",
    "andl $0x7fffffff, %eax",
    "movl %eax, %cr0",
    "movl %esi, %esp",
    "movl %edx, %esi",
    "movl $0x100000, %edi",
    "shrl $2, %ecx",
    "rep movsl",
    "movl %esp, %esi",
    "movl $0xC0000080, %ecx",
    "xorl %eax, %eax",
    "xorl %edx, %edx",
    "wrmsr",
    "movl %eax, %cr4",
    "lidt (%ebp)",
    "xorl %ebp, %ebp",
    "movw $0x18, %ax",
    "ltr %ax",
    "movl $0x11, %eax",
    "movl %eax, %cr0",
    "jmpl *%esi",
    ".balign 8",
    ".Lhandover_gdt:",
    ".quad 0",
    ".quad 0x00cf9b000000ffff",
    ".quad 0x00cf93000000ffff",
    ".quad 0x0000890000000067",
    ".Lhandover_gdtr:",
    ".word 4 * 8 - 1",
    ".quad 0",
    ".Lhandover_idtr:",
    ".word 0",
    ".quad 0",
    "rabbit_handover_end:",
    ".code64",
    options(att_syntax)
);

extern "C" {
    static rabbit_handover_start: u8;
    static rabbit_handover_end: u8;
}

/// `EFI_TABLE_HEADER`.
#[repr(C)]
struct TableHeader {
    signature: u64,
    revision: u32,
    header_size: u32,
    crc32: u32,
    reserved: u32,
}

/// `EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL`, up to `OutputString`.
#[repr(C)]
struct SimpleTextOutput {
    reset: usize,
    output_string: unsafe extern "efiapi" fn(*mut SimpleTextOutput, *const u16) -> Status,
}

/// `EFI_SYSTEM_TABLE`, up to the configuration table.
#[repr(C)]
struct SystemTable {
    header: TableHeader,
    firmware_vendor: *const u16,
    firmware_revision: u32,
    console_in_handle: Handle,
    con_in: *mut c_void,
    console_out_handle: Handle,
    con_out: *mut SimpleTextOutput,
    standard_error_handle: Handle,
    std_err: *mut c_void,
    runtime_services: *mut c_void,
    boot_services: *const BootServices,
    number_of_table_entries: usize,
    configuration_table: *const ConfigurationTable,
}

type AllocatePages = unsafe extern "efiapi" fn(u32, u32, usize, *mut u64) -> Status;
type FreePages = unsafe extern "efiapi" fn(u64, usize) -> Status;
type GetMemoryMap =
    unsafe extern "efiapi" fn(*mut usize, *mut u8, *mut usize, *mut usize, *mut u32) -> Status;
type AllocatePool = unsafe extern "efiapi" fn(u32, usize, *mut *mut u8) -> Status;
type FreePool = unsafe extern "efiapi" fn(*mut u8) -> Status;
type ExitBootServices = unsafe extern "efiapi" fn(Handle, usize) -> Status;
type LocateProtocol =
    unsafe extern "efiapi" fn(*const [u8; 16], *mut c_void, *mut *mut c_void) -> Status;
type HandleProtocol =
    unsafe extern "efiapi" fn(Handle, *const [u8; 16], *mut *mut c_void) -> Status;

/// `EFI_BOOT_SERVICES`, up to `LocateProtocol`.
#[repr(C)]
#[allow(dead_code)]
struct BootServices {
    header: TableHeader,
    raise_tpl: usize,
    restore_tpl: usize,
    allocate_pages: AllocatePages,
    free_pages: FreePages,
    get_memory_map: GetMemoryMap,
    allocate_pool: AllocatePool,
    free_pool: FreePool,
    /// Entries between `FreePool` and `HandleProtocol`, unused here.
    unused: [usize; 9],
    handle_protocol: HandleProtocol,
    /// Entries between `HandleProtocol` and `ExitBootServices`, unused here.
    unused_after: [usize; 9],
    exit_boot_services: ExitBootServices,
    /// `GetNextMonotonicCount`, unused here.
    unused_count: usize,
    stall: unsafe extern "efiapi" fn(usize) -> Status,
    set_watchdog_timer: unsafe extern "efiapi" fn(usize, u64, usize, *const u16) -> Status,
    /// Entries between `SetWatchdogTimer` and `LocateProtocol`, unused here.
    unused_last: [usize; 7],
    locate_protocol: LocateProtocol,
}

/// `EFI_GRAPHICS_OUTPUT_PROTOCOL_GUID`.
const GRAPHICS_OUTPUT_GUID: [u8; 16] = [
    0xde, 0xa9, 0x42, 0x90, 0xdc, 0x23, 0x38, 0x4a, 0x96, 0xfb, 0x7a, 0xde, 0xd0, 0x80, 0x51, 0x6a,
];

/// `EFI_GRAPHICS_OUTPUT_PROTOCOL`: three functions, not used, and the mode.
#[repr(C)]
struct GraphicsOutput {
    unused: [usize; 3],
    mode: *const GraphicsMode,
}

/// `EFI_GRAPHICS_OUTPUT_PROTOCOL_MODE`.
#[repr(C)]
struct GraphicsMode {
    max_mode: u32,
    mode: u32,
    info: *const GraphicsInfo,
    size_of_info: usize,
    frame_buffer_base: u64,
    frame_buffer_size: usize,
}

/// `EFI_GRAPHICS_OUTPUT_MODE_INFORMATION`.
#[repr(C)]
struct GraphicsInfo {
    version: u32,
    horizontal_resolution: u32,
    vertical_resolution: u32,
    /// 3 is `PixelBltOnly`: there is no framebuffer to write.
    pixel_format: u32,
    pixel_information: [u32; 4],
    pixels_per_scan_line: u32,
}

/// The picture the firmware has on, when there is one a program can write.
fn find_screen(bs: &BootServices) -> Option<Screen> {
    let mut interface: *mut c_void = ptr::null_mut();
    // SAFETY: the GUID and the output pointer are valid for the call.
    let status =
        unsafe { (bs.locate_protocol)(&GRAPHICS_OUTPUT_GUID, ptr::null_mut(), &mut interface) };
    if status != EFI_SUCCESS || interface.is_null() {
        return None;
    }
    // SAFETY: a protocol the firmware returned, with its mode and information,
    // all readable until boot services end.
    let (mode, info) = unsafe {
        let mode = (*interface.cast::<GraphicsOutput>()).mode.as_ref()?;
        (mode, mode.info.as_ref()?)
    };
    let screen = Screen {
        base: mode.frame_buffer_base,
        width: info.horizontal_resolution,
        height: info.vertical_resolution,
        stride: info.pixels_per_scan_line,
        // `PixelRedGreenBlueReserved8BitPerColor` is the format 0.
        red_first: info.pixel_format == 0,
    };
    (info.pixel_format < 3 && screen.bytes() <= mode.frame_buffer_size as u64).then_some(screen)
}

/// The time stamp counter of the processor.
fn read_tsc() -> u64 {
    let (low, high): (u32, u32);
    // SAFETY: `rdtsc` exists on every x86_64 processor and touches no memory.
    unsafe {
        asm!("rdtsc", out("eax") low, out("edx") high, options(nomem, nostack, preserves_flags))
    };
    u64::from(high) << 32 | u64::from(low)
}

/// The rate of the time stamp counter in kHz, timed with `Stall`, for a kernel
/// whose PIT does not count. The shortest of three waits: a wait can only be
/// made longer by what interrupts it.
fn measure_tsc_khz(bs: &BootServices) -> Option<u64> {
    let mut shortest = u64::MAX;
    for _ in 0..3 {
        let start = read_tsc();
        // SAFETY: `Stall` takes a count of microseconds and nothing else.
        if unsafe { (bs.stall)(TSC_STALL_US) } != EFI_SUCCESS {
            return None;
        }
        shortest = shortest.min(read_tsc().wrapping_sub(start));
    }
    Some(shortest / (TSC_STALL_US as u64 / 1_000))
}

/// `EFI_LOADED_IMAGE_PROTOCOL`, up to the device the image was loaded from.
#[repr(C)]
struct LoadedImage {
    revision: u32,
    parent_handle: Handle,
    system_table: *const SystemTable,
    device_handle: Handle,
}

/// `EFI_SIMPLE_FILE_SYSTEM_PROTOCOL`.
#[repr(C)]
struct SimpleFileSystem {
    revision: u64,
    open_volume: unsafe extern "efiapi" fn(*mut SimpleFileSystem, *mut *mut FileProtocol) -> Status,
}

/// `EFI_FILE_PROTOCOL`, up to `GetInfo`.
#[repr(C)]
struct FileProtocol {
    revision: u64,
    open: unsafe extern "efiapi" fn(
        *mut FileProtocol,
        *mut *mut FileProtocol,
        *const u16,
        u64,
        u64,
    ) -> Status,
    close: unsafe extern "efiapi" fn(*mut FileProtocol) -> Status,
    delete: usize,
    read: unsafe extern "efiapi" fn(*mut FileProtocol, *mut usize, *mut u8) -> Status,
    write: usize,
    get_position: usize,
    set_position: unsafe extern "efiapi" fn(*mut FileProtocol, u64) -> Status,
    get_info: unsafe extern "efiapi" fn(
        *mut FileProtocol,
        *const [u8; 16],
        *mut usize,
        *mut u8,
    ) -> Status,
}

/// The part of `EFI_FILE_INFO` that is read: the size of the file.
#[repr(C)]
struct FileInfo {
    size: u64,
    file_size: u64,
    physical_size: u64,
}

const LOADED_IMAGE_GUID: [u8; 16] = [
    0xA1, 0x31, 0x1B, 0x5B, 0x62, 0x95, 0xD2, 0x11, 0x8E, 0x3F, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B,
];
const SIMPLE_FILE_SYSTEM_GUID: [u8; 16] = [
    0x22, 0x5B, 0x4E, 0x96, 0x59, 0x64, 0xD2, 0x11, 0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B,
];
const FILE_INFO_GUID: [u8; 16] = [
    0x92, 0x6E, 0x57, 0x09, 0x3F, 0x6D, 0xD2, 0x11, 0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B,
];
/// `EFI_FILE_MODE_READ`.
const FILE_MODE_READ: u64 = 1;

/// `EFI_MEMORY_DESCRIPTOR`. The firmware may use a larger stride, so a map
/// is always walked with the descriptor size that `GetMemoryMap` returns.
#[repr(C)]
#[allow(dead_code)]
struct MemoryDescriptor {
    kind: u32,
    physical_start: u64,
    virtual_start: u64,
    number_of_pages: u64,
    attribute: u64,
}

/// `EFI_CONFIGURATION_TABLE`.
#[repr(C)]
struct ConfigurationTable {
    vendor_guid: [u8; 16],
    vendor_table: *const c_void,
}

const _: () = {
    assert!(size_of::<TableHeader>() == 24);
    assert!(offset_of!(SystemTable, boot_services) == 96);
    assert!(offset_of!(SystemTable, number_of_table_entries) == 104);
    assert!(offset_of!(SystemTable, configuration_table) == 112);
    assert!(offset_of!(BootServices, allocate_pages) == 40);
    assert!(offset_of!(BootServices, free_pages) == 48);
    assert!(offset_of!(BootServices, get_memory_map) == 56);
    assert!(offset_of!(BootServices, allocate_pool) == 64);
    assert!(offset_of!(BootServices, free_pool) == 72);
    assert!(offset_of!(BootServices, handle_protocol) == 152);
    assert!(offset_of!(BootServices, exit_boot_services) == 232);
    assert!(offset_of!(BootServices, stall) == 248);
    assert!(offset_of!(BootServices, set_watchdog_timer) == 256);
    assert!(offset_of!(BootServices, locate_protocol) == 320);
    assert!(offset_of!(SimpleTextOutput, output_string) == 8);
    assert!(offset_of!(LoadedImage, device_handle) == 24);
    assert!(offset_of!(SimpleFileSystem, open_volume) == 8);
    assert!(offset_of!(FileProtocol, open) == 8);
    assert!(offset_of!(FileProtocol, close) == 16);
    assert!(offset_of!(FileProtocol, read) == 32);
    assert!(offset_of!(FileProtocol, set_position) == 56);
    assert!(offset_of!(FileProtocol, get_info) == 64);
    assert!(offset_of!(FileInfo, file_size) == 8);
    assert!(offset_of!(MemoryDescriptor, kind) == 0);
    assert!(offset_of!(MemoryDescriptor, physical_start) == 8);
    assert!(offset_of!(MemoryDescriptor, virtual_start) == 16);
    assert!(offset_of!(MemoryDescriptor, number_of_pages) == 24);
    assert!(offset_of!(MemoryDescriptor, attribute) == 32);
    assert!(size_of::<MemoryDescriptor>() == 40);
    assert!(offset_of!(ConfigurationTable, vendor_guid) == 0);
    assert!(offset_of!(ConfigurationTable, vendor_table) == 16);
    assert!(size_of::<ConfigurationTable>() == 24);
    // The start info area is page aligned, so 8-byte offsets keep every
    // structure in it aligned.
    assert!(MODLIST_OFFSET.is_multiple_of(8) && MEMMAP_OFFSET.is_multiple_of(8));
    assert!(align_of::<HvmStartInfo>() == 8 && align_of::<HvmModule>() == 8);
    assert!(align_of::<HvmMemmapEntry>() == 8 && align_of::<Range>() == 8);
};

/// A memory map buffer and what the firmware reported about it.
struct MemoryMap {
    buffer: *mut u8,
    capacity: usize,
    key: usize,
    /// Bytes of the buffer the last successful `GetMemoryMap` filled.
    size: usize,
    /// Stride of the descriptors, as the last successful `GetMemoryMap`
    /// returned it. A map is always walked with this and never with the size
    /// of `MemoryDescriptor`.
    descriptor_size: usize,
}

/// Stop the processor for good.
fn halt() -> ! {
    // SAFETY: `cli` and `hlt` touch no memory. Masking interrupts keeps the
    // maskable ones from waking the loop; an NMI or SMI still can, and then
    // the loop halts again.
    unsafe { asm!("cli", options(nomem, nostack)) };
    loop {
        // SAFETY: see above.
        unsafe { asm!("hlt", options(nomem, nostack)) };
    }
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    stop(format_args!("rabbit-uefi: {info}"))
}

/// Find the RSDP in the configuration table: ACPI 2.0 first, then 1.0.
/// Returns zero if the firmware publishes none.
fn find_rsdp(st: &SystemTable) -> u64 {
    if st.configuration_table.is_null() || st.number_of_table_entries == 0 {
        return 0;
    }
    // SAFETY: the pointer is not null, and the firmware guarantees it points to
    // `number_of_table_entries` valid entries while boot services run.
    let tables =
        unsafe { core::slice::from_raw_parts(st.configuration_table, st.number_of_table_entries) };
    for guid in [&ACPI_20_GUID, &ACPI_10_GUID] {
        if let Some(entry) = tables.iter().find(|entry| &entry.vendor_guid == guid) {
            return entry.vendor_table as u64;
        }
    }
    0
}

/// Ask for the size of the memory map and the descriptor stride.
fn memory_map_size(bs: &BootServices) -> Option<(usize, usize)> {
    let mut size = 0usize;
    let mut key = 0usize;
    let mut descriptor_size = 0usize;
    let mut version = 0u32;
    // SAFETY: every pointer refers to a live local; a null map with size zero
    // is the documented way to query the size.
    let status = unsafe {
        (bs.get_memory_map)(
            &mut size,
            ptr::null_mut(),
            &mut key,
            &mut descriptor_size,
            &mut version,
        )
    };
    if status != EFI_BUFFER_TOO_SMALL {
        return None;
    }
    if descriptor_size == 0 {
        descriptor_size = DEFAULT_DESCRIPTOR_SIZE;
    }
    Some((size, descriptor_size))
}

/// Allocate `size` bytes of loader data.
fn allocate_pool(bs: &BootServices, size: usize) -> Option<*mut u8> {
    let mut buffer: *mut u8 = ptr::null_mut();
    // SAFETY: `buffer` is a live local that receives the allocation.
    let status = unsafe { (bs.allocate_pool)(LOADER_DATA, size, &mut buffer) };
    (status == EFI_SUCCESS && !buffer.is_null()).then_some(buffer)
}

/// Why a `GetMemoryMap` call did not give a usable map.
enum MapError {
    /// The firmware returned this status; with `EFI_BUFFER_TOO_SMALL` the size
    /// is what it wants.
    Firmware(Status, usize),
    /// The firmware reported a descriptor size below that of `MemoryDescriptor`.
    Stride,
}

const STRIDE_ERROR: &str = "firmware reports a memory map descriptor size below 40";

/// Read the memory map into the buffer. A map whose descriptor size is below
/// that of `MemoryDescriptor` is rejected, so no key from such a call is used.
fn read_memory_map(bs: &BootServices, map: &mut MemoryMap) -> Result<(), MapError> {
    let mut size = map.capacity;
    let mut descriptor_size = 0usize;
    let mut version = 0u32;
    // SAFETY: `buffer` was returned by `AllocatePool` with `capacity` bytes,
    // and the other pointers refer to live locals or fields.
    let status = unsafe {
        (bs.get_memory_map)(
            &mut size,
            map.buffer,
            &mut map.key,
            &mut descriptor_size,
            &mut version,
        )
    };
    if status != EFI_SUCCESS {
        return Err(MapError::Firmware(status, size));
    }
    if descriptor_size < size_of::<MemoryDescriptor>() {
        return Err(MapError::Stride);
    }
    map.size = size;
    map.descriptor_size = descriptor_size;
    Ok(())
}

/// Allocate a buffer for the memory map and read it, growing the buffer when
/// the firmware asks for more.
fn first_memory_map(bs: &BootServices) -> Result<MemoryMap, &'static str> {
    let (mut size, descriptor_size) = memory_map_size(bs).ok_or("cannot size the memory map")?;
    for _ in 0..MAP_SIZE_ATTEMPTS {
        let capacity = size + MAP_SLACK_DESCRIPTORS * descriptor_size;
        let buffer = allocate_pool(bs, capacity).ok_or("cannot allocate the memory map buffer")?;
        let mut map = MemoryMap {
            buffer,
            capacity,
            key: 0,
            size: 0,
            descriptor_size,
        };
        match read_memory_map(bs, &mut map) {
            Ok(()) => return Ok(map),
            Err(MapError::Firmware(EFI_BUFFER_TOO_SMALL, wanted)) => size = wanted.max(capacity),
            Err(MapError::Firmware(..)) => return Err("cannot read the memory map"),
            Err(MapError::Stride) => return Err(STRIDE_ERROR),
        }
    }
    Err("the memory map keeps growing")
}

/// Allocate a larger buffer for a map that no longer fits and read it again,
/// as many times as the firmware keeps asking for more.
fn regrow_memory_map(
    bs: &BootServices,
    map: &mut MemoryMap,
    mut wanted: usize,
) -> Result<(), &'static str> {
    for _ in 0..MAP_SIZE_ATTEMPTS {
        // Allocating changes the map once more, so the slack covers that.
        let capacity = wanted + MAP_SLACK_DESCRIPTORS * map.descriptor_size;
        map.buffer =
            allocate_pool(bs, capacity).ok_or("cannot allocate a larger memory map buffer")?;
        map.capacity = capacity;
        match read_memory_map(bs, map) {
            Ok(()) => return Ok(()),
            Err(MapError::Firmware(EFI_BUFFER_TOO_SMALL, more)) => wanted = more.max(capacity),
            Err(MapError::Firmware(..)) => return Err("cannot read the grown memory map"),
            Err(MapError::Stride) => return Err(STRIDE_ERROR),
        }
    }
    Err("the memory map keeps growing")
}

/// Leave boot services. A failure means the map changed since the key was
/// taken, so the map is read again; nothing else is called in between.
fn exit_boot_services(
    image: Handle,
    bs: &BootServices,
    map: &mut MemoryMap,
) -> Result<(), &'static str> {
    for _ in 0..EXIT_ATTEMPTS {
        // SAFETY: `image` is the handle the firmware passed to `efi_main` and
        // `key` comes from the latest `GetMemoryMap`.
        let status = unsafe { (bs.exit_boot_services)(image, map.key) };
        if status == EFI_SUCCESS {
            return Ok(());
        }
        match read_memory_map(bs, map) {
            Ok(()) => {}
            Err(MapError::Firmware(EFI_BUFFER_TOO_SMALL, wanted)) => {
                regrow_memory_map(bs, map, wanted)?
            }
            Err(MapError::Firmware(..)) => return Err("cannot read the memory map again"),
            Err(MapError::Stride) => return Err(STRIDE_ERROR),
        }
    }
    Err("boot services did not exit after repeated attempts")
}

const COM1: u16 = 0x3F8;
const REG_DATA: u16 = 0;
const REG_IER: u16 = 1;
const REG_FCR: u16 = 2;
const REG_LCR: u16 = 3;
const REG_MCR: u16 = 4;
const REG_LSR: u16 = 5;
const LSR_THRE: u8 = 1 << 5;
const LSR_TEMT: u8 = 1 << 6;
const LCR_DLAB: u8 = 1 << 7;
const LCR_8N1: u8 = 0x03;
const FCR_ENABLE_CLEAR_14: u8 = 0xC7;
const MCR_DTR_RTS: u8 = 0x03;
/// Divisor latch value for 115200 baud.
const DIVISOR_115200: u16 = 1;

fn outb(port: u16, value: u8) {
    // SAFETY: a byte write to an I/O port of the legacy UART; it touches no
    // memory.
    unsafe {
        asm!("out dx, al", in("dx") port, in("al") value, options(nomem, nostack, preserves_flags))
    };
}

fn inb(port: u16) -> u8 {
    let value: u8;
    // SAFETY: a byte read from an I/O port of the legacy UART; it touches no
    // memory.
    unsafe {
        asm!("in al, dx", in("dx") port, out("al") value, options(nomem, nostack, preserves_flags))
    };
    value
}

/// Configure COM1 like `rabbit-drivers`: 115200 baud, 8N1, FIFOs on,
/// interrupts disabled.
fn serial_init() {
    outb(COM1 + REG_IER, 0x00);
    outb(COM1 + REG_LCR, LCR_DLAB);
    outb(COM1 + REG_DATA, DIVISOR_115200 as u8);
    outb(COM1 + REG_IER, (DIVISOR_115200 >> 8) as u8);
    outb(COM1 + REG_LCR, LCR_8N1);
    outb(COM1 + REG_FCR, FCR_ENABLE_CLEAR_14);
    outb(COM1 + REG_MCR, MCR_DTR_RTS);
}

/// Polls of the line status register before a wait gives up.
const SERIAL_SPINS: u32 = 1_000_000;

/// Set when the transmitter did not answer in time: one poll per byte then, so
/// a stuck UART cannot stall the loader.
static SERIAL_STUCK: AtomicBool = AtomicBool::new(false);

/// Poll until `bit` of the line status register is set, a bounded number of
/// times. Answers whether it was.
fn serial_wait(bit: u8) -> bool {
    let spins = if SERIAL_STUCK.load(Ordering::Relaxed) {
        1
    } else {
        SERIAL_SPINS
    };
    for _ in 0..spins {
        if inb(COM1 + REG_LSR) & bit != 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

/// Send one byte. It is dropped if the transmitter does not take it in time.
fn serial_byte(byte: u8) {
    let ready = serial_wait(LSR_THRE);
    SERIAL_STUCK.store(!ready, Ordering::Relaxed);
    if ready {
        outb(COM1 + REG_DATA, byte);
    }
}

/// Wait until the transmitter has sent every byte, so the kernel resetting the
/// UART right after the handover cannot drop the last line.
fn serial_flush() {
    serial_wait(LSR_TEMT);
}

fn serial_str(text: &str) {
    text.bytes().for_each(serial_byte);
}

/// Characters of a line that are reported: longer ones are cut.
const LINE_BYTES: usize = 160;
/// Cells of the screen the loader draws an error on once the firmware console
/// is gone. A screen of more cells uses its top lines only.
const SCREEN_CELLS: usize = 16 * 1024;

/// One line, built whole before it is sent: the firmware console may itself
/// write on COM1, and pieces sent to both would mix there.
struct Line {
    bytes: [u8; LINE_BYTES],
    length: usize,
}

impl Write for Line {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        for &byte in text.as_bytes() {
            if let Some(slot) = self.bytes.get_mut(self.length) {
                *slot = byte;
                self.length += 1;
            }
        }
        Ok(())
    }
}

/// The console of the firmware, until boot services are asked to exit.
static CONSOLE: AtomicPtr<SimpleTextOutput> = AtomicPtr::new(ptr::null_mut());

/// The picture of the firmware and the cells to draw on it, for after that.
struct Fallback {
    screen: UnsafeCell<Option<Screen>>,
    cells: UnsafeCell<[Cell; SCREEN_CELLS]>,
    used: AtomicBool,
}

// SAFETY: the loader runs on one processor with no handler of its own.
unsafe impl Sync for Fallback {}

static FALLBACK: Fallback = Fallback {
    screen: UnsafeCell::new(None),
    cells: UnsafeCell::new([Cell::BLANK; SCREEN_CELLS]),
    used: AtomicBool::new(false),
};

/// Write `text` with the firmware console, if it is still there.
fn console_write(text: &[u8], ending: &[u8]) -> bool {
    let console = CONSOLE.load(Ordering::Relaxed);
    if console.is_null() {
        return false;
    }
    // The line, its ending of at most two bytes and the NUL, in UCS-2.
    let mut wide = [0u16; LINE_BYTES + 3];
    for (slot, &byte) in wide.iter_mut().zip(text.iter().chain(ending)) {
        *slot = u16::from(byte);
    }
    // SAFETY: the pointer is the console of the system table, which is valid
    // while boot services run, and the string is NUL terminated.
    unsafe { ((*console).output_string)(console, wide.as_ptr()) };
    true
}

/// Send a line to COM1 and to the firmware console.
fn say(args: fmt::Arguments<'_>) {
    let mut line = Line {
        bytes: [0; LINE_BYTES],
        length: 0,
    };
    let _ = line.write_fmt(args);
    let text = &line.bytes[..line.length];
    text.iter().copied().for_each(serial_byte);
    serial_str("\n");
    console_write(text, b"\r\n");
}

/// Show how much of the initramfs is read, over the previous figure: a carriage
/// return takes the cursor back to the start of the line, and there is no line
/// feed.
fn show_progress(percent: usize) {
    let mut line = Line {
        bytes: [0; LINE_BYTES],
        length: 0,
    };
    let _ = write!(line, "\rrabbit-uefi: reading the initramfs {percent}%");
    let text = &line.bytes[..line.length];
    text.iter().copied().for_each(serial_byte);
    console_write(text, b"");
}

/// Draw a line on the framebuffer itself, when the firmware console is gone.
fn draw(args: fmt::Arguments<'_>) {
    // SAFETY: written once, before anything can fail.
    let Some(screen) = (unsafe { *FALLBACK.screen.get() }) else {
        return;
    };
    // The cells are borrowed once, and the loader stops after one report.
    if FALLBACK.used.swap(true, Ordering::Relaxed) {
        return;
    }
    // SAFETY: the flag above makes this the only borrow of the cells, and the
    // picture is the one the firmware reported, identity mapped by its page
    // tables, that nothing else draws on any more.
    let text = unsafe {
        TextScreen::new(
            screen.base as *mut u32,
            screen.width as usize,
            screen.height as usize,
            screen.stride as usize,
            screen.red_first,
            &mut *FALLBACK.cells.get(),
        )
    };
    let mut line = Line {
        bytes: [0; LINE_BYTES],
        length: 0,
    };
    let _ = line.write_fmt(args);
    if let Some(mut text) = text {
        text.write(&line.bytes[..line.length]);
    }
}

/// Stop with `args` left where it can be read, on COM1 and on the screen.
fn stop(args: fmt::Arguments<'_>) -> ! {
    let on_console = !CONSOLE.load(Ordering::Relaxed).is_null();
    say(args);
    if !on_console {
        draw(args);
    }
    halt()
}

/// Report why the loader stops and halt.
fn fail(reason: &str) -> ! {
    stop(format_args!("rabbit-uefi: error: {reason}"))
}

/// Like [`fail`], for a firmware call that returned `status`.
fn fail_status(reason: &str, status: Status) -> ! {
    stop(format_args!(
        "rabbit-uefi: error: {reason} (status 0x{status:x})"
    ))
}

/// Ask the firmware for `pages` pages of `memory_type`. `address` is the exact
/// address for `alloc_type::ADDRESS` and the highest byte for
/// `alloc_type::MAX_ADDRESS`. Returns the address of the pages.
fn allocate_pages(
    bs: &BootServices,
    kind: u32,
    memory_type: u32,
    address: u64,
    pages: usize,
) -> Result<u64, Status> {
    let mut memory = address;
    // SAFETY: `memory` is a live local that holds the request and receives the
    // address of the allocation.
    let status = unsafe { (bs.allocate_pages)(kind, memory_type, pages, &mut memory) };
    if status == EFI_SUCCESS {
        Ok(memory)
    } else {
        Err(status)
    }
}

/// Lay out the kernel at `base` as it has to be at 0x100000: the segments at
/// their offsets from it and zeros in the rest of the range, so `.bss` and the
/// pages between segments are clean.
///
/// # Safety
///
/// `kernel.physical_end - LOAD_MIN` bytes at `base` must be owned by the
/// caller: allocated with `AllocatePages` and not used by anything else.
unsafe fn load_kernel(kernel: &elf::Image, base: u64) {
    let length = (kernel.physical_end - elf::LOAD_MIN) as usize;
    // SAFETY: the caller owns the range, and boot services identity map it.
    unsafe { ptr::write_bytes(base as *mut u8, 0, length) };
    for segment in kernel.segments() {
        // `parse` checked that the file bytes lie inside the image and that the
        // segment lies inside the range, so both slices are in bounds.
        let source = &KERNEL_ELF[segment.offset..segment.offset + segment.file_size];
        // SAFETY: the destination is inside the owned range, which no source
        // byte of the embedded image overlaps.
        unsafe {
            ptr::copy_nonoverlapping(
                source.as_ptr(),
                (base + (segment.paddr - elf::LOAD_MIN)) as *mut u8,
                source.len(),
            )
        };
    }
}

/// `true` when `pages` pages at `address` reach into the place of the kernel,
/// which ends at `kernel_end`.
fn in_kernel_range(address: u64, pages: usize, kernel_end: u64) -> bool {
    address < kernel_end && address + pages as u64 * elf::PAGE_SIZE > elf::LOAD_MIN
}

/// Where the kernel image waits until the handover.
struct Staged {
    /// Physical address and length of an image to be moved to 0x100000; the
    /// length is zero when the kernel was loaded in place.
    source: u64,
    length: u64,
}

/// Load the kernel at 0x100000, or elsewhere when the firmware holds some of
/// that range.
fn place_kernel(bs: &BootServices, kernel: &elf::Image) -> Staged {
    let length = kernel.physical_end - elf::LOAD_MIN;
    let pages = (length / elf::PAGE_SIZE) as usize;
    if allocate_pages(bs, alloc_type::ADDRESS, LOADER_DATA, elf::LOAD_MIN, pages).is_ok() {
        // SAFETY: the kernel range was just allocated.
        unsafe { load_kernel(kernel, elf::LOAD_MIN) };
        return Staged {
            source: elf::LOAD_MIN,
            length: 0,
        };
    }
    say(format_args!(
        "rabbit-uefi: the firmware holds part of 0x100000..0x{:x}, the kernel is moved there later",
        kernel.physical_end
    ));
    // Take the pages of the range that are free, so that nothing allocated from
    // here on lands where the kernel will be written. The others fail, which is
    // what they are for.
    for page in 0..pages as u64 {
        let _ = allocate_pages(
            bs,
            alloc_type::ADDRESS,
            LOADER_DATA,
            elf::LOAD_MIN + page * elf::PAGE_SIZE,
            1,
        );
    }
    let source = match allocate_pages(bs, alloc_type::MAX_ADDRESS, LOADER_DATA, 0xffff_ffff, pages)
    {
        Ok(source) => source,
        Err(status) => fail_status("cannot allocate pages to stage the kernel", status),
    };
    if in_kernel_range(source, pages, kernel.physical_end) {
        fail("the only free memory to stage the kernel is where it goes");
    }
    // SAFETY: the pages were just allocated.
    unsafe { load_kernel(kernel, source) };
    Staged { source, length }
}

/// Zero `pages` pages at `paddr`.
///
/// # Safety
///
/// The pages must be owned by the caller.
unsafe fn zero_pages(paddr: u64, pages: usize) {
    // SAFETY: the caller owns the pages, which boot services identity map.
    unsafe { ptr::write_bytes(paddr as *mut u8, 0, pages * PAGE_SIZE) };
}

/// The memory map and module list inside the start info area at `paddr`.
///
/// # Safety
///
/// `paddr` must be the start of a zeroed area of at least
/// `MEMMAP_OFFSET + entries * size_of::<HvmMemmapEntry>()` bytes that nothing
/// else references, and it must stay allocated for the rest of the program.
unsafe fn area_tables(
    paddr: u64,
    entries: usize,
) -> (&'static mut [HvmMemmapEntry], &'static mut [HvmModule]) {
    let base = paddr as *mut u8;
    // SAFETY: both ranges are inside the area and disjoint, they are 8-byte
    // aligned (asserted at compile time), and zero is a valid value of both
    // plain integer structures.
    unsafe {
        (
            core::slice::from_raw_parts_mut(
                base.add(MEMMAP_OFFSET) as *mut HvmMemmapEntry,
                entries,
            ),
            core::slice::from_raw_parts_mut(
                base.add(MODLIST_OFFSET) as *mut HvmModule,
                MODULE_SLOTS,
            ),
        )
    }
}

/// Store the finished header at the start of the area and borrow it back, so
/// the check reads the bytes the kernel would read.
///
/// # Safety
///
/// `paddr` must satisfy the contract of [`area_tables`].
unsafe fn store_header(paddr: u64, start: HvmStartInfo) -> &'static HvmStartInfo {
    let header = paddr as *mut HvmStartInfo;
    // SAFETY: the header slot is aligned, inside the area, and disjoint from
    // the tables, which are the only other references into the area.
    unsafe {
        header.write(start);
        &*header
    }
}

/// Carve two arrays of `entries` ranges out of one pool allocation.
fn allocate_ranges(
    bs: &BootServices,
    entries: usize,
) -> Option<(&'static mut [Range], &'static mut [Range])> {
    let bytes = entries.checked_mul(2 * size_of::<Range>())?;
    let buffer = allocate_pool(bs, bytes)?;
    if !(buffer as usize).is_multiple_of(align_of::<Range>()) {
        return None;
    }
    let start = buffer as *mut Range;
    for index in 0..entries * 2 {
        // SAFETY: `index` is inside the allocation, which is aligned for `Range`.
        unsafe { start.add(index).write((0, 0, MemmapKind::Reserved)) };
    }
    // SAFETY: the allocation holds `2 * entries` initialised ranges, nothing
    // else references it and it is never freed.
    let all = unsafe { core::slice::from_raw_parts_mut(start, entries * 2) };
    Some(all.split_at_mut(entries))
}

/// Convert the final firmware map into `(start, length, kind)` ranges sorted
/// by start, which the firmware does not promise. Returns how many there are.
fn collect_ranges(map: &MemoryMap, ranges: &mut [Range]) -> Result<usize, &'static str> {
    let stride = map.descriptor_size;
    if stride < size_of::<MemoryDescriptor>() {
        return Err("memory map descriptors are too small");
    }
    let count = map.size / stride;
    if count > ranges.len() {
        return Err("memory map grew past the room reserved for it");
    }
    for index in 0..count {
        // SAFETY: `index < size / stride` and `stride >= 40`, so the descriptor
        // lies inside the `size` bytes the firmware wrote. The stride need not
        // keep the structure aligned, hence the unaligned read.
        let descriptor = unsafe {
            ptr::read_unaligned(map.buffer.add(index * stride) as *const MemoryDescriptor)
        };
        let length = descriptor
            .number_of_pages
            .checked_mul(PAGE_SIZE as u64)
            .ok_or("memory descriptor length overflows")?;
        let entry = (
            descriptor.physical_start,
            length,
            memmap_kind_from_uefi(descriptor.kind),
        );
        // Insertion into the sorted prefix: linear for a map that is sorted.
        let mut slot = index;
        while slot > 0 && ranges[slot - 1].0 > entry.0 {
            ranges[slot] = ranges[slot - 1];
            slot -= 1;
        }
        ranges[slot] = entry;
    }
    Ok(count)
}

/// The start info area below 1 MiB and the buffers the final map is built in.
struct Buffers {
    /// Physical address of the start info area.
    area: u64,
    /// Pages of that area.
    area_pages: usize,
    /// Physical address of the copy of the handover thunk, below 1 MiB.
    handover: u64,
    /// Capacity, in entries, of the memory map in the area and of both range
    /// arrays.
    entries: usize,
    sorted: &'static mut [Range],
    merged: &'static mut [Range],
}

/// Copy the handover thunk into a page below 1 MiB and return the address of
/// the copy.
fn install_handover(bs: &BootServices) -> u64 {
    // The only buffer that is code: firmware that applies a no-execute policy
    // to `EfiLoaderData` (EDK2 can) would fault on the jump into the copy, so
    // the page is `EfiLoaderCode`. Everything the kernel reads stays data.
    let page = match allocate_pages(
        bs,
        alloc_type::MAX_ADDRESS,
        LOADER_CODE,
        START_INFO_LIMIT,
        1,
    ) {
        Ok(page) => page,
        Err(status) => fail_status("cannot allocate the handover page below 1 MiB", status),
    };
    // Only the addresses of the symbols are taken: they delimit the thunk
    // defined by the `global_asm!` block above.
    let (start, end) = (
        ptr::addr_of!(rabbit_handover_start),
        ptr::addr_of!(rabbit_handover_end),
    );
    let length = end as usize - start as usize;
    if length > PAGE_SIZE {
        fail("the handover thunk does not fit in a page");
    }
    // SAFETY: the page was just allocated, is `PAGE_SIZE` bytes and identity
    // mapped, and holds nothing else; the thunk is `length` bytes of the image.
    unsafe { ptr::copy_nonoverlapping(start, page as *mut u8, length) };
    page
}

/// Jump to the copied thunk, which does not return.
///
/// # Safety
///
/// `thunk` must be the address `install_handover` returned, `start_info` the
/// physical address of a valid start info, `entry` the PVH entry of the kernel
/// `staged` holds, and boot services must have exited. When the kernel has to be
/// moved, the final memory map must show that its range is free, and neither
/// the start info nor the initramfs may lie in it.
unsafe fn enter_handover(thunk: u64, start_info: u64, entry: u64, staged: &Staged) -> ! {
    // SAFETY: the thunk is entered in 64-bit mode with the registers it
    // expects, and it never returns.
    unsafe {
        asm!(
            "jmp rax",
            in("rax") thunk,
            in("rdi") start_info,
            in("rsi") entry,
            in("rdx") staged.source,
            in("rcx") staged.length,
            options(noreturn)
        )
    }
}

/// Allocate everything the start info needs. The firmware map changes with
/// each allocation, so this runs before the map that feeds `ExitBootServices`.
fn allocate_buffers(bs: &BootServices) -> Buffers {
    let handover = install_handover(bs);
    let Some((size, stride)) = memory_map_size(bs) else {
        fail("cannot size the memory map");
    };
    let entries = size / stride + MEMMAP_SLACK_ENTRIES;
    let pages =
        (MEMMAP_OFFSET + entries * size_of::<HvmMemmapEntry>() + LOADER_WORD_BYTES + CMDLINE_BYTES)
            .div_ceil(PAGE_SIZE);
    let area = match allocate_pages(
        bs,
        alloc_type::MAX_ADDRESS,
        LOADER_DATA,
        START_INFO_LIMIT,
        pages,
    ) {
        Ok(area) => area,
        Err(status) => fail_status("cannot allocate the start info area below 1 MiB", status),
    };
    // SAFETY: the pages were just allocated and nothing else uses them.
    unsafe { zero_pages(area, pages) };
    let Some((sorted, merged)) = allocate_ranges(bs, entries) else {
        fail("cannot allocate the memory map ranges");
    };
    Buffers {
        area,
        area_pages: pages,
        handover,
        entries,
        sorted,
        merged,
    }
}

/// What the loader found on the volume it was started from.
struct BootFiles {
    /// Physical address and size of the initramfs, when `\initramfs.cpio` is
    /// there.
    initramfs: Option<(u64, u64)>,
    /// The command line, NUL terminated, when `\cmdline.txt` is there.
    cmdline: [u8; CMDLINE_BYTES],
    cmdline_length: usize,
}

/// Open the root directory of the volume the image was loaded from.
fn open_volume(bs: &BootServices, image: Handle) -> Option<*mut FileProtocol> {
    let mut loaded: *mut c_void = ptr::null_mut();
    // SAFETY: `image` is the handle the firmware gave to `efi_main`, the GUID is
    // a 16 byte array and `loaded` is a valid pointer to write the interface in.
    let status = unsafe { (bs.handle_protocol)(image, &LOADED_IMAGE_GUID, &mut loaded) };
    if status != EFI_SUCCESS || loaded.is_null() {
        return None;
    }
    // SAFETY: the firmware returned a loaded image protocol, which is valid
    // while boot services run.
    let device = unsafe { (*(loaded as *const LoadedImage)).device_handle };
    let mut volume: *mut c_void = ptr::null_mut();
    // SAFETY: as above, for the file system protocol of the device.
    let status = unsafe { (bs.handle_protocol)(device, &SIMPLE_FILE_SYSTEM_GUID, &mut volume) };
    if status != EFI_SUCCESS || volume.is_null() {
        return None;
    }
    let mut root: *mut FileProtocol = ptr::null_mut();
    let volume = volume as *mut SimpleFileSystem;
    // SAFETY: `volume` is the interface the firmware returned; `root` is a valid
    // pointer to write the directory in.
    let status = unsafe { ((*volume).open_volume)(volume, &mut root) };
    (status == EFI_SUCCESS && !root.is_null()).then_some(root)
}

/// Open `path` on `root` and return the file and its size.
fn open_file(root: *mut FileProtocol, path: &[u16]) -> Option<(*mut FileProtocol, usize)> {
    let mut file: *mut FileProtocol = ptr::null_mut();
    // SAFETY: `root` is an open directory, `path` is NUL terminated UCS-2 and
    // `file` is a valid pointer to write the handle in.
    let status = unsafe { ((*root).open)(root, &mut file, path.as_ptr(), FILE_MODE_READ, 0) };
    if status != EFI_SUCCESS || file.is_null() {
        return None;
    }
    // The information record is the three sizes, the dates, the attributes and
    // the name: 512 bytes hold any name this loader asks for.
    let mut info = [0u64; 64];
    let mut size = size_of_val(&info);
    // SAFETY: `file` is open, the buffer is `size` bytes and 8-byte aligned.
    let status =
        unsafe { ((*file).get_info)(file, &FILE_INFO_GUID, &mut size, info.as_mut_ptr().cast()) };
    if status != EFI_SUCCESS {
        // SAFETY: `file` is open.
        unsafe { ((*file).close)(file) };
        return None;
    }
    // SAFETY: the firmware filled a `FileInfo` at the start of the buffer.
    let length = unsafe { (*(info.as_ptr() as *const FileInfo)).file_size };
    Some((file, usize::try_from(length).ok()?))
}

/// Read `length` bytes of an open file into `buffer` with one call.
fn read_once(file: *mut FileProtocol, buffer: *mut u8, length: usize) -> bool {
    let mut count = length;
    // SAFETY: `file` is open and `buffer` has room for `length` bytes.
    let status = unsafe { ((*file).read)(file, &mut count, buffer) };
    status == EFI_SUCCESS && count == length
}

/// Read `length` bytes of an open file into `buffer` in pieces, showing how far
/// it got.
///
/// The test build fails after the first piece, to go through the other way.
fn read_in_chunks(file: *mut FileProtocol, buffer: *mut u8, length: usize) -> bool {
    let mut done = 0;
    let mut shown = usize::MAX;
    while done < length {
        let mut count = (length - done).min(READ_CHUNK_BYTES);
        // SAFETY: `file` is open and `buffer` has room for `length` bytes, of
        // which `count` remain from `done`.
        let status = unsafe { ((*file).read)(file, &mut count, buffer.add(done)) };
        if status != EFI_SUCCESS || count == 0 || count > length - done {
            return false;
        }
        done += count;
        if cfg!(feature = "test-firmware") {
            return false;
        }
        let percent = (done as u64 * 100 / length as u64) as usize;
        if percent != shown {
            shown = percent;
            show_progress(percent);
        }
    }
    true
}

/// Read a large file: in pieces first, and if the firmware fails one, again from
/// the start with a single call, since some get one of the two wrong. Closes the
/// file.
fn read_large_file(file: *mut FileProtocol, buffer: *mut u8, length: usize) -> bool {
    let mut read = read_in_chunks(file, buffer, length);
    say(format_args!(""));
    if !read {
        say(format_args!(
            "rabbit-uefi: reading in pieces failed, reading in one call"
        ));
        // SAFETY: `file` is open; zero is the start of the file.
        let status = unsafe { ((*file).set_position)(file, 0) };
        read = status == EFI_SUCCESS && read_once(file, buffer, length);
    }
    // SAFETY: `file` is open.
    unsafe { ((*file).close)(file) };
    read
}

/// Read `length` bytes of an open file into `buffer`, and close it.
fn read_file(file: *mut FileProtocol, buffer: *mut u8, length: usize) -> bool {
    let read = read_once(file, buffer, length);
    // SAFETY: `file` is open.
    unsafe { ((*file).close)(file) };
    read
}

/// The largest and the total free memory below [`KERNEL_LIMIT`], in bytes, as
/// the map of the firmware has it now. Zeros when the map cannot be read.
fn free_memory(bs: &BootServices) -> (u64, u64) {
    let Ok(map) = first_memory_map(bs) else {
        return (0, 0);
    };
    let (mut largest, mut total) = (0, 0);
    for index in 0..map.size / map.descriptor_size {
        // SAFETY: `first_memory_map` filled `size` bytes with descriptors of
        // `descriptor_size` bytes, at least the size of the structure.
        let descriptor = unsafe {
            ptr::read_unaligned(
                map.buffer.add(index * map.descriptor_size) as *const MemoryDescriptor
            )
        };
        if descriptor.kind == CONVENTIONAL_MEMORY && descriptor.physical_start < KERNEL_LIMIT {
            let bytes = descriptor
                .number_of_pages
                .saturating_mul(PAGE_SIZE as u64)
                .min(KERNEL_LIMIT + 1 - descriptor.physical_start);
            largest = largest.max(bytes);
            total += bytes;
        }
    }
    (largest, total)
}

/// Pages for an initramfs of `length` bytes: below 4 GiB when they fit there,
/// where every firmware can read a file to, else anywhere the kernel reaches.
/// Stops, saying how much memory is missing, when they fit in neither.
fn allocate_initramfs(bs: &BootServices, length: usize) -> u64 {
    let pages = length.div_ceil(PAGE_SIZE).max(1);
    let below = |limit| allocate_pages(bs, alloc_type::MAX_ADDRESS, LOADER_DATA, limit, pages);
    // OVMF hands out low memory even when asked for the highest below 32 GiB,
    // so the test build names an address above 4 GiB itself.
    #[cfg(feature = "test-firmware")]
    if let Ok(address) = allocate_pages(bs, alloc_type::ADDRESS, LOADER_DATA, 1 << 32, pages) {
        return address;
    }
    if let Ok(address) = below(0xffff_ffff) {
        return address;
    }
    below(KERNEL_LIMIT).unwrap_or_else(|status| {
        let (largest, total) = free_memory(bs);
        stop(format_args!(
            "rabbit-uefi: error: initramfs needs {} MiB of free RAM in one piece; \
             largest {} MiB, {} MiB in all (status 0x{status:x})",
            length.div_ceil(1 << 20),
            largest >> 20,
            total >> 20
        ))
    })
}

/// Read `\initramfs.cpio` and `\cmdline.txt` from the volume the loader was
/// started from, as a boot manager reads what it boots. A file that is not there
/// is not an error: the kernel then boots without it, as it does through PVH
/// when no module is given.
fn load_boot_files(bs: &BootServices, image: Handle, kernel_end: u64) -> BootFiles {
    let mut files = BootFiles {
        initramfs: None,
        cmdline: [0; CMDLINE_BYTES],
        cmdline_length: 0,
    };
    let Some(root) = open_volume(bs, image) else {
        say(format_args!(
            "rabbit-uefi: no file system on the boot volume"
        ));
        return files;
    };
    if let Some((file, length)) = open_file(root, &INITRAMFS_PATH) {
        let address = allocate_initramfs(bs, length);
        let pages = length.div_ceil(PAGE_SIZE).max(1);
        if in_kernel_range(address, pages, kernel_end) {
            fail("the only free memory for the initramfs is where the kernel goes");
        }
        if !read_large_file(file, address as *mut u8, length) {
            fail("cannot read \\initramfs.cpio");
        }
        say(format_args!(
            "rabbit-uefi: initramfs {length} bytes at 0x{address:x}"
        ));
        files.initramfs = Some((address, length as u64));
    }
    if let Some((file, length)) = open_file(root, &CMDLINE_PATH) {
        if length >= CMDLINE_BYTES {
            fail("\\cmdline.txt is longer than 511 bytes");
        }
        if !read_file(file, files.cmdline.as_mut_ptr(), length) {
            fail("cannot read \\cmdline.txt");
        }
        // A trailing newline is not part of the command line.
        let mut end = length;
        while end > 0 && matches!(files.cmdline[end - 1], b'\n' | b'\r') {
            end -= 1;
            files.cmdline[end] = 0;
        }
        files.cmdline_length = end;
        say(format_args!("rabbit-uefi: cmdline {end} bytes"));
    }
    // SAFETY: `root` is an open directory.
    unsafe { ((*root).close)(root) };
    files
}

/// Build the start info from the final memory map and check it with the parser
/// the kernel uses.
///
/// It takes the buffers by value, so the area behind them is turned into
/// `&'static mut` tables once: `Buffers` is only made by `allocate_buffers`.
///
/// The map is written as the firmware reports it. The areas the loader itself
/// holds (the start info area below 1 MiB and the kernel image) are loader
/// data, so they come out as RAM. That is deliberate: the kernel reserves
/// `[0, 1 MiB)` and its whole image before it frees any frame, so nothing it
/// hands out can overlap them, and the map does not need to hide them. The
/// start info area never relies on the map for that: it lives below 1 MiB,
/// which the kernel reserves.
///
/// The map is also what says that `[0x100000, kernel_end)` is free for the
/// kernel and which page below 640 KiB the other processors can start in.
fn build_start_info(
    map: &MemoryMap,
    rsdp: u64,
    buffers: Buffers,
    files: &BootFiles,
    screen: Option<Screen>,
    tsc_khz: Option<u64>,
    kernel_end: u64,
) -> Result<BootInfo<'static>, &'static str> {
    let count = collect_ranges(map, buffers.sorted)?;
    let merged = merge_adjacent(&buffers.sorted[..count], buffers.merged)
        .map_err(|_| "memory map cannot be merged")?;
    let ranges = &buffers.merged[..merged];
    if !covered_by_ram(ranges, elf::LOAD_MIN, kernel_end) {
        return Err("the firmware keeps memory where the kernel goes, at 0x100000");
    }
    // Zero when there is no page: the kernel then runs on one processor.
    let ap_page = low_page(
        ranges,
        AP_PAGE_DEFAULT,
        &[
            (buffers.handover, elf::PAGE_SIZE),
            (buffers.area, buffers.area_pages as u64 * elf::PAGE_SIZE),
            // The firmware may have had room for it down here, and it is RAM in
            // the map: the trampoline must not be written into it.
            files.initramfs.unwrap_or((0, 0)),
        ],
    )
    .unwrap_or(0);
    say(format_args!(
        "rabbit-uefi: AP trampoline page at 0x{ap_page:x}"
    ));
    // SAFETY: `allocate_buffers` allocated and zeroed the area with room for
    // `entries` memory map entries, `buffers` is consumed so this runs once per
    // area, nothing else references it, and it is never freed.
    let (memmap, modules) = unsafe { area_tables(buffers.area, buffers.entries) };
    let mut writer = StartInfoWriter::new(memmap, modules);
    writer.set_rsdp(rsdp);
    writer.set_table_paddrs(
        buffers.area + MEMMAP_OFFSET as u64,
        buffers.area + MODLIST_OFFSET as u64,
    );
    for &(start, length, kind) in &buffers.merged[..merged] {
        writer
            .push_memmap(start, length, kind)
            .map_err(|_| "memory map does not fit the start info area")?;
    }
    if let Some((paddr, size)) = files.initramfs {
        writer
            .push_module(paddr, size, 0)
            .map_err(|_| "the initramfs does not fit the module list")?;
    }
    let (mut start, memmap, modules) = writer.finish();
    let mut word = [0u8; LOADER_WORD_BYTES];
    let mut word_length = screen
        .and_then(|screen| screen.write_word(&mut word))
        .unwrap_or(0);
    word_length += tsc_khz
        .and_then(|khz| write_tsc_word(khz, &mut word[word_length..]))
        .unwrap_or(0);
    word_length +=
        write_ap_word(ap_page, &mut word[word_length..]).ok_or("no room for the loader words")?;
    if files.cmdline_length != 0 || word_length != 0 {
        // The command line lives at the end of the area, below 1 MiB with the
        // rest of the start info, where the kernel reads it: the words of the
        // loader first, then the file, which may hold the `--` of the program.
        let at =
            buffers.area + (MEMMAP_OFFSET + buffers.entries * size_of::<HvmMemmapEntry>()) as u64;
        // SAFETY: `allocate_buffers` reserved `LOADER_WORD_BYTES` and then
        // `CMDLINE_BYTES` after the memory map entries of the area, and nothing
        // else uses them. `word_length` is at most the first.
        unsafe {
            ptr::copy_nonoverlapping(word.as_ptr(), at as *mut u8, word_length);
            ptr::copy_nonoverlapping(
                files.cmdline.as_ptr(),
                (at as *mut u8).add(word_length),
                CMDLINE_BYTES,
            );
        }
        start.cmdline_paddr = at;
    }
    // SAFETY: same area, and the tables above are the only other references.
    let start = unsafe { store_header(buffers.area, start) };
    BootInfo::parse(start, memmap, modules).map_err(|_| "start info rejected")
}

#[no_mangle]
extern "efiapi" fn efi_main(image: Handle, st: *const SystemTable) -> usize {
    serial_init();
    // SAFETY: the firmware passes a valid system table that stays readable
    // until the end of the program.
    let st = unsafe { &*st };
    // SAFETY: a valid system table points to a valid boot services table.
    let bs = unsafe { &*st.boot_services };
    CONSOLE.store(st.con_out, Ordering::Relaxed);
    let screen = find_screen(bs);
    // SAFETY: nothing reads it before this store.
    unsafe { *FALLBACK.screen.get() = screen };
    // The firmware arms a watchdog that resets the machine after five minutes,
    // which would take an error away from the screen. Zero turns it off.
    // SAFETY: a timeout of zero takes no data.
    unsafe { (bs.set_watchdog_timer)(0, 0, 0, ptr::null()) };
    say(format_args!("rabbit-uefi: loading the kernel"));

    let rsdp = find_rsdp(st);
    let kernel = elf::parse(KERNEL_ELF).unwrap_or_else(|reason| fail(reason));

    #[cfg(feature = "test-firmware")]
    test_firmware::occupy(bs);

    // Before anything else asks for memory. If the firmware holds the range,
    // the image waits elsewhere.
    let staged = place_kernel(bs, &kernel);
    // The files of the volume are read before the buffers of the map, because
    // each allocation changes the map that `ExitBootServices` is given.
    let files = load_boot_files(bs, image, kernel.physical_end);
    let tsc_khz = measure_tsc_khz(bs);
    // The last line of the firmware console: printing can change the memory
    // map, and after a first call to `ExitBootServices` no console is safe.
    say(format_args!("rabbit-uefi: leaving boot services"));
    let buffers = allocate_buffers(bs);
    let (area, handover) = (buffers.area, buffers.handover);
    let mut map = first_memory_map(bs).unwrap_or_else(|reason| fail(reason));
    CONSOLE.store(ptr::null_mut(), Ordering::Relaxed);
    exit_boot_services(image, bs, &mut map).unwrap_or_else(|reason| fail(reason));

    say(format_args!(
        "rabbit-uefi: boot services exited, rsdp=0x{rsdp:x}"
    ));

    let info = build_start_info(
        &map,
        rsdp,
        buffers,
        &files,
        screen,
        tsc_khz,
        kernel.physical_end,
    )
    .unwrap_or_else(|reason| fail(reason));
    say(format_args!(
        "rabbit-uefi: start info ok, memmap={} entries, ram={} MiB, rsdp=0x{:x}, kernel=0x{:x}..0x{:x}",
        info.memmap().len(),
        info.total_ram() >> 20,
        info.start_info().rsdp_paddr,
        elf::LOAD_MIN,
        kernel.physical_end
    ));
    say(format_args!(
        "rabbit-uefi: entering PVH entry at 0x{:x}",
        kernel.entry
    ));
    serial_flush();
    // SAFETY: the thunk was installed by `allocate_buffers`, the start info at
    // `area` passed `BootInfo::parse`, `kernel.entry` was validated against
    // the loaded segments, and boot services have exited. `build_start_info`
    // checked the range of the kernel, `load_boot_files` kept the initramfs out
    // of it, and the start info is in the area, below 1 MiB.
    unsafe { enter_handover(handover, area, kernel.entry, &staged) }
}
