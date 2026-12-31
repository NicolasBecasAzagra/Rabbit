// SPDX-License-Identifier: GPL-2.0-only
//! AMD IOMMU (AMD-Vi): discovery, and translation turned on with every device mapped one to one.
//!
//! A device that does DMA reads and writes memory without the processor. An accelerator
//! has to, so the kernel needs a way to say which memory a device may reach; the IOMMU is
//! the hardware for that. This module finds the unit the firmware describes in the IVRS
//! table, reads its registers, builds the three structures the unit works from (the device
//! table, the command buffer and the event log) and turns translation on.
//!
//! In this step every device keeps the memory it could reach before: all 65536 entries of the
//! device table are "valid, translation valid, mode 0, read and write allowed", which the
//! specification and the Linux driver call pass-through. What changes is that every DMA now goes
//! through the unit, so the next step (a domain per device) only has to change entries.
//!
//! ## Not done here
//!
//! - A driver limits its device with [`attach`], which gives it a domain whose page table maps
//!   nothing, and [`map`] and [`unmap`], which add and take away the memory the driver hands it.
//!   After the drivers of the kernel have attached, [`deny_unattached`] turns every other entry
//!   into a blocked one, so a device nobody claimed cannot read or write anything.
//! - The exception is what the firmware asks for in the unity map ranges (`IVMD`) of the IVRS
//!   table: the memory a device keeps using after boot. Those stay mapped at their own address
//!   for the devices they name, in the blocked entries and in every domain.
//! - A device with a domain of its own can send no interrupt: its entry says to abort them.
//!   [`allow_interrupt`] gives it a remapping table with one valid entry, so it raises the vector it
//!   was given and no other, whatever it writes to the interrupt addresses. Without this a driver
//!   that can start a DMA could raise any vector on any processor.
//! - The I/O page fault log and the peripheral page request log.
//! - Only the I/O page fault entry of the event log is looked at ([`take_event`]); the others are
//!   returned raw.
//!
//! The register offsets are the ones of the AMD I/O Virtualization Technology (IOMMU)
//! specification, section "MMIO registers": the device table base at `0x00`, the command
//! buffer base at `0x08`, the event log base at `0x10`, the control register at `0x18`, the
//! extended feature register at `0x30` and the status register at `0x2020`.

use core::cell::UnsafeCell;

use rabbit_mm::phys_to_virt;

use rabbit_bootinfo::ivrs::{self, Alias, Unity};

use crate::acpi;
use crate::memory;
use crate::pci;
use crate::sync::IrqSpinLock;

/// Device table base address register.
const REG_DEVICE_TABLE: u64 = 0x00;
/// Command buffer base address register.
const REG_COMMAND_BASE: u64 = 0x08;
/// Event log base address register.
const REG_EVENT_BASE: u64 = 0x10;
/// Control register.
const REG_CONTROL: u64 = 0x18;
/// Command buffer head and tail pointers (byte offsets into the buffer).
const REG_COMMAND_HEAD: u64 = 0x2000;
const REG_COMMAND_TAIL: u64 = 0x2008;
/// Event log head and tail pointers.
const REG_EVENT_HEAD: u64 = 0x2010;
const REG_EVENT_TAIL: u64 = 0x2018;
/// Extended feature register.
const REG_EXTENDED_FEATURE: u64 = 0x30;
/// Status register.
const REG_STATUS: u64 = 0x2020;

/// What the first IOMMU of the machine reports, for the boot log and for the next steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Found {
    /// Where the firmware says its registers are.
    pub mmio_base: u64,
    /// The extended feature register the unit reports.
    pub features: u64,
    /// The control register at boot: translation is off until the kernel turns it on.
    pub control: u64,
}

/// Control register bits.
const CONTROL_IOMMU_EN: u64 = 1 << 0;
const CONTROL_EVENT_LOG_EN: u64 = 1 << 2;
const CONTROL_COMMAND_BUFFER_EN: u64 = 1 << 12;

/// The device table covers every PCI identifier: 65536 entries of 32 bytes, 2 MiB, which the
/// buddy allocator hands out as one aligned block of order 9. The size field of the base register
/// holds the number of 4 KiB pages minus one.
const TABLE_ORDER: u8 = 9;
const TABLE_ENTRIES: usize = 65536;
const TABLE_SIZE_FIELD: u64 = 511;
/// The command buffer and the event log are 8 KiB (order 1): 512 entries of 16 bytes, the length
/// code 9 in bits 59:56 of their base registers.
const QUEUE_ORDER: u8 = 1;
const QUEUE_BYTES: u64 = 8192;
const QUEUE_LENGTH_512: u64 = 9 << 56;
/// Address bits 51:12 of a base register.
const BASE_ADDRESS_MASK: u64 = 0x000f_ffff_ffff_f000;

/// First word of an entry that lets the device reach all memory: valid (bit 0), translation valid
/// (bit 1), page table mode 0, read and write allowed (bits 61 and 62).
const DTE_PASS_THROUGH: u64 = 1 | (1 << 1) | (1 << 61) | (1 << 62);
/// Domain identifier of the pass-through domain; zero is not used.
const DOMAIN_PASS_THROUGH: u64 = 1;
/// Domain identifier of the blocked entries, which all share one page table with nothing in it.
const DOMAIN_BLOCKED: u64 = 2;

/// Command types (bits 31:28 of the second word) and the completion wait store flag.
const COMMAND_COMPLETION_WAIT: u32 = 0x01;
const COMMAND_INVALIDATE_DEVICE: u32 = 0x02;
const COMMAND_INVALIDATE_INTERRUPTS: u32 = 0x05;
const COMMAND_INVALIDATE_ALL: u32 = 0x08;
const COMPLETION_STORE: u32 = 1;

/// Third word of a device table entry: interrupts are checked (`IV`, bit 0), the length of the
/// remapping table as a power of two (bits 4:1, 9 is 512 entries), the address of the table (bits
/// 51:6) and what is done with a fixed interrupt (`IntCtl`, bits 61:60: 0 aborts it, 2 remaps it).
const DTE_INTERRUPTS_CHECKED: u64 = 1;
const DTE_INTERRUPT_TABLE_512: u64 = 9 << 1;
const DTE_INTERRUPT_REMAP: u64 = 2 << 60;
/// An entry of the remapping table: valid (bit 0), the destination (bits 15:8) and the vector
/// (bits 23:16). The delivery is fixed and physical.
const IRTE_VALID: u32 = 1;

/// Spins to wait for the unit before giving up.
const WAIT_SPINS: u32 = 5_000_000;

fn write64(base: u64, offset: u64, value: u64) {
    // SAFETY: as in `read64`.
    unsafe { ((phys_to_virt(base) + offset) as *mut u64).write_volatile(value) }
}

fn read64(base: u64, offset: u64) -> u64 {
    // SAFETY: the caller mapped the window that holds `base + offset` uncached, and the
    // registers are 64 bit aligned.
    unsafe { ((phys_to_virt(base) + offset) as *const u64).read_volatile() }
}

/// Look for an IOMMU and print what it reports. A machine without one boots as before.
pub fn init(rsdp_paddr: u64) -> Option<Found> {
    let unit = match acpi::iommu(rsdp_paddr) {
        Ok(Some(unit)) => unit,
        Ok(None) => {
            crate::kprintln!("[iommu] none described by the firmware");
            return None;
        }
        Err(error) => {
            crate::kprintln!("[iommu] the IVRS table could not be read: {:?}", error);
            return None;
        }
    };
    if !memory::map_mmio_uncached(unit.mmio_base) {
        crate::kprintln!(
            "[iommu] registers at 0x{:x} are outside the direct map",
            unit.mmio_base
        );
        return None;
    }
    let features = read64(unit.mmio_base, REG_EXTENDED_FEATURE);
    let control = read64(unit.mmio_base, REG_CONTROL);
    let table = read64(unit.mmio_base, REG_DEVICE_TABLE);
    let status = read64(unit.mmio_base, REG_STATUS);
    crate::kprintln!(
        "[iommu] AMD-Vi block=0x{:x} device={:02x}:{:02x}.{} registers=0x{:x} table_efr=0x{:x}",
        unit.block_type,
        unit.device_id >> 8,
        (unit.device_id >> 3) & 0x1f,
        unit.device_id & 7,
        unit.mmio_base,
        unit.efr
    );
    crate::kprintln!(
        "[iommu] features=0x{:x} control=0x{:x} device_table=0x{:x} status=0x{:x}",
        features,
        control,
        table,
        status
    );
    // Bit 0 of the control register is IommuEn: the unit translates nothing while it is clear.
    crate::kprintln!(
        "IOMMU found registers=0x{:x} enabled={}",
        unit.mmio_base,
        control & 1
    );
    let found = Found {
        mmio_base: unit.mmio_base,
        features,
        control,
    };
    read_unity(rsdp_paddr);
    read_aliases(rsdp_paddr);
    match enable(&found) {
        Ok(()) => Some(found),
        Err(reason) => {
            crate::kprintln!("[iommu] translation not enabled: {}", reason);
            Some(found)
        }
    }
}

/// A zeroed block of `1 << order` pages, as a physical address.
fn alloc(order: u8) -> Result<u64, &'static str> {
    memory::with(|manager| manager.alloc_zeroed_block(order))
        .flatten()
        .ok_or("out of memory")
}

/// What the kernel keeps of the unit it turned on.
struct State {
    /// Physical address of the registers.
    base: u64,
    /// Physical address of the device table.
    table: u64,
    /// Physical address of the command buffer, and the next byte offset to write.
    commands: u64,
    tail: u64,
    /// Physical address of the word the unit writes when a completion wait finishes, and the last
    /// value it was asked to write.
    semaphore: u64,
    token: u64,
    /// Physical address of the event log, and the next byte offset to read.
    events: u64,
    /// Domain identifier the next [`attach`] hands out.
    next_domain: u16,
}

struct Cell(UnsafeCell<Option<State>>);

// SAFETY: written once while the boot is single threaded and afterwards only reached with `LOCK`.
unsafe impl Sync for Cell {}

static STATE: Cell = Cell(UnsafeCell::new(None));
static LOCK: IrqSpinLock = IrqSpinLock::new("iommu");

impl State {
    /// Append one command to the buffer and tell the unit.
    fn submit(&mut self, words: [u32; 4]) {
        // SAFETY: `commands` is the zeroed block this module allocated for the command buffer;
        // `tail` is a multiple of 16 below its 8 KiB length.
        unsafe {
            let slot = (phys_to_virt(self.commands) + self.tail) as *mut u32;
            for (index, word) in words.iter().enumerate() {
                slot.add(index).write_volatile(*word);
            }
        }
        self.tail = (self.tail + 16) % QUEUE_BYTES;
        write64(self.base, REG_COMMAND_TAIL, self.tail);
    }

    /// Drop everything the unit cached and wait until it says it is done: the completion wait
    /// writes a value to the semaphore word when every command before it has finished.
    fn flush_all(&mut self) -> Result<(), &'static str> {
        self.submit([0, COMMAND_INVALIDATE_ALL << 28, 0, 0]);
        self.wait()
    }

    /// Give the entry of `to` what the entry of `from` says, the word with the valid bits last.
    fn copy_entry(&mut self, from: u16, to: u16) -> Result<(), &'static str> {
        let (source, target) = (self.entry(from), self.entry(to));
        // SAFETY: both entries are inside the device table block.
        unsafe {
            for word in [1, 2, 0] {
                target
                    .add(word)
                    .write_volatile(source.add(word).read_volatile());
            }
        }
        self.submit([u32::from(to), COMMAND_INVALIDATE_INTERRUPTS << 28, 0, 0]);
        self.flush_device(to)
    }

    /// Replace the interrupt word of the entry of `device`, tell the unit, and give back the table
    /// the old one named.
    fn set_interrupts(&mut self, device: u16, word: u64) -> Result<(), &'static str> {
        let entry = self.entry(device);
        // SAFETY: the entry is inside the device table block.
        let old = unsafe { entry.add(2).read_volatile() };
        // SAFETY: as above.
        unsafe { entry.add(2).write_volatile(word) };
        self.submit([u32::from(device), COMMAND_INVALIDATE_INTERRUPTS << 28, 0, 0]);
        self.flush_device(device)?;
        if let Some(source) = source_of(device) {
            self.copy_entry(device, source)?;
        }
        // Only now has the unit stopped reading the old table.
        if old & PTE_ADDRESS != 0 {
            let _ = memory::with(|manager| manager.free_frame(old & PTE_ADDRESS));
        }
        Ok(())
    }

    /// Tell the unit that the entry of `device` changed, then wait. Without it the unit may keep
    /// using the old entry (the Linux driver sends the same command after every change).
    fn flush_device(&mut self, device: u16) -> Result<(), &'static str> {
        self.submit([u32::from(device), COMMAND_INVALIDATE_DEVICE << 28, 0, 0]);
        self.submit([0, COMMAND_INVALIDATE_ALL << 28, 0, 0]);
        self.wait()
    }

    /// A completion wait: the unit writes a token to the semaphore once every command before it
    /// has finished.
    fn wait(&mut self) -> Result<(), &'static str> {
        self.token += 1;
        let token = self.token;
        self.submit([
            (self.semaphore as u32 & !7) | COMPLETION_STORE,
            ((self.semaphore >> 32) as u32) | (COMMAND_COMPLETION_WAIT << 28),
            token as u32,
            (token >> 32) as u32,
        ]);
        let mut spins = 0;
        // SAFETY: `semaphore` is a frame this module allocated, read through the direct map.
        while unsafe { (phys_to_virt(self.semaphore) as *const u64).read_volatile() } != token {
            spins += 1;
            if spins > WAIT_SPINS {
                return Err("the unit did not finish the invalidation");
            }
            core::hint::spin_loop();
        }
        Ok(())
    }

    /// The four words of the device table entry of `device`.
    fn entry(&self, device: u16) -> *mut u64 {
        (phys_to_virt(self.table) + u64::from(device) * 32) as *mut u64
    }
}

/// Whether the unit is on and the device table is the kernel's.
pub fn enabled() -> bool {
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    unsafe { (*STATE.0.get()).is_some() }
}

/// Turn translation off and leave the unit as the firmware gave it, which is what
/// the next boot expects. No device may still be doing DMA: it would reach memory
/// unchecked. The Linux driver does the same when the machine goes down.
pub fn disable() {
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let Some(state) = (unsafe { (*STATE.0.get()).take() }) else {
        return;
    };
    let control =
        read64(state.base, REG_CONTROL) & !(CONTROL_COMMAND_BUFFER_EN | CONTROL_EVENT_LOG_EN);
    write64(state.base, REG_CONTROL, control);
    write64(state.base, REG_CONTROL, control & !CONTROL_IOMMU_EN);
}

/// Page table of three levels: 9 bits each over a 4 KiB page, so 39 bits of address.
const PAGE_TABLE_MODE: u64 = 3;
const IOVA_LIMIT: u64 = 1 << 39;
/// Page table entry bits: present, next level in bits 11:9, read and write allowed.
const PTE_PRESENT: u64 = 1;
const PTE_READ: u64 = 1 << 61;
const PTE_WRITE: u64 = 1 << 62;
const PTE_READ_WRITE: u64 = PTE_READ | PTE_WRITE;
const PTE_ADDRESS: u64 = 0x000f_ffff_ffff_f000;

/// Ranges the firmware asks to keep reachable, and how many there are.
const MAX_UNITY: usize = 16;

struct Ranges(UnsafeCell<[Option<Unity>; MAX_UNITY]>);

// SAFETY: written once by `read_unity` while the boot is single threaded and only
// read afterwards.
unsafe impl Sync for Ranges {}

/// Static: the boot stack is not to carry a table.
static UNITY: Ranges = Ranges(UnsafeCell::new([None; MAX_UNITY]));

/// Aliases the firmware describes, and how many there can be.
const MAX_ALIASES: usize = 16;

struct Aliases(UnsafeCell<[Option<Alias>; MAX_ALIASES]>);

// SAFETY: written once by `read_aliases` while the boot is single threaded and only read
// afterwards.
unsafe impl Sync for Aliases {}

static ALIASES: Aliases = Aliases(UnsafeCell::new([None; MAX_ALIASES]));

fn aliases() -> &'static [Option<Alias>; MAX_ALIASES] {
    // SAFETY: nothing writes after `read_aliases`.
    unsafe { &*ALIASES.0.get() }
}

/// The identifier the accesses of `device` carry, when it is not its own.
fn source_of(device: u16) -> Option<u16> {
    aliases()
        .iter()
        .flatten()
        .find(|alias| device >= alias.first && device <= alias.last)
        .map(|alias| alias.source)
        .filter(|&source| source != device)
}

/// Whether the unit cannot tell `device` from another: it signs as another, or another signs
/// as it. Such a device cannot be limited on its own.
pub fn shares_identifier(device: u16) -> bool {
    source_of(device).is_some()
        || aliases()
            .iter()
            .flatten()
            .any(|alias| alias.source == device && (alias.first, alias.last) != (device, device))
}

/// Read the aliases of every IVRS table.
fn read_aliases(rsdp_paddr: u64) {
    // SAFETY: boot is single threaded and nothing reads the cell yet.
    let found = unsafe { &mut *ALIASES.0.get() };
    let mut count = 0;
    let read = acpi::ivrs_tables(rsdp_paddr, |table| {
        ivrs::aliases(table, |alias| {
            crate::kprintln!(
                "[iommu] alias devices={:04x}-{:04x} source={:04x}",
                alias.first,
                alias.last,
                alias.source
            );
            if let Some(slot) = found.get_mut(count) {
                *slot = Some(alias);
                count += 1;
            } else {
                crate::kprintln!("[iommu] alias left out: the table holds {MAX_ALIASES}");
            }
        });
    });
    if let Err(error) = read {
        crate::kprintln!("[iommu] aliases could not be read: {:?}", error);
    }
}

/// The ranges read at boot.
fn unity() -> &'static [Option<Unity>; MAX_UNITY] {
    // SAFETY: nothing writes after `read_unity`.
    unsafe { &*UNITY.0.get() }
}

/// Read the unity ranges of every IVRS table.
fn read_unity(rsdp_paddr: u64) {
    // SAFETY: boot is single threaded and nothing reads the cell yet.
    let ranges = unsafe { &mut *UNITY.0.get() };
    let mut count = 0;
    let read = acpi::ivrs_tables(rsdp_paddr, |table| {
        for range in ivrs::unity_ranges(table) {
            crate::kprintln!(
                "[iommu] unity map devices={:04x}-{:04x} start=0x{:x} length=0x{:x} read={} write={}",
                range.first,
                range.last,
                range.start,
                range.length,
                u8::from(range.read),
                u8::from(range.write)
            );
            if let Some(slot) = ranges.get_mut(count) {
                *slot = Some(range);
                count += 1;
            } else {
                crate::kprintln!("[iommu] unity map left out: the table holds {MAX_UNITY}");
            }
        }
    });
    if let Err(error) = read {
        crate::kprintln!("[iommu] unity maps could not be read: {:?}", error);
    }
}

/// Put the unity ranges for which `wanted` answers into the page table at `root`.
fn map_unity(root: u64, wanted: impl Fn(&Unity) -> bool) -> Result<(), &'static str> {
    for range in unity().iter().flatten().filter(|range| wanted(range)) {
        let permissions =
            if range.read { PTE_READ } else { 0 } | if range.write { PTE_WRITE } else { 0 };
        let end = range.start.saturating_add(range.length);
        if end > IOVA_LIMIT {
            crate::kprintln!("[iommu] unity map at 0x{:x} is past 39 bits", range.start);
            continue;
        }
        map_pages(root, range.start, end, permissions)?;
    }
    Ok(())
}

/// Give a device a domain of its own whose page table maps nothing, so every DMA it does faults
/// until [`map`] says otherwise.
pub fn attach(device: u16) -> Result<(), &'static str> {
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let state = unsafe { (*STATE.0.get()).as_mut() }.ok_or("no IOMMU")?;
    let entry = state.entry(device);
    // SAFETY: `entry` is inside the device table block, which the kernel owns.
    let first = unsafe { entry.read_volatile() };
    // SAFETY: as above.
    let domain_of = unsafe { entry.add(1).read_volatile() } & 0xffff;
    if (first >> 9) & 7 == PAGE_TABLE_MODE && domain_of != DOMAIN_BLOCKED {
        return Ok(());
    }
    // The accesses may carry another identifier, whose entry then has to say the same. If that
    // one has a domain already (another device behind the same bridge), this one joins it.
    let source = source_of(device);
    if let Some(source) = source {
        let from = state.entry(source);
        // SAFETY: inside the device table block.
        let (first, domain) =
            unsafe { (from.read_volatile(), from.add(1).read_volatile() & 0xffff) };
        if (first >> 9) & 7 == PAGE_TABLE_MODE && domain != DOMAIN_BLOCKED {
            state.copy_entry(source, device)?;
            return Ok(());
        }
    }
    let root = alloc(0)?;
    map_unity(root, |range| range.covers(device))?;
    let domain = state.next_domain;
    state.next_domain += 1;
    // The second word first, the word with the valid bits last, so the unit never reads an entry
    // that is valid and half written.
    // SAFETY: as above.
    unsafe {
        entry.add(1).write_volatile(u64::from(domain));
        entry.add(2).write_volatile(DTE_INTERRUPTS_CHECKED);
        entry.write_volatile(
            1 | (1 << 1) | (PAGE_TABLE_MODE << 9) | (root & PTE_ADDRESS) | PTE_READ_WRITE,
        );
    }
    state.flush_device(device)?;
    match source {
        Some(source) => state.copy_entry(device, source),
        None => Ok(()),
    }
}

/// Let `device`, which has a domain, raise `vector` on the processor `destination` and nothing
/// else. The device sends it as the message whose data is the vector.
pub fn allow_interrupt(device: u16, vector: u8, destination: u8) -> Result<(), &'static str> {
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let state = unsafe { (*STATE.0.get()).as_mut() }.ok_or("no IOMMU")?;
    // A page holds the 512 entries of 4 bytes and is aligned as the unit asks.
    let table = alloc(0)?;
    let entry = IRTE_VALID | (u32::from(destination) << 8) | (u32::from(vector) << 16);
    // SAFETY: `table` is a zeroed page and the index is below 512.
    unsafe {
        (phys_to_virt(table) as *mut u32)
            .add(usize::from(vector))
            .write_volatile(entry);
    }
    state.set_interrupts(
        device,
        DTE_INTERRUPTS_CHECKED
            | DTE_INTERRUPT_TABLE_512
            | (table & PTE_ADDRESS)
            | DTE_INTERRUPT_REMAP,
    )
}

/// Take every interrupt away from `device` again.
pub fn block_interrupts(device: u16) -> Result<(), &'static str> {
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let state = unsafe { (*STATE.0.get()).as_mut() }.ok_or("no IOMMU")?;
    state.set_interrupts(device, DTE_INTERRUPTS_CHECKED)
}

/// Let `device` reach `bytes` bytes of memory from `phys`, at the same address (the address the
/// device uses is the physical one). `attach` has to come first.
pub fn map(device: u16, phys: u64, bytes: usize) -> Result<(), &'static str> {
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let state = unsafe { (*STATE.0.get()).as_mut() }.ok_or("no IOMMU")?;
    // SAFETY: the entry is inside the device table block.
    let (first, domain_of) = unsafe {
        let entry = state.entry(device);
        (entry.read_volatile(), entry.add(1).read_volatile() & 0xffff)
    };
    if (first >> 9) & 7 != PAGE_TABLE_MODE || first & 2 == 0 || domain_of == DOMAIN_BLOCKED {
        return Err("the device has no domain");
    }
    let root = first & PTE_ADDRESS;
    let start = phys & !0xfff;
    let end = (phys + bytes as u64).div_ceil(4096) * 4096;
    if end > IOVA_LIMIT {
        return Err("address beyond the 39 bits of the page table");
    }
    map_pages(root, start, end, PTE_READ_WRITE)?;
    state.flush_all()
}

/// Identity map the pages of `[start, end)` in the three level table at `root`,
/// with `permissions` in the leaves.
fn map_pages(root: u64, start: u64, end: u64, permissions: u64) -> Result<(), &'static str> {
    let mut page = start & !0xfff;
    while page < end {
        let mut table = root;
        for level in [3u64, 2, 1] {
            let shift = 12 + 9 * (level - 1);
            let index = (page >> shift) & 0x1ff;
            // SAFETY: `table` is a zeroed page this module allocated, `index` is below 512.
            let slot = unsafe { (phys_to_virt(table) as *mut u64).add(index as usize) };
            if level == 1 {
                // SAFETY: as above.
                unsafe { slot.write_volatile((page & PTE_ADDRESS) | PTE_PRESENT | permissions) };
            } else {
                // SAFETY: as above.
                let entry = unsafe { slot.read_volatile() };
                table = if entry & PTE_PRESENT != 0 {
                    entry & PTE_ADDRESS
                } else {
                    let next = alloc(0)?;
                    // The next level goes in bits 11:9 of the entry that points at the table.
                    // SAFETY: as above.
                    unsafe {
                        slot.write_volatile(
                            (next & PTE_ADDRESS)
                                | PTE_PRESENT
                                | ((level - 1) << 9)
                                | PTE_READ_WRITE,
                        )
                    };
                    next
                };
            }
        }
        page += 4096;
    }
    Ok(())
}

/// Take `bytes` bytes from `phys` away from `device`: the pages stop being reachable for it.
pub fn unmap(device: u16, phys: u64, bytes: usize) -> Result<(), &'static str> {
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let state = unsafe { (*STATE.0.get()).as_mut() }.ok_or("no IOMMU")?;
    // SAFETY: the entry is inside the device table block.
    let (first, domain_of) = unsafe {
        let entry = state.entry(device);
        (entry.read_volatile(), entry.add(1).read_volatile() & 0xffff)
    };
    if (first >> 9) & 7 != PAGE_TABLE_MODE || first & 2 == 0 || domain_of == DOMAIN_BLOCKED {
        return Err("the device has no domain");
    }
    let root = first & PTE_ADDRESS;
    let start = phys & !0xfff;
    let end = (phys + bytes as u64).div_ceil(4096) * 4096;
    let mut page = start;
    while page < end {
        let mut table = root;
        for level in [3u64, 2, 1] {
            let index = (page >> (12 + 9 * (level - 1))) & 0x1ff;
            // SAFETY: `table` is a page of this domain, `index` is below 512.
            let slot = unsafe { (phys_to_virt(table) as *mut u64).add(index as usize) };
            // SAFETY: as above.
            let entry = unsafe { slot.read_volatile() };
            if entry & PTE_PRESENT == 0 {
                break;
            }
            if level == 1 {
                // SAFETY: as above.
                unsafe { slot.write_volatile(0) };
            } else {
                table = entry & PTE_ADDRESS;
            }
        }
        page += 4096;
    }
    // What the firmware asks for stays, whatever a driver takes back.
    map_unity(root, |range| range.covers(device))?;
    state.flush_all()
}

/// Display controllers that are kept: more than a PC has.
const MAX_DISPLAYS: usize = 8;
/// Configuration register with the class code, and the base class of a display.
const CLASS_REGISTER: u8 = 0x08;
const CLASS_DISPLAY: u32 = 0x03;

/// The identifiers whose accesses a display controller makes, with the ones it
/// signs as. The kernel drives none of them, but the firmware left one scanning
/// out the picture the console is on: blocked, the screen would go dark.
fn displays() -> [Option<u16>; 2 * MAX_DISPLAYS] {
    let mut found = [None; 2 * MAX_DISPLAYS];
    let mut count = 0;
    let _ = pci::find(|at, _| {
        let class = pci::read_register(at.bus, at.device, at.function, CLASS_REGISTER)
            .map_or(0, rabbit_arch::pci::class_code);
        if class >> 16 == CLASS_DISPLAY && count < MAX_DISPLAYS {
            let id = u16::from(at.bus) << 8 | u16::from(at.device) << 3 | u16::from(at.function);
            crate::kprintln!(
                "[iommu] display {:02x}:{:02x}.{} stays pass-through",
                at.bus,
                at.device,
                at.function
            );
            found[2 * count] = Some(id);
            found[2 * count + 1] = source_of(id);
            count += 1;
        }
        false
    });
    found
}

/// Turn every entry that is still pass-through into a blocked one: valid, with a page table of
/// three levels that all share one empty top table, so a device that no driver attached reaches
/// nothing. Call it after the drivers of the kernel have attached their devices.
///
/// What the firmware lists as unity maps stays reachable for the devices it names,
/// and display controllers stay pass-through.
pub fn deny_unattached() -> Result<usize, &'static str> {
    let displays = displays();
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let state = unsafe { (*STATE.0.get()).as_mut() }.ok_or("no IOMMU")?;
    // One page table for every blocked device, with only what the firmware
    // asks for every device.
    let shared = alloc(0)?;
    map_unity(shared, Unity::is_for_all)?;
    let entry_of =
        |root: u64| 1 | (1 << 1) | (PAGE_TABLE_MODE << 9) | (root & PTE_ADDRESS) | PTE_READ_WRITE;
    let mut changed = 0;
    for device in 0..=u16::MAX {
        let entry = state.entry(device);
        // SAFETY: the entry is inside the device table block.
        if unsafe { (entry.read_volatile() >> 9) & 7 } != 0 || displays.contains(&Some(device)) {
            continue;
        }
        let named = unity()
            .iter()
            .flatten()
            .any(|range| !range.is_for_all() && range.covers(device));
        // A device the firmware names has a domain of its own with its ranges.
        let (domain, root) = if named {
            let root = alloc(0)?;
            map_unity(root, |range| range.covers(device))?;
            let domain = state.next_domain;
            state.next_domain += 1;
            (u64::from(domain), root)
        } else {
            (DOMAIN_BLOCKED, shared)
        };
        // SAFETY: as above.
        unsafe {
            entry.add(1).write_volatile(domain);
            entry.write_volatile(entry_of(root));
        }
        changed += 1;
    }
    state.flush_all()?;
    Ok(changed)
}

/// One entry of the event log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Event {
    /// Event type: 2 is an I/O page fault.
    pub kind: u8,
    /// PCI identifier of the device that caused it.
    pub device: u16,
    /// Address the device used.
    pub address: u64,
    /// The four words of the entry as the unit wrote them.
    pub raw: [u32; 4],
}

/// Event type of an I/O page fault.
pub const EVENT_IO_PAGE_FAULT: u8 = 2;

/// Take the oldest entry of the event log, if there is one.
pub fn take_event() -> Option<Event> {
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let state = unsafe { (*STATE.0.get()).as_mut() }?;
    let head = read64(state.base, REG_EVENT_HEAD);
    let tail = read64(state.base, REG_EVENT_TAIL);
    if head == tail {
        return None;
    }
    // SAFETY: `head` is a multiple of 16 below the 8 KiB of the log the unit keeps in range.
    let words = unsafe {
        let slot = (phys_to_virt(state.events) + head) as *const u32;
        [
            slot.read_volatile(),
            slot.add(1).read_volatile(),
            slot.add(2).read_volatile(),
            slot.add(3).read_volatile(),
        ]
    };
    write64(state.base, REG_EVENT_HEAD, (head + 16) % QUEUE_BYTES);
    Some(Event {
        kind: ((words[1] >> 28) & 0xf) as u8,
        device: words[0] as u16,
        address: (u64::from(words[3]) << 32) | u64::from(words[2]),
        raw: words,
    })
}

/// Build the structures, point the unit at them and turn translation on with every device
/// mapped one to one.
fn enable(found: &Found) -> Result<(), &'static str> {
    let base = found.mmio_base;
    if found.control & CONTROL_IOMMU_EN != 0 {
        return Err("the firmware left the unit enabled");
    }
    let table = alloc(TABLE_ORDER)?;
    let commands = alloc(QUEUE_ORDER)?;
    let events = alloc(QUEUE_ORDER)?;
    let semaphore = alloc(0)?;

    // Every entry: pass-through in the first word, the domain in the second.
    // SAFETY: `table` is the zeroed 2 MiB block just allocated; the loop writes 65536 entries of
    // four 64 bit words inside it.
    unsafe {
        let entries = phys_to_virt(table) as *mut u64;
        for index in 0..TABLE_ENTRIES {
            entries.add(index * 4).write(DTE_PASS_THROUGH);
            entries.add(index * 4 + 1).write(DOMAIN_PASS_THROUGH);
        }
    }

    write64(
        base,
        REG_DEVICE_TABLE,
        (table & BASE_ADDRESS_MASK) | TABLE_SIZE_FIELD,
    );
    write64(base, REG_COMMAND_HEAD, 0);
    write64(base, REG_COMMAND_TAIL, 0);
    write64(
        base,
        REG_COMMAND_BASE,
        (commands & BASE_ADDRESS_MASK) | QUEUE_LENGTH_512,
    );
    write64(base, REG_EVENT_HEAD, 0);
    write64(base, REG_EVENT_TAIL, 0);
    write64(
        base,
        REG_EVENT_BASE,
        (events & BASE_ADDRESS_MASK) | QUEUE_LENGTH_512,
    );

    // Buffers first, translation second, as the Linux driver does.
    let control = read64(base, REG_CONTROL);
    write64(
        base,
        REG_CONTROL,
        control | CONTROL_COMMAND_BUFFER_EN | CONTROL_EVENT_LOG_EN,
    );
    write64(
        base,
        REG_CONTROL,
        control | CONTROL_COMMAND_BUFFER_EN | CONTROL_EVENT_LOG_EN | CONTROL_IOMMU_EN,
    );

    let mut state = State {
        base,
        table,
        commands,
        tail: 0,
        semaphore,
        token: 0x5261_6262_6974_0000,
        events,
        next_domain: 3,
    };
    state.flush_all()?;

    let status = read64(base, REG_STATUS);
    let head = read64(base, REG_EVENT_HEAD);
    let event_tail = read64(base, REG_EVENT_TAIL);
    crate::kprintln!(
        "[iommu] device table 0x{:x} ({} KiB), commands 0x{:x}, events 0x{:x}, status=0x{:x}",
        table,
        (TABLE_ENTRIES * 32) / 1024,
        commands,
        events,
        status
    );
    if head != event_tail {
        return Err("the unit logged an event while it was being enabled");
    }
    // SAFETY: boot is single threaded and nothing reads the cell yet.
    unsafe { *STATE.0.get() = Some(state) };
    crate::kprintln!(
        "IOMMU translation on devices={} pass-through",
        TABLE_ENTRIES
    );
    Ok(())
}
