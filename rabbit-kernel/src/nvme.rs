// SPDX-License-Identifier: GPL-2.0-only
//! NVMe driver: one controller, the first namespace, read only.
//!
//! The controller is a PCI function of class `01:08:02` whose registers sit in
//! the memory region of base address register zero. The driver follows the
//! initialisation of the NVMe 1.4 base specification, section 7.6.1:
//!
//! 1. disable the controller and wait for `CSTS.RDY` to clear;
//! 2. place the admin submission and completion queues and write their
//!    addresses and sizes;
//! 3. enable the controller and wait for `CSTS.RDY` to set;
//! 4. identify the controller and the first namespace;
//! 5. create one I/O completion queue and one I/O submission queue.
//!
//! Every command is polled: the driver rings the doorbell and reads the
//! completion queue until the phase bit of the next entry flips. No interrupt
//! is routed, which keeps the driver usable before the interrupt controller is
//! programmed and under the same rules as the network card.
//!
//! ## What it does not implement
//!
//! - Namespaces beyond the first (`NSID` 1 only).
//! - Power states, namespace management, firmware commands and every optional
//!   feature: the driver sends identify, create queue and read, nothing else.
//! - The write path: there is no write, flush or trim command. The disk is
//!   mounted read only and the kernel never changes it.
//! - Interrupts, more than one I/O queue pair, and more than one command in
//!   flight.
//! - Metadata and protection information: a namespace format with metadata
//!   per block is refused.
//! - A controller without the NVM command set, or a page size other than
//!   4 KiB.
//!
//! ## Where the registers live
//!
//! The firmware's address is kept. Without firmware the base address register
//! is zero, and the kernel gives a controller on bus zero a window at
//! [`BAR_BASE`]; it does the same for one the firmware placed past what it can
//! map. The registers are mapped uncached either way.

use core::cell::UnsafeCell;
use core::sync::atomic::{fence, AtomicU32, Ordering};

use rabbit_arch::pci as pci_arch;
use rabbit_mm::{phys_to_virt, FRAME_SIZE};

use crate::iommu;
use crate::memory;
use crate::pci::{self, read_register, read_register_raw, write_register, Function};
use crate::sync::IrqSpinLock;

/// Class code of an NVM Express controller: mass storage, non-volatile memory,
/// NVMe interface.
const CLASS_NVME: u32 = 0x01_08_02;

/// Configuration register with the command and status words.
const COMMAND_REGISTER: u8 = 0x04;

/// Configuration register of the first base address.
const BAR0_REGISTER: u8 = 0x10;

/// Configuration register of the second base address, the upper half of a
/// 64-bit region.
const BAR1_REGISTER: u8 = 0x14;

/// Command register bit: the function decodes its I/O ports.
const COMMAND_IO: u32 = 1 << 0;

/// Command register bit: the function decodes its memory region.
const COMMAND_MEMORY: u32 = 1 << 1;

/// Command register bit: the function may read and write guest memory.
const COMMAND_BUS_MASTER: u32 = 1 << 2;

/// Base address register bit: the region is memory, not ports.
const BAR_IO: u32 = 1;

/// Base address register bits that hold flags, not address.
const BAR_FLAGS: u32 = 0xf;

/// Physical address the kernel gives the registers of a controller that has none.
///
/// It lies in the 32-bit hole below the input output APIC at `0xfec00000`,
/// where no RAM exists and the direct map can reach it.
const BAR_BASE: u64 = 0xfe00_0000;

/// Largest register window the driver accepts: the doorbells of the queues it
/// uses end well before this.
const BAR_LIMIT: u32 = 2 * 1024 * 1024;

/// Register: controller capabilities, 64 bits.
const REG_CAP: usize = 0x00;
/// Register: controller configuration.
const REG_CC: usize = 0x14;
/// Register: controller status.
const REG_CSTS: usize = 0x1c;
/// Register: admin queue attributes.
const REG_AQA: usize = 0x24;
/// Register: admin submission queue base, 64 bits.
const REG_ASQ: usize = 0x28;
/// Register: admin completion queue base, 64 bits.
const REG_ACQ: usize = 0x30;
/// First doorbell register.
const REG_DOORBELLS: usize = 0x1000;

/// `CC.EN`.
const CC_ENABLE: u32 = 1;
/// `CC` with the I/O queue entry sizes set (64 bytes and 16 bytes), the NVM
/// command set, 4 KiB pages and round robin arbitration.
const CC_SETUP: u32 = (6 << 16) | (4 << 20);
/// `CC.SHN`: the field, and the value that asks for a normal shutdown.
const CC_SHUTDOWN_MASK: u32 = 0b11 << 14;
const CC_SHUTDOWN_NORMAL: u32 = 0b01 << 14;
/// `CSTS.SHST`: the field, and the value that says the shutdown is done.
const CSTS_SHUTDOWN_MASK: u32 = 0b11 << 2;
const CSTS_SHUTDOWN_COMPLETE: u32 = 0b10 << 2;
/// `CSTS.RDY`.
const CSTS_READY: u32 = 1;
/// `CSTS.CFS`: the controller reports a fatal status.
const CSTS_FATAL: u32 = 1 << 1;

/// Entries of every queue. One page holds 64 submission entries of 64 bytes.
const QUEUE_ENTRIES: u16 = 64;
/// Bytes of a submission entry.
const SQ_ENTRY: usize = 64;
/// Bytes of a completion entry.
const CQ_ENTRY: usize = 16;

/// Admin opcode: create an I/O submission queue.
const ADMIN_CREATE_SQ: u8 = 0x01;
/// Admin opcode: create an I/O completion queue.
const ADMIN_CREATE_CQ: u8 = 0x05;
/// Admin opcode: identify.
const ADMIN_IDENTIFY: u8 = 0x06;
/// NVM opcode: read.
const IO_READ: u8 = 0x02;

/// Identifier of the I/O queue pair.
const IO_QUEUE: u16 = 1;

/// Pages of the data buffer: one command moves at most this many.
const BUFFER_PAGES: usize = 16;
/// Bytes of the data buffer.
const BUFFER_BYTES: usize = BUFFER_PAGES * FRAME_SIZE;
/// Buddy order of the data buffer block.
const BUFFER_ORDER: u8 = 4;

/// Reads of a register before the driver gives up on a step of the setup.
const SETUP_SPINS: u32 = 20_000_000;
/// How long the controller has to finish a shutdown, and how many reads of its
/// status stand for that where there is no calibrated clock.
const SHUTDOWN_NANOSECONDS: u64 = 2_000_000_000;
const SHUTDOWN_SPINS: u32 = 2_000_000;
/// Reads of a completion entry before the driver gives up on a command.
const COMMAND_SPINS: u32 = 100_000_000;

/// Why the controller could not be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The base address register is not a memory region the driver can use.
    BarUnsupported,
    /// The kernel could not map the registers.
    MapFailed,
    /// The controller needs something the driver does not do.
    Unsupported(&'static str),
    /// The kernel has no memory for a queue or the buffer.
    OutOfMemory,
    /// The controller did not change state in time.
    Timeout(&'static str),
    /// The controller reported a fatal status.
    Fatal,
    /// A command finished with an error: status code type and code.
    Command(u8, u8),
    /// A read goes past the end of the namespace.
    OutOfRange,
}

/// One queue pair: the memory of both rings and where the controller is.
struct Queue {
    submission: u64,
    completion: u64,
    /// Next free submission entry.
    tail: u16,
    /// Next completion entry to read.
    head: u16,
    /// Phase bit that marks a new completion entry.
    phase: bool,
    /// Offset of the doorbell of the submission queue.
    sq_doorbell: usize,
    /// Offset of the doorbell of the completion queue.
    cq_doorbell: usize,
}

/// The controller and what the driver learnt about it.
pub struct Controller {
    registers: u64,
    admin: Queue,
    io: Queue,
    /// Physical address of the page that holds a list of page addresses.
    prp_list: u64,
    /// Physical address of the data buffer.
    buffer: u64,
    /// Bytes of one logical block.
    block_size: u32,
    /// Blocks of the first namespace.
    blocks: u64,
    /// Next command identifier.
    next_id: u16,
    /// Start of the byte range the buffer holds, and how many bytes.
    cached_start: u64,
    cached_length: usize,
}

struct Cell(UnsafeCell<Option<Controller>>);

// SAFETY: the cell is written once during single-threaded boot and afterwards
// only reached with `LOCK` held.
unsafe impl Sync for Cell {}

static DISK: Cell = Cell(UnsafeCell::new(None));
static LOCK: IrqSpinLock = IrqSpinLock::new("nvme");

/// Capacity of the disk in bytes, when the machine has one.
pub fn capacity() -> Option<u64> {
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let disk = unsafe { (*DISK.0.get()).as_ref() }?;
    Some(disk.blocks * u64::from(disk.block_size))
}

/// Read `out.len()` bytes starting at byte `offset` of the disk.
///
/// The read is split in commands of at most 64 KiB, and the lock is released
/// between them so a long read does not keep interrupts off.
pub fn read(offset: u64, out: &mut [u8]) -> Result<(), Error> {
    let mut done = 0;
    while done < out.len() {
        let _guard = LOCK.lock();
        // SAFETY: `LOCK` is held for the whole use of the controller.
        let Some(disk) = (unsafe { (*DISK.0.get()).as_mut() }) else {
            return Err(Error::Unsupported("no disk"));
        };
        done += disk.read_some(offset + done as u64, &mut out[done..])?;
    }
    Ok(())
}

/// Tell the controller the machine is going away (NVMe 2.0, `CC.SHN`), so that
/// a disk does not count an unsafe shutdown.
pub fn stop() {
    let _guard = LOCK.lock();
    // SAFETY: `LOCK` is held.
    let Some(disk) = (unsafe { (*DISK.0.get()).take() }) else {
        return;
    };
    let configuration = read32(disk.registers, REG_CC) & !CC_SHUTDOWN_MASK;
    write32(disk.registers, REG_CC, configuration | CC_SHUTDOWN_NORMAL);
    // A controller that never says it is done does not hold the machine: the
    // wait is bounded by the clock, or by reads where the clock stands still.
    let timed = crate::clock::tsc_hz() != 0;
    let until = crate::clock::uptime_nanoseconds() + SHUTDOWN_NANOSECONDS;
    let mut reads = 0;
    loop {
        let status = read32(disk.registers, REG_CSTS);
        // All ones: the controller is gone.
        if status == u32::MAX || status & CSTS_SHUTDOWN_MASK == CSTS_SHUTDOWN_COMPLETE {
            break;
        }
        reads += 1;
        let late = if timed {
            crate::clock::uptime_nanoseconds() >= until
        } else {
            reads >= SHUTDOWN_SPINS
        };
        if late {
            break;
        }
        // Interrupts are off here, and another processor may be waiting.
        crate::tlb::service_pending();
        core::hint::spin_loop();
    }
}

/// Find the controller and bring it up. Returns whether a disk exists.
///
/// A machine without a controller is not an error. A controller that fails is
/// reported and the boot goes on without a disk.
pub fn init() -> bool {
    let Some(at) = find() else {
        return false;
    };
    match setup(at) {
        Ok(controller) => {
            crate::kprintln!(
                "[nvme] disk: {} blocks of {} bytes, {} MiB",
                controller.blocks,
                controller.block_size,
                controller.blocks * u64::from(controller.block_size) / (1024 * 1024)
            );
            let mut controller = controller;
            if DMA_DEVICE.load(Ordering::Relaxed) != u32::MAX {
                controller.dma_probe();
            }
            // SAFETY: boot is single threaded and nothing reads the cell yet.
            unsafe { *DISK.0.get() = Some(controller) };
            true
        }
        Err(error) => {
            crate::kprintln!("[nvme] {:?}", error);
            false
        }
    }
}

/// Walk bus zero for the first NVMe controller.
fn find() -> Option<Function> {
    pci::find(|at, _| {
        read_register(at.bus, at.device, at.function, 0x08)
            .is_ok_and(|class| pci_arch::class_code(class) == CLASS_NVME)
    })
}

fn setup(at: Function) -> Result<Controller, Error> {
    let Function {
        bus,
        device,
        function,
    } = at;
    let low =
        read_register(bus, device, function, BAR0_REGISTER).map_err(|_| Error::BarUnsupported)?;
    if low & BAR_IO != 0 {
        return Err(Error::BarUnsupported);
    }
    // A 64-bit region (type bits 10) uses the next register for the high half.
    let wide = (low >> 1) & 0x3 == 0x2;
    let high = if wide {
        read_register_raw(bus, device, function, BAR1_REGISTER)
    } else {
        0
    };
    // The upper half of the register is the status, which a written one would
    // clear.
    let command = read_register(bus, device, function, COMMAND_REGISTER)
        .map_err(|_| Error::BarUnsupported)?
        & 0xffff;
    // The function must not decode while the address register holds anything
    // but its address (PCI Local Bus 3.0, 6.2.5.1).
    write_register(
        bus,
        device,
        function,
        COMMAND_REGISTER,
        command & !(COMMAND_IO | COMMAND_MEMORY),
    );

    // Size the region: all ones in, the mask of the address bits comes out.
    write_register(bus, device, function, BAR0_REGISTER, u32::MAX);
    let sized = read_register(bus, device, function, BAR0_REGISTER);
    write_register(bus, device, function, BAR0_REGISTER, low);

    let sized = sized.unwrap_or(0);
    let size = (!(sized & !BAR_FLAGS)).wrapping_add(1);
    let sized_well = size.is_power_of_two() && (0x2000..=BAR_LIMIT).contains(&size);
    let placed = u64::from(high) << 32 | u64::from(low & !BAR_FLAGS);
    // The address stays where it was put: behind a bridge nothing else is
    // forwarded, and on bus zero it may be one the platform needs. One that is
    // missing or out of reach is replaced, on bus zero only.
    let keep = placed != 0 && placed < memory::MMIO_SPAN;
    let registers_at = if keep { placed } else { BAR_BASE };
    if sized_well && !keep && bus == 0 {
        write_register(
            bus,
            device,
            function,
            BAR0_REGISTER,
            (BAR_BASE as u32) | (low & BAR_FLAGS),
        );
        if wide {
            write_register(bus, device, function, BAR1_REGISTER, 0);
        }
    }
    write_register(bus, device, function, COMMAND_REGISTER, command);
    if !sized_well || (!keep && bus != 0) {
        return Err(Error::BarUnsupported);
    }
    crate::kprintln!(
        "[nvme] registers at 0x{:x}, {}",
        registers_at,
        if keep { "where they were" } else { "assigned" }
    );
    write_register(
        bus,
        device,
        function,
        COMMAND_REGISTER,
        command | COMMAND_MEMORY | COMMAND_BUS_MASTER,
    );

    // The doorbells are in the first 8 KiB and the window is mapped by 2 MiB
    // pages, so one mapping covers the region.
    if !memory::map_mmio_uncached(registers_at) {
        return Err(Error::MapFailed);
    }
    let registers = phys_to_virt(registers_at);

    let cap = read64(registers, REG_CAP);
    if cap == u64::MAX {
        return Err(Error::Unsupported("no registers at the address"));
    }
    // `CAP.TO`, bits 31:24: the longest `CSTS.RDY` takes to follow `CC.EN`, in
    // units of 500 ms.
    let ready_units = ((cap >> 24) & 0xff).max(1);
    let ready_nanoseconds = ready_units * 500_000_000;
    let max_entries = (cap & 0xffff) as u16 + 1;
    let stride = 4usize << ((cap >> 32) & 0xf);
    let nvm_command_set = (cap >> 37) & 1 == 1;
    let min_page_shift = 12 + ((cap >> 48) & 0xf);
    if !nvm_command_set {
        return Err(Error::Unsupported("no NVM command set"));
    }
    if min_page_shift > 12 {
        return Err(Error::Unsupported("page size above 4 KiB"));
    }
    if max_entries < QUEUE_ENTRIES {
        return Err(Error::Unsupported("queues shorter than 64 entries"));
    }

    // 1. Disable and wait for the controller to stop.
    write32(registers, REG_CC, read32(registers, REG_CC) & !CC_ENABLE);
    wait_ready(registers, false, ready_nanoseconds, "disable")?;

    // The IOMMU, when the machine has one, limits the controller to the memory the driver gives
    // it below: it gets a domain that maps nothing, and every block allocated next is mapped.
    let device_id = (u16::from(bus) << 8) | (u16::from(device) << 3) | u16::from(function);
    // The kernel drives it from here on: no program may open it.
    crate::pci::claim(device_id);
    if iommu::enabled() {
        iommu::attach(device_id).map_err(Error::Unsupported)?;
        DMA_DEVICE.store(u32::from(device_id), Ordering::Relaxed);
    }

    // 2. The admin queues and the memory the driver needs for the commands.
    let admin_sq = alloc_block(0)?;
    let admin_cq = alloc_block(0)?;
    let io_sq = alloc_block(0)?;
    let io_cq = alloc_block(0)?;
    let identify = alloc_block(0)?;
    let prp_list = alloc_block(0)?;
    let buffer = alloc_block(BUFFER_ORDER)?;

    write32(
        registers,
        REG_AQA,
        (u32::from(QUEUE_ENTRIES - 1) << 16) | u32::from(QUEUE_ENTRIES - 1),
    );
    write64(registers, REG_ASQ, admin_sq);
    write64(registers, REG_ACQ, admin_cq);

    // 3. Enable.
    write32(registers, REG_CC, CC_SETUP | CC_ENABLE);
    wait_ready(registers, true, ready_nanoseconds, "enable")?;

    let mut controller = Controller {
        registers,
        admin: Queue {
            submission: admin_sq,
            completion: admin_cq,
            tail: 0,
            head: 0,
            phase: true,
            sq_doorbell: REG_DOORBELLS,
            cq_doorbell: REG_DOORBELLS + stride,
        },
        io: Queue {
            submission: io_sq,
            completion: io_cq,
            tail: 0,
            head: 0,
            phase: true,
            sq_doorbell: REG_DOORBELLS + 2 * usize::from(IO_QUEUE) * stride,
            cq_doorbell: REG_DOORBELLS + (2 * usize::from(IO_QUEUE) + 1) * stride,
        },
        prp_list,
        buffer,
        block_size: 0,
        blocks: 0,
        next_id: 1,
        cached_start: 0,
        cached_length: 0,
    };

    // 4. Identify the controller, then the first namespace.
    controller.admin_command(ADMIN_IDENTIFY, 0, identify, [1, 0, 0, 0, 0, 0])?;
    let data = phys_to_virt(identify) as *const u8;
    let mut model = [0u8; 40];
    // SAFETY: `identify` is a page the controller just filled; the model name
    // is the 40 bytes at offset 24.
    unsafe { core::ptr::copy_nonoverlapping(data.add(24), model.as_mut_ptr(), 40) };
    let model_text = core::str::from_utf8(&model).unwrap_or("?").trim();
    crate::kprintln!("[nvme] controller: {}", model_text);

    controller.admin_command(ADMIN_IDENTIFY, 1, identify, [0, 0, 0, 0, 0, 0])?;
    // SAFETY: as above; the namespace data is 4096 bytes.
    let (size, flbas, formats) = unsafe {
        (
            (data as *const u64).read_volatile(),
            data.add(26).read_volatile(),
            data.add(128),
        )
    };
    let format = usize::from(flbas & 0xf);
    // SAFETY: the format table has 64 entries of 4 bytes and `format` is four bits.
    let descriptor = unsafe { (formats.add(format * 4) as *const u32).read_unaligned() };
    let metadata = descriptor & 0xffff;
    let shift = (descriptor >> 16) & 0xff;
    if metadata != 0 {
        return Err(Error::Unsupported("metadata per block"));
    }
    if !(9..=12).contains(&shift) {
        return Err(Error::Unsupported("block size outside 512 to 4096 bytes"));
    }
    controller.block_size = 1 << shift;
    controller.blocks = size;

    // 5. The I/O queue pair. The completion queue goes first.
    let queue_bits = u32::from(QUEUE_ENTRIES - 1) << 16;
    controller.admin_command(
        ADMIN_CREATE_CQ,
        0,
        io_cq,
        [queue_bits | u32::from(IO_QUEUE), 1, 0, 0, 0, 0],
    )?;
    controller.admin_command(
        ADMIN_CREATE_SQ,
        0,
        io_sq,
        [
            queue_bits | u32::from(IO_QUEUE),
            (u32::from(IO_QUEUE) << 16) | 1,
            0,
            0,
            0,
            0,
        ],
    )?;
    Ok(controller)
}

impl Controller {
    /// Send one admin command and wait for it.
    ///
    /// `namespace` is the identifier of the namespace, `prp1` the address of
    /// the data page and `dwords` the command dwords 10 to 15.
    fn admin_command(
        &mut self,
        opcode: u8,
        namespace: u32,
        prp1: u64,
        dwords: [u32; 6],
    ) -> Result<(), Error> {
        let id = self.take_id();
        let entry = entry(opcode, id, namespace, prp1, 0, dwords);
        let registers = self.registers;
        submit(registers, &mut self.admin, &entry);
        complete(registers, &mut self.admin, id)
    }

    fn take_id(&mut self) -> u16 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    /// Fill the buffer with the blocks that hold `offset` and copy what fits
    /// into `out`. Returns the number of bytes copied.
    fn read_some(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, Error> {
        let capacity = self.blocks * u64::from(self.block_size);
        if offset >= capacity {
            return Err(Error::OutOfRange);
        }
        let hit =
            offset >= self.cached_start && offset < self.cached_start + self.cached_length as u64;
        if !hit {
            let block = u64::from(self.block_size);
            let first = offset / block;
            let count = ((BUFFER_BYTES as u64 / block).min(self.blocks - first)) as u32;
            self.read_blocks(first, count)?;
            self.cached_start = first * block;
            self.cached_length = (count as usize) * block as usize;
        }
        let within = (offset - self.cached_start) as usize;
        let count = out.len().min(self.cached_length - within);
        let source = phys_to_virt(self.buffer) as *const u8;
        // SAFETY: the buffer holds `cached_length` bytes, and `within + count`
        // does not pass it.
        unsafe { core::ptr::copy_nonoverlapping(source.add(within), out.as_mut_ptr(), count) };
        Ok(count)
    }

    /// Ask the controller to read the first block into a page the IOMMU was not told about. The
    /// data must not arrive (the page stays zero, and block zero is not zero) and the unit must
    /// log I/O page faults naming this device.
    ///
    /// The address of the fault is not required: the unit that QEMU emulates writes the entry
    /// with the address field empty, while the specification has it. When it is there, it has to
    /// be this page.
    fn dma_probe(&mut self) {
        let device = DMA_DEVICE.load(Ordering::Relaxed) as u16;
        let Some(stray) = memory::with(|manager| manager.alloc_zeroed_block(0)).flatten() else {
            crate::kprintln!("[nvme] IOMMU probe skipped: no memory");
            return;
        };
        // Entries from the setup are not the answer to this command.
        while iommu::take_event().is_some() {}
        let id = self.take_id();
        let command = entry(IO_READ, id, 1, stray, 0, [0, 0, 0, 0, 0, 0]);
        let registers = self.registers;
        submit(registers, &mut self.io, &command);
        let outcome = complete(registers, &mut self.io, id);
        let mut faults = 0u32;
        while let Some(event) = iommu::take_event() {
            let here = event.address == 0 || event.address & !0xfff == stray;
            if event.kind == iommu::EVENT_IO_PAGE_FAULT && event.device == device && here {
                faults += 1;
            }
        }
        let page = phys_to_virt(stray) as *const u8;
        // SAFETY: `stray` is a frame allocated above and read through the direct map.
        let arrived = (0..self.block_size as usize)
            .any(|index| unsafe { page.add(index).read_volatile() } != 0);
        if faults > 0 && !arrived {
            crate::kprintln!(
                "IOMMU fault OK device={:02x}:{:02x}.{} page=0x{:x} faults={} the data did not arrive",
                device >> 8,
                (device >> 3) & 0x1f,
                device & 7,
                stray,
                faults
            );
        } else {
            crate::kprintln!(
                "IOMMU fault MISSING outcome={:?} faults={} arrived={}",
                outcome,
                faults,
                arrived
            );
        }
    }

    /// Read `count` blocks from block `first` into the buffer.
    fn read_blocks(&mut self, first: u64, count: u32) -> Result<(), Error> {
        // The cache is lost whatever the outcome: the buffer is about to change.
        self.cached_length = 0;
        let bytes = count as usize * self.block_size as usize;
        let pages = bytes.div_ceil(FRAME_SIZE);
        // Two pages or fewer fit in the two pointers of the command; more need
        // the second pointer to name a list of the pages after the first.
        let prp2 = match pages {
            0 | 1 => 0,
            2 => self.buffer + FRAME_SIZE as u64,
            _ => {
                let list = phys_to_virt(self.prp_list) as *mut u64;
                for page in 1..pages {
                    // SAFETY: the list page holds 512 entries and `pages` is at
                    // most `BUFFER_PAGES`.
                    unsafe {
                        list.add(page - 1)
                            .write_volatile(self.buffer + (page * FRAME_SIZE) as u64)
                    };
                }
                self.prp_list
            }
        };
        let id = self.take_id();
        let entry = entry(
            IO_READ,
            id,
            1,
            self.buffer,
            prp2,
            [first as u32, (first >> 32) as u32, count - 1, 0, 0, 0],
        );
        let registers = self.registers;
        submit(registers, &mut self.io, &entry);
        complete(registers, &mut self.io, id)
    }
}

/// Build a submission entry as sixteen dwords.
fn entry(opcode: u8, id: u16, namespace: u32, prp1: u64, prp2: u64, dwords: [u32; 6]) -> [u32; 16] {
    let mut entry = [0u32; 16];
    entry[0] = u32::from(opcode) | (u32::from(id) << 16);
    entry[1] = namespace;
    entry[6] = prp1 as u32;
    entry[7] = (prp1 >> 32) as u32;
    entry[8] = prp2 as u32;
    entry[9] = (prp2 >> 32) as u32;
    entry[10..16].copy_from_slice(&dwords);
    entry
}

/// Put an entry in the submission queue and ring its doorbell.
fn submit(registers: u64, queue: &mut Queue, entry: &[u32; 16]) {
    let slot = phys_to_virt(queue.submission) as *mut u32;
    for (index, dword) in entry.iter().enumerate() {
        // SAFETY: the slot is inside the page of the queue, `tail` is below
        // `QUEUE_ENTRIES` and a slot is `SQ_ENTRY` bytes.
        unsafe {
            slot.add(usize::from(queue.tail) * SQ_ENTRY / 4 + index)
                .write_volatile(*dword)
        };
    }
    queue.tail = (queue.tail + 1) % QUEUE_ENTRIES;
    // The entry has to be visible to the controller before it sees the tail.
    fence(Ordering::SeqCst);
    write32(registers, queue.sq_doorbell, u32::from(queue.tail));
}

/// Wait for the completion of command `id` on `queue`.
fn complete(registers: u64, queue: &mut Queue, id: u16) -> Result<(), Error> {
    let slot = phys_to_virt(queue.completion) as *const u32;
    let base = usize::from(queue.head) * CQ_ENTRY / 4;
    for _ in 0..COMMAND_SPINS {
        // SAFETY: `head` is below `QUEUE_ENTRIES` and a slot is `CQ_ENTRY` bytes.
        let status = unsafe { slot.add(base + 3).read_volatile() };
        if (status >> 16) & 1 == u32::from(queue.phase) {
            fence(Ordering::SeqCst);
            // SAFETY: as above.
            let identifier = unsafe { slot.add(base + 3).read_volatile() } as u16;
            queue.head += 1;
            if queue.head == QUEUE_ENTRIES {
                queue.head = 0;
                queue.phase = !queue.phase;
            }
            write32(registers, queue.cq_doorbell, u32::from(queue.head));
            if identifier != id {
                return Err(Error::Timeout("completion of another command"));
            }
            let code = ((status >> 17) & 0xff) as u8;
            let kind = ((status >> 25) & 0x7) as u8;
            if code != 0 || kind != 0 {
                return Err(Error::Command(kind, code));
            }
            return Ok(());
        }
        if read32(registers, REG_CSTS) & CSTS_FATAL != 0 {
            return Err(Error::Fatal);
        }
        core::hint::spin_loop();
    }
    Err(Error::Timeout("command"))
}

/// Wait for `CSTS.RDY` to take the value `ready`, for `nanoseconds` at most,
/// or for a number of reads where the clock stands still.
fn wait_ready(
    registers: u64,
    ready: bool,
    nanoseconds: u64,
    step: &'static str,
) -> Result<(), Error> {
    let timed = crate::clock::tsc_hz() != 0;
    let until = crate::clock::uptime_nanoseconds().saturating_add(nanoseconds);
    let mut reads = 0;
    loop {
        let status = read32(registers, REG_CSTS);
        // A fatal status ends an enable. A disable is the reset that clears it.
        if ready && status & CSTS_FATAL != 0 {
            return Err(Error::Fatal);
        }
        if (status & CSTS_READY != 0) == ready {
            return Ok(());
        }
        reads += 1;
        let late = if timed {
            crate::clock::uptime_nanoseconds() >= until
        } else {
            reads >= SETUP_SPINS
        };
        if late {
            return Err(Error::Timeout(step));
        }
        core::hint::spin_loop();
    }
}

/// PCI identifier of the controller when the IOMMU limits it, or `u32::MAX`. Set once, during setup.
static DMA_DEVICE: AtomicU32 = AtomicU32::new(u32::MAX);

/// A zeroed block of `1 << order` pages, as a physical address. When the IOMMU limits the
/// controller, the block is also mapped for it: the controller reaches no other memory.
fn alloc_block(order: u8) -> Result<u64, Error> {
    let physical = memory::with(|manager| manager.alloc_zeroed_block(order))
        .flatten()
        .ok_or(Error::OutOfMemory)?;
    let device = DMA_DEVICE.load(Ordering::Relaxed);
    if device != u32::MAX {
        iommu::map(device as u16, physical, (1usize << order) * FRAME_SIZE)
            .map_err(Error::Unsupported)?;
    }
    Ok(physical)
}

fn read32(registers: u64, offset: usize) -> u32 {
    // SAFETY: `registers` is the uncached mapping of the controller and the
    // offsets used are inside the first 8 KiB of it.
    unsafe { ((registers as usize + offset) as *const u32).read_volatile() }
}

fn write32(registers: u64, offset: usize, value: u32) {
    // SAFETY: as in `read32`.
    unsafe { ((registers as usize + offset) as *mut u32).write_volatile(value) }
}

fn read64(registers: u64, offset: usize) -> u64 {
    u64::from(read32(registers, offset)) | (u64::from(read32(registers, offset + 4)) << 32)
}

fn write64(registers: u64, offset: usize, value: u64) {
    write32(registers, offset, value as u32);
    write32(registers, offset + 4, (value >> 32) as u32);
}
