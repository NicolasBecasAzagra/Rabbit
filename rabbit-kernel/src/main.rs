// SPDX-License-Identifier: GPL-2.0-only
//! Rabbit x86_64 kernel entry point (milestone M4b).
//!
//! Boots through the Xen PVH protocol: QEMU jumps to `_start32`, the 32-bit
//! trampoline enables long mode with an identity map of the first GiB, and the
//! 64-bit switch routine then installs the final page tables, loads the new
//! PML4 and jumps to the higher half. From that point on the kernel runs at
//! `0xffffffff80000000` and reaches physical memory only through the direct map
//! at `0xffff888000000000`.
//!
//! The kernel then builds a physical frame allocator and a kernel heap from the
//! PVH memory map, installs a GDT with one TSS per processor, an IDT with
//! recoverable exception stubs, remaps the 8259 PIC and programs the PIT. The
//! RSDP from the handover leads to the MADT, which names the processors: the
//! boot processor starts the others with INIT, SIPI, SIPI, each one gets its
//! own kernel stack, TSS, `GS` base and per processor block, and every
//! processor runs its own copy of the scheduler with its own local APIC timer.
//! The input output APIC takes the PIT line from the 8259, which stays for a
//! machine without a local APIC. Finally it spawns three kernel threads, lets
//! the timer preempt them round robin, waits for them to finish and only then
//! runs the exception and tick checks. Before the user program starts, the
//! scheduler self test measures the wakeup latency and the slice tail on the
//! target, and the processors report their heartbeats.
//!
//! After the thread demonstration the kernel loads the embedded user program
//! into the user half of the same page tables, enters ring 3 with `iretq`,
//! serves its system calls and continues with the exception and tick checks
//! once the program exits.

#![no_std]
#![no_main]
#![deny(unsafe_op_in_unsafe_fn)]
#![feature(alloc_error_handler)]

extern crate alloc;

mod acpi;
mod clock;
mod console;
mod fault;
mod gdt;
mod idt;
mod ioapic;
mod iommu;
mod lapic;
mod memory;
mod net;
mod nvme;
mod pci;
mod percpu;
mod pic;
mod pit;
mod power;
mod profile;
mod random;
mod rtc;
mod sched;
mod sched_test;
mod smp;
mod sync;
mod thread;
mod tlb;
mod usb;
mod user;
mod vectors;
mod virtio;
mod virtio_modern;
mod wx;

use core::sync::atomic::{AtomicUsize, Ordering};

use rabbit_arch::cpu;
use rabbit_bootinfo::{BootInfo, HvmMemmapEntry, HvmModule, HvmStartInfo};
use rabbit_drivers::debug_exit;
use rabbit_mm::{phys_to_virt, DIRECT_MAP_BASE, DIRECT_MAP_LIMIT, DIRECT_MAP_SPAN};

use crate::console::console;

core::arch::global_asm!(include_str!("trampoline.s"), options(att_syntax));
core::arch::global_asm!(include_str!("isrs.s"), options(att_syntax));
core::arch::global_asm!(include_str!("context.s"), options(att_syntax));
core::arch::global_asm!(include_str!("ap_trampoline.s"), options(att_syntax));

/// Lines each demo thread prints before it returns.
const DEMO_ITERATIONS: u64 = 20;
/// Demo threads the boot path spawns.
const DEMO_THREADS: usize = 3;
/// Upper bound on the wait for the demo threads, in timer ticks (20 s).
///
/// The worst case is twenty lines per thread at one tick per line, so the
/// bound leaves a large margin while still turning a lost thread or a broken
/// scheduler into a clear failure instead of a hang.
const SCHED_DEADLINE_TICKS: u64 = 2_000;

/// Demo threads that returned from their loop.
static DEMO_DONE: AtomicUsize = AtomicUsize::new(0);

/// 64-bit kernel entry point, called by `higher_half_start` once the kernel
/// runs from the higher half.
///
/// `start_info_physical` is the *physical* address of `hvm_start_info`, `probe`
/// the physical address the trampoline read before the switch, `observed` the
/// value it read there and `highest_ram` the highest RAM end the PVH memory map
/// reported, before the trampoline limited the direct map to the page
/// directories it reserved.
///
/// Bytes of the kernel command line that are read, the NUL included.
const COMMAND_LINE_LIMIT: usize = 1024;

/// Map the framebuffer and write the console on it too. A range that touches
/// RAM, or cannot be mapped, is refused: it did not come from the firmware.
fn show_screen(screen: rabbit_bootinfo::screen::Screen, memmap: &[HvmMemmapEntry]) {
    let end = screen.base + screen.bytes();
    let over_ram = memmap
        .iter()
        .any(|region| region.is_ram() && region.addr < end && screen.base < region.end());
    if over_ram || end > memory::MMIO_SPAN {
        kwarn!("[screen] refused: 0x{:x} to 0x{end:x}", screen.base);
        return;
    }
    let window = 2 << 20;
    let mut at = screen.base & !(window - 1);
    while at < end {
        if !memory::map_mmio_write_combining(at) {
            kwarn!("[screen] cannot map 0x{at:x}");
            return;
        }
        at += window;
    }
    // SAFETY: mapped just above, not RAM, and only the console writes it.
    if let Some((columns, lines)) = unsafe { console::show_on(screen) } {
        console::progress(format_args!(
            "Rabbit is starting. rabbit.log=full shows the whole log here."
        ));
        kprintln!(
            "[screen] {}x{} at 0x{:x}: {columns} columns, {lines} lines",
            screen.width,
            screen.height,
            screen.base
        );
    }
}

/// Copy the NUL terminated command line at `paddr` into `out`.
///
/// `out` is zeroed by the caller. Zero means the loader passed none. Returns
/// `false` for a line that does not fit, which could cut an argument in two.
fn copy_command_line(paddr: u64, out: &mut [u8; COMMAND_LINE_LIMIT]) -> bool {
    let length = out.len() as u64;
    if paddr == 0 || paddr.saturating_add(length) >= DIRECT_MAP_SPAN {
        return true;
    }
    for (offset, slot) in out.iter_mut().enumerate() {
        // SAFETY: the address is inside the direct map, checked above, and
        // nothing writes the loader's string at this point of the boot.
        let byte = unsafe { (phys_to_virt(paddr + offset as u64) as *const u8).read_volatile() };
        if byte == 0 {
            return true;
        }
        *slot = byte;
    }
    false
}

/// # Safety
///
/// Called exactly once from the `higher_half_start` assembly stub with a
/// physical address that points to a valid Xen PVH `hvm_start_info`, and with a
/// probe pair taken from RAM. It never returns.
#[no_mangle]
unsafe extern "C" fn _start(
    start_info_physical: u64,
    probe: u64,
    observed: u64,
    highest_ram: u64,
) -> ! {
    let uart = console();
    uart.init();

    // Install the GS base of the boot processor before the first lock is
    // taken. The GDT load later resets it and calls back into `percpu`.
    percpu::init_bsp();

    kprintln!("Rabbit: x86_64 kernel, M4b (SMP)");

    // Before anything that can fault: without these an exception during the
    // memory setup or the device probing is a triple fault, which resets the
    // machine with no message. Both use static storage only, and interrupts
    // stay off until the controllers are programmed below.
    gdt::init();
    kprintln!("[arch] GDT and TSS loaded");
    idt::init();
    kprintln!("[arch] IDT loaded");
    kprintln!(
        "[mm] kernel virtual: 0x{:016x}",
        memory::kernel_virtual_base()
    );
    kprintln!("[mm] direct map: 0x{:016x}", DIRECT_MAP_BASE);

    // What is past the direct map is never handed out, so a machine with more
    // memory boots and uses the part below.
    if highest_ram > DIRECT_MAP_LIMIT {
        kwarn!(
            "[mm] memory reaches {} MiB, only the first {} MiB are used",
            highest_ram / (1024 * 1024),
            DIRECT_MAP_LIMIT / (1024 * 1024)
        );
    }

    if !memory::direct_map_probe_matches(probe, observed) {
        kprintln!("Rabbit: boot FAILED: the direct map does not translate physical memory");
        uart.flush();
        debug_exit::exit(debug_exit::EXIT_MEMORY_FAILED);
    }
    kprintln!("MM DIRECTMAP OK");

    if start_info_physical == 0 {
        kprintln!("Rabbit: boot FAILED: null hvm_start_info");
        debug_exit::exit(debug_exit::EXIT_BOOT_INFO_INVALID);
    }

    // SAFETY: the PVH loader guarantees a valid `hvm_start_info` at the physical
    // address it passed in EBX, and the trampoline hands that same address
    // over. The direct map translates it into a valid virtual address.
    let start = unsafe { &*(phys_to_virt(start_info_physical) as *const HvmStartInfo) };

    let memmap: &[HvmMemmapEntry] = if start.memmap_entries == 0 {
        &[]
    } else if start.memmap_paddr == 0 {
        kprintln!("Rabbit: boot FAILED: memmap_entries > 0 but memmap_paddr is zero");
        debug_exit::exit(debug_exit::EXIT_BOOT_INFO_INVALID);
    } else {
        // SAFETY: the PVH loader points `memmap_paddr` at `memmap_entries`
        // consecutive `hvm_memmap_table_entry` records in RAM, and the direct
        // map translates the table for as long as the kernel runs.
        unsafe {
            core::slice::from_raw_parts(
                phys_to_virt(start.memmap_paddr) as *const HvmMemmapEntry,
                start.memmap_entries as usize,
            )
        }
    };

    let modules: &[HvmModule] = if start.nr_modules == 0 {
        &[]
    } else if start.modlist_paddr == 0 {
        kprintln!("Rabbit: boot FAILED: nr_modules > 0 but modlist_paddr is zero");
        debug_exit::exit(debug_exit::EXIT_BOOT_INFO_INVALID);
    } else {
        // SAFETY: the PVH loader points `modlist_paddr` at `nr_modules`
        // consecutive `hvm_modlist_entry` records in RAM, and the direct map
        // translates the list for as long as the kernel runs.
        unsafe {
            core::slice::from_raw_parts(
                phys_to_virt(start.modlist_paddr) as *const HvmModule,
                start.nr_modules as usize,
            )
        }
    };

    // Copied before the allocator owns the memory the loader left it in.
    let mut command_line = [0u8; COMMAND_LINE_LIMIT];
    let command_line_fits = copy_command_line(start.cmdline_paddr, &mut command_line);
    smp::take_trampoline_page(&command_line);

    // The picture of the firmware, when the loader found one: a machine with no
    // serial port shows the boot on it (issue 26). It comes up here, before the
    // memory manager, so its failures can be read. A picture above the direct
    // map needs page tables from the manager and waits for it.
    let screen = rabbit_bootinfo::screen::Screen::from_command_line(&command_line);
    // Someone at a shell reads a short boot; the serial line has all of it.
    if rabbit_bootinfo::asks_for_terminal(&command_line)
        && !rabbit_bootinfo::full_log(&command_line)
    {
        console::quiet_screen();
    }
    let early = screen.filter(|screen| screen.base + screen.bytes() <= DIRECT_MAP_SPAN);
    if let Some(screen) = early {
        show_screen(screen, memmap);
    }

    // A copy of the list, because moving the initramfs changes its record and
    // the loader's list may sit in memory that ignores a write. A list too long
    // for it is refused by the memory manager.
    let mut records = [HvmModule {
        paddr: 0,
        size: 0,
        cmdline_paddr: 0,
        reserved: 0,
    }; memory::MAX_MODULES];
    let modules = match records.get_mut(..modules.len()) {
        Some(copy) => {
            copy.copy_from_slice(modules);
            memory::align_initramfs(start_info_physical, start, memmap, copy);
            copy
        }
        None => modules,
    };

    let boot_info = match BootInfo::parse(start, memmap, modules) {
        Ok(info) => info,
        Err(error) => {
            kprintln!("Rabbit: boot FAILED: {:?}", error);
            debug_exit::exit(debug_exit::EXIT_BOOT_INFO_INVALID);
        }
    };

    kprintln!(
        "[boot] hvm_start_info at physical 0x{:016x}: version={} flags=0x{:x} modules={}",
        start_info_physical,
        start.version,
        start.flags,
        start.nr_modules
    );
    kprintln!("[mem] {} memory map entries", memmap.len());

    for region in boot_info.ram_regions() {
        kprintln!(
            "[mem] RAM 0x{:012x} - 0x{:012x} ({} KiB)",
            region.addr,
            region.end(),
            region.size / 1024
        );
    }

    kprintln!(
        "[mem] total usable RAM: {} bytes ({} MiB)",
        boot_info.total_ram(),
        boot_info.total_ram() / (1024 * 1024)
    );

    if !command_line_fits {
        kprintln!("Rabbit: boot FAILED: the kernel command line is too long");
        uart.flush();
        debug_exit::exit(debug_exit::EXIT_BOOT_INFO_INVALID);
    }

    if let Err(error) = memory::init(&boot_info) {
        kprintln!("Rabbit: boot FAILED: memory manager: {}", error);
        uart.flush();
        debug_exit::exit(debug_exit::EXIT_MEMORY_FAILED);
    }

    let managed_frames = memory::with(|manager| manager.managed_frames()).unwrap_or(0);
    let free_frames = memory::with(|manager| manager.free_frames()).unwrap_or(0);
    kprintln!(
        "MEM describable: {} MiB ({} frames)",
        DIRECT_MAP_LIMIT / (1024 * 1024),
        memory::MAX_FRAMES
    );
    kprintln!(
        "MEM managed: {} MiB",
        managed_frames as u64 * rabbit_mm::FRAME_SIZE as u64 / (1024 * 1024)
    );
    kprintln!("MEM metadata: {} bytes (1 byte per frame)", managed_frames);
    kprintln!("MEM managed frames: {}", managed_frames);
    kprintln!("MEM free frames: {}", free_frames);

    if let Err(error) = memory::self_test() {
        kprintln!("Rabbit: memory self test FAILED: {:?}", error);
        uart.flush();
        debug_exit::exit(debug_exit::EXIT_MEMORY_FAILED);
    }
    kprintln!("MEM OK");
    kprintln!("HEAP OK {}", memory::SELF_TEST_BLOCKS);
    let ram = memory::with(|manager| manager.ram_frames()).unwrap_or(0) as u64;
    console::progress(format_args!(
        "  memory       {} MiB",
        ram * rabbit_mm::FRAME_SIZE as u64 / (1024 * 1024)
    ));
    // The tables that let a device region above 512 GiB be mapped later: they must exist before the
    // first address space copies the top level table.
    if memory::reserve_mmio_tables() {
        kprintln!("[mm] device windows: up to {} GiB", memory::MMIO_SPAN >> 30);
    } else {
        kwarn!("[mm] device windows: no memory for the tables, nothing above 512 GiB");
    }

    if let (Some(screen), None) = (screen, early) {
        show_screen(screen, memmap);
    }

    // Parse the program and build its address space and stack now, so a bad
    // image stops the boot before the threads start. An initramfs handed over
    // as a PVH module wins over the embedded copy; without one the embedded
    // program keeps the old path, including its boot log.
    // Before the first page of a program is mapped: an entry that forbids
    // execution is only valid once the processor honours the bit.
    let no_execute = rabbit_arch::cpu::enable_no_execute();
    if no_execute {
        user::use_no_execute();
    }
    kprintln!("[cpu] NX={}", u8::from(no_execute));
    wx::protect(no_execute);
    let (both, executable) = wx::count();
    kprintln!("[mm] kernel pages writable and executable: {both} of {executable} executable");

    // Before the first program is loaded: its addresses and the bytes its
    // stack canary comes from are drawn from the generator.
    random::init();

    let program = match user::initramfs::find(boot_info.modules().len(), boot_info.modules()) {
        Some(initramfs) => {
            let modules = initramfs.module_count();
            let files = initramfs.file_count();
            let entries = initramfs.entry_count();
            kprintln!(
                "[user] initramfs: {} {}, {} {}, {} {}",
                modules,
                if modules == 1 { "module" } else { "modules" },
                files,
                if files == 1 { "file" } else { "files" },
                entries,
                if entries == 1 { "entry" } else { "entries" }
            );
            user::initramfs::install(&initramfs);
            let Some(file) = initramfs.program() else {
                kprintln!("Rabbit: boot FAILED: initramfs has no executable");
                uart.flush();
                debug_exit::exit(debug_exit::EXIT_USER_FAILED);
            };
            kprintln!("[user] program: /{} ({} bytes)", file.name, file.data.len());
            // Input from the serial line, for someone at the other end.
            if rabbit_bootinfo::asks_for_terminal(&command_line) {
                user::tty::enable();
            }
            if let Some(name) = rabbit_bootinfo::keyboard_layout(&command_line) {
                if !user::tty::set_layout(name) {
                    kprintln!("[tty] rabbit.kbd: no such layout, kept us");
                }
            }
            let mut arguments: [&[u8]; user::MAX_ARGUMENTS] = [&[]; user::MAX_ARGUMENTS];
            let mut count = 0;
            for word in rabbit_bootinfo::program_arguments(&command_line) {
                let Some(slot) = arguments.get_mut(count) else {
                    kprintln!("Rabbit: boot FAILED: too many program arguments");
                    uart.flush();
                    debug_exit::exit(debug_exit::EXIT_USER_FAILED);
                };
                *slot = word;
                count += 1;
            }
            if count > 0 {
                kprintln!("[user] arguments: {}", count);
            }
            match user::load_program(file.data, &arguments[..count]) {
                Ok(program) => program,
                Err(error) => {
                    kprintln!("Rabbit: boot FAILED: user program: {:?}", error);
                    uart.flush();
                    debug_exit::exit(debug_exit::EXIT_USER_FAILED);
                }
            }
        }
        None => {
            kprintln!("[user] embedded ELF: {} bytes", user::embedded_size());
            match user::load() {
                Ok(program) => program,
                Err(error) => {
                    kprintln!("Rabbit: boot FAILED: user program: {:?}", error);
                    uart.flush();
                    debug_exit::exit(debug_exit::EXIT_USER_FAILED);
                }
            }
        }
    };
    // The image is loaded at a fixed base. A position independent executable
    // carries an entry offset, so the first instruction is base + e_entry; both
    // numbers are logged to keep a wrong base visible.
    kprintln!("[user] entry at 0x{:x}", user::load_base(&program));
    kprintln!(
        "[user] start at 0x{:x} (base + e_entry)",
        user::entry(&program)
    );

    let cpuid = cpu::cpuid(0);
    let vendor = cpuid.vendor();
    let mut vendor_text = [0u8; 12];
    for (slot, byte) in vendor_text.iter_mut().zip(vendor.iter()) {
        *slot = *byte;
    }
    kprintln!(
        "[cpu] vendor: {}",
        core::str::from_utf8(&vendor_text).unwrap_or("unknown")
    );

    // The configuration space is reached through two ports and needs no
    // interrupt, so the bus is enumerated before the interrupt controller is
    // reprogrammed.
    console::progress(format_args!("  pci"));
    pci::enumerate();

    console::progress(format_args!("  iommu"));
    // Find the IOMMU the firmware describes, if any. It only reads its registers for now.
    if rabbit_bootinfo::iommu_off(&command_line) {
        kprintln!("[iommu] left alone: rabbit.iommu=off");
    } else {
        let _iommu = iommu::init(start.rsdp_paddr);
    }

    console::progress(format_args!("  disk"));
    // The disk is polled like the network card, so it comes up before the
    // interrupt controller too. A machine without one boots as before.
    if rabbit_bootinfo::nvme_off(&command_line) {
        kprintln!("[nvme] left alone: rabbit.nvme=off");
    } else if nvme::init() {
        let bytes = nvme::capacity().unwrap_or(0);
        console::progress(format_args!("  disk found   {} MiB", bytes / (1024 * 1024)));
    }

    // A device that no driver has claimed gets nothing from the IOMMU: the entries still left as
    // pass-through become blocked ones. The network card below attaches from that state.
    if iommu::enabled() {
        match iommu::deny_unattached() {
            Ok(count) => kprintln!("IOMMU default deny devices={}", count),
            Err(reason) => kwarn!("[iommu] default deny failed: {}", reason),
        }
    }

    console::progress(format_args!("  network"));
    // Take the network card when the machine carries one. The legacy window
    // is polled, so this stays before the interrupt controller is programmed
    // too; a card that does not answer leaves the rest of the boot alone.
    match virtio::probe() {
        Ok(Some(device)) => {
            if let Err(error) = net::run(device) {
                kwarn!("[net] {:?}", error);
            }
        }
        Ok(None) => {}
        Err(error) => kwarn!("[virtio] net: {:?}", error),
    }

    console::progress(format_args!("  interrupts"));
    user::init_cpu();
    pic::init();
    kprintln!("[irq] PIC remapped, IRQ0 unmasked");
    pit::init();
    kprintln!(
        "[irq] PIT programmed at {} Hz ({} Hz accounting tick)",
        pit::IRQ_HZ,
        pit::TICK_HZ
    );
    console::progress(format_args!("  clock"));
    let loader_hz = rabbit_bootinfo::tsc_khz(&command_line).map(|khz| khz * 1_000);
    let (tsc_hz, source) = clock::init(loader_hz);
    kprintln!("[time] TSC {} MHz", tsc_hz / 1_000_000);
    if !clock::pit_answers() {
        kprintln!("[time] the PIT does not answer: TSC rate from {source}");
    }
    match rtc::read_unix() {
        Some(unix) => {
            clock::set_wall(unix);
            kprintln!("[time] RTC {unix} seconds since 1970");
        }
        None => kprintln!("[time] RTC has no date: CLOCK_REALTIME counts from boot"),
    }
    // A machine can have a keyboard on USB only. Its setup waits on the clock,
    // and comes after the IOMMU is there.
    if user::tty::enabled() {
        console::progress(format_args!("  usb"));
        usb::init();
    }

    // Enable the vector state before any thread exists, and before the other
    // processors start, because they copy what the boot processor chose.
    let vector = rabbit_arch::vector::init_boot();
    kprintln!(
        "[cpu] vector state: {:?} xcr0={:#x}",
        vector.mode,
        vector.xcr0
    );

    // The trampoline sets CR0.WP; the system calls rely on it (issue 66).
    if !rabbit_arch::cpu::write_protect_on() {
        kprintln!("Rabbit: KERNEL BUG: CR0.WP is clear on the boot processor");
        rabbit_arch::cpu::halt_loop();
    }
    kprintln!("[cpu] CR0.WP set");
    let (smep, umip, smap) = rabbit_arch::cpu::protect_supervisor();
    rabbit_arch::cpu::enable_machine_check();
    kprintln!(
        "[cpu] SMEP={} UMIP={} SMAP={}",
        u8::from(smep),
        u8::from(umip),
        u8::from(smap)
    );

    sched::init();

    if rabbit_bootinfo::forces_x2apic(&command_line) && !lapic::enable_x2apic() {
        kprintln!("[apic] rabbit.x2apic=on: the processor has no x2APIC");
    }
    if lapic::adopt_mode() {
        kprintln!("[apic] x2APIC mode");
    }

    console::progress(format_args!("  smp"));
    // Discover the processors and start them before the workloads exist. The
    // boot processor keeps the loaded thread as its current context; every
    // other one enters an idle loop on its own stack.
    let online = smp::init(start.rsdp_paddr);
    match smp::described_count() {
        found if found > online => {
            console::progress(format_args!("  processors   {online} of {found} used"))
        }
        _ => console::progress(format_args!("  processors   {online}")),
    }
    power::init(start.rsdp_paddr);
    // Without a tick the first wait below would never end.
    if !clock::pit_answers() && !pit::apic_timer_counts() {
        if smp::tick_without_pit() {
            kprintln!("[time] ticks from the local APIC timer");
        } else if !pit::counts() {
            kprintln!("Rabbit: boot FAILED: no timer: no PIT and no calibrated local APIC timer");
            uart.flush();
            debug_exit::exit(debug_exit::EXIT_SCHEDULER_FAILED);
        }
    }
    if online > 1 {
        match smp::wake_test() {
            Some(target) => kprintln!("SMP wake cpu={} OK", target),
            None => {
                kprintln!("Rabbit: boot FAILED: cannot wake a thread on another processor");
                uart.flush();
                debug_exit::exit(debug_exit::EXIT_SCHEDULER_FAILED);
            }
        }
        if !smp::syscall_msr_test() {
            kprintln!("Rabbit: boot FAILED: a processor is not set up for system calls");
            uart.flush();
            debug_exit::exit(debug_exit::EXIT_SCHEDULER_FAILED);
        }
    }
    let mut demo_ids = [usize::MAX; DEMO_THREADS];
    for (slot, name) in ["T1", "T2", "T3"].into_iter().enumerate() {
        match sched::spawn(name, demo_thread) {
            Ok(id) => demo_ids[slot] = id,
            Err(error) => {
                kprintln!(
                    "Rabbit: boot FAILED: cannot create thread {}: {:?}",
                    name,
                    error
                );
                uart.flush();
                debug_exit::exit(debug_exit::EXIT_SCHEDULER_FAILED);
            }
        }
    }

    cpu::enable_interrupts();

    // The first timer tick preempts this thread and the three demo threads run
    // round robin. The boot waits until the slot of each one is reclaimed: a
    // thread adds itself to `DEMO_DONE` before it returns, so the count alone
    // says nothing about a thread that is preempted in between.
    let deadline = pit::ticks() + SCHED_DEADLINE_TICKS;
    loop {
        thread::reclaim_finished();
        if demo_ids.iter().all(|&id| thread::state(id).is_none()) {
            break;
        }
        if pit::ticks() >= deadline {
            kprintln!(
                "Rabbit: boot FAILED: scheduler stopped with {} of {} demo threads finished",
                DEMO_DONE.load(Ordering::Acquire),
                DEMO_THREADS
            );
            for id in demo_ids {
                kprintln!(
                    "Rabbit: lost demo thread {} state {:?} cpu {:?} on_cpu {:?} queue {:?}",
                    id,
                    thread::state(id),
                    thread::cpu(id),
                    thread::on_cpu(id),
                    sched::queue_of(id)
                );
            }
            uart.flush();
            debug_exit::exit(debug_exit::EXIT_SCHEDULER_FAILED);
        }
        sched::yield_now();
        cpu::hlt();
    }

    console::progress(format_args!("  self tests   running"));
    // Measure the scheduler on the target before the program takes over: a
    // wakeup that waits for the tick would show up here as a tail of a full
    // slice, and the test stops the boot instead of reporting a healthy run.
    if !sched_test::run() {
        kprintln!("Rabbit: boot FAILED: scheduler self test");
        uart.flush();
        debug_exit::exit(debug_exit::EXIT_SCHEDULER_FAILED);
    }
    if !user::smp_test::run() {
        kprintln!("Rabbit: boot FAILED: user memory self test");
        uart.flush();
        debug_exit::exit(debug_exit::EXIT_SCHEDULER_FAILED);
    }

    console::progress(format_args!("  self tests   passed"));
    // Run the user program. It prints through the write system call and leaves
    // through exit_group; the kernel prints the status it received.
    let status = user::run(&program);
    kprintln!("USER OK exit={}", status);
    if status != 0 {
        kprintln!(
            "Rabbit: boot FAILED: user program exited with status {}",
            status
        );
        uart.flush();
        debug_exit::exit(debug_exit::EXIT_USER_FAILED);
    }
    kprintln!("SCHED OK");

    fault::trigger_divide_by_zero();
    kprintln!("Rabbit: exception survived");

    while pit::ticks() < pit::TICK_HZ {
        cpu::hlt();
    }

    kprintln!("TICKS 100");
    smp::report_heartbeats();
    kprintln!("SMP OK cpus={}", smp::online_count());
    kprintln!("Rabbit: boot OK");

    uart.flush();
    debug_exit::exit(debug_exit::EXIT_SUCCESS);
}

/// Entry function of every demo thread.
///
/// The thread control block supplies the name, so one function serves all
/// three threads. The `hlt` between lines waits for the next timer tick; with
/// one-tick time slices every thread prints exactly one line per turn, so the
/// serial log alternates between the three identifiers.
fn demo_thread(name: &'static str) {
    for iteration in 0..DEMO_ITERATIONS {
        kprintln!("{name} {iteration}");
        cpu::hlt();
    }
    DEMO_DONE.fetch_add(1, Ordering::Release);
    // The thread is counted before it has returned. Waiting here keeps that
    // window open on every boot, so the check below is tested against it.
    cpu::hlt();
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo<'_>) -> ! {
    cpu::disable_interrupts();
    console::fatal(format_args!("\r\nRabbit: PANIC: {}\r\n", info));
    cpu::halt_loop()
}
