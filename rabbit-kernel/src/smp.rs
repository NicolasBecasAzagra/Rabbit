// SPDX-License-Identifier: GPL-2.0-only
//! Discovery and startup of the other processors (milestone E3b).
//!
//! ## Discovery
//!
//! The RSDP comes from the PVH handover. [`crate::acpi`] validates it and walks
//! the RSDT or XSDT to the MADT, which names every enabled local APIC, the
//! local APIC base and the input output APIC. A machine without that
//! description is not an error: the kernel keeps the PIT and the 8259 and
//! prints why it stayed on one processor.
//!
//! ## Startup
//!
//! The boot processor copies [`ap_trampoline`](crate::ap_trampoline) to a page
//! below 1 MiB, temporarily installs the identity map of the first GiB that the
//! early boot code left in `.bss`, and sends INIT, SIPI, SIPI to one processor
//! at a time. The trampoline enters long mode on the kernel page tables and
//! calls [`ap_main`], which installs the GDT, the IDT and the local APIC timer
//! of that processor and then enters its idle loop. Once every processor is
//! online the identity map is removed and a TLB shootdown makes every processor
//! drop it.
//!
//! ## Verification
//!
//! A processor is online only after its timer has interrupted it at least once,
//! so a processor that failed the startup sequence is reported instead of
//! sitting silently in the idle loop.

use core::ptr::addr_of;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};

use rabbit_arch::cpu;
use rabbit_mm::phys_to_virt;

use crate::acpi;
use crate::clock;
use crate::gdt;
use crate::idt;
use crate::ioapic;
use crate::lapic;
use crate::memory;
use crate::percpu::{self, MAX_CPUS};
use crate::pit;
use crate::sched;
use crate::thread;
use crate::vectors::IPI_TLB_VECTOR;

/// Physical address of the page the trampoline is copied to, below 640 KiB;
/// zero when there is none. The loader may name another than the default.
static TRAMPOLINE: AtomicU64 = AtomicU64::new(rabbit_bootinfo::AP_PAGE_DEFAULT);
/// Physical load address of the kernel image.
const KERNEL_PHYSICAL_BASE: u64 = 0x100_000;
/// Delay between INIT and the first SIPI, in microseconds.
const INIT_DELAY_US: u64 = 10_000;
/// Delay between the two SIPIs, in microseconds.
const SIPI_DELAY_US: u64 = 200;
/// Time to wait for one processor to report itself online, in milliseconds. It
/// prints on the way, which on a slow screen takes most of a second, and an
/// emulator can leave it without host time: only a processor that is broken
/// makes the boot wait this long.
const ONLINE_TIMEOUT_MS: u64 = 5000;
/// Time to wait for a processor that has not reached the kernel, once
/// [`DEAD_BEFORE_SHORT`] in a row never did: a table that names processors that
/// are not there would else hold the boot for seconds each.
const ABSENT_TIMEOUT_MS: u64 = 500;
const DEAD_BEFORE_SHORT: usize = 2;
/// Time to wait for the first timer interrupt of an online processor.
const HEARTBEAT_TIMEOUT_MS: u64 = 1000;

extern "C" {
    static ap_trampoline_start: u8;
    static ap_trampoline_end: u8;
    static ap_trampoline_cr3: u8;
    static ap_trampoline_stack: u8;
    static ap_trampoline_percpu: u8;
    static ap_trampoline_index: u8;
    static ap_trampoline_entry: u8;
    static boot_pdpt: u8;
    static mm_pml4: u8;
}

/// Number of processors that passed the heartbeat check.
static ONLINE: AtomicUsize = AtomicUsize::new(1);
/// Kernel stack top of every processor, for the startup sequence.
static STACKS: [AtomicU64; MAX_CPUS] = [const { AtomicU64::new(0) }; MAX_CPUS];
/// Logical processors the firmware described.
static DESCRIBED: AtomicUsize = AtomicUsize::new(1);

/// Number of logical processors the firmware described, started or not.
pub fn described_count() -> usize {
    DESCRIBED.load(Ordering::Acquire)
}

/// Where a starting processor is. It moves itself from `PENDING` to `ENTERED`
/// when it reaches [`ap_main`] and on to `JOINED` when it is ready; the boot
/// processor moves one it stops waiting for to `ABANDONED`.
static STARTUP: [AtomicU8; MAX_CPUS] = [const { AtomicU8::new(PENDING) }; MAX_CPUS];
const PENDING: u8 = 0;
const ENTERED: u8 = 1;
const JOINED: u8 = 2;
const ABANDONED: u8 = 3;
/// Processors in a row that never left `PENDING`.
static DEAD: AtomicUsize = AtomicUsize::new(0);

/// Move processor `index` from one state of [`STARTUP`] to the next. `false`
/// when it is not in `from`.
fn advance(index: usize, from: u8, to: u8) -> bool {
    STARTUP.get(index).is_some_and(|state| {
        state
            .compare_exchange(from, to, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    })
}

/// Stop for good: the processor that was too late to be counted.
fn park() -> ! {
    loop {
        cpu::disable_interrupts();
        cpu::hlt();
    }
}

/// Stop waiting for a processor that did not report itself online, so that it
/// cannot run on later: on a trampoline patched for the next one, or on tables
/// that are gone. `false` when it turned out to be ready after all.
fn abandon(index: usize, apic_id: u32) -> bool {
    if advance(index, PENDING, ABANDONED) {
        DEAD.fetch_add(1, Ordering::Relaxed);
        // It has run no kernel code, so it holds no lock: back to the state in
        // which it waits for a start up interrupt.
        lapic::send_init(apic_id);
        return true;
    }
    // Inside the kernel it may hold the console lock: it parks itself.
    advance(index, ENTERED, ABANDONED)
}

/// Number of processors that are running.
pub fn online_count() -> usize {
    ONLINE.load(Ordering::Acquire)
}

/// Take the page of the trampoline from the command line. Before [`init`].
pub fn take_trampoline_page(command_line: &[u8]) {
    TRAMPOLINE.store(rabbit_bootinfo::ap_page(command_line), Ordering::Relaxed);
}

/// Find and start the other processors.
///
/// Returns the number of processors that are online, including the boot
/// processor. Called once on the boot processor with interrupts disabled.
pub fn init(rsdp_paddr: u64) -> usize {
    let boot_apic = boot_apic_id();
    let Some(processor) = percpu::get(0) else {
        return 1;
    };
    processor.apic_id.store(boot_apic, Ordering::Release);

    let info = match acpi::discover(rsdp_paddr) {
        Ok(info) => info,
        Err(error) => {
            crate::kwarn!(
                "SMP processors=1 boot=0: no usable ACPI tables ({:?})",
                error
            );
            return 1;
        }
    };
    let Some(ioapic_info) = info.ioapic else {
        crate::kwarn!("SMP processors=1 boot=0: the MADT names no input output APIC");
        return 1;
    };
    if info.processor_count == 0 || !contains(&info, boot_apic) {
        crate::kwarn!(
            "SMP processors=1 boot=0: the MADT does not describe the boot processor (APIC {})",
            boot_apic
        );
        return 1;
    }

    DESCRIBED.store(info.processor_count, Ordering::Release);

    // The boot processor is index zero, the others follow in table order,
    // unless there are more than the kernel starts.
    let mut apic_ids = [0u32; MAX_CPUS];
    let described = &info.processors[..info.processor_count];
    let count = rabbit_sched::select_processors(described, boot_apic, smt_shift(), &mut apic_ids);
    if info.processor_count > count {
        crate::kprintln!(
            "SMP: {} logical processors, {} used, one thread of each core first",
            info.processor_count,
            count
        );
    }

    for index in 1..count {
        if !gdt::prepare(index) {
            crate::kprintln!("SMP cpu {}: cannot allocate its interrupt stacks", index);
            return online_count();
        }
        let Some(block) = percpu::allocate(index) else {
            crate::kprintln!("SMP cpu {}: cannot allocate its per processor block", index);
            return online_count();
        };
        block.apic_id.store(apic_ids[index], Ordering::Release);
        let Some(block_allocation) = memory::with(|manager| manager.alloc(thread::STACK_SIZE))
        else {
            crate::kprintln!("SMP cpu {}: cannot allocate its kernel stack", index);
            return online_count();
        };
        let Some(stack) = block_allocation else {
            crate::kprintln!("SMP cpu {}: cannot allocate its kernel stack", index);
            return online_count();
        };
        let top = stack.as_ptr() as u64 + thread::STACK_SIZE as u64;
        STACKS[index].store(top, Ordering::Release);
        thread::install_idle(index, "idle", top);
        block.idle_thread.store(index, Ordering::Release);
    }

    let lapic_address = if info.lapic_address == 0 {
        0xfee0_0000
    } else {
        info.lapic_address
    };
    // The IOAPIC window (0xfec00000) is the same 2 MiB page as the registers of an AMD
    // IOMMU (0xfed80000 on QEMU), so it is mapped uncached like every device register.
    if !memory::map_mmio(lapic_address) || !memory::map_mmio_uncached(ioapic_info.address) {
        crate::kwarn!("SMP processors=1 boot=0: the APIC windows are outside the direct map");
        return 1;
    }

    lapic::init();
    let calibrated = lapic::calibrate();
    if calibrated == 0 {
        crate::kprintln!("SMP processors=1 boot=0: the local APIC timer did not calibrate");
        return 1;
    }
    if !lapic::start_timer() {
        crate::kprintln!("SMP processors=1 boot=0: the local APIC timer did not start");
        return 1;
    }
    percpu::this().heartbeat.store(0, Ordering::Release);

    if !ioapic::init(ioapic_info.address) {
        crate::kwarn!(
            "SMP processors=1 boot=0: the input output APIC at 0x{:x} is unusable",
            ioapic_info.address
        );
        return 1;
    }
    // PIT stays unrouted: a second interrupt a millisecond costs an exit of a
    // virtual machine each time and tells nothing new.
    crate::pic::mask_all();
    pit::count_on_apic_timer();
    crate::kprintln!(
        "[acpi] MADT: {} processors ({} described), local APIC 0x{:x}, input output APIC 0x{:x}, timer GSI {}",
        count,
        info.processor_count,
        info.lapic_address,
        ioapic_info.address,
        info.timer_gsi
    );

    if count == 1 {
        ONLINE.store(1, Ordering::Release);
        crate::kprintln!("SMP processors=1 boot=0 (one processor in the MADT)");
        return 1;
    }
    if TRAMPOLINE.load(Ordering::Relaxed) == 0 {
        ONLINE.store(1, Ordering::Release);
        crate::kwarn!("SMP processors=1 boot=0: no free page below 640 KiB to start the others");
        return 1;
    }

    start_application_processors(&apic_ids[..count]);
    let online = online_count();
    crate::kprintln!("SMP processors={} boot=0 online={}", count, online);
    online
}

/// Take the ticks from the local APIC timer when the PIT does not give them:
/// the startup of the processors does it, but not on a machine where it gave up
/// before. Returns `false` when there is no local APIC timer to take them from.
pub fn tick_without_pit() -> bool {
    if !lapic::timer_active() {
        boot_apic_id();
        lapic::init();
        if lapic::calibrate() == 0 || !lapic::start_timer() {
            return false;
        }
    }
    crate::pic::mask_all();
    pit::count_on_apic_timer();
    true
}

/// Identifier of the local APIC of the boot processor.
///
/// Read from the APIC, in the mode the firmware left it, and not from CPUID,
/// which only describes the initial identifier. In xAPIC mode the register
/// window is installed in the direct map first.
fn boot_apic_id() -> u32 {
    if !lapic::adopt_mode() && !memory::map_mmio(lapic::window()) {
        return 0;
    }
    lapic::id()
}

/// Low bits of an APIC identifier that name the thread within its core.
///
/// `CPUID.0BH`, subleaf 0: `EAX[4:0]` is the shift to the identifier of the
/// next level and `ECX[15:8]` is 1 for the SMT level. Zero, every identifier a
/// core of its own, on a processor without the leaf.
fn smt_shift() -> u32 {
    if cpu::cpuid(0).eax < 0x0b {
        return 0;
    }
    let leaf = cpu::cpuid_subleaf(0x0b, 0);
    if leaf.ebx & 0xffff == 0 || (leaf.ecx >> 8) & 0xff != 1 {
        return 0;
    }
    leaf.eax & 0x1f
}

/// `true` when the firmware listed `apic_id`.
fn contains(info: &acpi::Info, apic_id: u32) -> bool {
    info.processors[..info.processor_count].contains(&apic_id)
}

/// Start every processor after the boot one.
fn start_application_processors(apic_ids: &[u32]) {
    install_trampoline();
    let saved_entry = enable_identity_map();

    let mut started = 1;
    for (index, apic_id) in apic_ids.iter().copied().enumerate().skip(1) {
        if !start_one(index, apic_id) {
            crate::kprintln!("SMP cpu {} (APIC {}) did not start", index, apic_id);
            continue;
        }
        started += 1;
    }

    disable_identity_map(saved_entry);
    ONLINE.store(started, Ordering::Release);
}

/// Copy the trampoline blob to its physical page.
fn install_trampoline() {
    let start = addr_of!(ap_trampoline_start);
    let end = addr_of!(ap_trampoline_end);
    let size = end as usize - start as usize;
    let page = TRAMPOLINE.load(Ordering::Relaxed);
    // SAFETY: both symbols bound one object in the kernel image and the
    // destination is a page of low memory, which the memory manager never hands
    // out. The copy is the only access to that page before an AP starts.
    unsafe {
        core::ptr::copy_nonoverlapping(start, phys_to_virt(page) as *mut u8, size);
    }
}

/// Temporarily map the first GiB at low addresses for the startup code.
///
/// The user program is already loaded in PML4 entry zero, so the previous value
/// is returned and restored after the last processor has left real mode.
fn enable_identity_map() -> u64 {
    let pml4 = addr_of!(mm_pml4) as *mut u64;
    let pdpt = physical(addr_of!(boot_pdpt) as u64);
    let previous = unsafe { pml4.read() };
    // SAFETY: `mm_pml4` is the top level table of the running address space and
    // entry zero holds either nothing or the user half. The memory manager
    // reserves the whole page table block with the kernel image.
    unsafe {
        pml4.write(pdpt | 0x3);
        cpu::flush_tlb();
    }
    previous
}

/// Restore the low half and make every processor drop the identity map.
fn disable_identity_map(previous: u64) {
    let pml4 = addr_of!(mm_pml4) as *mut u64;
    // SAFETY: the value was read from the same entry by `enable_identity_map`
    // and restores the user half the loader built before the startup sequence.
    unsafe {
        pml4.write(previous);
        cpu::flush_tlb();
    }
    lapic::broadcast_ipi(IPI_TLB_VECTOR);
}

/// Start one processor with INIT, SIPI, SIPI.
fn start_one(index: usize, apic_id: u32) -> bool {
    let Some(processor) = percpu::get(index) else {
        return false;
    };
    let Some(stack) = STACKS.get(index).map(|slot| slot.load(Ordering::Acquire)) else {
        return false;
    };
    if stack == 0 {
        return false;
    }
    patch(
        addr_of!(ap_trampoline_cr3),
        physical(addr_of!(mm_pml4) as u64),
    );
    patch(addr_of!(ap_trampoline_stack), stack);
    patch(addr_of!(ap_trampoline_percpu), processor.base());
    patch(addr_of!(ap_trampoline_index), index as u64);
    patch(
        addr_of!(ap_trampoline_entry),
        ap_main as *const () as usize as u64,
    );

    // The SIPI operand is the page number, below 0xA0 by construction.
    let vector = (TRAMPOLINE.load(Ordering::Relaxed) >> 12) as u8;
    lapic::send_init(apic_id);
    delay_us(INIT_DELAY_US);
    lapic::send_startup(apic_id, vector);
    delay_us(SIPI_DELAY_US);
    lapic::send_startup(apic_id, vector);

    if !wait_online(index, ONLINE_TIMEOUT_MS)
        && (abandon(index, apic_id) || !wait_online(index, ONLINE_TIMEOUT_MS))
    {
        return false;
    }
    DEAD.store(0, Ordering::Relaxed);
    if wait_heartbeat(index, HEARTBEAT_TIMEOUT_MS) {
        true
    } else {
        // The processor reached its idle loop but its timer never interrupted
        // it. Take it out of the scheduler targets instead of leaving a CPU
        // that cannot be preempted.
        processor.online.store(false, Ordering::Release);
        // It sits halted in its idle loop and holds nothing.
        lapic::send_init(apic_id);
        false
    }
}

/// Write one word of the copied trampoline.
///
/// The offset is taken from the linked symbols, so the patched word is in the
/// copy the processor executes, not in the read only image.
fn patch(symbol: *const u8, value: u64) {
    let start = addr_of!(ap_trampoline_start);
    let offset = symbol as usize - start as usize;
    let page = TRAMPOLINE.load(Ordering::Relaxed);
    let destination = phys_to_virt(page + offset as u64) as *mut u64;
    // SAFETY: `symbol` names a word inside the trampoline blob and the copy in
    // the page is writable low memory owned by the boot path.
    unsafe {
        destination.write(value);
    }
}

/// Translate a kernel virtual address into its physical load address.
fn physical(address: u64) -> u64 {
    address - memory::kernel_virtual_base() + KERNEL_PHYSICAL_BASE
}

/// Wait until a processor reports itself online, for less while it has not
/// reached the kernel and the ones before it never did.
fn wait_online(index: usize, milliseconds: u64) -> bool {
    let deadline = milliseconds.saturating_mul(1000);
    let absent = DEAD.load(Ordering::Relaxed) >= DEAD_BEFORE_SHORT;
    let mut waited = 0;
    while waited < deadline {
        if percpu::get(index).is_some_and(|processor| processor.online.load(Ordering::Acquire)) {
            return true;
        }
        let pending = STARTUP
            .get(index)
            .is_some_and(|state| state.load(Ordering::Acquire) == PENDING);
        if absent && pending && waited >= ABSENT_TIMEOUT_MS * 1000 {
            return false;
        }
        delay_us(100);
        waited += 100;
    }
    false
}

/// Wait until the timer of an online processor has interrupted it once.
fn wait_heartbeat(index: usize, milliseconds: u64) -> bool {
    let deadline = milliseconds.saturating_mul(1000);
    let mut waited = 0;
    while waited < deadline {
        if percpu::get(index)
            .is_some_and(|processor| processor.heartbeat.load(Ordering::Acquire) != 0)
        {
            return true;
        }
        delay_us(100);
        waited += 100;
    }
    false
}

/// Busy wait for `microseconds`, using the calibrated time stamp counter.
fn delay_us(microseconds: u64) {
    let hertz = clock::tsc_hz();
    if hertz == 0 {
        let mut spins = microseconds.saturating_mul(100);
        while spins > 0 {
            core::hint::spin_loop();
            spins -= 1;
        }
        return;
    }
    let cycles = microseconds.saturating_mul(hertz) / 1_000_000;
    let start = cpu::read_tsc();
    while cpu::read_tsc().wrapping_sub(start) < cycles {
        core::hint::spin_loop();
    }
}

/// Move one thread from the boot processor to the second processor.
///
/// The thread only returns, so the test proves that the queue push, the
/// reschedule interrupt and the idle wakeup of the target processor work. The
/// boot processor spins with interrupts disabled; the target runs on its own.
pub fn wake_test() -> Option<usize> {
    let target = (1..MAX_CPUS).find(|index| {
        percpu::get(*index).is_some_and(|processor| processor.online.load(Ordering::Acquire))
    })?;
    let before = sched::finished_threads();
    if sched::spawn_on_cpu(
        target,
        "probe",
        probe_thread,
        rabbit_sched::Priority::DEFAULT,
    )
    .is_err()
    {
        return None;
    }
    wait_finished(before).then_some(target)
}

/// Wait up to [`ONLINE_TIMEOUT_MS`] for one more thread to retire than
/// `before`. The thread prints, so the bound is that of a starting processor.
fn wait_finished(before: usize) -> bool {
    let hertz = clock::tsc_hz();
    let deadline = hertz.saturating_mul(ONLINE_TIMEOUT_MS / 1000);
    let start = cpu::read_tsc();
    let mut spins = 0u64;
    loop {
        if sched::finished_threads() > before {
            return true;
        }
        if hertz == 0 {
            spins += 1;
            if spins > 100_000_000 {
                return false;
            }
        } else if cpu::read_tsc().wrapping_sub(start) > deadline {
            return false;
        }
        core::hint::spin_loop();
    }
}

/// Entry function of the cross processor probe.
fn probe_thread(_name: &'static str) {}

/// Set by [`msr_probe`] on a processor that is not set up for system calls.
static MSRS_MISSING: AtomicBool = AtomicBool::new(false);

/// Have a thread on every application processor read its system call registers
/// back. Returns `false` when one of them does not hold the kernel's values.
pub fn syscall_msr_test() -> bool {
    for index in 1..MAX_CPUS {
        if !percpu::get(index).is_some_and(|processor| processor.online.load(Ordering::Acquire)) {
            continue;
        }
        let before = sched::finished_threads();
        if sched::spawn_on_cpu(index, "msrs", msr_probe, rabbit_sched::Priority::DEFAULT).is_err()
            || !wait_finished(before)
        {
            return false;
        }
    }
    !MSRS_MISSING.load(Ordering::Acquire)
}

fn msr_probe(_name: &'static str) {
    let index = percpu::this().index;
    if crate::user::syscall_msrs_programmed() {
        crate::kprintln!("SMP syscall msrs cpu={} OK", index);
    } else {
        MSRS_MISSING.store(true, Ordering::Release);
        crate::kprintln!("SMP syscall msrs cpu={} FAILED", index);
    }
}

/// Print one heartbeat line with the processor that reported it.
pub fn report_heartbeats() {
    crate::kprint!("SMP heartbeat");
    for index in 0..MAX_CPUS {
        let Some(processor) = percpu::get(index) else {
            continue;
        };
        crate::kprint!(
            " cpu{}={}{}",
            index,
            processor.heartbeat.load(Ordering::Acquire),
            if processor.online.load(Ordering::Acquire) {
                ""
            } else {
                "!"
            }
        );
    }
    crate::kprintln!();
}

/// Entry point of an application processor, called by the trampoline.
///
/// It runs with interrupts disabled, on the kernel page tables and on the stack
/// the boot processor patched into the trampoline.
#[no_mangle]
pub extern "C" fn ap_main(index: u64) -> ! {
    let index = usize::try_from(index).unwrap_or(0);
    if !advance(index, PENDING, ENTERED) {
        park();
    }
    percpu::load_base(index);
    gdt::install(index);
    idt::load();
    rabbit_arch::vector::init_secondary();
    lapic::init();
    if !lapic::start_timer() {
        crate::kprintln!("SMP cpu {}: the local APIC timer did not start", index);
        cpu::halt_loop();
    }
    crate::user::init_cpu();
    if !cpu::write_protect_on() {
        crate::kprintln!("SMP cpu {}: CR0.WP is clear", index);
        cpu::halt_loop();
    }
    crate::kprintln!("SMP cpu {} CR0.WP set", index);
    let (smep, umip, smap) = cpu::protect_supervisor();
    // The firmware's setting does not survive the INIT that started this one.
    cpu::enable_machine_check();
    // Before this processor reads a table of a program that has the bit set.
    cpu::enable_no_execute();
    crate::kprintln!(
        "SMP cpu {} SMEP={} UMIP={} SMAP={}",
        index,
        u8::from(smep),
        u8::from(umip),
        u8::from(smap)
    );
    crate::kprintln!("SMP cpu {} up APIC {}", index, lapic::id());
    if !advance(index, ENTERED, JOINED) {
        park();
    }
    sched::ap_start(index)
}
