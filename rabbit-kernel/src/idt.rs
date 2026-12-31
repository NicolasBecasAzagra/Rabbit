// SPDX-License-Identifier: GPL-2.0-only
//! Interrupt descriptor table and the common interrupt handler.

use core::arch::asm;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, Ordering};

use rabbit_arch::cpu;
use rabbit_elf::USER_SPACE_END;
use rabbit_mm::paging::PAGE_SIZE;

use crate::gdt::{CODE_SELECTOR, DOUBLE_FAULT_IST, MACHINE_CHECK_IST, NMI_IST};
use crate::lapic;
use crate::pic;
use crate::pit;
use crate::user::vm::PageFaultOutcome;
use crate::vectors::{IPI_RESCHEDULE_VECTOR, IPI_TLB_VECTOR, LAPIC_TIMER_VECTOR, SPURIOUS_VECTOR};

const IDT_ENTRIES: usize = 256;
const IDT_ENTRY_SIZE: usize = 16;
const PRESENT_RING0_INTERRUPT_GATE: u8 = 0x8E;

/// Interrupted context as laid out on the stack by `isr_common`.
///
/// The order matches the pushes in `isrs.s`, lowest address first.
#[repr(C)]
pub struct InterruptFrame {
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rbp: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rbx: u64,
    pub rax: u64,
    pub error_code: u64,
    pub vector: u64,
    pub rip: u64,
    pub cs: u64,
    pub rflags: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct IdtEntry {
    offset_low: u16,
    selector: u16,
    ist: u8,
    attributes: u8,
    offset_mid: u16,
    offset_high: u32,
    reserved: u32,
}

impl IdtEntry {
    const ZERO: Self = Self {
        offset_low: 0,
        selector: 0,
        ist: 0,
        attributes: 0,
        offset_mid: 0,
        offset_high: 0,
        reserved: 0,
    };

    fn new(handler: u64, ist: u8) -> Self {
        Self {
            offset_low: handler as u16,
            selector: CODE_SELECTOR,
            ist,
            attributes: PRESENT_RING0_INTERRUPT_GATE,
            offset_mid: (handler >> 16) as u16,
            offset_high: (handler >> 32) as u32,
            reserved: 0,
        }
    }
}

struct Idt(UnsafeCell<[IdtEntry; IDT_ENTRIES]>);

// SAFETY: the table is written once during single-threaded early boot, before
// any interrupt can be delivered, and is only read by the CPU afterwards.
unsafe impl Sync for Idt {}

static IDT: Idt = Idt(UnsafeCell::new([IdtEntry::ZERO; IDT_ENTRIES]));

#[repr(C, packed)]
struct IdtPointer {
    limit: u16,
    base: u64,
}

extern "C" {
    /// 256 stubs emitted by `isrs.s`, indexed by vector.
    static isr_table: [u64; IDT_ENTRIES];
}

/// Install the IDT with one stub per vector and load it here.
pub fn init() {
    build();
    load();
}

/// Fill every entry of the table once.
fn build() {
    // SAFETY: `isr_table` is defined in the linked `isrs.s` object with exactly
    // 256 eight-byte entries, one per vector.
    let handlers: &[u64; IDT_ENTRIES] = unsafe { &isr_table };

    // SAFETY: the IDT is a static array of IDT_ENTRIES entries and every index
    // below is smaller than that length.
    let table = unsafe { &mut *IDT.0.get() };
    for (vector, handler) in handlers.iter().enumerate() {
        // These three can arrive with any stack and any GS base, so each has
        // its own stack and the `isr_paranoid` entry. A corrupt kernel stack
        // then does not turn a double fault into a triple fault.
        let ist = match vector {
            2 => NMI_IST,
            8 => DOUBLE_FAULT_IST,
            18 => MACHINE_CHECK_IST,
            _ => 0,
        };
        table[vector] = IdtEntry::new(*handler, ist);
    }
}

/// Load the IDT on the calling processor.
///
/// The table itself is shared and immutable after [`init`], so an application
/// processor only has to install its descriptor.
pub fn load() {
    // SAFETY: the table is a static array of IDT_ENTRIES entries and every
    // index used by the build is smaller than that length.
    let table = unsafe { &*IDT.0.get() };
    let pointer = IdtPointer {
        limit: (IDT_ENTRIES * IDT_ENTRY_SIZE - 1) as u16,
        base: table.as_ptr() as u64,
    };

    // SAFETY: `pointer` describes the fully populated static IDT above and
    // `lidt` reads exactly the ten bytes of the descriptor.
    unsafe {
        asm!("lidt [{}]", in(reg) &pointer, options(readonly, nostack, preserves_flags));
    }
}

/// The page fault error code: the page is there, and the access was from ring 3.
const PRESENT_FAULT: u64 = 1;
const USER_MODE_FAULT: u64 = 1 << 2;
/// `RFLAGS.AC`, set while SMAP is lifted.
const ALIGNMENT_CHECK: u64 = 1 << 18;

fn exception_name(vector: u64) -> &'static str {
    match vector {
        0 => "DIV0",
        2 => "NMI",
        6 => "INVALIDOP",
        8 => "DOUBLEFAULT",
        13 => "GP",
        14 => "PAGEFAULT",
        _ => "UNKNOWN",
    }
}

/// A thread of a program that is exiting does not return to ring 3.
fn stop_if_exiting(frame: &mut InterruptFrame) {
    if frame.cs & 3 == 3 {
        crate::user::stop_if_exiting();
        // A signal with a handler runs before the program goes on.
        // SAFETY: the interrupt came from ring 3, so the frame has the stack
        // pointer and the segment above the flags.
        unsafe { crate::user::signal::deliver_in_interrupt(frame) };
    }
}

/// The signal a fault of a program is, with its `si_code` and `si_addr`, or `None`
/// for a vector that is not the fault of an instruction of the program.
fn fault_signal(
    frame: &InterruptFrame,
    address: u64,
    outcome: PageFaultOutcome,
) -> Option<crate::user::signal::Fault> {
    let (signal, code, at, cr2) = match frame.vector {
        // SIGFPE, FPE_INTDIV.
        0 => (8, 1, frame.rip, 0),
        // SIGTRAP, TRAP_BRKPT.
        1 | 3 => (5, 1, frame.rip, 0),
        // SIGILL, ILL_ILLOPN.
        6 => (4, 2, frame.rip, 0),
        // SIGBUS, SI_KERNEL.
        11 | 12 => (7, 0x80, 0, 0),
        // SIGSEGV, SI_KERNEL: a bad selector, a privileged instruction or a
        // non canonical address.
        4 | 5 | 13 => (11, 0x80, 0, 0),
        // SIGSEGV, SEGV_ACCERR or SEGV_MAPERR.
        14 => {
            let code = if outcome == PageFaultOutcome::Protection {
                2
            } else {
                1
            };
            (11, code, address, address)
        }
        // SIGFPE: an x87 or SSE exception the program unmasked.
        16 | 19 => (8, 0, frame.rip, 0),
        // SIGBUS, BUS_ADRALN.
        17 => (7, 1, 0, 0),
        _ => return None,
    };
    Some(crate::user::signal::Fault {
        signal,
        code,
        address: at,
        vector: frame.vector,
        error: frame.error_code,
        cr2,
    })
}

/// A fault of ring 3: run the handler of the program, or end the process. Returns
/// `true` when the program goes on in its handler. A process other than the first
/// one ends here and the call does not return; `false` means the first process
/// has no way on, and the caller reports it.
fn user_fault(frame: &mut InterruptFrame, address: u64, outcome: PageFaultOutcome) -> bool {
    let Some(fault) = fault_signal(frame, address, outcome) else {
        return false;
    };
    // Out of memory is not a fault of the program, so no handler answers it.
    let signal = if outcome == PageFaultOutcome::OutOfMemory {
        9
    } else {
        // SAFETY: the callers checked that the fault came from ring 3.
        if unsafe { crate::user::signal::deliver_fault(frame, fault) } {
            return true;
        }
        fault.signal
    };
    if crate::user::process::current_slot() == 0 {
        return false;
    }
    crate::kprintln!(
        "[user] process {} ended by signal {}: exception {} at RIP=0x{:016x}",
        crate::user::process::current_pid(),
        signal,
        frame.vector,
        frame.rip
    );
    crate::user::process::end_with(signal);
    // Does not return: the process is exiting.
    crate::user::stop_if_exiting();
    false
}

/// Common entry point called from `isr_common` for every vector.
///
/// # Safety
///
/// Must only be reached through the assembly stubs in `isrs.s`, which pass a
/// pointer to a complete [`InterruptFrame`] on the kernel stack.
#[no_mangle]
pub extern "C" fn rabbit_interrupt_handler(frame: &mut InterruptFrame) {
    let vector = frame.vector;

    // A machine check is the hardware's failure, whatever was running: it is
    // not reported as a fault of a program, and nothing goes on after it.
    if vector == 18 {
        // It can reach every processor at once: the first one reports, so that
        // the lines do not run into each other.
        static REPORTED: AtomicBool = AtomicBool::new(false);
        if REPORTED.swap(true, Ordering::SeqCst) {
            cpu::halt_loop();
        }
        crate::console::fatal(format_args!(
            "\r\nRabbit: machine check: the hardware reported an error it could not correct, RIP=0x{:016x} CS=0x{:x}\r\n",
            frame.rip, frame.cs
        ));
        cpu::halt_loop();
    }

    // The local APIC timer of this processor drives preemption. The end of
    // interrupt comes first: the switch may keep this thread off the CPU for a
    // while, and the next tick must not be lost.
    if vector == u64::from(LAPIC_TIMER_VECTOR) {
        lapic::eoi();
        crate::user::cputime::tick(frame.rip, frame.cs & 3 == 3);
        crate::sched::on_tick();
        stop_if_exiting(frame);
        return;
    }

    // Another processor placed a thread in this processor's run queue.
    if vector == u64::from(IPI_RESCHEDULE_VECTOR) {
        lapic::eoi();
        crate::sched::on_ipi();
        stop_if_exiting(frame);
        return;
    }

    // A processor changed the page tables. A request for user addresses names
    // the range. Without one, the boot processor cleared the identity mapping
    // the startup sequence needed, or the request was already answered.
    if vector == u64::from(IPI_TLB_VECTOR) {
        if !crate::tlb::service_pending() {
            // SAFETY: the page tables are consistent and only stale
            // translations are being dropped.
            unsafe { cpu::flush_tlb() };
        }
        lapic::eoi();
        return;
    }

    // A machine without a local APIC keeps the 8259 and its timer vector. When
    // the local APIC timer drives preemption, the PIT only counts ticks.
    if vector == u64::from(pic::TIMER_VECTOR) {
        pit::record_tick();
        pic::send_eoi(vector as u8);
        if !lapic::timer_active() {
            crate::sched::on_tick();
            stop_if_exiting(frame);
        }
        return;
    }

    if (u64::from(pic::IRQ_BASE)..u64::from(pic::IRQ_BASE) + 16).contains(&vector) {
        crate::kprintln!("IRQ vector=0x{:02x}", vector);
        pic::send_eoi(vector as u8);
        return;
    }

    // A device a program has open signalled a message interrupt.
    if (u64::from(crate::vectors::DEVICE_VECTOR_BASE)
        ..u64::from(crate::vectors::DEVICE_VECTOR_BASE) + crate::user::MAX_OPEN_DEVICES as u64)
        .contains(&vector)
    {
        // The end of interrupt first: waking the waiting thread may switch away from here.
        lapic::eoi();
        crate::user::device_interrupt(vector as u8);
        return;
    }

    if vector == u64::from(SPURIOUS_VECTOR) {
        return;
    }

    // A page fault in the user half is the demand paging path: the handler
    // installs the frame the program just touched and the instruction retries.
    if vector == 14 {
        let address = cpu::read_cr2();
        let mut lap = crate::profile::Lap::start();
        // Ring 0 touching a page that is there, with SMAP on and not lifted:
        // the page allows the access and the processor does not. Resolving it
        // would run the same instruction into the same fault for ever.
        let forbidden = frame.cs & 3 == 0
            && frame.error_code & (PRESENT_FAULT | USER_MODE_FAULT) == PRESENT_FAULT
            && frame.rflags & ALIGNMENT_CHECK == 0
            && address < rabbit_elf::USER_SPACE_END
            && cpu::smap_on();
        let outcome = if forbidden {
            PageFaultOutcome::Protection
        } else {
            crate::user::vm::handle_page_fault(address, frame.error_code)
        };
        if outcome == PageFaultOutcome::Resolved {
            lap.mark(crate::profile::Phase::Total);
            crate::profile::count_fault();
            return;
        }
        // A copy of a system call that touched a user page that is gone fails
        // instead of ending the program.
        if crate::fault::resume_after_user_fault(frame, address) {
            return;
        }
        if frame.cs & 3 == 3 && user_fault(frame, address, outcome) {
            return;
        }
        fatal_page_fault(frame, address, outcome);
    }

    // A fault in ring 3 cannot be resumed by the kernel: report it with the
    // reason and the program counter, then leave QEMU instead of hanging.
    if frame.cs & 3 == 3 {
        if user_fault(frame, 0, PageFaultOutcome::Resolved) {
            return;
        }
        crate::console::fatal(format_args!(
            "Rabbit: user program FAILED: exception {} {} RIP=0x{:016x}\r\n",
            vector,
            exception_name(vector),
            frame.rip
        ));
        crate::user::report_denials();
        crate::console::console().flush();
        crate::debug_exit::exit(crate::debug_exit::EXIT_USER_FAILED);
    }

    let rip = frame.rip;
    if vector == 0 && crate::fault::resume_after_divide_by_zero(frame) {
        crate::kprintln!(
            "EXCEPTION {} {} RIP=0x{:016x}",
            vector,
            exception_name(vector),
            rip
        );
        return;
    }

    // An exception that cannot be recovered from stops the kernel. Returning
    // to the faulting instruction would repeat the same fault forever, so the
    // only way out is to report it and halt.
    crate::console::fatal(format_args!(
        "\r\nEXCEPTION {} {} RIP=0x{:016x} ERR=0x{:x} CS=0x{:x}\r\n",
        vector,
        exception_name(vector),
        rip,
        frame.error_code,
        frame.cs
    ));
    cpu::halt_loop();
}

/// Report a page fault the kernel cannot resolve and stop.
///
/// A fault from ring 3 stops the user program with the faulting address from
/// CR2. So does a fault of the kernel on a user address: a system call checks a
/// buffer before it copies, and another thread of the program can unmap it in
/// between. Any other fault from the kernel is a kernel bug, because the kernel
/// half and the direct map are fully mapped. Every path prints a reason and
/// never returns.
#[cold]
fn fatal_page_fault(frame: &InterruptFrame, address: u64, outcome: PageFaultOutcome) -> ! {
    if frame.cs & 3 == 3 {
        crate::console::fatal(format_args!(
            "Rabbit: user program FAILED: page fault at 0x{:016x}: {} (RIP=0x{:016x})\r\n",
            address,
            outcome.describe(),
            frame.rip
        ));
        crate::user::report_denials();
        crate::console::console().flush();
        crate::debug_exit::exit(crate::debug_exit::EXIT_USER_FAILED);
    }

    // The null page stays a kernel bug: no program can map it.
    if (PAGE_SIZE..USER_SPACE_END).contains(&address) {
        crate::console::fatal(format_args!(
            "Rabbit: user program FAILED: kernel access to unmapped user memory at 0x{:016x}: {} (RIP=0x{:016x})\r\n",
            address,
            outcome.describe(),
            frame.rip
        ));
        crate::user::report_denials();
        crate::console::console().flush();
        crate::debug_exit::exit(crate::debug_exit::EXIT_USER_FAILED);
    }

    crate::console::fatal(format_args!(
        "\r\nRabbit: KERNEL BUG: page fault at 0x{:016x}: {} (RIP=0x{:016x})\r\n",
        address,
        outcome.describe(),
        frame.rip
    ));
    cpu::halt_loop();
}
