// SPDX-License-Identifier: GPL-2.0-only
//! Controlled fault injection used to prove that exceptions are recoverable.

use core::arch::global_asm;

use crate::idt::InterruptFrame;

global_asm!(
    r#"
    .section .text.div0, "ax", @progbits
    .code64
    .global rabbit_trigger_div0
    .global rabbit_div0_instruction
    .global rabbit_div0_after
rabbit_trigger_div0:
    movl %edi, %ecx
    movl $1, %eax
    xorl %edx, %edx
rabbit_div0_instruction:
    divl %ecx
rabbit_div0_after:
    ret
"#,
    options(att_syntax)
);

global_asm!(
    r#"
    .section .text.usercopy, "ax", @progbits
    .code64
    .global rabbit_copy_user
    .global rabbit_copy_user_instruction
    .global rabbit_copy_user_fault
// rabbit_copy_user(destination: rdi, source: rsi, length: rdx) -> eax
// Copy bytes, one of whose two ends is user memory. 0 when it is all copied,
// 1 when a page of the user end is not mapped (or not writable) and the demand
// paging could not provide it: the fault handler of the kernel then resumes at
// `rabbit_copy_user_fault`.
rabbit_copy_user:
    movq %rdx, %rcx
    cld
    cmpb $0, rabbit_smap(%rip)
    je rabbit_copy_user_instruction
    stac
rabbit_copy_user_instruction:
    rep movsb
    xorl %eax, %eax
    jmp 1f
rabbit_copy_user_fault:
    movl $1, %eax
1:
    cmpb $0, rabbit_smap(%rip)
    je 2f
    clac
2:
    ret
"#,
    options(att_syntax)
);

extern "C" {
    fn rabbit_copy_user(destination: *mut u8, source: *const u8, length: usize) -> u32;
    static rabbit_copy_user_instruction: u8;
    static rabbit_copy_user_fault: u8;
    fn rabbit_trigger_div0(divisor: u32);
    static rabbit_div0_instruction: u8;
    static rabbit_div0_after: u8;
}

/// Execute a divide by zero whose dividend and divisor cannot be folded away
/// by the compiler.
pub fn trigger_divide_by_zero() {
    // SAFETY: the IDT is installed before this is called, so the resulting
    // #DE is delivered to `rabbit_interrupt_handler`, which resumes at
    // `rabbit_div0_after`.
    unsafe {
        rabbit_trigger_div0(core::hint::black_box(0));
    }
}

/// Move the interrupted RIP past the injected divide instruction.
///
/// Any other divide error keeps its RIP and faults again; only the known
/// trigger can make progress, so a deliberate fault elsewhere stays visible.
///
/// Returns `true` when the fault was the registered trigger and execution may
/// continue.
pub fn resume_after_divide_by_zero(frame: &mut InterruptFrame) -> bool {
    let faulting = core::ptr::addr_of!(rabbit_div0_instruction) as u64;
    let resume = core::ptr::addr_of!(rabbit_div0_after) as u64;

    if frame.rip == faulting {
        frame.rip = resume;
        true
    } else {
        false
    }
}

/// Copy `length` bytes from `source` to `destination`, where one of the two is user
/// memory, and answer `false` instead of faulting when a page of it is not there:
/// another thread of the program can unmap it between a check and the copy.
///
/// # Safety
///
/// The kernel end is valid for `length` bytes. The user end is a user address
/// below the end of the user half (so a fault on it is the fault of a user page).
pub unsafe fn copy_user(destination: *mut u8, source: *const u8, length: usize) -> bool {
    // SAFETY: the caller guarantees the kernel end; a fault on the user end is
    // recovered by `resume_after_user_fault`.
    unsafe { rabbit_copy_user(destination, source, length) == 0 }
}

/// Make the copy of [`copy_user`] fail when it faulted on a user address.
///
/// Any other fault keeps its RIP and stays fatal. Returns `true` when the frame
/// was moved to the failure path.
pub fn resume_after_user_fault(frame: &mut InterruptFrame, address: u64) -> bool {
    let copying = core::ptr::addr_of!(rabbit_copy_user_instruction) as u64;
    let failed = core::ptr::addr_of!(rabbit_copy_user_fault) as u64;
    if frame.cs & 3 == 0 && frame.rip == copying && address < rabbit_elf::USER_SPACE_END {
        frame.rip = failed;
        true
    } else {
        false
    }
}
