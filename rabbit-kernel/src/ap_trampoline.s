/* SPDX-License-Identifier: GPL-2.0-only */
/*
 * Application processor startup trampoline (milestone E3b).
 *
 * The boot processor copies this blob to the start of a page below 640 KiB and
 * patches the five data words at the end. The processor starts in real mode at
 * CS = page >> 4 and IP = 0, so the first byte of the blob is the first
 * instruction. The blob builds a small protected mode GDT, enables PAE and long
 * mode, loads the kernel page tables, and jumps to the higher half entry point
 * with its own stack and its own per processor block.
 *
 * The page is not known when the kernel is linked, so the code takes it from CS:
 * in real mode the segments start there, in protected mode ESI holds it and in
 * long mode the words are reached relative to RIP.
 */

    /* Real mode stack: the end of the page, far above the blob. */
    .set AP_REAL_STACK, 0x1000

    .section .rodata.ap_trampoline, "a", @progbits
    .balign 16
    .code16
    .global ap_trampoline_start
ap_trampoline_start:
    cli
    cld
    movw %cs, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss
    movw $AP_REAL_STACK, %sp
    xorl %esi, %esi
    movw %ax, %si
    shll $4, %esi

    /* The addresses that depend on the page: the GDT and the two far jumps. */
    leal (ap_gdt - ap_trampoline_start)(%esi), %eax
    movl %eax, (ap_gdtr - ap_trampoline_start + 2)
    leal (ap_pm32 - ap_trampoline_start)(%esi), %eax
    movl %eax, (ap_far32 - ap_trampoline_start)
    leal (ap_lm64 - ap_trampoline_start)(%esi), %eax
    movl %eax, (ap_far64 - ap_trampoline_start)
    lgdtl (ap_gdtr - ap_trampoline_start)

    movl %cr0, %eax
    orl $0x1, %eax
    movl %eax, %cr0
    ljmpl *(ap_far32 - ap_trampoline_start)

    .code32
ap_pm32:
    movw $0x10, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss
    movw %ax, %fs
    movw %ax, %gs

    /* The patched word is the physical address of the kernel PML4. */
    movl (ap_trampoline_cr3 - ap_trampoline_start)(%esi), %eax
    movl %eax, %cr3

    /* PAE, OSFXSR and OSXMMEXCPT; clear EM and TS in CR0, and CD and NW:
     * INIT keeps them, and a processor must not run with its caches off. */
    movl %cr4, %eax
    orl $((1 << 5) | (1 << 9) | (1 << 10)), %eax
    movl %eax, %cr4
    movl %cr0, %eax
    andl $~((1 << 2) | (1 << 3) | (1 << 29) | (1 << 30)), %eax
    orl $((1 << 1) | (1 << 5)), %eax
    movl %eax, %cr0
    fninit

    /* EFER.LME, and NXE where the processor has it: the tables of the kernel
     * carry the bit, which is reserved without it. */
    movl $0x80000001, %eax
    cpuid
    movl %edx, %ebx
    movl $0xc0000080, %ecx
    rdmsr
    orl $(1 << 8), %eax
    testl $(1 << 20), %ebx
    jz 3f
    orl $(1 << 11), %eax
3:
    wrmsr

    /* Paging and write protect on, as on the boot processor: the CPU is now in
     * compatibility mode. */
    movl %cr0, %eax
    orl $0x80010001, %eax         /* PG, WP and PE */
    movl %eax, %cr0
    ljmpl *(ap_far64 - ap_trampoline_start)(%esi)

    .code64
ap_lm64:
    movw $0x10, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss
    movw %ax, %fs
    movw %ax, %gs

    /* Kernel stack, patched to the higher half by the boot processor. */
    movq ap_trampoline_stack(%rip), %rsp

    /* Both GS bases name the per processor block of this processor. */
    movq ap_trampoline_percpu(%rip), %rax
    movq %rax, %rdx
    shrq $32, %rdx
    movl $0xc0000101, %ecx
    wrmsr
    movq ap_trampoline_percpu(%rip), %rax
    movq %rax, %rdx
    shrq $32, %rdx
    movl $0xc0000102, %ecx
    wrmsr

    /* Processor index is the first argument of the Rust entry point. */
    movq ap_trampoline_index(%rip), %rdi
    movq ap_trampoline_entry(%rip), %rax
    call *%rax

1:
    cli
    hlt
    jmp 1b

    /* Values the boot processor patches before it sends the start up IPI. */
    .balign 8
    .global ap_trampoline_cr3
ap_trampoline_cr3:
    .quad 0
    .global ap_trampoline_stack
ap_trampoline_stack:
    .quad 0
    .global ap_trampoline_percpu
ap_trampoline_percpu:
    .quad 0
    .global ap_trampoline_index
ap_trampoline_index:
    .quad 0
    .global ap_trampoline_entry
ap_trampoline_entry:
    .quad 0

    .balign 8
ap_gdt:
    .quad 0x0000000000000000
    .quad 0x00cf9a000000ffff   /* 32-bit code, base 0, limit 4 GiB */
    .quad 0x00cf92000000ffff   /* 32-bit data, base 0, limit 4 GiB */
    .quad 0x00af9a000000ffff   /* 64-bit code, base 0, limit 4 GiB */
ap_gdt_end:
ap_gdtr:
    .word ap_gdt_end - ap_gdt - 1
    .long 0                    /* patched in real mode */

    /* The far jumps: an offset patched in real mode and a selector. */
ap_far32:
    .long 0
    .word 0x08
ap_far64:
    .long 0
    .word 0x18

    .balign 16
    .global ap_trampoline_end
ap_trampoline_end:
