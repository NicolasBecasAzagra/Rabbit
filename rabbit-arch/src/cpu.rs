// SPDX-License-Identifier: GPL-2.0-only
//! CPU control and identification helpers.

#[cfg(target_arch = "x86_64")]
mod imp {
    use core::arch::asm;
    use core::sync::atomic::{AtomicU8, Ordering};

    /// Result of a `CPUID` instruction.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Cpuid {
        pub eax: u32,
        pub ebx: u32,
        pub ecx: u32,
        pub edx: u32,
    }

    impl Cpuid {
        /// The 12-byte vendor identification string, e.g. `b"GenuineIntel"`.
        pub const fn vendor(&self) -> [u8; 12] {
            let ebx = self.ebx.to_le_bytes();
            let edx = self.edx.to_le_bytes();
            let ecx = self.ecx.to_le_bytes();
            [
                ebx[0], ebx[1], ebx[2], ebx[3], edx[0], edx[1], edx[2], edx[3], ecx[0], ecx[1],
                ecx[2], ecx[3],
            ]
        }

        /// `true` when CPUID reports the hypervisor-present bit.
        pub const fn hypervisor_present(&self) -> bool {
            self.ecx & (1 << 31) != 0
        }
    }

    /// Execute `CPUID` with an explicit subleaf.
    pub fn cpuid_subleaf(leaf: u32, subleaf: u32) -> Cpuid {
        let (eax, ebx, ecx, edx): (u32, u32, u32, u32);
        // SAFETY: `cpuid` is available on every x86_64 CPU, reads no memory and
        // only writes the four general purpose registers listed as outputs.
        // `rbx` is reserved by LLVM, so it is preserved around the instruction
        // by hand: the value is saved to a scratch register, CPUID overwrites
        // ebx, the result is copied out, and rbx is restored.
        unsafe {
            asm!(
                "mov {saved}, rbx",
                "cpuid",
                "mov {ebx_out:e}, ebx",
                "mov rbx, {saved}",
                saved = lateout(reg) _,
                ebx_out = lateout(reg) ebx,
                inout("eax") leaf => eax,
                inout("ecx") subleaf => ecx,
                out("edx") edx,
                options(nomem, nostack),
            );
        }
        Cpuid { eax, ebx, ecx, edx }
    }

    /// Execute `CPUID` on a leaf, ignoring subleaves.
    pub fn cpuid(leaf: u32) -> Cpuid {
        cpuid_subleaf(leaf, 0)
    }

    /// Read CR2, the faulting linear address of the last page fault.
    pub fn read_cr2() -> u64 {
        let value: u64;
        // SAFETY: `mov` from CR2 only reads a control register into a general
        // purpose register and has no memory side effects.
        unsafe {
            asm!("mov {}, cr2", out(reg) value, options(nomem, nostack, preserves_flags));
        }
        value
    }

    /// Read a model specific register.
    pub fn read_msr(register: u32) -> u64 {
        let low: u32;
        let high: u32;
        // SAFETY: `rdmsr` reads the register named in ECX into EDX:EAX. It has
        // no memory side effects and is available on every x86_64 CPU. The
        // caller must pass a register the CPU implements; a reserved one would
        // raise #GP.
        unsafe {
            asm!(
                "rdmsr",
                in("ecx") register,
                out("eax") low,
                out("edx") high,
                options(nomem, nostack, preserves_flags),
            );
        }
        (u64::from(high) << 32) | u64::from(low)
    }

    /// Write a model specific register.
    ///
    /// # Safety
    ///
    /// The caller must pass a register the CPU implements and a value that is
    /// valid for it: a reserved register raises #GP, and a bad value can change
    /// how the CPU translates addresses or handles system calls.
    pub unsafe fn write_msr(register: u32, value: u64) {
        // SAFETY: the caller guarantees that `register` exists and that `value`
        // is valid for it, which is the only requirement of `wrmsr`.
        unsafe {
            asm!(
                "wrmsr",
                in("ecx") register,
                in("eax") value as u32,
                in("edx") (value >> 32) as u32,
                options(nomem, nostack, preserves_flags),
            );
        }
    }

    /// Read the time stamp counter.
    ///
    /// The counter ticks at a constant rate on every x86_64 CPU that reports
    /// the invariant TSC bit; the kernel calibrates the rate against the PIT.
    pub fn read_tsc() -> u64 {
        let low: u32;
        let high: u32;
        // SAFETY: `rdtsc` reads the time stamp counter into EDX:EAX. It has no
        // memory side effects and is available on every x86_64 CPU.
        unsafe {
            asm!(
                "rdtsc",
                out("eax") low,
                out("edx") high,
                options(nomem, nostack, preserves_flags),
            );
        }
        (u64::from(high) << 32) | u64::from(low)
    }

    /// `true` when CR0.WP is set, so ring 0 is held to the writable bit of a page.
    pub fn write_protect_on() -> bool {
        let value: u64;
        // SAFETY: `mov` from CR0 only reads a control register into a general
        // purpose register and has no memory side effects.
        unsafe {
            asm!("mov {}, cr0", out(reg) value, options(nomem, nostack, preserves_flags));
        }
        value & (1 << 16) != 0
    }

    /// Non zero once SMAP is on: `stac` and `clac` exist and are needed. The
    /// assembly of the kernel reads it by this name.
    #[no_mangle]
    static rabbit_smap: AtomicU8 = AtomicU8::new(0);

    /// Whether SMAP is on.
    pub fn smap_on() -> bool {
        rabbit_smap.load(Ordering::Relaxed) != 0
    }

    /// Run `access`, which touches user memory, with SMAP lifted. It must not
    /// nest and must not switch threads.
    pub fn user_access<R>(access: impl FnOnce() -> R) -> R {
        let on = rabbit_smap.load(Ordering::Relaxed) != 0;
        if on {
            // SAFETY: the processor has the instruction. Without `nomem` the
            // accesses of `access` stay after it.
            unsafe { asm!("stac", options(nostack)) };
        }
        let result = access();
        if on {
            // SAFETY: as above.
            unsafe { asm!("clac", options(nostack)) };
        }
        result
    }

    /// Turn on, where the processor has them, the protections that cost next to
    /// nothing: SMEP and SMAP, so that ring 0 cannot execute a user page nor
    /// touch one outside [`user_access`], and UMIP, so that a program cannot read
    /// where the descriptor tables are. Returns which of SMEP, UMIP and SMAP are
    /// on, for the calling processor.
    pub fn protect_supervisor() -> (bool, bool, bool) {
        const CR4_UMIP: u64 = 1 << 11;
        const CR4_SMEP: u64 = 1 << 20;
        const CR4_SMAP: u64 = 1 << 21;
        if super::cpuid(0).eax < 7 {
            return (false, false, false);
        }
        let leaf = super::cpuid_subleaf(7, 0);
        let mut wanted = 0;
        if leaf.ebx & (1 << 7) != 0 {
            wanted |= CR4_SMEP;
        }
        if leaf.ebx & (1 << 20) != 0 {
            wanted |= CR4_SMAP;
        }
        if leaf.ecx & (1 << 2) != 0 {
            wanted |= CR4_UMIP;
        }
        let cr4: u64;
        // SAFETY: the bits set are those the processor reports. The kernel never
        // executes a user page, touches one only inside `user_access` or between
        // `stac` and `clac`, and never runs `sgdt` or `sidt` in ring 3.
        unsafe {
            asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack, preserves_flags));
            asm!("mov cr4, {}", in(reg) cr4 | wanted, options(nostack, preserves_flags));
        }
        if wanted & CR4_SMAP != 0 {
            rabbit_smap.store(1, Ordering::Release);
        }
        (
            wanted & CR4_SMEP != 0,
            wanted & CR4_UMIP != 0,
            wanted & CR4_SMAP != 0,
        )
    }

    /// Set `EFER.NXE` on the calling processor, so that a page table entry can
    /// forbid execution. `false` when the processor has no such bit.
    pub fn enable_no_execute() -> bool {
        const EFER: u32 = 0xc000_0080;
        const EFER_NXE: u64 = 1 << 11;
        if super::cpuid(0x8000_0000).eax < 0x8000_0001
            || super::cpuid(0x8000_0001).edx & (1 << 20) == 0
        {
            return false;
        }
        // SAFETY: EFER exists in long mode, and the processor reports the bit.
        unsafe { super::write_msr(EFER, super::read_msr(EFER) | EFER_NXE) };
        true
    }

    /// Set `CR4.MCE` on the calling processor, so that a machine check raises
    /// `#MC` instead of shutting the processor down without a word. The IDT and
    /// the task register must be loaded. `false` when the processor has no
    /// machine check exception.
    pub fn enable_machine_check() -> bool {
        const CR4_MCE: u64 = 1 << 6;
        if super::cpuid(1).edx & (1 << 7) == 0 {
            return false;
        }
        let cr4: u64;
        // SAFETY: the processor reports the bit, and the caller has a handler
        // for the exception it lets through.
        unsafe {
            asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack, preserves_flags));
            asm!("mov cr4, {}", in(reg) cr4 | CR4_MCE, options(nostack, preserves_flags));
        }
        true
    }

    /// Make entry 1 of the page attribute table of the calling processor write
    /// combining, for framebuffers. A page selects it with `PWT` alone; out of
    /// reset it is write through, which no mapping of the kernel asks for.
    ///
    /// Every processor needs the same table before it touches such a page.
    /// Call with interrupts disabled. Does nothing when already set.
    pub fn enable_write_combining() {
        const PAT: u32 = 0x277;
        const ENTRY_1: u64 = 0xff << 8;
        const WRITE_COMBINING: u64 = 0x01 << 8;
        const CR0_NOT_WRITE_THROUGH: u64 = 1 << 29;
        const CR0_CACHE_DISABLE: u64 = 1 << 30;
        // CPUID.01H:EDX[16]: the processor has the table.
        if super::cpuid(1).edx & (1 << 16) == 0 {
            return;
        }
        let old = super::read_msr(PAT);
        if old & ENTRY_1 == WRITE_COMBINING {
            return;
        }
        // The order of the Intel SDM (volume 3A, "Programming the PAT", which
        // follows that of the MTRRs): caches off and flushed, translations
        // dropped, the register written, and both flushed again.
        // SAFETY: interrupts are off, CR0 gets back the value it had, the
        // register exists, and only the type of entry 1 changes.
        unsafe {
            let cr0: u64;
            asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack, preserves_flags));
            let off = (cr0 | CR0_CACHE_DISABLE) & !CR0_NOT_WRITE_THROUGH;
            asm!("mov cr0, {}", in(reg) off, options(nostack, preserves_flags));
            asm!("wbinvd", options(nostack, preserves_flags));
            flush_tlb();
            super::write_msr(PAT, old & !ENTRY_1 | WRITE_COMBINING);
            asm!("wbinvd", options(nostack, preserves_flags));
            flush_tlb();
            asm!("mov cr0, {}", in(reg) cr0, options(nostack, preserves_flags));
        }
    }

    /// Drain the write combining buffers, so that what was drawn is on the
    /// screen even if the processor stops right after.
    pub fn store_fence() {
        // SAFETY: `sfence` only orders stores; every x86_64 processor has it.
        unsafe { asm!("sfence", options(nostack, preserves_flags)) };
    }

    /// Read CR3, the physical address of the top level page table.
    pub fn read_cr3() -> u64 {
        let value: u64;
        // SAFETY: `mov` from CR3 only reads a control register into a general
        // purpose register and has no memory side effects.
        unsafe {
            asm!("mov {}, cr3", out(reg) value, options(nomem, nostack, preserves_flags));
        }
        value
    }

    /// Load CR3 with the physical address of a top level page table.
    ///
    /// # Safety
    ///
    /// `value` must be the physical address of a valid top level table whose
    /// kernel half maps the running code, the stack and the direct map, because
    /// the next instruction is fetched through it.
    pub unsafe fn write_cr3(value: u64) {
        // SAFETY: the caller guarantees the table maps what runs next.
        unsafe {
            asm!("mov cr3, {}", in(reg) value, options(nostack, preserves_flags));
        }
    }

    /// Drop the cached translation of one page.
    pub fn invalidate_page(address: u64) {
        // SAFETY: `invlpg` only removes the entry for `address` from the TLB.
        // It does not touch memory and is valid on every x86_64 CPU.
        unsafe {
            asm!("invlpg [{}]", in(reg) address, options(nostack, preserves_flags));
        }
    }

    /// Reload CR3, which discards every cached translation.
    ///
    /// # Safety
    ///
    /// The caller must have finished every change to the active page tables
    /// that the current instruction stream depends on.
    pub unsafe fn flush_tlb() {
        // SAFETY: the caller made the page tables consistent; reloading the
        // unchanged CR3 value only drops stale TLB entries.
        unsafe {
            asm!(
                "mov {scratch}, cr3",
                "mov cr3, {scratch}",
                scratch = out(reg) _,
                options(nomem, nostack, preserves_flags),
            );
        }
    }

    /// Halt the CPU until the next interrupt.
    pub fn hlt() {
        // SAFETY: `hlt` only stops instruction retirement; it has no memory
        // effects and no control flow of its own.
        unsafe {
            asm!("hlt", options(nomem, nostack, preserves_flags));
        }
    }

    /// Clear the interrupt flag.
    pub fn disable_interrupts() {
        // SAFETY: `cli` only modifies the interrupt flag in RFLAGS.
        unsafe {
            asm!("cli", options(nomem, nostack));
        }
    }

    /// Set the interrupt flag.
    pub fn enable_interrupts() {
        // SAFETY: `sti` only modifies the interrupt flag in RFLAGS.
        unsafe {
            asm!("sti", options(nomem, nostack));
        }
    }

    /// Set the interrupt flag and stop, with no window in between: the flag
    /// takes effect after the next instruction, so an interrupt that is pending
    /// ends the `hlt` instead of arriving before it.
    pub fn enable_interrupts_and_hlt() {
        // SAFETY: as for `sti` and `hlt` on their own.
        unsafe {
            asm!("sti", "hlt", options(nomem, nostack));
        }
    }

    /// Stop this CPU forever.
    pub fn halt_loop() -> ! {
        loop {
            hlt();
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod imp {
    /// Host stub mirroring [`Cpuid`] from the x86_64 implementation.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Cpuid {
        pub eax: u32,
        pub ebx: u32,
        pub ecx: u32,
        pub edx: u32,
    }

    impl Cpuid {
        /// Host stub: reports an empty vendor string.
        pub const fn vendor(&self) -> [u8; 12] {
            [0; 12]
        }

        /// Host stub: never reports a hypervisor.
        pub const fn hypervisor_present(&self) -> bool {
            false
        }
    }

    /// Host stub: returns an all-zero result.
    pub fn cpuid_subleaf(_leaf: u32, _subleaf: u32) -> Cpuid {
        Cpuid {
            eax: 0,
            ebx: 0,
            ecx: 0,
            edx: 0,
        }
    }

    /// Host stub: returns an all-zero result.
    pub fn cpuid(_leaf: u32) -> Cpuid {
        cpuid_subleaf(0, 0)
    }

    /// Host stub: reports zero bytes read.
    pub fn read_cr2() -> u64 {
        0
    }

    /// Host stub: reports a zero register value.
    pub fn read_msr(_register: u32) -> u64 {
        0
    }

    /// Host stub: drops the write.
    ///
    /// # Safety
    ///
    /// The host has no model specific registers, so nothing can be corrupted.
    pub unsafe fn write_msr(_register: u32, _value: u64) {}

    /// Host stub: reports a zero top level page table.
    pub fn read_cr3() -> u64 {
        0
    }

    /// Host stub: reports a zero time stamp counter.
    pub fn read_tsc() -> u64 {
        0
    }

    /// Host stub: drops the invalidate.
    ///
    /// # Safety
    ///
    /// The host has no page tables to invalidate.
    pub unsafe fn flush_tlb() {}

    /// # Safety
    ///
    /// The host has no page tables, so nothing can be corrupted.
    pub unsafe fn write_cr3(_value: u64) {}

    /// Host stub: does nothing.
    pub fn invalidate_page(_address: u64) {}

    /// Host stub: reports the protection a real processor is booted with.
    pub fn write_protect_on() -> bool {
        true
    }

    /// Host stub: there is no attribute table.
    pub fn enable_write_combining() {}

    /// Host stub: nothing to drain.
    pub fn store_fence() {}

    /// Host stub: nothing is on.
    pub fn enable_no_execute() -> bool {
        false
    }

    /// Host stub: there is no exception to enable.
    pub fn enable_machine_check() -> bool {
        false
    }

    /// Host stub: nothing is on.
    pub fn protect_supervisor() -> (bool, bool, bool) {
        (false, false, false)
    }

    /// Host stub: nothing is on.
    pub fn smap_on() -> bool {
        false
    }

    /// Host stub: there is nothing to lift.
    pub fn user_access<R>(access: impl FnOnce() -> R) -> R {
        access()
    }

    pub fn hlt() {}

    /// Host stub: does nothing.
    pub fn disable_interrupts() {}

    /// Host stub: does nothing.
    pub fn enable_interrupts_and_hlt() {}

    /// Host stub: does nothing.
    pub fn enable_interrupts() {}

    /// Host stub: spins forever.
    pub fn halt_loop() -> ! {
        loop {
            core::hint::spin_loop();
        }
    }
}

pub use imp::{
    cpuid, cpuid_subleaf, disable_interrupts, enable_interrupts, enable_interrupts_and_hlt,
    enable_machine_check, enable_no_execute, enable_write_combining, flush_tlb, halt_loop, hlt,
    invalidate_page, protect_supervisor, read_cr2, read_cr3, read_msr, read_tsc, smap_on,
    store_fence, user_access, write_cr3, write_msr, write_protect_on, Cpuid,
};
