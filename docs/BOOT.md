# Boot protocol

Rabbit boots through the Xen PVH handover. This document records what the
bootloader guarantees, what the kernel must do, and how to debug it.

## Why PVH

QEMU's `-kernel` loader accepts three kinds of x86 images:

- Linux `bzImage` (the Linux boot protocol),
- 64-bit ELF with a PVH note,
- 32-bit Multiboot images.

Multiboot2 is **not** supported for 64-bit images. `hw/i386/multiboot.c` in
QEMU rejects them, and QEMU 11.1.2 reports:

```text
qemu-system-x86_64: Error loading uncompressed kernel without PVH ELF Note
```

when a 64-bit ELF without a PVH note is passed to `-kernel`. This was
reproduced locally on QEMU 11.1.2 with a minimal ELF64.

PVH was chosen over a Multiboot2 plus external bootloader setup because:

- QEMU implements the PVH handover natively, so no ISO has to be built and no
  bootloader binary has to be vendored;
- the same handover path boots mainline Linux (`vmlinux` carries a PVH note
  when `CONFIG_PVH` is enabled), so both kernels can be booted with the same
  QEMU command line, the same `-initrd` and the same `-append`. That is what
  makes the benchmark comparison fair.

## The ELF note

The kernel ELF must carry a note of type `XEN_ELFNOTE_PHYS32_ENTRY` (`0x12`),
name `Xen`, whose descriptor is the physical address of the 32-bit entry
point:

```text
namesz = 4, descsz = 8, type = 0x12, name = "Xen\0", desc = <u32 entry address> + 4 zero bytes
```

The descriptor is 8 bytes because QEMU reads a 64-bit word there when it boots
an ELF64 image. The UEFI loader accepts a descriptor of 4 or 8 bytes.

The note is emitted by `rabbit-kernel/src/trampoline.s` in the `.note.Xen`
input section, so the descriptor always matches the real entry address. The
linker script only places that section in the `PT_NOTE` segment, at a 4-byte
alignment. Verify it with:

```sh
llvm-readelf -n target/x86_64-rabbit/release/rabbit-kernel
```

## CPU state at the 32-bit entry

The loader jumps to the 32-bit entry with:

- `cr0`: PE set, every other writable bit cleared.
- `cr4`: all bits cleared, so paging is off.
- `cs`: 32-bit read/execute segment, base 0, limit `0xFFFFFFFF`.
- `ds`, `es`, `ss`: 32-bit read/write segments, base 0, limit `0xFFFFFFFF`.
- `tr`: 32-bit TSS, base 0, limit `0x67`.
- `eflags`: IF cleared, VM cleared, TF cleared.
- `ebx`: physical address of the `hvm_start_info` structure.

No stack is provided. The kernel sets up its own stack, GDT and IDT.

## `hvm_start_info`

```text
offset  size  field
0       4     magic           0x336ec578
4       4     version         1
8       4     flags
12      4     nr_modules
16      8     modlist_paddr
24      8     cmdline_paddr
32      8     rsdp_paddr
40      8     memmap_paddr
48      4     memmap_entries
52      4     reserved
```

A zero address field means the item is absent. Memory map entries are
`{ u64 addr; u64 size; u32 type; u32 reserved; }` with types `1=RAM`,
`2=RESERVED`, `3=ACPI`, `4=NVS`, `5=UNUSABLE`, `6=DISABLED`, `7=PMEM`.

QEMU fills `cmdline_paddr` from `-append` and passes `-initrd` as a module, so
the kernel receives the kernel command line and the initramfs through the same
structures mainline Linux uses.

## Trampoline flow

The 32-bit entry does, in order:

1. Point `ESP` at the stack reserved in `.bss`.
2. Save `EBX` (the `start_info` physical address) into a known `.bss` slot.
3. Build a 4-level page table in `.bss` identity-mapping the first 1 GiB with
   2 MiB pages.
4. Enable `CR4.PAE`, set `EFER.LME` (MSR `0xC0000080`, bit 8), load `CR3`.
5. Set `CR0.PG | CR0.PE` and far jump to the 64-bit block with a temporary
   GDT.
6. In the 64-bit block, load the data selectors and call the Rust entry with
   the `start_info` pointer.

M0 links the kernel identity-mapped at physical `0x100000`, so virtual and
physical addresses coincide and the note descriptor is directly the link
address. Relocation to the higher half happens in M2.

## Higher half

The kernel is linked at the higher half and loaded at a low physical address:

```text
virtual:  0xffffffff80000000   (kernel image)
physical: 0x00000000100000      (load address)
direct map: 0xffff888000000000 (physical memory, 2 MiB pages)
```

The PVH note keeps carrying the **physical** address of the 32-bit entry
(`0x100000`), not its virtual address, because that is what the loader jumps
to.

The boot has three stages:

1. **32-bit entry.** The processor is in protected mode with paging off, so
   the entry point first clears the kernel `.bss` (the ELF format does not
   require the loader to do it), then builds a temporary identity map of the
   first GiB and enables long mode.
2. **Switch routine.** Still running at its physical address, it builds the
   final page tables: the kernel image at the higher half (two tables of 4 KiB
   pages, 4 MiB, because the image starts at 1 MiB and is therefore not 2 MiB
   aligned) and a direct map of physical memory.
   It loads the new PML4, moves the stack pointer to the higher-half copy of
   the boot stack and jumps to the higher half.
3. **Higher half entry.** The identity map is dropped from `PML4[0]`, so from
   that point on physical memory is reachable only through the direct map.

Page table indices: the kernel image uses PML4 entry 511, PDPT entry 510 and
PD entry 0; the direct map uses PML4 entry 273 and PDPT entry 0.

The direct map reserves 32 page directories, one per gigabyte of physical
memory, so it describes 32 GiB. The switch routine sizes the mapping from the
memory the boot information reports instead of clamping it: a guest with more
memory than that is refused at boot with a clear message, before any frame is
handed out.

The linker script asserts that the image still fits in the 4 MiB that is
mapped with 4 KiB pages, and that the entry point is the first byte of the
image.

## User mode

The kernel loads a user program and enters ring 3 with it:

- The program is a position independent executable. The loader maps its
  segments at the load base `0x400000`, adds the base to every `p_vaddr` and
  enters at the base plus `e_entry`, which is why the boot log prints the base
  and the real entry point on separate lines.
- The initial user stack holds the System V argument block: `argc`, `argv`,
  the environment, and the auxiliary vector with `AT_PHDR`, `AT_ENTRY`,
  `AT_BASE`, `AT_PAGESZ`, the identifiers and `AT_RANDOM`.
- The transition is an `iretq` with the ring 3 selectors and the user stack
  pointer, with the user `RFLAGS` setting the interrupt flag.
- A system call arrives through `SYSCALL`: the stub swaps to the kernel `GS`
  base, saves the user stack pointer, switches to the kernel stack from the
  TSS `rsp0`, saves every register and calls the dispatcher. The return path
  restores everything and returns with `sysretq`.
- The `SFMASK` masks the interrupt flag on entry, so a system call is never
  interrupted by the timer while it runs.

## Runtime sequence

The boot path is deterministic and asserted by CI:

```text
Rabbit: x86_64 kernel, M4b (SMP)
[mm] kernel virtual: 0xffffffff80000000
[mm] direct map: 0xffff888000000000
MM DIRECTMAP OK
[boot] hvm_start_info at physical 0x0000000000001580: version=1 flags=0x0 modules=0
[mem] 9 memory map entries
[mem] RAM 0x000000000000 - 0x0000000009fc00 (639 KiB)
[mem] RAM 0x00000000100000 - 0x00001ffdf000 (523132 KiB)
[mem] total usable RAM: 536341504 bytes (511 MiB)
MEM managed frames: 131039
Hello from Rabbit userland
USER OK exit=0
MEM free frames: 130679
MEM OK
HEAP OK 10000
[cpu] vendor: AuthenticAMD
[arch] GDT and TSS loaded
[arch] IDT loaded
[irq] PIC remapped, IRQ0 unmasked
[irq] PIT programmed at 100 Hz
T1 0
T2 0
T3 0
... the three threads take turns, one line per time slice ...
SCHED OK
EXCEPTION 0 DIV0 RIP=0x...
Rabbit: exception survived
TICKS 100
Rabbit: boot OK
```

The `DIV0` line comes from a deliberate fault injection that proves the
exception path saves the full register context, reports the faulting RIP and
returns to the interrupted code. QEMU then exits with status 33 through the
`isa-debug-exit` device.

## UEFI path

`rabbit-uefi` is a PE32+ application (`BOOTX64.EFI`) that embeds the kernel ELF
and boots it on firmware that has no PVH loader. It reaches the same 32-bit
entry as the QEMU handover:

- It validates the embedded ELF (header, `PT_LOAD` segments, the `Xen` note),
  reserves `0x100000` up to the end of the image, copies the segments to their
  physical addresses and zeroes the rest. When the firmware holds part of that
  range, the image is laid out in other pages below 4 GiB and the thunk moves it
  down.
- It finds the ACPI RSDP in the firmware configuration table and builds the
  same `hvm_start_info` below 1 MiB, with a memory map converted from the UEFI
  one (version 1). It reads `\initramfs.cpio` and `\cmdline.txt` from the
  volume it was started from, when they exist, and hands them over as the module
  and the command line, the way QEMU does with `-initrd` and `-append`; a missing
  file is not an error. It checks the result with the parser the kernel uses.
- From the final memory map it takes a page of RAM below 640 KiB for the
  other processors, `0x8000` if it is free, and names it in the command line
  (`rabbit.ap=`). Without such a page the kernel runs on one processor.
- It leaves boot services and jumps to a small thunk, copied to a page below
  1 MiB (`EfiLoaderCode`, so a no-execute policy cannot fault the jump). The
  thunk disables interrupts, clears `EFLAGS`, leaves long mode and paging, and
  recreates the entry state above: `cr0` = PE, `cr4` = 0, flat 32-bit `cs`,
  `ds`, `es`, `ss`, a 32-bit TSS with base 0 and limit `0x67`, `ebx` = the
  `start_info` address. It also loads a null IDT, so a 64-bit gate left by the
  firmware cannot be taken with paging off. The kernel loads its own GDT, TSS
  and IDT before it enables interrupts, and a fault before that is a reset.

Limits of this first stage:

- `0x100000` up to the end of the image must be free once boot services have
  ended; otherwise the loader reports the error on COM1 and the screen and halts.
  `make run-uefi-occupied` boots with part of that range and the page at `0x8000`
  held.
- The loader itself prints on COM1 (`0x3F8`) only; the kernel also writes on the screen
  of the firmware ([The screen](#the-screen)).
- The initramfs and the command line come from files on the boot volume; there
  is no other source (no network boot, no embedded archive).
- It has only been tested with QEMU and OVMF: `make run-uefi-user` boots the user
  program with an initramfs and the arguments `-- one two`, and
  `make run-uefi-nvme` adds an NVMe disk; both run in the CI. No physical machine
  has booted it.

The kernel maps the first 32 GiB of physical memory and leaves what is past them alone, so a
machine with more boots and uses those. The loader puts the initramfs below 4 GiB when it
fits there, and else anywhere below 32 GiB; when it fits in neither it says how large it
is and how much memory is free. `make run-uefi-occupied` boots with it above 4 GiB.

## The screen

A small computer often has no serial port. The loader asks the firmware for its
picture (the graphics output protocol) and puts a word before the command line of the
file, `rabbit.screen=BASE,WIDTH,HEIGHT,STRIDE`; a user program never sees it, because
it comes before `--`. From the point where it has the memory manager, the kernel writes
its console and the console of the programs on that framebuffer as well as on the
serial line. The font is drawn for the project (5 by 7 dots, doubled). After the last
line the text moves up a quarter of the screen; what each cell shows is kept in
memory, so video memory is never read.

`make run-uefi-screen` boots through OVMF, takes a picture of the emulated screen and
reads the last lines of the boot back from its pixels (`bench/screen/gate.py`).

Not covered: what is printed before the memory manager is on the serial line only; a
boot through PVH has no screen; and nothing of this has run on a physical machine. One
risk is not tested at all: the IOMMU blocks the devices that have no driver, the
display included, and on an integrated GPU that might stop the picture.

## The disk

The kernel enumerates the PCI bus before the interrupt controller is programmed
and brings up the first NVMe controller it finds (`rabbit-kernel/src/nvme.rs`):
the admin queue, one I/O queue pair, polled, the first namespace, read only. It
does not take the address the firmware gave the registers: it writes its own
window (`0xfe000000`, below the input output APIC) into the base address
register and maps it uncached, so the same path serves PVH (no firmware, the
register is zero) and UEFI (OVMF puts it above 4 GiB, out of the direct map).

The disk holds a `cpio` archive in the `newc` format, the one of the initramfs,
and `user/disk.rs` mounts it at `/disk`. A path under `/disk` is looked up by
walking the headers with small reads, and an open file reads from the drive at
the offset of its data; nothing is copied into RAM. Writing is refused with
`EROFS`, and a disk file cannot be mapped (`mmap` answers `ENODEV`). What the
driver does not implement is listed at the top of `nvme.rs`.

A disk with a GUID partition table ([`rabbit-gpt`](../rabbit-gpt/src/lib.rs): the header and
the array of entries, each checked against its CRC32) is mounted from the partition
named `rabbit-models`; a table that fails a checksum, or has no such partition, leaves the
mount empty, and a disk with no table is one archive from byte 0. `bench/mkgpt.py` writes
such a disk with the standard library of Python alone (the image of a stick is one too).

`bench/mkdisk.sh DIRECTORY` builds the image. `make run-nvme` boots QEMU with a
random 3 MB file on a disk and compares the hash the guest prints with the one of
`bench/fnv.py`; `make infer-disk` runs the inference runtime with its model on
the disk. The measurements are in [bench/results/nvme](../bench/results/nvme/README.md).

## The image of a stick and the model store

Two things are kept apart so that one can change without the other (issue 37):

| | what it is | made by |
|---|---|---|
| the image | a disk with a GUID partition table and one EFI system partition (FAT) holding `EFI/BOOT/BOOTX64.EFI`, `initramfs.cpio` and `cmdline.txt`; a stick that firmware boots | `bench/mkimage.py`, with `mtools` |
| the store | a disk with a partition table whose partition `rabbit-models` holds a `cpio` archive: `models/NAME/` for each model, with its files and a `SHA256` in the format of `sha256sum` | `bench/mkstore.py` |

`rabbit-agent --models --root=/disk` lists the store and checks it, under a policy that
reads `/disk` and nothing else: `MODEL name=… files=… bytes=… sha256=ok`, or `MISMATCH`
(with both digests), `MISSING` (a listed file that is not there, or a file that is not
listed) or `none` (no `SHA256`). `getdents64` lists a directory of the disk like one of
the initramfs.

`make run-store` makes a store of three models (one good, one with a wrong digest, one
with no sums) and checks the three lines. `make run-image` boots the image from a USB disk
under OVMF with the store on an NVMe disk, then writes a second image with another command
line, boots it, and checks that the store is the same file byte for byte and the model
still verifies: the update does not erase the models.

What is not done: the kernel has no driver for USB storage (its USB driver is for a
keyboard), so the stick is read by the firmware and a store of models must be on a disk
the kernel does read (NVMe), while the image of `make image` carries its models in the
initramfs; a store is built by a tool
on another computer, and nothing on Rabbit copies a model onto the disk; and no physical
stick has been booted.

## Debugging

```sh
qemu-system-x86_64 -M q35 -m 512M -kernel target/x86_64-rabbit/release/rabbit-kernel \
    -display none -monitor none -no-reboot -serial stdio -s -S
```

The CPU stays stopped until a debugger attaches on port 1234.

```sh
# macOS
lldb target/x86_64-rabbit/release/rabbit-kernel
# (lldb) gdb-remote 1234
# (lldb) breakpoint set -n _start

# Linux
gdb target/x86_64-rabbit/release/rabbit-kernel -ex 'target remote :1234'
```

`isa-debug-exit` gives the boot test a deterministic exit code: the device
`-device isa-debug-exit,iobase=0xf4,iosize=0x04` terminates QEMU with status
`(value << 1) | 1`, so writing `0x10` yields status 33.

## A physical machine

It boots through the [UEFI path](#uefi-path), from a stick made as above; the steps are
in [the first boot on a PC](HARDWARE.md#the-first-boot-on-a-pc). No physical machine has
booted Rabbit yet.

The Linux `bzImage` boot protocol is not implemented. The UEFI path does not need it, and
under QEMU the PVH handover covers both Rabbit and mainline Linux with identical flags. A
machine or boot manager without UEFI cannot start Rabbit.
