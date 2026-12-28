# The first accelerator: a go or no-go

Issue [#34](https://github.com/NicolasBecasAzagra/Rabbit/issues/34). Written
2026-12-19. No code for a device is merged before this document is accepted.

## Decision

**No-go for a driver today. Go for a bounded study (M0 below), on one condition:
a machine with the candidate device exists.**

Reasons, in the order they weigh:

1. **There is no device to test on.** The only machine of the project is the
   rented server: an AMD Ryzen 5 PRO 3600, which has no integrated GPU, and a
   BMC display adapter (`lspci`: ASPEED 1a03:2000). The owner has no physical
   machine yet (step 3, issues #28 and #60). A driver that has never touched the
   device is not a driver. Every exit criterion below needs the real device.
2. **The route exists, and it is smaller than a graphics driver.** Another
   project drives the same family from user space without the Linux driver
   (see *The route*), so what the kernel has to give is device registers, memory
   the device can reach, and interrupts. It is not a display stack.
3. **The firmware licence sets one condition.** The device does not start without
   signed firmware blobs from AMD. The licence text that was read allows an image to
   carry them unmodified, in binary form, with its notices. It was read from a mirror
   (see *What is not verified*), so M0 compares it with the file of the day.

## The candidate

An integrated GPU of a recent AMD processor, of the RDNA3 or RDNA4 generation,
because it is the family the route below covers and because the instruction
set is public (RDNA3 and RDNA4 ISA PDFs and a machine readable form on GPUOpen).
The exact part is not chosen: it follows the machine the owner gets, and the
hardware matrix of [#38](https://github.com/NicolasBecasAzagra/Rabbit/issues/38).

## The route

What was read, and what it says.

**The AM driver of tinygrad** is "a userspace driver targeting AMD's
RDNA3/RDNA4" ([docs](https://docs.tinygrad.org/developer/am/)). With the Linux
`amdgpu` module unloaded it takes the device over. Its documented choices:

- one compute queue bound straight to the MEC, "bypassing MES"; one SDMA queue;
- one `VMID` and one 3-level page directory, up to 512 GB of virtual space;
- a boot that either does a full set up (after a reset) or keeps what a previous
  run of the driver left, flagged in `regSCRATCH_REG7`.

Its source ([`amdev.py`](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/runtime/support/am/amdev.py))
shows the order of the bring up, which is the work list of this project:

| step | what | needs from the kernel |
|---|---|---|
| 1 | disable ASPM on the endpoint, map BAR0 (VRAM), BAR2 (doorbells), BAR5 (registers) | PCI config access, uncached memory mapping (Rabbit has both for NVMe) |
| 2 | read the VRAM size and the IP discovery table at the top of VRAM | the BAR, nothing else |
| 3 | build the register maps from the versions found | none |
| 4 | load firmware: `psp_*_sos.bin`, `smu_*.bin`, `sdma_*.bin`, `gc_*_{pfp,me,mec,imu,rlc}.bin` | the blobs, from the initramfs or the disk |
| 5 | start the blocks in order: SOC, GMC (memory), IH (interrupts), PSP (loads and validates firmware), SMU (clocks, resets), GFX, SDMA | MMIO, delays |
| 6 | if the device was in an unknown state, a "mode1 reset" first | PCI reset |
| 7 | submit work: PM4 packets on the compute queue, rung by a doorbell | memory the device reads, a doorbell write |

Where the driver keeps the buffers the device reads from host memory, it uses
`mmap` with `MAP_LOCKED`, physical addresses from `/proc/self/pagemap`, and,
when an IOMMU translates, `vfio` (`VFIO_IOMMU_MAP_DMA`) and an event file for
interrupts
([`system.py`](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/runtime/support/system.py)).
All of that is a Linux facility Rabbit does not have, and the kernel would have
to provide its equivalent: **memory that is pinned, contiguous where the device
needs it, and mapped for the device (safe DMA)**. That is the largest piece the
kernel owes. Doing it without an IOMMU means the device can read any memory, so
it is a hole in the promise that the kernel keeps the agent to its rules; with
the IOMMU it is a domain per device, which Rabbit does not program yet.

**What the kernel documents about the blocks.** The `amdgpu` documentation
describes the PSP as the block that "validates and loads firmwares for other
blocks", the SMU as the power and reset microcontroller, the IH as the interrupt
ring buffers, the GMC as the per-process virtual address spaces, and says that
on GFX 11 and newer the MES replaces the KIQ
([driver core](https://docs.kernel.org/gpu/amdgpu/driver-core.html)). It does not
list the blobs a boot needs; the list above comes from the code of tinygrad.

**What AMD publishes.** The RDNA3 and RDNA4 ISA, which says how to write the
program the compute units run, and a document on the MES firmware that is "an
overview" and "not meant to serve as a programming guide"
([GPUOpen](https://gpuopen.com/amd-isa-documentation/)). The register names and
offsets, the PM4 packet formats and the firmware interfaces are in the headers
of the Linux driver, which is the working reference; they are not a vendor
manual.

## What is not verified

- **The licence of the firmware as `linux-firmware` ships it today.** The text of
  `LICENSE.amdgpu` was read from
  [a mirror of `linux-firmware`](https://github.com/thesofproject/linux-firmware/blob/master/LICENSE.amdgpu)
  whose copy is dated 2019. It permits, free of any fee, installing, copying and
  distributing the microcode **in binary form only**; it forbids reverse engineering,
  decompilation and disassembly; a redistribution has to carry the copyright notice,
  the permission notice and the disclaimers; and it names the export regulations of the
  United States. It grants no right to modify. The file of the upstream repository of
  today could not be fetched, so M0 compares the two. Consequence: an image may carry
  the blobs unmodified, with the licence text next to them.
- **The behaviour of any part on this route.** Everything above is the reading of
  documentation and of another project's source. Nothing was run, because there
  is nothing to run it on.
- **The state of the device when the firmware of the machine hands over.** A
  physical machine boots through UEFI, whose GOP driver may have initialised the
  device. The "unknown state, reset first" path of the route is the answer, and
  it is the part most likely to differ between machines.
- **Whether the speed is there.** An integrated GPU shares system memory with
  the CPU. The first figure that matters is the bandwidth it gets against the
  cores already in use: token generation is limited by reading the weights.
  Issue #35 measures it; this document does not promise it.

## Milestones and exit criteria

| | work | exit criterion | stop if |
|---|---|---|---|
| M0 | the machine: a part of the family on the table, a serial line, the firmware blobs, the licence text read | the licence allows what the image needs, and the device answers a register read from a program on the machine | the licence forbids carrying the blobs, or no part of the family can be had |
| M1 | the kernel reads the device: PCI config, BARs mapped uncached, VRAM size and the IP discovery table printed | the printed versions equal those the Linux driver reports on the same machine | the table cannot be read without a vendor secret |
| M2 | memory the device can reach: pinned, contiguous, mapped for the device, and a policy for who may ask | a DMA copy by the SDMA queue of a known pattern in both directions, byte for byte | the device can only be made safe with a facility the platform lacks (an IOMMU), and the owner does not accept the risk |
| M3 | firmware and start: PSP, SMU, GMC, IH, GFX and one compute queue | one PM4 packet that writes a value to memory is executed and the value is read back | the PSP refuses the blobs and no supported order of loading is found within the documentation |
| M4 | the first dispatch (issue #35): a matrix product on the compute units | equals the CPU path within a stated tolerance; the same operation is timed on both and the report says which is faster | the device is slower than the CPU on the same machine and no step explains why |
| M5 | the product used by the runtime for the weights it holds in device memory | the logits equal the CPU path within the tolerance; a speed against llama.cpp on the same machine is reported with its losses | M4 stopped |

**Where the project stops.** At each "stop if" column, the work ends and this
document is updated with the reason. The claim of speed does not depend on an
accelerator: step 1 stands on the CPU. A failed accelerator costs this step, not
the others.

## Groundwork that needs no device

M2 asks for memory that a device can reach and that only the right device can reach. The IOMMU is
the hardware for the second half, and QEMU emulates one (`-device amd-iommu`), so that half can be
built and tested before any GPU exists. Progress, in order:

| step | what | state |
|---|---|---|
| G1 | the kernel finds the IOMMU through the IVRS table and reads its registers (`make run-iommu`, in CI) | done 2026-12-22: `[iommu] AMD-Vi block=0x10 device=00:03.0 registers=0xfed80000`, translation off |
| G2 | device table (2 MiB, all 65536 entries pass-through), command buffer and event log; translation turned on; an invalidate-all and a completion wait that the unit answers; the NVMe read with its DMA going through the unit (`make run-nvme NVME_EXTRA="-device amd-iommu"`, in CI) | done 2026-12-22. Limit: QEMU treats mode 0 as pass-through whatever the read and write bits say, so this step shows the unit is on and the commands work, not that it blocks. G3 shows that |
| G3 | a domain per device (a page table of three levels, `iommu::attach`) and `iommu::map` for the memory a driver hands it; the NVMe driver maps every block it allocates; a probe reads a block into a page it was not given | done 2026-12-22 (`make run-nvme-iommu`, in CI): the disk reads through its pages with the same hash, and the probe is refused: `IOMMU fault OK device=00:03.0 page=0x38b000 faults=129 the data did not arrive`. Only the NVMe controller is limited; every other device keeps pass-through until its driver maps what it uses (the network card next), then the default turns to deny |
| G4 | the network card asks for a domain too (rings, receive buffers and transmit buffers are mapped when allocated and unmapped when freed), and the default turned to deny: after the NVMe driver, every entry still pass-through becomes a blocked one that shares an empty page table; the card attaches from that state | code done 2026-12-22 (`make run-listen-iommu`, in CI): a client of the host gets its line back. **Not shown: that the IOMMU limits the card.** QEMU does not translate the DMA of a legacy virtio device (measured 2026-12-23: no translation at all for `00:02.0` in the traces of the unit), and the driver of the kernel is the legacy one, which cannot ask for `iommu_platform`. So this test shows the mapping code does not break the network, not that it is enforced. The NVMe controller (G3) and `edu` (G5b-2) are the devices where enforcement was shown. On a real board the unity maps (`IVMD`) have to be honoured before this default is used |
| G4b | interrupts of a device (MSI-X) | done in G5b-3b and limited in G7 |
| G5a | a `Device` capability in `rabbit-policy` (wire format version 4): up to four PCI identifiers; a program may use a device only if the policy grants `Device` and lists its identifier (`check_device`: `NotGranted`, or `DeviceNotListed` for another device) | done 2026-12-22 (host tests: 41 in the crate) |
| G5b-1 | the calls a program uses to drive a device (private system call 501): open it (policy first: `Device` and a listed identifier, and a program without a policy gets nothing), size and read and write its registers; the kernel decodes the base address registers, places one that has no address, turns on decoding and bus mastering, and gives the device an IOMMU domain that maps nothing | done 2026-12-22 (`make run-device`, in CI) on the `edu` device of QEMU: a program reads its identification (`0x010000ed`), checks the liveness register and runs a factorial through the registers; refused without a policy and for another identifier |
| G5b-2 | memory a program can hand to a device: `dma_alloc` takes pinned contiguous memory (up to 1 MiB a buffer, eight a device) and maps it in the IOMMU for that device only; `dma_write` and `dma_read` copy to and from it; `faults` says how many accesses of the device the IOMMU refused; closing the device takes the memory away and returns it | done 2026-12-23 (`make run-device`, in CI): the DMA engine of `edu` copies a 4096 byte pattern into the memory of the device and out into a second buffer, and the bytes are equal; a copy from an address that was never mapped is refused (`DEVICE dma unmapped refused faults=16`). The address the device uses is the physical one for now |
| G5b-3a | the message interrupt of a device (one vector of `0x60..0x63` per open device; the kernel writes the address of its local APIC and the vector into the MSI capability, turns it on, counts what arrives and the program polls the count) | done 2026-12-23 (`make run-device`, in CI): `DEVICE interrupt OK vector=0x60 count=1 status=0x2a`. Not done: MSI-X (the capability a graphics card uses), a wait that blocks, interrupt remapping |
| G5b-3c | the regions of a device mapped wherever the firmware put them: the kernel reserves 16 top level entries (8 TiB) at boot, before any address space copies the table, and adds page directories when a window is mapped; a region of 16 GiB at most; the sizing of a 64-bit base address register no longer takes the all ones of its upper half for an absent device (a bug found on the way: such a region was never seen) | done 2026-12-23 (`make run-device-memory` and `make run-uefi-device-memory`, in CI): under OVMF the region of a virtio device is at `0xc000000000` (768 GiB), and the program reads both ends of it |
| G5b-3d | a wait that sleeps: the program asks to be woken when the device has sent more interrupts than it has seen, with a time limit of at most a minute; the thread leaves the run queue and the interrupt, the time limit, the exit of the program or closing the device bring it back | done 2026-12-23 (`make run-device`, in CI): the program sleeps through a DMA of `edu` that takes a tenth of a second and is woken by its interrupt; a wait with nothing coming ends with `ETIMEDOUT` |
| G5b-3e | the registers mapped into the program: a piece of a region (at most 16 MiB) in a window of the user half, uncached, each page entry marked as a device so it is never given back to the allocator, refused to `mlock`, and taken away when the device is closed | done 2026-12-23 (`make run-device`, in CI): the program reads the identification of `edu`, checks its liveness register and runs a factorial through its own pointer, with no call per access |
| G5b-3b | MSI-X, the interrupt capability a graphics card uses: the kernel writes entry zero of the table and masks the rest, and the pages of the table are never read, written or mapped for a program (a program that could write it could raise any vector); closing the device turns the interrupts off | done 2026-12-23 (`make run-device-msix`, in CI) with a driver written in the program for `virtio-rng`: the queue in DMA memory, mapped registers, a doorbell, the MSI-X interrupt and 64 random bytes written by DMA. The traces of the unit show its DMA translated (13 translations for `00:06.0`); the device needs `iommu_platform=on` for that |
| G6a | devices behind PCI bridges: the kernel walks every bridge (the firmware numbers the buses), the NVMe driver and the device calls work there, and the registers stay where the firmware put them, since a bridge forwards only its own window | done 2026-12-23 (`make run-device-bridge`, `make run-nvme-bridge`, in CI): `edu` on bus 1 with its registers, DMA and interrupt, its DMA translated by the unit (16 page faults for `01:00.0` in the traces); an NVMe disk on bus 3 behind a root port and a switch. A region the firmware did not place cannot be placed behind a bridge. QEMU leaves the bus out of the device in its event log, so the count of refused accesses does not reach a device behind a bridge there; on hardware the field holds it |
| G6b | the unity map ranges (`IVMD`) of the IVRS table: the memory the firmware says a device keeps using stays mapped at its own address, for the devices it names, in the blocked entries and in every domain | done 2026-12-23 (`make run-device-unity`, in CI): QEMU writes no such block, so a second IVRS table with one is handed over; the copy of `edu` from an address it was never given is refused without it (16 faults) and goes through with it (none). Not seen on a real board |
| G4c | the network card behind the unit for real: a driver of the modern virtio interface, which negotiates `VIRTIO_F_ACCESS_PLATFORM`; used when the card has no other interface or when the IOMMU is on | done 2026-12-23 (`make run-listen-iommu`, in CI): a client of the host gets its line back and the traces of the unit show its DMA translated (209 translations for `00:02.0`; with the legacy driver of G4 there were none). Not shown for the card: a refused access, since nothing in the driver asks for memory it was not given |
| G7 | interrupt remapping: a device with a domain can send no interrupt until it is given one, and then only that vector, to that processor. Without it a program that can start a DMA of its device could raise any vector by writing to the addresses of the interrupt controller | done 2026-12-23 (`make run-device`, in CI): the traces of the unit show the message of `edu` looked up in its table; with the one valid entry moved on purpose the interrupt does not arrive. **Not shown: that a DMA aimed at the interrupt addresses is stopped.** QEMU takes such a write for one of the input output APIC, whoever made it; on hardware the request carries the identifier of the device. Without an IOMMU the kernel cannot stop it at all |
| G8 | the limits of the device call, from a review of the code: a device a driver of the kernel owns and a bridge are refused even when the policy lists them; without an IOMMU a program gets the registers only (no bus mastering, no DMA, no interrupt); a copy, a register access and turning interrupts on hold the lock of the device table, so a close or a free on another thread cannot leave them on freed memory or a reused slot; closing clears bus mastering before the memory goes back; `execve` closes the devices | done 2026-12-23 (`make run-device`, in CI): the two refusals and the boot without an IOMMU are tested, and a sleeper woken by a close and by the exit of the program, and a new program after `execve` that has no handle. **The races themselves have no test**: they were found and fixed by reading |
| G9 | the alias entries of the IVRS table: a device of the kernel whose accesses carry another identifier shares its domain with it, and a program gets no such device, since it cannot be limited alone | done 2026-12-24 (`make run-device-alias`, in CI) with a table written for the test: the refusal is tested. **The shared domain of a driver of the kernel is not**: QEMU sends every access with the identifier of the device |

Two facts about QEMU found on the way, for whoever repeats this: QEMU 10 and later translate the DMA
of an emulated device only with `-device amd-iommu,dma-remap=on` and only after the guest sends
`INVALIDATE_DEVTAB_ENTRY` for that device (the Makefile adds the property when the QEMU has it); and
the I/O page fault entry QEMU writes has an empty address field, so the probe asks for a fault of the
device and for a page that stayed zero, not for the address.

What this does not show: that the firmware of a real board leaves the IOMMU in a state the kernel
can take over, or that a GPU works behind it. Those need the machine.

A note for whoever builds the kernel: the image has to fit in what the boot maps (4 MiB today), and
the program of the tests is embedded in it. When the tests of the device made it too large the symbol tables of that program
(167 KB, nothing reads them at run time) were stripped (`strip = "symbols"` in its `Cargo.toml`).

## Next

1. The owner gets a machine with a part of the family (also needed by #28 and
   #60). The machine is chosen with a device of this family in mind.
2. M0, starting with the licence text of the upstream repository, compared with the
   copy read here.
3. This document is accepted or changed by the owner before M1.

## Sources

| source | what was taken from it | read in full |
|---|---|---|
| [tinygrad, AM driver](https://docs.tinygrad.org/developer/am/) | the scope, the queues, the boot states | yes |
| [`amdev.py`](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/runtime/support/am/amdev.py) | the bring up order and the firmware files | yes (summary by a helper, 25 KB) |
| [`system.py`](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/runtime/support/system.py) | host DMA memory, BARs, vfio | yes (summary by a helper, 32 KB) |
| [Linux `amdgpu` driver core](https://docs.kernel.org/gpu/amdgpu/driver-core.html) | what each block does | first 40 KB read, the rest summarised |
| [GPUOpen ISA documentation](https://gpuopen.com/amd-isa-documentation/) | which documents are public | the page, not the PDFs |
| Debian `firmware-nonfree` copyright file | the class of the licence of the blobs | search result only |
| `LICENSE.amdgpu`, from a mirror (2019 copy) | the actual terms | yes |
