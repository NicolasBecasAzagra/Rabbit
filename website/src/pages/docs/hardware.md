---
title: "The hardware matrix"
description: "Only what was tested is listed, by what, when and at which commit, with the log of the boot in the repository. A new row needs a log: `bench/matrix/check.py` runs in the CI and fails when a row has no"
source: "docs/HARDWARE.md"
order: 9
layout: ../../layouts/DocLayout.astro
---
Only what was tested is listed, by what, when and at which commit, with the log of the
boot in the repository. A new row needs a log: `bench/matrix/check.py` runs in the CI
and fails when a row has no log file, no `Rabbit: boot OK` line in it, a date that is
not a date, or a commit that is not in the repository (issue 38).

**No physical machine has booted Rabbit.** Every row below is a virtual machine. The
table says so in its second column and the README repeats it, so a virtual machine is
never read as hardware. A physical machine joins the table when it boots from the image
of [BOOT.md](/Rabbit/docs/boot#the-image-of-a-stick-and-the-model-store) and its log is committed.

<!-- matrix:start -->
| Machine | Kind | Processor | Accelerator | Works | Does not work | Date | Commit | Log |
|---|---|---|---|---|---|---|---|---|
| QEMU 11.1.2 `q35`, TCG, on an Apple M1 (the development Mac) | virtual | x86_64 emulated | none | boot to `Rabbit: boot OK`, the user program, one processor | the speed of a real processor is not measured here | 2026-12-20 | 2e1d424 | bench/results/matrix/qemu-tcg-apple-silicon-20261220.log |
| QEMU 8.2 `q35` with KVM (`-cpu host`) on a bare metal AMD Ryzen 5 PRO 3600 (rented server) | virtual | AMD Zen 2, 6 cores, one virtual processor of the guest | none | boot, the user program, the model and the agent (Qwen3-1.7B), the figures of the report | the guest is not the machine: no firmware of its own, no driver of that processor | 2026-12-13 | 110865b | bench/results/qwen3-kvm/20261213T190602Z/boot-1.serial.log |
<!-- matrix:end -->

The commit of the first row is the one the kernel of that boot was built from. The
dataset of the second row did not record the commit it ran, so its commit is the one that
added the log to the repository, which is the nearest thing the history can say.

## The first boot on a PC

No physical machine has booted Rabbit yet. This is what to do with the first one.

**What it needs.** An x86_64 processor, UEFI, 2 GB of memory or more (the image has been run
in QEMU with 2 GB, the shell with a model with 1 GB), a screen and a keyboard. A processor
with AVX2 (most since 2014) computes much faster. A USB stick of 1 GB or more.

Follow the steps in order. Steps 1 to 3 are on the computer you use now, the rest on the PC
that boots Rabbit (it can be the same one).

### 1. Download the image and check it

From the [v0.3.3 pre-release](https://github.com/NicolasBecasAzagra/Rabbit/releases/tag/v0.3.3)
take `rabbit-0.3.3-es.img.gz` and `SHA256SUMS` into one folder. Then:

```sh
sha256sum --ignore-missing -c SHA256SUMS            # Linux
shasum -a 256 --ignore-missing -c SHA256SUMS        # macOS
```

```powershell
Get-FileHash .\rabbit-0.3.3-es.img.gz                # Windows, PowerShell
```

The SHA-256 of the image is
`302e5064ed7c973e605ab9083480cfa113553fb07043bc15a06bfb324d2a2743`. If yours differs, do not
write it: download it again. The keyboard of this image starts in the Spanish layout.

Then unpack it: `gunzip -k rabbit-0.3.3-es.img.gz` on Linux and macOS, or 7-Zip on Windows.
The result is `rabbit-0.3.3-es.img`, 819 MiB.

To build your own image instead, `make image KBD=es` (what it needs is in the
[README](https://github.com/NicolasBecasAzagra/Rabbit/blob/main/README.md#build-and-run)); it says where the file is.

### 2. Find the stick

**Writing the image erases the whole disk you name.** List the disks without the stick, plug
it in, list them again: the new one is the stick. Check that its size and name are those of
the stick.

| system | list the disks | the stick is named like |
|---|---|---|
| Linux | `lsblk -o NAME,SIZE,MODEL,TRAN,MOUNTPOINT` | `/dev/sdX` (the disk, not a partition such as `sdX1`), with `usb` under `TRAN` |
| macOS | `diskutil list external physical` | `/dev/diskN` |
| Windows | `Get-Disk` in PowerShell, or Disk Management | a disk number, with the name of the stick |

### 3. Unmount and write

Replace `X` or `N` with what step 2 showed.

```sh
# Linux
sudo umount /dev/sdX?*            # "not mounted" is fine
sudo dd if=rabbit-0.3.3-es.img of=/dev/sdX bs=4M conv=fsync status=progress
sync
```

```sh
# macOS
diskutil unmountDisk /dev/diskN
sudo dd if=rabbit-0.3.3-es.img of=/dev/rdiskN bs=4m
sync
diskutil eject /dev/diskN
```

On Windows write the unpacked `.img` with [Rufus](https://rufus.ie) or
[balenaEtcher](https://etcher.balena.io), choosing the stick by its name and size, and eject
it. If the system then offers to format the stick, say no.

### 4. Turn Secure Boot off and boot the stick

The loader is not signed, so a PC with Secure Boot on will not start it.

**If the PC runs Windows with BitLocker** (or "device encryption"), do this first. Microsoft
documents that BitLocker can use the state of Secure Boot to
[check the integrity of the boot](https://learn.microsoft.com/en-us/windows/security/operating-system-security/data-protection/bitlocker/configure),
and that a change in what it checks
[asks for the recovery key](https://learn.microsoft.com/en-us/windows/security/operating-system-security/data-protection/bitlocker/recovery-overview)
at the next start of Windows. In a PowerShell run as administrator:

```powershell
manage-bde -protectors -get C:                     # write down the recovery password, off this PC
Suspend-BitLocker -MountPoint "C:" -RebootCount 0  # suspended until you resume it
```

Then, in the firmware settings (often F2 or Del at power on), turn Secure Boot off. Choose the
stick in the boot menu (often F12, F11, F9 or Esc at power on), in UEFI mode. Nothing is
installed: Rabbit runs from memory.

### 5. What you should see

1. For a while, the logo of the PC or a black screen: the firmware is reading about 800 MiB
   from the stick. How long this takes on a PC has not been measured.
2. The lines of the boot of the kernel.
3. The Rabbit logo in blue dots, beside the processor, the cores and the memory it found, then
   `Type help to see what there is` and the prompt `root@rabbit /`. This is
   [how it looks in QEMU](https://github.com/NicolasBecasAzagra/Rabbit/blob/main/website/public/screens/shell-boot.png).

Type `poweroff` to turn the PC off. Do not use `exit`: it ends the shell, and with it the run.

### What Rabbit does not write

The kernel has no code that writes to a disk. Its NVMe driver
([`nvme.rs`](https://github.com/NicolasBecasAzagra/Rabbit/blob/main/rabbit-kernel/src/nvme.rs)) has no write, flush or trim command and only
reads, and there is no driver for SATA disks or for USB storage (the firmware reads the
stick). The loader opens its files for reading. What you create in the shell is in memory and
is lost at power off. This comes from the code and from runs in QEMU, not from a PC: if the
PC holds something you cannot lose, back it up first.

**Once it is up.**

| Type | What it checks |
|---|---|
| `free`, `nproc` | the memory and processors it found |
| the signs of your keyboard | the layout (`keymap` lists them) |
| `top`, then `q` | the clock and the scheduler |
| `ask What is the capital of France?` | the model |
| `reboot`, then `poweroff` | ACPI |

**If something fails**, photograph the screen. A boot into the shell lists each step before it
runs it (`memory`, `pci`, `iommu`, `interrupts`, `clock`, `disk`, `network`, `usb`, `smp`,
`self tests`), so the last one on the screen is where it stopped.
A black screen means the loader or the firmware picture; no keys from a USB keyboard: the boot
has a `[usb]` line that says which controller has it or why none was found. The published
image reads a keyboard only when it is plugged straight into a port of the PC before turning it
on; in a build from the source, hubs (monitors, docks) and plugging in later work too, so far in
QEMU only, and if they fail, try a port of the PC. A stop before the prompt is in the kernel. Note the make and model of the PC and its network card (issue 60).

**Afterwards**, turn Secure Boot back on in the firmware, start Windows, and run
`Resume-BitLocker -MountPoint "C:"` if you suspended it.

### If it does not start

| what happens | what to try |
|---|---|
| the stick is not in the boot menu, or the firmware refuses it | Secure Boot is off, the boot mode is UEFI (not "legacy" or CSM), and the stick was written from the unpacked `.img` to the disk, not to a partition |
| black screen or the logo of the PC, for minutes | try another USB port, and report it |
| `rabbit-uefi: error: ...` | the loader cannot go on: photograph the line and report it |
| the screen shows only a short list and you need what happened | add `rabbit.log=full` before `--` in `cmdline.txt`; the serial line always has the whole log |
| on an AMD machine, the boot stops at `iommu`, or a device stops working | add `rabbit.iommu=off` before `--` in `cmdline.txt` on the stick, and report it (v0.3.0 and earlier ignore it) |
| the boot stops at `disk`, or the disk misbehaves | add `rabbit.nvme=off` before `--` in `cmdline.txt`, and report it |
| a short list, then nothing, or `boot FAILED` | photograph the whole screen and report it |

**Report every first boot, good or bad**, with the
[boot report form](https://github.com/NicolasBecasAzagra/Rabbit/issues/new?template=boot-report.yml).

## Rows still to come

| What | Waits for |
|---|---|
| a physical x86_64 machine booted from the image of a stick | a machine of the owner ([#28](https://github.com/NicolasBecasAzagra/Rabbit/issues/28)) |
| the network card of that machine | the same machine ([#60](https://github.com/NicolasBecasAzagra/Rabbit/issues/60)) |
| an accelerator | a machine with a device of the family ([#34](https://github.com/NicolasBecasAzagra/Rabbit/blob/main/docs/ACCELERATOR.md)) |
