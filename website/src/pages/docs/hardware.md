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

**Before.** Build the image and write it (this erases the stick, check the device twice):

```sh
make image KBD=es
sudo dd if=<the image> of=/dev/<the stick> bs=4M
```

In the firmware of the PC turn Secure Boot off and choose the stick in the boot menu (often
F12, F11, F9 or Esc at power on). Nothing is installed: Rabbit runs from memory.

**Once it is up.**

| Type | What it checks |
|---|---|
| `free`, `nproc` | the memory and processors it found |
| the signs of your keyboard | the layout (`keymap` lists them) |
| `top`, then `q` | the clock and the scheduler |
| `ask What is the capital of France?` | the model |
| `reboot`, then `poweroff` | ACPI |

**If something fails**, photograph the screen: the last lines of the boot say how far it got.
A black screen means the loader or the firmware picture; no keys means the keyboard is behind
a USB hub or a controller Rabbit does not drive (try another port); a stop before the prompt
is in the kernel. Note the make and model of the PC and its network card (issue 60).

## Rows still to come

| What | Waits for |
|---|---|
| a physical x86_64 machine booted from the image of a stick | a machine of the owner ([#28](https://github.com/NicolasBecasAzagra/Rabbit/issues/28)) |
| the network card of that machine | the same machine ([#60](https://github.com/NicolasBecasAzagra/Rabbit/issues/60)) |
| an accelerator | a machine with a device of the family ([#34](https://github.com/NicolasBecasAzagra/Rabbit/blob/main/docs/ACCELERATOR.md)) |
