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

## Rows still to come

| What | Waits for |
|---|---|
| a physical x86_64 machine booted from the image of a stick | a machine of the owner ([#28](https://github.com/NicolasBecasAzagra/Rabbit/issues/28)) |
| the network card of that machine | the same machine ([#60](https://github.com/NicolasBecasAzagra/Rabbit/issues/60)) |
| an accelerator | a machine with a device of the family ([#34](https://github.com/NicolasBecasAzagra/Rabbit/blob/main/docs/ACCELERATOR.md)) |
