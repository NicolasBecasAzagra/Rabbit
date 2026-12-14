# Rabbit

[![Watch Rabbit in 40 seconds](website/public/video/rabbit-poster.jpg)](https://nicolasbecasazagra.github.io/Rabbit/video/rabbit.mp4)

[![CI](https://github.com/NicolasBecasAzagra/Rabbit/actions/workflows/ci.yml/badge.svg)](https://github.com/NicolasBecasAzagra/Rabbit/actions/workflows/ci.yml)

**An operating system for local AI agents, written in Rust from the kernel up.**

Rabbit is a from-scratch x86_64 kernel that runs Linux programs. On it run an
inference runtime that serves a language model using only the Rust standard
library, and an agent that asks the model what to do and runs the tools.

[Website](https://nicolasbecasazagra.github.io/Rabbit/) ·
[Report with every figure](REPORT.md) ·
[Roadmap](docs/ROADMAP.md)

## In one minute

**The problem.** An agent runs tools on your machine because a model told it to.
It should be able to do what its tools declare and nothing else.

**The idea.** A small kernel built for that job: what the tools declare becomes a
rule the kernel enforces, and the model is served next to it.

**Where it goes.** A system you can boot on your own hardware to run local
agents, as fast as the alternative or faster. That is the goal, not a result.

| | today |
|---|---|
| runs Linux binaries | yes, in virtual machines (QEMU and KVM) |
| runs an agent that finishes a task | yes, on one task and one host |
| limits what the tools may do | yes: which files are read and which addresses are reached |
| as fast as llama.cpp on Linux | **no** |
| physical machine, accelerator | no |

## Models it has run

| model | format | where | what happened |
|---|---|---|---|
| Qwen3-1.7B | 8-bit (Q8) | Rabbit, KVM on a physical server | finishes its agent task, 3 runs of 3 |
| SmolLM2-135M | bfloat16, Q8, Q4 | Rabbit, KVM on a physical server | bfloat16 and Q8 give the reference tokens; Q4 does not |
| SmolLM2-135M-Instruct | bfloat16 | Rabbit, KVM and emulator | writes text, never finishes an agent task |
| SmolLM2-135M | GGUF Q8_0 | Rabbit, KVM on a physical server | compared with llama.cpp, same tokens, slower |

## Measured

Figures from a KVM virtual machine on one physical server (AMD Ryzen 5 PRO
3600). Rabbit has never booted directly on hardware.

**The kernel, against Linux 7.3.0 with mitigations off** ([data](bench/results/kvm/README.md)):

| | Rabbit | Linux |
|---|---|---|
| system call | **42 ns** | 49 ns |
| futex round trip | **1.31 us** | 2.25 us |
| map and touch memory, per MiB | **61 us** | 138 us |
| fault in memory, 4 KiB pages, per MiB | 237 us | **174 us** |

**The model, against llama.cpp on Linux**, same GGUF file, SmolLM2-135M
([data](bench/results/compare-kvm/README.md)):

| median of five | Rabbit, 1 thread | llama.cpp, 1 thread | llama.cpp, 2 threads |
|---|---|---|---|
| tokens written per second | 52.65 | **96.01** | **146.95** |
| prompt tokens read per second | 58.70 | **288.14** | **525.06** |
| program start to first token | 1100 ms | **256 ms** | **164 ms** |

These are two different programs, so this table does not say how much of the gap
belongs to the kernel. Separating them is the next experiment.

The first figures of the project were taken under QEMU TCG, an emulator, and are
kept, labelled, in [REPORT.md](REPORT.md).

## The tool policy

The agent declares its tools, and that declaration does two things. It
constrains what the model may write, through the grammar, and it generates a
manifest that the kernel enforces: which files the process may read and which
addresses it may reach. The same binary applies the same manifest on Linux with
Landlock and seccomp, so the two sides are compared with two adversaries: one
that makes only the calls the grammar accepts, and a compromised binary that
issues raw system calls under the tools.

On a Linux 7.0 kernel with Landlock ABI 8 and a seccomp filter, the agent could
still:

- send TCP and UDP to **another IP address** on the allowed port, with
  `connect`, `sendto`, `sendmsg` and `sendmmsg`, and the data reached the server
  of the test;
- send UDP to **another port**, because the UDP port rules of Landlock need
  ABI 10;
- tell a file outside its read root from a path that does not exist, with `stat`.

Rabbit refuses the `connect`, the `sendto` and the `newfstatat` of those cases
with the policy of its kernel, and no path of the 1554 of the enumerated family
outside the read root is allowed on either side. Read it with its limits:

- **22 of the 43 raw calls of the compromised binary are system calls that
  Rabbit does not implement.** They count as missing, not as protection: only
  11 are refusals by the policy.
- The UDP port rows depend on the kernel version. The rows about the destination
  address do not, because Landlock names ports and no addresses.
- It is not the first work on policies for the tools of agents, and it runs on
  an emulator against a runner, with one policy per boot and no defence against
  prompt injection.

The method, the table and the list of what it does not show are in
[the section of the report](REPORT.md#the-tool-policy-enforced-by-the-kernel),
the raw lines and the script that derives the table are in
[`bench/results/policy/`](bench/results/policy/), and the gaps that are left are
the milestone v0.8.

## Status

Every milestone listed below is implemented, verified on the host and asserted
in the continuous integration. What is not listed is in [the open milestones](https://github.com/NicolasBecasAzagra/Rabbit/milestones),
and the agent closes one task with Qwen3-1.7B, calling a tool and then `done`
([issue 14](https://github.com/NicolasBecasAzagra/Rabbit/issues/14)): under KVM on one host, 3% slower
than on Linux as measured ([the report](REPORT.md#results-the-agent-finishes-a-task-under-kvm)) and about 1% once
[an error of the clock of Rabbit](REPORT.md#a-correction-the-clock-of-rabbit-read-slow) is taken out.

<details>
<summary>The milestones that are done</summary>

| Milestone | What it delivers | State |
|---|---|---|
| M0 | Boot through the Xen PVH handover, serial output, physical memory map | done |
| M1 | GDT, TSS with an IST stack, IDT, recoverable exceptions, 8259 PIC, PIT | done |
| M2 | Buddy allocator, size class heap, higher half kernel, direct map | done |
| M2b | The kernel reaches physical memory only through the direct map | done |
| M2c | Frame metadata carved out of the memory it describes, 32 GiB of guests | done |
| M3 | Kernel threads, preemptive round robin scheduler, interrupt safe locks | done |
| M4 | Ring 3, `SYSCALL`/`SYSRET`, ELF64 loader, 59 Linux system calls | done |
| M4b | A real userland: a standard library program running unmodified | done |
| M4c | Demand paging for anonymous mappings | done |
| M8 | Benchmark rig, seventeen measurements, the comparison published with its raw data | done |
| M9 | SMP: ACPI MADT, INIT-SIPI-SIPI, LAPIC and IOAPIC, IPIs, four processors | done |
| M10 | The network: the bus PCI, a virtio device, IPv4 and UDP, the sockets of the ABI | done |
| M11 | Quantization: a quantized checkpoint decoded by the same runtime, token for token | done |
| M12 | TCP in the kernel, the sockets of a stream, so the agent can speak HTTP | done |
| E1 | The initramfs as a read only file system | done |
| E2 | A file backed mapping and large pages | done |
| E2b | Large pages for file mappings and `mlock` residency of the weights | done |
| E3a | A scheduler with priorities and wakeup preemption | done |
| E3b | The tail of the scheduler measured, and the policy that shortens it | done |
| E4 | The inference runtime: a real model, token for token against the reference | done |
| E5 | The measurement of the runtime on both kernels, same machine, same binary | done |
| E6 | The agent: model, tool call, tool result and model, with a grammar that forces the call | done |
| M14 | The tool policy: the kernel enforces the manifest of the tools, measured against Landlock and seccomp | done |
| M15 | The rig under KVM on a bare metal host, and what it found: the vector state of a thread, a copy in `mlock`, the cost of a fault | done |

</details>

## What comes next

In the order it has to happen, one row per milestone of the tracker. The
reasoning and the exit criteria of each one are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and the issues carry the same
criteria.

| Milestone | Issues | Why it is next |
|---|---|---|
| **v0.8 Policy hardening** | [#21](https://github.com/NicolasBecasAzagra/Rabbit/issues/21), [#22](https://github.com/NicolasBecasAzagra/Rabbit/issues/22), [#23](https://github.com/NicolasBecasAzagra/Rabbit/issues/23), [#24](https://github.com/NicolasBecasAzagra/Rabbit/issues/24), [#25](https://github.com/NicolasBecasAzagra/Rabbit/issues/25) | The gaps the policy report names: `bind`, the copies of user memory, the descriptors open before the install, the log of denials, and the same tables on a kernel with Landlock ABI 10. |
| **v0.5 An agent that finishes** | [#15](https://github.com/NicolasBecasAzagra/Rabbit/issues/15) | The agent finishes one task. The tools that need a writable file system, `write_file` and `list_dir`, are left. |
| **v0.6 Reach the world** | [#18](https://github.com/NicolasBecasAzagra/Rabbit/issues/18), [#19](https://github.com/NicolasBecasAzagra/Rabbit/issues/19) | The model context protocol, so the agent works with the clients people already have, and TLS, because almost every API people call is HTTPS. |
| **v0.9 Real hardware** | [#26](https://github.com/NicolasBecasAzagra/Rabbit/issues/26), [#27](https://github.com/NicolasBecasAzagra/Rabbit/issues/27), [#28](https://github.com/NicolasBecasAzagra/Rabbit/issues/28) | No physical machine has booted Rabbit. A UEFI entry (it boots under emulated firmware), a disk driver and a first boot on a named machine are what turn the experiment into an operating system. |
| **v0.10 Fast on the CPU** | [#39](https://github.com/NicolasBecasAzagra/Rabbit/issues/39) | Done: the SSE2 and AVX2 kernels of Q8 and Q4, the GGUF format and a model of 1.7 billion parameters under KVM ([the dataset](bench/results/qwen3-kvm/README.md)). AVX-512 waits for a machine that can run it. |
| **v0.11 The fair comparison** | [#32](https://github.com/NicolasBecasAzagra/Rabbit/issues/32), [#33](https://github.com/NicolasBecasAzagra/Rabbit/issues/33) | **Measured once: llama.cpp is faster in every timed row** ([the report](REPORT.md#results-the-same-weights-against-llamacpp-under-kvm)). Next, the experiments that separate the kernel from the runtime, with a written rule that stops the claim of speed. |
| **v0.12 One accelerator** | [#34](https://github.com/NicolasBecasAzagra/Rabbit/issues/34), [#35](https://github.com/NicolasBecasAzagra/Rabbit/issues/35) | Most of the speed of local inference is in the accelerator. One is chosen with a written go or no-go before any driver code. |
| **v1.0 The standard** | [#36](https://github.com/NicolasBecasAzagra/Rabbit/issues/36), [#37](https://github.com/NicolasBecasAzagra/Rabbit/issues/37), [#38](https://github.com/NicolasBecasAzagra/Rabbit/issues/38) | A bootable image, the API the clients already speak and a hardware matrix that lists only tested machines. |
| **Deferred** | [#16](https://github.com/NicolasBecasAzagra/Rabbit/issues/16) | Processes, signals, dynamic linking and a shell test suite: named so they are not lost. |

The aim behind the order is to be the fastest system for local AI. That is a
goal, not a result: the only run on hardware acceleration is one host, and on it
Rabbit is ahead on some operations, level on the model and behind on the cost of
a fault in memory. [docs/ROADMAP.md](docs/ROADMAP.md) states the
ladder, the proof that closes each rung and the rule that stops the project if
an operating system turns out not to be where the speed is.

A scheduler with a better tail, for batching inference requests, is the work
after these.

## Build and run

Requirements:

- Rust nightly (pinned in `rust-toolchain.toml`), with the `rust-src` and
  `llvm-tools` components.
- QEMU 8.2 or newer (`qemu-system-x86_64`).
- `xorriso` and `mtools` only if you build disk images.

```sh
rustup toolchain install nightly-2026-10-24 \
    --component rust-src --component llvm-tools --component rustfmt --component clippy
make build          # the kernel
make run            # boot it in QEMU, serial on stdout
make test           # host unit tests of every crate
make fmt-check      # the format of every crate
make clippy         # the clippy of every crate, for its target
make clippy-host    # the clippy of every crate, for the host
```

Boot directly with QEMU:

```sh
qemu-system-x86_64 -M q35 -m 512M \
    -kernel "$(make -s print-kernel-path)" \
    -display none -monitor none -no-reboot -serial stdio \
    -device isa-debug-exit,iobase=0xf4,iosize=0x04
```

Debugging: add `-s -S` to QEMU (gdbstub on port 1234, CPU halted), then attach
`lldb "$(make -s print-kernel-path)"` with `gdb-remote 1234`
(macOS) or `gdb` with `target remote :1234` (Linux).

### The comparison against mainline

```sh
bench/prepare-mainline.sh ~/rabbit/artifacts   # the reference image, on a Linux host
bench/fetch-model.sh ~/rabbit/artifacts/model-instruct   # the checkpoint, verified
python3 bench/run.py \
    --rabbit "$(make -s print-kernel-path)" \
    --mainline ~/rabbit/artifacts/vmlinux \
    --mainline-variant "nomitig=mitigations=off" \
    --out bench/results
```

### The agent

```sh
make agent agent-initramfs
EXTRA_DIR=~/rabbit/artifacts/model-instruct \
    bench/mkinitramfs.sh ~/rabbit/artifacts/agent.cpio rabbit-agent/rabbit-agent.elf
python3 bench/run.py --rabbit "$(make -s print-kernel-path)" \
    --mainline ~/rabbit/artifacts/vmlinux \
    --initrd ~/rabbit/artifacts/agent.cpio --memory 1024M \
    --only agent-steps,agent-tokens,agent-seconds,agent-step-ms
```

The full Linux VM setup (for building mainline Linux and a distro rootfs) is in
[docs/VM-SETUP.md](docs/VM-SETUP.md).

## Repository layout

<details>
<summary>The crates and folders</summary>

```text
rabbit-arch/       x86_64 hardware access, port I/O, boot trampoline
rabbit-bootinfo/   pure parsing of the PVH boot handover structures, and the helpers that build them from a UEFI memory map
rabbit-drivers/    16550A UART, isa-debug-exit
rabbit-mm/         paging, the buddy allocator, the heap, the mappings
rabbit-sched/      the scheduler and its policy
rabbit-elf/        the ELF64 reader
rabbit-initramfs/  the reader of the cpio archive of the initramfs
rabbit-kernel/     the no_std kernel binary
rabbit-uefi/       the UEFI loader: a PE32+ application that starts the kernel from firmware
rabbit-userland/   the test program that runs unmodified in ring 3
rabbit-net/        Ethernet, ARP, IPv4, UDP and TCP, pure and tested on the host
rabbit-http/       the HTTP/1.1 messages of the client of the agent
rabbit-policy/     the capability policy of a program, shared by the agent and the kernel
rabbit-bench/      the workload that measures the kernel
rabbit-netclient/  the datagram round trip client, the same binary on both kernels
rabbit-netstream/  the stream round trip client, the same binary on both kernels
rabbit-infer/      the inference runtime, the grammar, the merge encoder
rabbit-agent/      the agent loop: model, tool call, tool result
bench/             the rig, the workloads, the reference build, the datasets
docs/              architecture, boot protocol, benchmarking, VM setup
scripts/           the generator of the interrupt stubs
```

Dependencies policy: kernel crates may only use MIT, BSD or ISC licensed code.
`GPL-2.0-only` is incompatible with `Apache-2.0-only`, so Apache-only crates
are forbidden in the kernel.

</details>

## What this project is not

Being "better than Linux at everything" is not a goal, and it is not a
measurable one. Rabbit publishes a narrow, defensible claim instead:

- Same userspace, same QEMU version, same machine model, same rootfs, same
  benchmark scripts, raw results committed to the repository.
- Two areas where a purpose-built kernel can plausibly win in a private VM:
  syscall entry cost (no KPTI/retpoline in a trusted single-tenant guest) and
  fork/exec plus tail latency (no LSM, no audit, no cgroups, no hook framework;
  the tool policy is the one check on the system call path).
- Every loss is published too. No cherry-picking, no "mitigations off!" as the
  only comparison point.

The methodology is specified in [docs/BENCHMARKING.md](docs/BENCHMARKING.md).

## Boot protocol

Rabbit boots through the Xen PVH handover (`XEN_ELFNOTE_PHYS32_ENTRY`), which
QEMU supports natively for 64-bit ELF kernels. Multiboot2 is not an option:
QEMU's Multiboot loader rejects 64-bit images. The same path also boots
mainline Linux (`vmlinux` with a PVH note), which is what makes the benchmark
comparison fair. Details in [docs/BOOT.md](docs/BOOT.md).

There is also a UEFI path, which is the first step toward a physical machine
([#26](https://github.com/NicolasBecasAzagra/Rabbit/issues/26)). `make uefi`
builds `rabbit-uefi`, a PE32+ application that embeds the kernel, loads it at
its physical address, builds the same PVH start info from the UEFI memory map,
leaves boot services and jumps to the PVH entry. `make run-uefi` boots it under
QEMU with OVMF, and the CI does the same with one and four processors. That is
all it is tested on: an emulated firmware. It needs `0x100000` and the page at
`0x8000` to be free, writes only to COM1, and has no framebuffer, no initramfs
and no command line yet, so no physical machine has booted it.

## How this was built

Rabbit was written with the assistance of an AI agent, and this is stated
here on purpose rather than left for someone to discover.

- The design decisions, the milestone criteria and the verification belong to
  a human. Every milestone has an objective exit criterion that a machine
  checks: a serial log assertion in CI, a unit test on the host, a row in the
  benchmark data. Not "it compiles".
- The code was written by an AI agent against those criteria, and every
  change was checked against the build, the tests and the boot log before it
  was committed. Several of the defects this repository fixed were found by
  that checking, not by the code looking wrong.
- The repository is the evidence: one milestone per commit, host tests for
  everything that can be tested on the host, and a benchmark rig that
  publishes its raw data with the failures included.
- What an agent cannot do is explain why a line is there. The reading path in
  [docs/LEARNING.md](docs/LEARNING.md), with its experiments, is the human
  part of the work.

The method is the reusable part. "How much of an operating system can be
written this way, and how do you know it works" is a question worth an
answer, and this repository is one answer to it.

## Documentation

- **[REPORT.md](REPORT.md)** - the measurements, the findings, the losses and the threats to validity.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) - crates, design decisions, milestone ladder, risks, stop rules.
- [docs/BOOT.md](docs/BOOT.md) - PVH boot protocol, trampoline, memory map, debugging.
- [docs/BENCHMARKING.md](docs/BENCHMARKING.md) - the method, and the raw numbers with their caveats.
- [bench/results/kvm/](bench/results/kvm/README.md) - the rig under KVM on a bare metal host: the table, the five stages, and the raw data.
- [docs/LEARNING.md](docs/LEARNING.md) - how to read the kernel and the userland, experiments to run, sources to read next.
- [docs/VM-SETUP.md](docs/VM-SETUP.md) - the Linux build host: mainline Linux, rootfs, and the artifact handoff.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Code, comments and commits are in
English. Every file carries an SPDX identifier, every `unsafe` block carries a
`SAFETY:` justification, and CI must be green.

## License

`GPL-2.0-only`. See [LICENSE](LICENSE).
