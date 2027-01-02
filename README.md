<p align="center">
  <a href="https://nicolasbecasazagra.github.io/Rabbit/video/rabbit.mp4"><img src="website/public/cover.png" alt="Rabbit: a computer you own, for AI agents. Up to 1.52x writing against llama.cpp, refuses what a tool did not declare, boots by UEFI and reads NVMe. Click to watch the 45-second film." width="100%"></a><br>
  <a href="https://nicolasbecasazagra.github.io/Rabbit/video/rabbit.mp4">&#9654; Watch the 45-second film</a> (no voice; turn the sound on)
</p>

# Rabbit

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
| runs Linux binaries | yes, in virtual machines (QEMU and KVM): static and dynamically linked programs of `musl` and of `glibc`, and a static busybox shell. A distribution userland has not been tried |
| protects memory | data cannot be executed, code cannot be written, `PROT_NONE` holds, no page of the kernel is writable and executable, SMEP, SMAP, and the addresses of a program move; not audited, no page table isolation ([report](REPORT.md#what-protects-the-memory)) |
| runs an agent that finishes a task | yes, on one task and one host |
| limits what the tools may do | yes: which files are read and written, which addresses and ports are reached, and a socket opened before the limits is refused; 1575 attack cases on Rabbit (1576 on Linux, which has one case more) and 47 raw system calls are run against it, on Rabbit and on Linux (Landlock ABI 4, 8 and 11) |
| talks to the world over HTTPS and to people's clients over the model context protocol | yes: TLS 1.3 with the certificate, its dates and its name checked (a wrong name and an expired certificate are refused), and the protocol over standard input and output and over HTTP (the streamable transport, one connection at a time) |
| faster than llama.cpp on Linux (the target of step 1: 5% to 10% faster) | **writing, yes** (1.29x to 1.52x on four models); **reading a prompt, yes at 512 tokens** (1.05x to 1.09x on four models) **and by a little at 59 tokens** (1.02x to 1.06x: the 5% floor on two of the four); **the same logits as llama.cpp bit for bit** on five models (SmolLM2 135M, 360M, 1.7B, Qwen3-0.6B and 1.7B). One processor, one thread, Q8_0, [data](bench/results/compare-kvm/models-20261218/README.md). **That is one physical Ryzen**: on two hosted virtual machines the runtime wrote 0.99x and 1.23x as fast. The same llama.cpp binary there was 4% to 9% slower on Rabbit than on Linux; after the timers and large pages were fixed (2026-12-24) it reads as fast, and writes 0.97x to 0.98x as fast on two AMD processors and 0.92x to 0.94x on two Intel ones, all within the spread of the runs ([data](bench/results/experiments-kvm-runners/README.md)) |
| disk and firmware | UEFI boot with an initramfs and a command line, and a read only NVMe disk (a 1.8 GB model loads in 2.1 s); **in QEMU only** |
| physical machine, accelerator | no: the owner has no machine yet and the server has no GPU; the [hardware matrix](docs/HARDWARE.md) lists only virtual machines, each with its boot log, and the [decision on the accelerator](docs/ACCELERATOR.md) is written |

## Models it has run

| model | format | where | what happened |
|---|---|---|---|
| Qwen3-1.7B | 8-bit (Q8) | Rabbit, KVM on a physical server | finishes its agent task, 3 runs of 3 |
| SmolLM2-135M | bfloat16, Q8, Q4 | Rabbit, KVM on a physical server | bfloat16 and Q8 give the reference tokens; Q4 does not |
| SmolLM2-135M-Instruct | bfloat16 | Rabbit, KVM and emulator | writes text, never finishes an agent task |
| SmolLM2-135M, 360M, 1.7B, Qwen3-0.6B, Qwen3-1.7B | GGUF Q8_0 | Rabbit, KVM on a physical server | compared with llama.cpp: the same logits bit for bit, faster (see above) |
| SmolLM2-1.7B | GGUF Q8_0, 1.82 GB | Rabbit, KVM, from an emulated NVMe disk | loads in 2.1 s and answers `The capital of France is Paris.` |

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

**The model, against llama.cpp on Linux**, the same GGUF files (Q8_0), one thread,
the same session for both ([data](bench/results/compare-kvm/models-20261218/README.md)):

| Rabbit over llama.cpp on Linux | reading, prompt of 512 tokens | writing | the tokens |
|---|---|---|---|
| SmolLM2-135M | **1.091x** (308.4 / 282.8 tok/s) | **1.390x** (101.8 / 73.2) | 64 of 64 equal |
| SmolLM2-360M | **1.075x** (111.3 / 103.5) | **1.524x** (43.5 / 28.5) | 64 of 64 equal |
| Qwen3-0.6B | **1.073x** (78.1 / 72.8) | **1.293x** (25.7 / 19.9) | 64 of 64 equal |
| SmolLM2-1.7B | **1.051x** (23.1 / 22.0) | **1.495x** (10.4 / 6.9) | 64 of 64 equal |

With a prompt of 59 tokens reading is 1.02x to 1.06x, and the 5% is not firm
there. The logits are the same `f32` bit for bit as those of llama.cpp (the
largest difference of the top logit is 0 on every case), on five models.

The same llama.cpp binary writes within 1% of the same speed on both kernels, so
the kernel is not where the speed of writing is: the gain belongs to the
runtime (integer activations, a kernel that reads the weights in order, the
prompt in batches of 128, and a tiled attention that is the one of ggml, bit for
bit). Two threads make `rabbit-infer` about 1.5x faster. What this does not show:
one thread, one quantization, small models, one host (a Ryzen 5 PRO 3600), and
differences between sessions of a point or two that the dataset documents. The
first row of this project, on SmolLM2-135M with `f32` weights, lost to llama.cpp
(52 against 96 tokens per second written, 0.20x reading); it is kept in
[the first comparison](bench/results/compare-kvm/README.md).

**A disk**, in QEMU with KVM and an emulated NVMe controller
([data](bench/results/nvme/README.md)): a file of 800 MB reads in 847 ms
(0.94 GB/s), and a model of 1.8 GB loads in 2.1 s. A physical drive was not
measured.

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

- **Some of the 47 raw calls of the compromised binary are system calls that
  Rabbit does not implement.** They count as missing, not as protection. On
  2026-12-19 they were 22, and 13 were refusals by the policy; on 2026-12-28 they
  are 8, and 28 are refusals
  ([data](bench/results/policy/ci-runner-2026-12-28/README.md)).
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
| M2c | Frame metadata carved out of the memory it describes, up to 512 GiB of RAM | done |
| M3 | Kernel threads, preemptive round robin scheduler, interrupt safe locks | done |
| M4 | Ring 3, `SYSCALL`/`SYSRET`, ELF64 loader, 60 Linux system calls | done |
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
| M16 | Faster than llama.cpp on one CPU: tiled flash attention, integer kernels, a batched prompt, the same logits bit for bit | done |
| M17 | The agent can keep files (a store in memory, `getdents64`), speak HTTPS (`rustls` in the program, a real `getrandom`, a wall clock) and the Model Context Protocol over standard input and output | done |
| M18 | The policy closed: bind, faulting copies answer `EFAULT`, sockets before the install refused, Landlock measured on ABI 4 and ABI 11 | done |
| M19 | UEFI loader with an initramfs and a command line from the boot disk (QEMU and OVMF) | done |
| M20 | NVMe driver and a read only disk at `/disk`; the runtime loads its model from it (QEMU) | done |
| M21 | A program may listen and accept under a `NetListen` capability and a listed port; the agent serves under it (QEMU) | done |
| M22 | The Model Context Protocol over HTTP, with the rules of the transport, on Rabbit and on Linux | done |
| M23 | The chat endpoint of OpenAI with a stream, the tokens equal to the runtime's, the `openai` package unchanged but for its base URL | done |
| M24 | A GUID partition table for the model disk, a model store with checked hashes, the image of a stick that the firmware boots, a hardware matrix (QEMU only) | done |
| M25 | Processes: a table with `wait4`, `clone` of a process (`CLONE_VFORK`), an address space and a page table root for each program that is given back when it ends, `execve` under a policy that lists the programs, `kill`, and signal handlers with the Linux frame (QEMU) | done |
| M26 | Ordinary software: `fork` with copy on write, per process descriptors and blocking pipes, faults turned into signals, `sigaltstack`, and dynamic linking with the loader of `musl`; a suite whose output is the same in the guest and on Linux (QEMU) | done |
| M27 | Groundwork for real hardware, in QEMU only: PCI behind bridges, the unity maps of the IVRS table, interrupt remapping, a modern virtio-net driver behind the IOMMU, and the console on the screen of a UEFI boot | done |
| M28 | Memory protections: data cannot be executed, code cannot be written, `PROT_NONE` holds, no page of the kernel is writable and executable, SMEP and UMIP, and the addresses of each program move (QEMU; not audited) | done |
| M29 | Running real programs, found with `busybox` in the guest: the kernel heap has no fixed cap per size, `execve` keeps nothing, and files can be shortened, dated and given permissions (QEMU) | done |
| M30 | Room and behaviour of Linux: symbolic links (not followed under a policy), `/proc` for `free` and `ps`, `SA_RESTART`, and more processes, threads, descriptors, pipes, sockets and files (QEMU) | done |
| M31 | Programs of a distribution: `git`, `sqlite3` and `python3` of Alpine run in the guest, with `epoll`, `select`, timers, process groups, shared memory and shared file mappings, hard links, record locks and local sockets (QEMU) | done |

</details>

## What comes next

Five steps, in this order. The work of each one and the proof that closes it are
in [docs/ROADMAP.md](docs/ROADMAP.md).

| Milestone | Issues | Why it is next |
|---|---|---|
| **1. Fast on the CPU** | [#55](https://github.com/NicolasBecasAzagra/Rabbit/issues/55), [#56](https://github.com/NicolasBecasAzagra/Rabbit/issues/56), [#57](https://github.com/NicolasBecasAzagra/Rabbit/issues/57), [#58](https://github.com/NicolasBecasAzagra/Rabbit/issues/58), [#59](https://github.com/NicolasBecasAzagra/Rabbit/issues/59), [#33](https://github.com/NicolasBecasAzagra/Rabbit/issues/33) | Closed on 2026-12-19: writing 1.29x to 1.52x and reading 1.02x to 1.09x as fast as llama.cpp on one thread, the same logits bit for bit; the 5% is firm for writing and a long prompt, not a short one. |
| **2. An agent you can trust** | [#21](https://github.com/NicolasBecasAzagra/Rabbit/issues/21), [#22](https://github.com/NicolasBecasAzagra/Rabbit/issues/22), [#23](https://github.com/NicolasBecasAzagra/Rabbit/issues/23), [#24](https://github.com/NicolasBecasAzagra/Rabbit/issues/24), [#25](https://github.com/NicolasBecasAzagra/Rabbit/issues/25), [#15](https://github.com/NicolasBecasAzagra/Rabbit/issues/15), [#19](https://github.com/NicolasBecasAzagra/Rabbit/issues/19), [#18](https://github.com/NicolasBecasAzagra/Rabbit/issues/18) | Done: files, HTTPS, the policy gaps and the protocol over standard input and output. Done: the protocol over HTTP too, served by the agent under a policy that lists its port (`NetListen`, [`make run-serve-mcp`](bench/serve/gate.sh)). The OpenAI compatible chat endpoint of step 5 follows on the same port ([docs/API.md](docs/API.md), `make run-serve-api`). |
| **3. A real computer** | [#26](https://github.com/NicolasBecasAzagra/Rabbit/issues/26), [#27](https://github.com/NicolasBecasAzagra/Rabbit/issues/27), [#60](https://github.com/NicolasBecasAzagra/Rabbit/issues/60), [#28](https://github.com/NicolasBecasAzagra/Rabbit/issues/28) | UEFI with an initramfs and a command line, and NVMe with a 1.8 GB model, work in QEMU. **No physical machine has booted Rabbit**: the network card and the first boot wait for one. |
| **4. An accelerator** | [#34](https://github.com/NicolasBecasAzagra/Rabbit/issues/34), [#35](https://github.com/NicolasBecasAzagra/Rabbit/issues/35) | Most of the speed of local inference is there. The [go or no-go](docs/ACCELERATOR.md) is written: no driver until a machine with a device of the family exists. The groundwork that needs no device is built and tested in QEMU: the IOMMU with a domain per device, a `Device` capability, and calls for a program to drive a device with protected DMA, mapped registers and MSI or MSI-X interrupts. |
| **5. A system people install** | [#36](https://github.com/NicolasBecasAzagra/Rabbit/issues/36), [#37](https://github.com/NicolasBecasAzagra/Rabbit/issues/37), [#38](https://github.com/NicolasBecasAzagra/Rabbit/issues/38), [#16](https://github.com/NicolasBecasAzagra/Rabbit/issues/16), [#39](https://github.com/NicolasBecasAzagra/Rabbit/issues/39), [#41](https://github.com/NicolasBecasAzagra/Rabbit/issues/41), [#42](https://github.com/NicolasBecasAzagra/Rabbit/issues/42) | The API the apps already speak, an image to boot and a list of tested machines. |

The goal is a computer you own that runs AI agents fast, and whose kernel keeps
them to their rules. It is a goal, not a result.

## Build and run

![The screen of Rabbit: the logo in dots beside what the machine says of itself, the list of models, and a question answered by ask](website/public/screens/shell-boot.png)

*The USB image booted in QEMU through UEFI. It has not been booted on a machine yet.*

To only try Rabbit on a PC, nothing has to be built: follow
[the first boot on a PC](docs/HARDWARE.md#the-first-boot-on-a-pc).

To build it:

- Rust nightly (pinned in `rust-toolchain.toml`, through `rustup`), with the `rust-src` and
  `llvm-tools` components.
- QEMU 8.2 or newer (`qemu-system-x86_64`).

`make shell`, `make chat` and `make image` also build programs against `musl`:

| system | what they need besides |
|---|---|
| Ubuntu (what the CI runs) | `sudo apt-get install cpio python3 musl-tools busybox-static`; `curl` for the models and `mtools` for the image |
| macOS | `python3`, `clang`, an `ld.lld`, `musl` and `musl-dev` of x86_64 unpacked (the Alpine packages work) and a static x86_64 `busybox`, given as `MUSL_SYSROOT=`, `LLD=` and `BUSYBOX=` ([`build.sh`](rabbit-posix/build.sh)); `mtools` for the image |
| Windows | building there has not been tried; the released image can be written from Windows |

`make chat` runs a guest with 2 GB of memory. `make run-usb` also needs the OVMF firmware.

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

To type at a program in the guest, `make shell` starts `busybox sh` on the serial line, with
line editing, `Ctrl+C` and `Ctrl+D`; `exit` ends it. It needs the `musl` tools of the POSIX
suite. A keyboard, PS/2 or on USB, is read too, for a machine that shows the console on its screen.
`Ctrl+Z`, `fg`, `bg` and `jobs` work.

The keyboard starts with the US layout. `keymap es` changes it, `keymap` lists the others
(`us`, `es`, `latam`, `uk`, `de`, `fr`, `it`, `pt`, `br`, `dvorak`, `colemak`), and
`make shell KBD=es` or `make usb KBD=es` boots with one. `poweroff` turns the machine off
and `reboot` starts it again.

The shell can ask a model. `make chat` starts it with two, fetched at pinned revisions and
quantized to eight bits: Qwen3-0.6B and SmolLM2-135M-Instruct, both Apache 2.0.

```sh
ask what is the capital of France      # one question
ask                                    # a conversation: /help, /new, /model NAME, /exit
ask -m smollm2 what is a kernel        # one question to another model
ask --help                             # how to use it, without loading a model
models                                 # the models there are, their size and the one in use
models use smollm2                     # the one `ask` takes from now on
```

A question with `'`, `"`, `?`, `*`, `(`, `)`, `;`, `&` or `|` in it goes in quotes, since the
shell reads them first. An answer stops at 200 tokens and a long conversation loses its oldest
turns; `ask` says so when either happens. The list holds the models of `/models`, in the image,
and of `/disk/models`, on the disk (tried in QEMU with an NVMe disk). In an image without a
model, `ask` says how to build one with it.

They are small models and are often wrong. `make menu` asks which ones go into an image
(`bench/models.py list` says which there are), and `make image MODELS="qwen3 /path/to/yours"`
takes a model of your own, of the Llama family (SmolLM2), Qwen2, Qwen2.5 or Qwen3. A Llama 3.x
model goes in as a GGUF file, and so does a Mistral with its SentencePiece tokenizer. No other
family is supported. It can be one downloaded file, `make image MODELS=/path/to/model.gguf`: the model is
named after the file and goes in as it is, with the tokenizer the file carries. Such a file has:

- the `llama`, `qwen2` or `qwen3` architecture, with `F32`, `F16`, `Q8_0`, `Q5_0`, `Q4_K` or `Q6_K` tensors;
- a byte-level BPE tokenizer (`gpt2`) with the `gpt-2`, `smollm`, `qwen2` or `llama-bpe`
  pre-tokenizer, or the SentencePiece tokenizer (`llama`) of Mistral;
- a ChatML chat template, that of Llama 3 with `llama-bpe`, or with SentencePiece the official
  one of Mistral 1 or 3 (not Mistral 7, Tekken or Llama 2), and its markers, so a base model is
  refused.

`models` also lists a `.gguf` file that lies loose in `/models` or `/disk/models` (tried in QEMU
from `/models`, not from a disk). Or the model is a folder that holds:

- `config.json`, without `rope_scaling` or bias weights (Qwen2 and Qwen2.5 have their own bias
  on the query, key and value projections), with its `eos_token_id`;
- `vocab.json` and `merges.txt`, a byte-level BPE tokenizer, plus `tokenizer_config.json` for
  a Qwen (a folder with only `tokenizer.json` or `tokenizer.model` is not taken);
- `model.safetensors`, or its shards and their index, in F32, BF16 or F16;
- `generation_config.json`, if the model has one.

Each family is compared with llama.cpp, token id by token id and greedy token by greedy token
([`bench/families`](bench/families/compare.py), the [Model families](.github/workflows/families.yml)
workflow). Qwen2.5-0.5B-Instruct: the same ids, and the same tokens except at near ties. As for
SmolLM2, no default system message is added to a question that has none. Llama 3.x: its weights
are under a licence one has to accept, so none was run. The tokenizer gives the ids of llama.cpp
on its own `llama-bpe` tests, and a model with random weights and the `llama3` RoPE scaling
decodes the tokens of llama.cpp. Mistral likewise: no published weights were run, the
SentencePiece tokenizer gives the ids of llama.cpp on the Llama SentencePiece vocabulary of its
tests, and random models with that vocabulary decode its tokens. Whether a published Llama 3 or
Mistral model loads, fits and answers well is not tried.

The file or folder is checked first, and most of what cannot run is refused there with the reason; the
converter refuses the rest, such as a weight that is not finite or an `lm_head.weight` that
differs from the embeddings it is tied to. The name of the folder is the name of the model in the shell. The path
must have no space, since `MODELS` is split on spaces, and no `$`, backtick, `"` or `\`. The check
does not measure memory: whether a large model fits in the machine is not tested.

The [v0.3.3 pre-release](https://github.com/NicolasBecasAzagra/Rabbit/releases/tag/v0.3.3) has that
image already built, with the Spanish keyboard layout.

To try it on a machine with UEFI, follow
[the first boot on a PC](docs/HARDWARE.md#the-first-boot-on-a-pc): it has the released image,
its checksum and how not to erase the wrong disk. To build the image yourself, `make image` builds the image of a stick that boots into
that shell, with the models, and says where it is (`make usb` builds it without). Writing it
destroys what the stick holds, so check the device twice:

```sh
make image KBD=es
sudo dd if=<the image> of=/dev/<the stick> bs=4M
```

Secure Boot has to be off, since the loader is not signed. `poweroff` turns the machine off.
`make run-usb`, which CI runs, boots that image in QEMU. It has not been booted on a machine.

The boots that need more than the kernel (each one is a step of the CI):

```sh
make run-uefi-user  # through the UEFI loader, with an initramfs and a command line (OVMF)
make run-uefi-nvme  # the same, with an NVMe disk
make run-nvme       # an NVMe disk with a file of known hash, read through the ABI
make infer-disk     # the inference runtime with its model on that disk
make run-listen     # a client of the host reaches a program that listens in the guest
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
docs/              roadmap, architecture, boot protocol, benchmarking, accelerator decision, VM setup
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
all it is tested on: an emulated firmware. It reads `\initramfs.cpio` and
`\cmdline.txt` from the disk it was started from and hands them over as the
module and the command line (`make run-uefi-user` boots the user program that
way, and the CI checks its arguments and the exit status). The kernel runs at
`0x100000`: when the firmware holds part of that range while it runs, the loader
moves the kernel there after boot services, and stops only if the range is not
free even then. The other processors start in any free page below 640 KiB
(`make run-uefi-occupied`). The loader reports its progress and errors on
the screen and on COM1; the kernel writes on the framebuffer of the
firmware too ([the screen](docs/BOOT.md#the-screen)). No physical machine has
booted it.

A disk is read through NVMe ([#27](https://github.com/NicolasBecasAzagra/Rabbit/issues/27)):
`rabbit-kernel/src/nvme.rs` brings up one controller (admin queue and one I/O
queue pair, polled) and reads the first namespace; `user/disk.rs` mounts it at
`/disk` read only. The format is a `cpio` archive, the one of the initramfs, so
the same parser reads it and nothing is copied into RAM: a read goes to the
drive at the offset of the file. `make run-nvme` boots QEMU with such a disk,
and the program reads a random 3 MB file and prints its hash, which the target
compares with the one of Python. It does not implement namespaces beyond the
first, power states, the write path, interrupts or metadata, and it has only
run on QEMU's emulated controller.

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
- [docs/ROADMAP.md](docs/ROADMAP.md) - the five steps, what is done in each and what waits.
- [docs/API.md](docs/API.md) - the chat endpoint of OpenAI and the Model Context Protocol over HTTP: what is served, what is not, and the proof.
- [docs/HARDWARE.md](docs/HARDWARE.md) - the hardware matrix: what was tested, when, at which commit, with the log; no physical machine yet.
- [docs/ACCELERATOR.md](docs/ACCELERATOR.md) - the written go or no-go for the first accelerator, with its sources and stop points.
- [bench/results/nvme/](bench/results/nvme/README.md) - reading a file and a 1.8 GB model from the NVMe disk.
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
