# Roadmap

**Goal: a computer you own that runs AI agents fast, and whose kernel keeps them
to their rules.**

That is where the project is going, not what it is today. The work is five
steps, in this order. A step is done when its proof is published with the raw
data, and a loss is published like a win. There are no dates.

## Where we are

| | today |
|---|---|
| the kernel | boots in virtual machines, runs static and dynamically linked Linux programs, llama.cpp among them, and a busybox shell; memory protections on, not audited |
| models | up to Qwen3-1.7B on the CPU; the shell asks Qwen3-0.6B or SmolLM2-135M-Instruct with `ask` |
| to try it | the [v0.3.1 pre-release](https://github.com/NicolasBecasAzagra/Rabbit/releases/tag/v0.3.1): an image for a USB stick with the shell and those two models; booted only in QEMU ([first boot](HARDWARE.md#the-first-boot-on-a-pc)) |
| agent | finishes a task that fetches a page over HTTPS, keeps it in a file, reads it back and lists it, on both kernels; its files, addresses and sockets are limited by the kernel; speaks the Model Context Protocol over standard input and output and over HTTP |
| llama.cpp on Rabbit | the same tokens as on Linux and **within 1% of its speed when it writes**; KVM on a Ryzen server, five sessions ([data](../bench/results/compare-kvm/README.md)). Its speed reading a prompt with two threads on Linux swings between two values, so no difference is claimed |
| our runtime against llama.cpp on Linux | **writes 1.29x to 1.52x and reads 1.02x to 1.09x as fast (1.05x to 1.09x with a prompt of 512 tokens, 1.02x to 1.06x with one of 59), with the same logits bit for bit** (SmolLM2 135M, 360M, 1.7B and Qwen3-0.6B), against llama.cpp on the same kernel, one thread (0.54x and 0.20x at the start); load 53 ms against 75 ms on the 135M ([data](../bench/results/compare-kvm/models-20261218/README.md)); one processor |
| processes | `fork` with copy on write, per process descriptors and blocking pipes, faults turned into signals, `sigaltstack`, and dynamic linking with the loaders of `musl` and `glibc`; a program the policy does not list cannot be started, and a policy without `exec` cannot make a process; a suite that runs a busybox shell prints the same in the guest and on Linux; in QEMU, tested in CI |
| processors | the threads of a program run on every processor the kernel starts; two threads make our runtime 1.5x to 1.6x faster (KVM, one model) |
| disk and firmware | boots through UEFI with an initramfs and a command line, and reads a disk through NVMe (a 1.8 GB model loads in 2.1 s); **in QEMU only** |
| physical machine, accelerator | none: the owner has no machine yet, and the server has no GPU |

## The five steps

| step | the question it answers | proof that closes it |
|---|---|---|
| 1. Fast on the CPU (closed 2026-12-19) | Can it be faster than what people use? | the same file on the same host, 5% to 10% faster than llama.cpp reading and writing (the target of the owner, confirmed 2026-12-17) |
| **2. An agent you can trust** (almost closed) | Can it do real work without getting out of its rules? | a task with files and HTTPS finished, and a published set of attacks, all refused |
| **3. A real computer** (done in QEMU; waits for a machine) | Does it run on hardware? | a named machine boots from USB and the agent finishes a task on it |
| 4. An accelerator (go or no-go written) | Can it use the hardware that does most of the work? | one computation on the device matches the CPU, then a model runs on it |
| 5. A system people install | Can someone else use it? | a downloadable image, the API their apps speak and a list of tested machines |

### 1. Fast on the CPU

Needs no hardware of our own: a server rented by the hour for each measurement.

| order | work | issue |
|---|---|---|
| done | Find why the scheduler lost a thread once: the boot check, not the scheduler | [#55](https://github.com/NicolasBecasAzagra/Rabbit/issues/55) |
| done | Run the threads of a program on every processor | [#56](https://github.com/NicolasBecasAzagra/Rabbit/issues/56) |
| done | Run llama.cpp unchanged on Rabbit: the same program on both kernels | [#57](https://github.com/NicolasBecasAzagra/Rabbit/issues/57) |
| done | Use every processor in our runtime: two threads write 1.60x as fast as one | [#58](https://github.com/NicolasBecasAzagra/Rabbit/issues/58) |
| done | Integer kernels and a batched prompt in our runtime: reading the prompt 2.85x, writing 1.13x, each change measured alone | [#59](https://github.com/NicolasBecasAzagra/Rabbit/issues/59) |
| done | Get ahead of llama.cpp: writing 1.29x to 1.52x, reading a prompt of 512 tokens 1.05x to 1.09x and of 59 tokens 1.02x to 1.06x, same logits bit for bit; closed on 2026-12-19 | [#72](https://github.com/NicolasBecasAzagra/Rabbit/issues/72) |
| open, not needed to close the step | Measure where the kernel helps and where it does not: writing and reading done; to do: weights without a copy, large pages, jitter, first token from a cold boot (idle power needs hardware) | [#33](https://github.com/NicolasBecasAzagra/Rabbit/issues/33) |

**Step 1 is closed (2026-12-19), with one caveat: the 5% is firm for writing and for a long prompt, not for a short one.** The target is that Rabbit is **5% to 10% faster** than
llama.cpp, reading a prompt and writing, on the same file and the same host (the
owner confirmed it on 2026-12-17; it replaces the earlier proposal of "within 10%",
which was met that day: reading 0.91x). On the Ryzen server, one thread, in one
session with llama.cpp beside Rabbit
([data](../bench/results/compare-kvm/models-20261218/README.md)):

| model | reading, 59 tokens | reading, 512 tokens | writing (59 / 512) | the tokens |
|---|---|---|---|---|
| SmolLM2-135M | 1.051x | 1.091x | 1.357x / 1.390x | the same bits as llama.cpp |
| SmolLM2-360M | 1.062x | 1.075x | 1.388x / 1.524x | the same bits |
| Qwen3-0.6B | 1.042x | 1.073x | 1.327x / 1.293x | the same bits |
| SmolLM2-1.7B | 1.021x | 1.051x | 1.335x / 1.495x | the same bits |

Writing is past the floor on the four, and reading a prompt of 512 tokens too (5.1% to 9.1%); reading a prompt of 59 tokens is past it on two (one session gave 1.025x on the Qwen3-0.6B another day), so for a short prompt the 5% is not firm. The best session
of the work gave 1.108x on the 135M and the same binary measured hours later gave
1.05x, so what is published is the ratio of one session and the range, not the best.
Why reading is close to llama.cpp: on the 1.7B 99% of the prompt is the Q8_0 products,
which run at about 37 GMAC/s in both programs, the speed of the integer multiplies of
Zen 2, and the margin left is what llama.cpp loses to its overhead per call on a small
model.

What changed since the first closing of this paragraph is **the exactness**: the norm,
the angles and the rotation of RoPE, the sine, the cosine and the exponential of
glibc, and the attention of llama.cpp (a cache of binary16, the row of its flash
attention for the batches of fewer than 64 rows and the tiled kernel for the others)
are now the same bits, found one tensor at a time with a hash of every tensor of the
first layers in both programs, so the logits are identical (not close) and a near tie
cannot break the other way: 11 prompts of 63 to 1100 tokens on five models, every
one with a difference of zero in the logits. **The 512-token column exists because
the first version of this table, with 59 tokens only, hid that the same Rabbit read a
prompt of 512 tokens 7% slower than llama.cpp** (0.93x on the 135M: the attention
was a row at a time, 22% of the time); the tiled kernel fixed it, and a batch of 128
tokens (the weights stream four times for 512 tokens, not eight) lifted it to the
figures above. What is left of the step: reading a short prompt on the Qwen3-0.6B and
the 1.7B, the list of #33, and more processors.

What the work showed. Running llama.cpp unchanged on Rabbit was the shortest way
to know where the speed is: the same program writes at the same speed on both
kernels (within 1%), so the kernel is not the lever for the CPU. The gap was in
our runtime, and the profile found its cause (the kernel read the weights in a
pattern the memory system handles badly). The runtime now writes and reads a
prompt faster than llama.cpp on four models. The runtime stays
as the reference that proves the tokens: every integer row of the comparison has
to write the tokens of llama.cpp.

### 2. An agent you can trust

Started early, with the owner's agreement, because it needs no server; step 1 is
closed. Added on 2026-12-28: the protections of memory, of the programs and of
the kernel ([report](../REPORT.md#what-protects-the-memory)). This bent the rule below that work of a later step waits, and it is
written here so that it is not lost. Done: #66, #24, #21, #22, #23, #25, #15 and
#19; #18 is done over standard input and output.

This is what sets Rabbit apart. Sandboxes for agents already isolate them in
microVMs such as Firecracker or behind gVisor; Rabbit is not a replacement for
those. It enforces, inside the machine, rules derived from the tools the agent
declares.

| order | work | issue |
|---|---|---|
| 1 | Close the gaps of the tool policy: #66 (the kernel writing into read only memory) and #24 (the denial count) done, #21 (bind), #22 (a copy of user memory that faults answers `EFAULT`), #25 (a socket opened before the install is refused) and #23 (Landlock measured on ABI 4 and on ABI 11, a Linux 7.3.9 booted in QEMU) done | [#21](https://github.com/NicolasBecasAzagra/Rabbit/issues/21) to [#25](https://github.com/NicolasBecasAzagra/Rabbit/issues/25), [#66](https://github.com/NicolasBecasAzagra/Rabbit/issues/66) |
| 2 | A writable file system, `write_file` and `list_dir`. Done: a store in memory next to the archive, `getdents64`, the tools on both kernels with the same program (`--tools`), their cost on both | [#15](https://github.com/NicolasBecasAzagra/Rabbit/issues/15) |
| 3 | HTTPS, in the program (not in the kernel): `rustls` with the Graviola provider, the chain, the dates and the name checked, a gate with a certificate of its own on both kernels, and the kernel prerequisites it found: a real `getrandom`, a wall clock, `writev`, random ephemeral ports | [#19](https://github.com/NicolasBecasAzagra/Rabbit/issues/19) |
| 4 | The Model Context Protocol, at its [current revision](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http), which has no sessions. Done: the stdio transport, both generations of the protocol, a gate over pipes on Linux and a scripted client on Rabbit; the streamable HTTP transport too (revision 2026-07-28: one endpoint, `POST`, `202` for a notification, `405` for `GET`, the `Origin` checked, the headers that repeat the body, `-32020` and `-32022`), served by the agent under a `NetListen` capability and a listed port, with a client of the host that checks the rules on Rabbit and on Linux (`make run-serve-mcp`, in CI). One connection at a time and no timeout: for a trusted client on a private address. The kernel side: `NetListen`, `accept4`, and a fix for the accepted connection (a stale peer on the listener took its segments) | [#18](https://github.com/NicolasBecasAzagra/Rabbit/issues/18) |

### 3. A real computer

Choose one machine and write only what it needs. It needs a way to read the
serial line or the screen when it fails to boot.

| order | work | issue |
|---|---|---|
| 1 | UEFI boot with a command line and the files of the system. Done in QEMU/OVMF: initramfs and command line from the disk; the console is also written on the screen of the firmware, read back from a picture in CI (`make run-uefi-screen`); left: a physical machine | [#26](https://github.com/NicolasBecasAzagra/Rabbit/issues/26) |
| 2 | NVMe, so the model loads from a disk. Done in QEMU: a polled driver (admin queue and one I/O queue pair, first namespace, read only) and the disk mounted at `/disk` as a `cpio` archive read in place, 3 MB file read through the ABI with a matching hash on 512 and 4096 byte blocks; the same through UEFI with OVMF (`make run-uefi-nvme`, in CI); the inference runtime also loads its model from the disk (`make infer-disk`, same tokens as from the archive, in CI); a 1.8 GB model (SmolLM2-1.7B Q8_0) loads from it in 2.1 s on KVM and answers correctly ([data](../bench/results/nvme/README.md)); not done: a real drive, and a model larger than RAM (the file is read once, not mapped) | [#27](https://github.com/NicolasBecasAzagra/Rabbit/issues/27) |
| 3 | The network card of that machine. Waits for a machine: the owner has none yet | [#60](https://github.com/NicolasBecasAzagra/Rabbit/issues/60) |
| 4 | The first boot, with the agent running. Waits for a machine | [#28](https://github.com/NicolasBecasAzagra/Rabbit/issues/28) |

### 4. An accelerator

Most of the speed of local inference is in the accelerator, and it is the
hardest step. It starts with a written go or no-go
([#34](https://github.com/NicolasBecasAzagra/Rabbit/issues/34)) and only then a
first computation ([#35](https://github.com/NicolasBecasAzagra/Rabbit/issues/35)).

**The go or no-go is written ([ACCELERATOR.md](ACCELERATOR.md), 2026-12-19): no
driver code yet, a bounded study once a machine with a device of the family
exists.** The server has no such device. The licence of the firmware has been
read since (binary redistribution only, unmodified, with the notice; no reverse
engineering). The document lists six milestones with exit criteria and where the
work stops.

**What was built meanwhile, without a device (2026-12-22 and 23, all in QEMU and
in CI):** the AMD IOMMU, found through the firmware table and turned on, with a
domain per device, so a device reaches only the memory a driver gave it and a
device nobody claimed is blocked; a `Device` capability in the policy; the calls a
program uses to open a device, read and write its registers, get memory the IOMMU
maps for that device only, count the accesses it refused, sleep until its
interrupt (MSI or MSI-X) and map its registers into itself; and device regions mapped wherever the firmware puts them, up to 8 TiB
of address space (OVMF put one at 768 GiB). It was tried on the `edu` device of
QEMU (registers, a factorial unit, a DMA engine and an interrupt), and MSI-X
with a driver written in the program for `virtio-rng`. The network card asks for
a domain too: with the driver of the modern virtio interface the unit translates
its DMA (with the legacy one QEMU translated none of it). What it does not show: that a real board leaves the IOMMU in a state the kernel can take over,
or that a GPU works behind it. The steps are in [ACCELERATOR.md](ACCELERATOR.md).

The route to study first is the one of tinygrad, whose
[AM driver](https://docs.tinygrad.org/developer/am/) drives AMD RDNA3 and RDNA4
cards from user space without the Linux driver. If that carries over, the kernel
has to give a program the device's memory and safe DMA, not a whole graphics
driver. Not verified: the licences of the firmware and the work to port it. A
virtual GPU in QEMU does not help here, because the driver of the host does the
work.

### 5. A system people install

| work | issue |
|---|---|
| An API compatible with the one of OpenAI. Done for the chat endpoint, with a stream ([docs/API.md](API.md)): `make run-serve-api`, the tokens equal those of the runtime, and the published `openai` package works with only its base URL changed, in CI. Not supported, and said so by the server: sampling, tools in the request, `logprobs`, other endpoints. One connection at a time | [#36](https://github.com/NicolasBecasAzagra/Rabbit/issues/36) |
| An image to boot, with a store of models. Done in QEMU: an image with a partition table and an EFI partition that the firmware boots from a USB disk, a store on an NVMe disk with the hashes checked, and an update that leaves the store untouched (`make run-image`, `make run-store`, in CI); not done: a physical stick, a driver for USB storage, and copying a model onto the disk from Rabbit | [#37](https://github.com/NicolasBecasAzagra/Rabbit/issues/37) |
| A list of tested machines, and only tested ones. Done for what exists: [docs/HARDWARE.md](HARDWARE.md) has two rows, both virtual, each with its boot log, and a check in CI (`bench/matrix/check.py`) fails when a row has no log; a physical machine joins when #28 is done | [#38](https://github.com/NicolasBecasAzagra/Rabbit/issues/38) |
| Processes, signals and dynamic linking, so ordinary software runs. Done in QEMU, in CI ([docs/PROCESSES.md](PROCESSES.md)): `fork` with copy on write, per process descriptors and blocking pipes, faults turned into signals, `sigaltstack`, and dynamic linking with the loader of `musl`; a suite run in the guest and natively on the runner, whose outputs are identical. Since 2026-12-24 also the programs of `glibc`. A `fork` costs 9 to 47 times that of Linux ([data](../bench/results/fork-kvm-runners/README.md)). Not shown: a distribution userland, a physical machine | [#16](https://github.com/NicolasBecasAzagra/Rabbit/issues/16) |
| AVX-512, an arm64 runner and scheduled runs of the real model files. Done: the kernel keeps the AVX-512 state (tested under KVM in CI) and the runtime has an AVX-512 product, off by default because it was slower on Zen 4 | [#39](https://github.com/NicolasBecasAzagra/Rabbit/issues/39), [#41](https://github.com/NicolasBecasAzagra/Rabbit/issues/41), [#42](https://github.com/NicolasBecasAzagra/Rabbit/issues/42) |

## Rules

* **One step at a time.** Work of a later step waits, unless it blocks the
  current one.
* **Every speed claim comes from the same file on the same host**, against
  llama.cpp, with the losses.
* **When to drop the claim of speed.** If llama.cpp runs on Rabbit and is not
  faster there than on Linux beyond the spread of the runs, the operating system
  is not where the speed is. The project then says so and keeps the trust goal.
  **This holds for writing** (2026-12-15: within 2%). The speed of our runtime is
  a matter of its own arithmetic, which is issue 59, not of the kernel.
  On hosted runners with KVM (2026-12-24, [data](../bench/results/experiments-kvm-runners/README.md))
  the same binary was 4% to 9% slower on Rabbit, and no experiment of issue 33 put
  Rabbit ahead of Linux in both sessions. After the timers and large pages were
  fixed the difference is within the spread of the runs ([data](../bench/results/timer-exits-runners/README.md)): **no
  speed is claimed from the kernel.**
* **Hardware is added only when it is tested.** "All hardware" is the last claim.

## Done so far

Boot, memory, scheduler and user space; the Linux ABI; four processors started;
network with UDP and TCP; an initramfs as file system and large pages; a runtime
checked token for token; SSE2 and AVX2 kernels; GGUF; an agent with a grammar;
the tool policy; measurements under KVM and the first comparison with llama.cpp.
The milestones are listed in the [README](../README.md#status) and the figures in
the [report](../REPORT.md).
