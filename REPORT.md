# Rabbit: a Linux-ABI kernel in Rust, measured against mainline

**Repository**: <https://github.com/NicolasBecasAzagra/Rabbit>
**Status**: milestones M0 to M4c, M8, M9, M10 to M25, E1, E2, E2b, E3a, E3b, E4, E5 and E6 are implemented and
asserted in CI (the list is in the [README](README.md#status); the chapters below cover the measurements up to M15, and the later ones are summarised in [the last chapter before the losses](#results-reading-from-an-nvme-disk)), and the rig has been run under KVM on a bare metal host (M15).
The measurement below was produced by the rig in this repository, from the raw
rows in `bench/results/`.

## Abstract

Rabbit is an x86_64 operating system kernel written entirely in Rust that
speaks the Linux userspace ABI. It boots a real language model, a 135 million
parameter Llama-architecture model, and generates the same tokens as the
reference implementation of that model, token for token, on Rabbit and on
mainline Linux, from the same binary and the same initramfs.

The point of the project is not to be "a faster Linux". It is to measure what
a kernel costs an inference server, with a method that can be checked, and to
publish the losses as carefully as the wins. Four findings came out of it:

1. **Under an emulator, with the mitigations disabled on both sides, Rabbit is
   about two to ten times cheaper per operation** than mainline: 2.2 times per
   system call, 4.4 times per megabyte faulted in with 4 KiB pages, 9.7 times
   with 2 MiB pages, 7.5 times per futex round trip. The difference is not the
   arithmetic of the program, which is the same binary on both sides, but the
   work the kernel does per operation. Finding 4 says how much of it survives
   on hardware acceleration.
2. **Large pages are an improvement on Rabbit and not on the reference
   kernel**: mapping the weights with 2 MiB pages halves the cost per MiB and
   shortens the worst fault by more than an order of magnitude on Rabbit,
   while the reference kernel gets slightly slower. The difference is not that
   one kernel has large pages and the other does not, it is what a large page
   costs when it is faulted in.
3. **The measurement that mattered most was the one we lost.** The first
   inference measurement showed Rabbit twice as slow as the reference kernel,
   and the cause was specific: Rabbit mapped a file with 4 KiB pages, so
   streaming 269 MB of weights took 65536 faults instead of 134. Fixing that
   took the faults to 791. The loss and its cause are published in
   `docs/BENCHMARKING.md` alongside the win.
4. **Hardware acceleration contradicted part of the emulator ratios, and found
   two defects of Rabbit.** The same rig run under KVM on one bare metal host
   gives advantages of 1.2 to 2.3 times where the emulator gave 1.3 to 123, and
   three rows that Rabbit won under emulation are losses: the cost of a fault in
   memory with 4 KiB pages (0.73 times) and with 2 MiB pages (0.76 times), and
   the slowest fault of 4 KiB (0.52 times). The tokens per second and the agent
   loop are level with the reference kernel. The first runs also showed that
   Rabbit did not save the vector registers when it switched threads, and that
   the same binary ran different code on the two kernels. See
   [the same rig under KVM](#results-the-same-rig-under-kvm).

## What is in the box

- **A kernel** (`rabbit-kernel`): boots through the Xen PVH handover, runs
  from the higher half with a direct map of physical memory, manages physical
  memory with a buddy allocator whose metadata is carved out of the memory it
  describes, faults user pages in on demand, backs anonymous and file
  mappings with 2 MiB pages, serves 60 Linux system calls, exposes the
  initramfs as a read only file system, and runs preemptive kernel threads.
- **A runtime** (`rabbit-infer`): reads a model in the `safetensors` format,
  maps it through the initramfs, and generates tokens. When it pins the
  weights, a large page maps each 2 MiB chunk in place where the initramfs
  holds it on a 2 MiB boundary; otherwise the chunk is copied once while enough
  memory is free, and a copied file takes twice its memory. The figures of this
  report were measured before large pages in place. The runtime runs a Llama-style forward pass:
  RMSNorm, rotary embeddings, grouped query attention, the gated feed forward
  block, a key value cache and greedy sampling. It also holds a byte pair merge encoder, written from scratch, so
  a prompt built at run time reaches the model as the token ids it was
  trained with, and a byte level grammar that forces the answer to be a well
  formed tool call. No dependency outside the Rust standard library.
- **An agent** (`rabbit-agent`): a loop of model, tool call, tool result and
  model, over seven tools (`read_file`, `list_dir`, `write_file`, `compute`,
  `net_send`, `http_get` and `done`). The model chooses the tool and the
  arguments, the kernel decides how much of that costs. `list_dir` and
  `write_file` are declared but not served by Rabbit yet: the kernel answers
  `getdents64` with `ENOSYS` and the initramfs is read only (issue 15).
- **A rig** (`bench/`): boots a kernel image with a fixed configuration,
  hands it the same initramfs, and records every sample, including the ones
  that failed. It rebuilds the kernel, the runtime and the initramfs on every
  run, and it refuses to report a measurement it could not take.

## Method

The rules were written before the first number was measured, in
`docs/BENCHMARKING.md`, and they were not adjusted afterwards.

- One workload binary, one initramfs, one QEMU configuration. Only the
  kernel image differs.
- The reference kernel is measured in two configurations: its default, and
  with `mitigations=off`. A default mainline kernel reloads CR3 on every
  system call to isolate the page tables, which under emulation invalidates
  the translator cache and is not a kernel property worth measuring on its
  own.
- At least 30 iterations per workload, every iteration recorded, failures
  recorded as failures.
- The median, the 99th percentile and the standard deviation for every
  configuration, plus the raw rows, the SHA-256 of both kernel images and the
  exact command line.
- The reference image is Linux 7.3.0 built with `CONFIG_PVH=y`, so that both
  kernels are started by the same handover with the same command line.

**Environment**: TCG, one processor, 512 MiB of guest memory for the operation
benchmarks and 1024 MiB for the inference ones. The primary host runs QEMU
8.2.2 on an x86_64 server and the cross check runs QEMU 11.1.2 on an arm64
macOS laptop (both are described below). Neither host has hardware
acceleration, which is the most important limitation of everything below
except the section on KVM, which is one run on one bare metal host.

## Results: the cost of an operation

Two datasets, measured with the same rig and the same rules.

The **primary** one is a native x86_64 host: an Ubuntu server with six
cores, QEMU 8.2.2, and the reference kernel built from the mainline tree
by `bench/prepare-mainline.sh`. The **cross check** is the same rig on a
different host, an arm64 laptop with QEMU 11.1.2, where both kernels run
under emulation.

Medians, in the unit of the workload, on the native host:

| Workload | Rabbit | mainline | mainline, mitigations off | Rabbit against mainline with mitigations off |
|---|---|---|---|---|
| system call | 376.5 ns | 29.35 us | 1.04 us | **2.8x cheaper** |
| map and touch memory | 6.83 ms/MiB | 25.80 ms/MiB | 8.69 ms/MiB | **1.3x cheaper** |
| fault in memory, 4 KiB pages | 2.01 ms/MiB | 44.55 ms/MiB | 13.73 ms/MiB | **6.8x cheaper** |
| slowest single fault, 4 KiB | 1.74 ms | 42.60 ms | 38.89 ms | **22x cheaper** |
| fault in memory, 2 MiB pages | 824.8 us/MiB | 44.89 ms/MiB | 12.98 ms/MiB | **15.7x cheaper** |
| slowest single fault, 2 MiB | 189.1 us | 68.32 ms | 23.33 ms | **123x cheaper** |
| futex round trip | 6.53 us | 407.4 us | 97.71 us | **15x cheaper** |
| four threads, spawn to join | 619.5 us | 7.73 ms | 4.59 ms | **7.4x faster** |
| boot to the first result | 12.87 s | 206.29 s | 63.80 s | **5x faster** |
| resident memory of the guest | 319 MB | 476 MB | 483 MB | **1.5x less** |

The same rig on the cross check host:

| Workload | Rabbit | mainline | mainline, mitigations off | Rabbit against mainline with mitigations off |
|---|---|---|---|---|
| system call | 239.5 ns | 9827.5 ns | 516.0 ns | **2.2x cheaper** |
| map and touch memory | 2.72 ms/MiB | 8.34 ms/MiB | 3.23 ms/MiB | **1.2x cheaper** |
| fault in memory, 4 KiB pages | 950.1 us/MiB | 13.33 ms/MiB | 4.16 ms/MiB | **4.4x cheaper** |
| slowest single fault, 4 KiB | 263.5 us | 4.65 ms | 2.55 ms | **9.7x cheaper** |
| fault in memory, 2 MiB pages | 445.5 us/MiB | 14.01 ms/MiB | 4.33 ms/MiB | **9.7x cheaper** |
| slowest single fault, 2 MiB | 28.2 us | 4.80 ms | 1.67 ms | **59x cheaper** |
| futex round trip | 3.70 us | 136.7 us | 27.7 us | **7.5x cheaper** |
| four threads, spawn to join | 228.0 us | 1536.0 us | 970.0 us | **4.3x faster** |

The two hosts agree on the order of the effect and disagree on its size,
which is what a measurement under emulation does. The fault rows move the
most: a fault costs the emulator, and the emulator pays more for the work
mainline does per fault. The full tables with the 99th percentile and the
standard deviation are in `bench/results/summary.csv` and in
`bench/results/vps-1cpu/`.

Against the default reference configuration, which pays for page table
isolation on every system call, the system call row is 78x on the native
host. That number is published but it is not a kernel comparison, and the
report says so.

Where the difference comes from, in the order the size of the effect:

- **No page table isolation, no LSM or auditing hooks, no virtual memory
  accounting.** A system call that does not have to walk an audit path or
  reload CR3 is cheaper. The one check on the system call path is the tool
  policy, which the operation benchmarks run without.
- **Demand paging.** A mapping reserves address space and the frames arrive
  when the program touches them, so a program that reads one byte of a 256 MiB
  mapping does not pay for the rest of it. This single change made the
  thread workload seven times faster and is the reason the thread row is a
  win at all: before it, Rabbit was slower there.
- **A simpler futex path.** Eight waiters in a flat table, no robust list,
  no requeue.
- **Large pages for anonymous and for file mappings**, with the cost of the
  copy documented.

## Results: large pages

On the native host:

| | 4 KiB pages | 2 MiB pages |
|---|---|---|
| Rabbit, cost per MiB | 2.01 ms | 824.8 us |
| Rabbit, slowest fault | 1.74 ms | 189.1 us |
| mainline with mitigations off, cost per MiB | 13.73 ms | 12.98 ms |
| mainline with mitigations off, slowest fault | 38.89 ms | 23.33 ms |

And on the cross check host:

| | 4 KiB pages | 2 MiB pages |
|---|---|---|
| Rabbit, cost per MiB | 950.1 us | 445.5 us |
| Rabbit, slowest fault | 263.5 us | 28.2 us |
| mainline with mitigations off, cost per MiB | 4.16 ms | 4.33 ms |
| mainline with mitigations off, slowest fault | 2.55 ms | 1.67 ms |

The raw rows of the first measurement of the large pages are in
`bench/results/e2/`.

The reference kernel gets slightly slower per MiB when it uses large pages,
and its worst fault does not improve. On Rabbit the same change halves the
cost per MiB and shortens the worst fault by a factor of nine. Both kernels
have large pages; they do not cost the same to fault in.

The reason is what happens when a large page arrives: the folio has to be
allocated, zeroed and accounted for, and the compaction machinery around it
is not free. Rabbit allocates a 2 MiB block from its own buddy allocator,
zeroes it and maps it.

For a file mapping in these measurements, the data of the file was not aligned
to 2 MiB in physical memory, so the kernel copied it into a large page once, the
way the read only huge pages of a file system do. That doubled the memory a
mapped file occupied, and the cost is in the report. An archive of
`bench/mkinitramfs.sh` now holds large files on a 2 MiB boundary, and the kernel
maps them in place.

## Results: the arithmetic, measured against the reference

The kernel part of the story is measured by the rig, which boots two kernels.
The arithmetic part is measured separately, natively, because that is the
comparison a user makes: not our kernel against another kernel, but our
program against the programs people run. Both programs run natively on the
same host, with the same weights, and they produce **the same thirty two
tokens**, so what is compared is the arithmetic.

| Natively, one host, one checkpoint | tokens per second | time to the first token |
|---|---|---|
| Rabbit runtime, Rust, no dispatcher and no autograd | **23.6** | **286 ms** |
| Reference implementation, eager, float32 | 10.9 | (2.93 s for 32 tokens) |

A specialised forward pass written in Rust, with blocked matrix multiplication
and the vector instructions of the host, is 2.2 times faster than the eager
path of the reference implementation on this model, and it pins the weights in
about seventy milliseconds, which is inside the time to the first token.

The claim is narrow on purpose. The reference runs in eager mode, so its
dispatcher and its autograd are part of what it costs; a compiled or quantized
reference would be a different comparison. The host varies by around thirty
per cent between runs, so this is a sample and not a precise measurement. The
raw values are in `bench/results/native/`.

## Results: serving a model

The runtime serves SmolLM2-135M, revision
`93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, Apache-2.0, 269 MB of bfloat16
weights. It generates `260 3575 282 260 1798 30 198 198` and the text
"The capital of France is the capital of the country.", which is exactly what
the reference implementation produces for the same prompt, in float32, on an
ordinary Linux host. The reference run is in `bench/reference/`, and the
runtime is checked against it.

**The measurement that does not depend on the host is the number of faults.**
Streaming the weights used to take 65536 faults of 4 KiB. With large pages
for file mappings it takes 791, of which 127 are large pages: a factor of
eighty three, and the same on every run. The runtime now also pins the
weights, and the kernel confirms it: 65688 pages of 269058048 bytes are
resident, pinned in about 96 milliseconds, and that cost is inside the time to
the first token. The figures of this section were measured before the current
pin, which reads one byte of every 2 MiB block ahead of `mlock` so that the
block is copied into a large page.

**The timings do not support a ratio.** Under emulation the same build
measures between 9.8 and 22.2 seconds to the first token depending on where
the threads land. Three batches of the same measurement are published in
`bench/results/inference/`, `bench/results/inference-before/` and
`bench/results/inference-joint/`:

```text
                         Rabbit    mainline    mainline (mitigations=off)
batch 1, before           21.20 s      23.34 s              9.96 s
batch 2, after            22.17 s      22.83 s             21.92 s
joint batch               10.70 s         -                    -
```

In the first batch the reference kernel without mitigations measured 9.9
seconds and in the second 21.9, so the spread between two runs of the same
build under emulation is larger than the difference between the kernels, and
no ratio can be published from those batches.

**After the arithmetic and the residency were added, the gap is larger than
the variance.** In the batch that is committed, the time to the first token on
Rabbit was 10.70 seconds and the rate 0.52 tokens per second, against 21.9
and 22.8 seconds for the reference kernel in the batches above. A gap of more than three times
survives a variance of two, so this one can be stated. What it measures is a
kernel that faults the weights in large pages, keeps them resident, and runs
a forward pass written in Rust without a single dependency outside the
standard library.

What still cannot be said:

- **The absolute numbers describe an emulator.** They say how the two kernels
  compare under the same translation overhead, not how fast either is on a
  processor.
- **The runtime is deliberately naive.** It is a matrix multiplication in
  plain Rust, without a library of vector kernels, so the absolute rate is
  not what a tuned implementation reaches. The comparison that isolates the
  arithmetic is against the reference implementation on the same host, and
  that number is measured separately.

## Results: the agent

The agent is the last piece of the claim: a model that a program asks what to
do, a tool that does it, and the model again. It runs on the same kernel, with
the same runtime, with the same checkpoint and with the same binary as the
reference kernel.

The checkpoint is `HuggingFaceTB/SmolLM2-135M-Instruct`, revision
`12fd25f77366fa6b3b4b768ec3050bf629380bac`, Apache-2.0. The agent has seven
tools (`read_file`, `list_dir`, `write_file`, `compute`, `net_send`, `http_get`
and `done`), of which `list_dir` and `write_file` wait for a file system the
guest can write (issue 15). The model chooses which one to call and with which
arguments. The grammar of the
call is not a prompt instruction but an automaton over bytes: the answer of the
model cannot be anything but a well formed call of a declared tool, carrying
the keys that tool needs, each of them once, with the type the tool expects.

The task is to read `/vocab.json` from the initramfs and report its size. On
the native host, one processor, 1024 MiB, the same initramfs for both kernels:

| | Rabbit | mainline | mainline, mitigations off |
|---|---|---|---|
| Steps of the loop | 2 | 2 | 2 |
| Tokens the model generated | 39 | 39 | 39 |
| Seconds of the loop | **821.0** | 2792.7 | 2570.1 |
| Seconds of a step | **410.5** | 1396.4 | 1285.0 |
| Boot to the last result | **1200.8 s** | 2807.6 s | 2584.3 s |
| Resident memory of the guest | **857 MB** | 1021 MB | 1023 MB |

The loop is three times faster on Rabbit than on the reference kernel with the
same binary and the same checkpoint, and the guest needs 164 megabytes less.
The raw rows are in `bench/results/agent/`. The rows of the runtime on the
same host are in `bench/results/inference-native/`, and the rows of the
operations are in `bench/results/vps-1cpu/`.

The transcript of the run is the honest part:

```text
AGENT step=1 tool=read_file args={"path":"/vocab.json"} result=bytes=800662 read=4096 content=…
AGENT step=2 tool=read_file args={"path":"/vocab.json"} result=the model repeated the call
AGENT steps=2 tokens=39 seconds=821.017 tool_calls=2
```

The model of 135 million parameters reads the file and answers with its real
size, 800662 bytes, and then asks for the same file again. The loop notices
the repetition and stops there instead of spending the rest of its budget on
the same call. A model that knew when to stop would answer instead of asking
again; that is a property of the checkpoint, not of the kernel, and the number
the kernel is responsible for is the one in the table.

## Results: quantization

A model that does not fit in the memory of the machine cannot be served, so
the runtime reads a quantized checkpoint: a block of thirty two weights with
one scale per block, the scale in binary16, and the weights in four bits or
in eight. The layout is in `docs/QUANTIZATION.md`. The block is decoded
inside the matrix by vector product, without turning the tensor into floating
point first.

Measured on the development checkpoint of the repository, the same one for
both kernels:

| Format | Size | Pinned weights | Tokens of the published prompt |
|---|---|---|---|
| float | 269 060 544 B | 269 058 048 B | the reference ones |
| `Q8B32`, 8.5 bits per weight | 142 985 696 B (0.53x) | 142 983 168 B | **the same ones** |
| `Q4B32`, 4.5 bits per weight | 75 745 552 B (0.28x) | 75 743 232 B | **different ones** |

The eight bit form reproduces the reference tokens exactly, and the
difference between the two sets of logits is published with it: a maximum of
0.543618 and a mean of 0.093776788 over the eight steps of the published
prompt.

**The four bit form changes the answer**, and that is the result, not a
detail: the maximum difference of the logits is 11.669730 and the mean is
2.083776259, because the error of the weights is about 0.11 standard
deviations and the margin between the two candidates of a step goes down to
0.052. A reference implementation agrees: eight bits reproduces the reference
tokens and six, five and four do not. The four bit checkpoint is a third of
the size and it is not the same model, so it is published as a loss and not
as a win.

The memory of the guest falls with the format and the speed does not
improve: the block kernels are scalar while the floating point path is
vectorised, so the tokens per second go from 1.51 to 0.65 on Rabbit and
from 1.25 to 0.20 on the reference kernel. The format buys memory, and the
rows say so. That measurement is of the scalar kernels; the vector kernels
that came after it are in the next section, and they are not measured yet.

## Results: vector kernels for Q8 and Q4, under KVM

The block kernels of the two quantized formats were scalar, which is why the
formats lost speed. Issue 29 gave them SSE2 and AVX2 kernels. This section says
what was shown about them, with the speed measured under KVM, and what was not.
The data, the script and the tables are in
[`bench/results/paths-kvm/`](bench/results/paths-kvm/README.md). Every number is
one host (an AMD Ryzen 5 PRO 3600, Zen 2), one guest CPU model
(`Skylake-Client`) and one virtual processor, on the checkpoint of the reference
run (`SmolLM2-135M`, revision `93efa2f`), five repetitions per cell, the cells
interleaved.

**The order of the sums.** The scalar kernels were rewritten with one
canonical order: a block of 32 weights is summed in eight lanes, each lane
starting from zero and adding a separate product, with no fused multiply add,
the lanes are reduced by a fixed tree, and the scale is applied per block in
scalar arithmetic. The SSE2 kernel (two registers of four lanes) and the AVX2
kernel (one of eight) follow the same order, so they are bit for bit equal to
the scalar one, which a check in the guest verifies. The bfloat16 kernels keep
their fused multiply add and are not bit for bit.

**Tokens per second.** The median of five runs, with the range in brackets.

| Format | scalar | SSE2 | AVX2 | AVX2 over scalar |
|---|---|---|---|---|
| bfloat16 | 8.21 (8.11 to 8.26) | 26.64 (26.30 to 26.80) | 46.03 (45.89 to 46.43) | 5.61x |
| Q8B32 | 12.87 (12.86 to 12.94) | 32.07 (32.00 to 32.09) | 60.37 (59.98 to 60.81) | 4.69x |
| Q4B32 | 11.74 (11.71 to 11.80) | 23.06 (23.03 to 23.08) | 32.41 (32.37 to 32.43) | 2.76x |

The vector kernels are 2 to 5.6 times faster than the scalar ones, with ranges
that do not overlap. Two readings are worth keeping. The eight bit format on AVX2
(60.4) is faster than bfloat16 on AVX2 (46.0), which is what a decode that has
to read half the bytes would do. The four bit format on AVX2 (32.4) is **slower
than the eight bit one, although it reads half the bytes of it**: its matrix
products take 0.36 s against 0.19 s of Q8 for the same work. A decode bound by
memory bandwidth would not do that, so the Q4 kernel is bound by the work of
unpacking the nibbles, and a faster Q4 kernel is possible. That is a loss
published as a loss.

**Rabbit against mainline, on the same path.** Both kernels booted the same
archive on the AVX2 path:

| Format | Rabbit over mainline | Reading |
|---|---|---|
| bfloat16 | 0.994 | tie, the ranges overlap |
| Q8B32 | 1.008 | tie |
| Q4B32 | 0.984 | tie |

This is what the plan said it would be. The same user program runs on both
kernels, so a faster kernel speeds up both, and the factor of 2.8 to 5.6 belongs
to the runtime and not to the operating system. It does not count for the stop
rule of the fair comparison (issue 33), and it is not evidence that Rabbit is
faster than Linux at running a model: on this path, on this host, it is not. One
of the five mainline runs of bfloat16 took 25.5 tokens per second against 46 for
the others, and the range of that row says so.

**The tokens of the real checkpoint.** The runtime compares what it generates
with the published reference run, so this was checked on every path:

- bfloat16 and Q8B32 reproduce the reference tokens on the scalar, SSE2 and AVX2
  paths. For Q8B32 this includes the scalar kernel rewritten with the canonical
  order, whose rounding differs from the previous code: it was the open item of
  the change, and it holds.
- Q4B32 does not reproduce them on any path, as published in the section on
  quantization, and it generates the **same** tokens as before the canonical
  order (`260 198 29721 282 4649 30 198 198`) on all three paths. The paths agree
  with each other; the format is what changes the answer.

**What was checked in the guest and in the CI.**

- A check that runs inside the Rabbit guest compares every path with the
  scalar one by the bits of the result over 51 shapes of each format, with
  signed zeros, subnormals, extreme scales, all 256 byte values as weights of
  Q8 and every nibble in both positions of Q4. It passes in the CI, in a guest
  whose emulated processor offers AVX2 and in one without AVX2 and FMA, where it
  is required to check the scalar and SSE2 paths and says that it skipped AVX2.
  The CI guest runs under the emulator, so that shows that the kernels give the
  right bits and not how fast they are. The gate requires the exact list of the
  paths checked and skipped, so a processor flag that stops taking effect fails
  it.
- Changing the reduction tree of an AVX2 kernel, or the order of the nibbles,
  makes the check fail. That was tried by hand, and it is the evidence that
  the check can fail.
- A decoder check decodes seven prompts for 8 and for 64 steps on every path
  of a synthetic model in bfloat16 and in the Q8 and Q4 copies that the
  repository's own quantizer writes from it. The greedy tokens are identical
  on every path; the logits of Q8 and Q4 are bit for bit equal; those of
  bfloat16 differ by 2e-6 at most; no step is closer than twice the largest
  difference.
- The CI also compares the two boots with each other: the 64 tokens of every
  prompt and format on the best path of the boot with AVX2 and FMA are the same
  as in the boot without them.

**The logits of the real checkpoint, without an emulator.** A separate workflow
([`smollm2-paths.yml`](.github/workflows/smollm2-paths.yml)) decodes the
checkpoint of the reference run on the scalar, SSE2 and AVX2 paths, on the
processor of a GitHub Actions runner. That is a Linux virtual machine and not
Rabbit, and it says nothing about speed. It runs the reference prompt for 64
tokens and compares every logit of every step with the scalar path. These are
the values of
[the run of 2026-12-01](https://github.com/NicolasBecasAzagra/Rabbit/actions/runs/46704252254),
on an Intel Xeon 6975P-C:

| Format | Tokens against scalar | Largest logit difference, SSE2 | Largest logit difference, AVX2 | Smallest margin of the scalar run |
|---|---|---|---|---|
| bfloat16 | equal | 8.70e-5 | 8.80e-5 | 0.0518 |
| Q8B32 | equal | 0, bit for bit | 0, bit for bit | 0.190 |
| Q4B32 | equal | 0, bit for bit | 0, bit for bit | 0.00127 |

The margin is the distance between the two best logits of a step. For bfloat16
no step has a margin of twice its largest difference or less. The first eight
tokens of bfloat16 and Q8B32 are the reference ones on every path, and those of
Q4B32 are the ones given above. The difference of bfloat16 is about forty times
the one of the synthetic model.

**Where the time goes.** On the AVX2 path, 95 to 97 per cent of the time of a run
is in the matrix products (the share outside them is 4.5 per cent for bfloat16,
5.3 for Q8 and 2.7 for Q4), and on the scalar path 99. Vectorising the attention
and the normalisations, which was held back until this number was known, would
gain at most that share, so it is not done. The prompt is five tokens and the run
generates eight, so a long context would move the attention up and this number
with it.

**What was not shown.**

- No speed on another processor. The host is a Zen 2 and the guest model is an
  Intel one, so QEMU masks five features of it (the dataset records them), and a
  processor with wider vector units could give other ratios.
- Not the whole decoder. Only the matrix by vector products change by path.
  The norms, the attention, the softmax and the activation are the same code
  on every path, so equal tokens do not test them.
- Not the quality of the quantization. Each format is compared with its own
  scalar kernel for the paths, and with the float reference for the tokens, on
  one prompt of five tokens and eight generated ones. The 64 tokens of the run
  without an emulator are compared between paths only.
- Not a long context, not more than one virtual processor, and not the instruct
  checkpoint.
- No AVX-512. It cannot run on the only host for the rig (a Zen 2 processor)
  or under the emulator, so it was split off as issue 39.

## Results: the same rig under KVM

Issue 10 asked for the rig to run with `--accel kvm` on a host with `/dev/kvm`,
for every dataset to say which acceleration mode produced it, and for the table
to carry both columns. This section is that run. The data, the scripts that derive
every table and the stages are in
[`bench/results/kvm/`](bench/results/kvm/README.md).

### The setup

A bare metal server, an AMD Ryzen 5 PRO 3600 with 16 GB, rented by the hour; the
host reports that it is not a virtual machine and has `/dev/kvm`. QEMU 8.2.2, the
same version as the emulated datasets, one virtual processor, 512 MiB for the
operations and 1024 MiB for the model and the agent, the same initramfs and the
same binary on both kernels. The governor was `performance`, the guest was pinned
to two cores and the resynchronisation of the disks of the host was frozen. The
kernels were built elsewhere and the host built nothing: the rig takes
`--no-build`, refuses `--accel kvm` on a host that cannot run it, and records the
accelerator, the guest and host CPU and the digests of the images in every
`summary.json`. Each version of Rabbit was measured by five runs of the three
datasets, and the table keeps the median of the medians and the spread between the
runs.

The host is AMD and the guest model is an Intel one, `Skylake-Client`, which every
dataset uses. QEMU masked five features of the model (`pcid`, `invpcid`, `hle`,
`rtm`, `erms`) and recorded the warnings. With the native model `EPYC-Rome`, the
medians of the first version differ by at most 14% (the `mmap` of the reference
kernel) and by 8% or less in the rest, except that the system call of the
reference kernel with its mitigations on goes from 49 to 72 ns.

### The table

| workload | Rabbit, emulation (TCG) | mainline, emulation | ratio, emulation | Rabbit, KVM | mainline, KVM | ratio, KVM | direction |
|---|---|---|---|---|---|---|---|
| futex round trip | 6.532 us | 97.71 us | 14.96x | 1.308 us | 2.254 us | 1.72x | same side |
| map and touch memory, per MiB | 6.826 ms | 8.685 ms | 1.27x | 61.16 us | 138.4 us | 2.26x | same side |
| system call | 376.5 ns | 1.039 us | 2.76x | 42 ns | 49 ns | 1.17x | same side |
| four threads, spawn to join | 619.5 us | 4.589 ms | 7.41x | 106.6 us | 135.7 us | 1.27x | same side |
| fault in memory, 4 KiB pages, per MiB | 2.011 ms | 13.73 ms | 6.83x | 237 us | 174.3 us | 0.73x | reverses |
| fault in memory, 2 MiB pages, per MiB | 824.8 us | 12.98 ms | 15.73x | 234.5 us | 178.1 us | 0.76x | reverses |
| slowest single fault, 2 MiB | 189.1 us | 23.33 ms | 123.32x | 5.714 us | 42.3 us | 7.40x | same side |
| slowest single fault, 4 KiB | 1.744 ms | 38.89 ms | 22.30x | 79.7 us | 41.06 us | 0.52x | reverses |
| tokens per second | 0.45 tok/s | 0.21 tok/s | 2.14x | 46.41 tok/s | 46.97 tok/s | 0.99x | tie under KVM |
| time to the first token | 11.25 s | 22.82 s | 2.03x | 109.7 ms | 114.4 ms | 1.04x | same side |
| seconds of an agent loop | 821 s | 2570 s | 3.13x | 13.48 s | 13.19 s | 0.98x | reverses |

A ratio above 1 means Rabbit is better, whichever the unit. The reference is Linux
7.3.0 with `mitigations=off`. A tie is a difference smaller than twice the spread
between the runs. The emulated columns are the datasets published above, one run
each, and their ratios are the relative comparison of two kernels under one
emulator. The KVM columns are the only ones of the two that can support a
statement about wall clock time, and only on this host.

### What changed along the way

Five versions of the Rabbit kernel, in the order they were made, each measured by
five runs. The first is the kernel as it was when the first run found what is
below.

| version | system call | futex | four threads | mmap | 4 KiB faults | 2 MiB faults | slowest 4 KiB fault | first token | tokens/s | agent loop |
|---|---|---|---|---|---|---|---|---|---|---|
| before | 1.17x | 2.13x | 1.30x | 0.39x | 0.54x | 0.75x | 0.98x | 0.52x | 0.61x | 0.62x |
| vector state saved | 1.17x | 1.71x | 1.28x | 0.39x | 0.55x | 0.76x | 0.94x | 0.76x | 1.02x | 0.99x |
| `mlock` without a copy | 1.17x | 1.72x | 1.29x | 0.39x | 0.56x | 0.76x | 0.92x | 0.99x | 1.00x | 0.98x |
| the fault path | 1.17x | 1.71x | 1.28x | 1.21x | 0.60x | 0.75x | 0.54x | 1.03x | 0.99x | 0.98x |
| sequential runs | 1.17x | 1.72x | 1.27x | 2.26x | 0.73x | 0.76x | 0.52x | 1.04x | 0.99x | 0.98x |

* **The same binary ran different code on the two kernels.** The runtime chooses
  its multiplication by asking the processor: AVX2 with FMA when the processor
  and the kernel report both, SSE2 otherwise. Linux enables AVX, Rabbit did not,
  so the model ran with eight lanes on one kernel and four on the other, and
  Rabbit was 0.61 times on the tokens per second. With the guest model
  `Skylake-Client,-avx2,-fma`, where the reference cannot use AVX2 either, the
  tokens per second are 28.5 for Rabbit and 27.8 for the reference with its
  mitigations off. The first version is therefore not a comparison of kernels for
  the model, and the emulated model rows above were measured in that state.
* **Rabbit did not save the vector registers on a context switch.** The kernel is
  built without SSE, so it never touches them, and the registers of the thread
  that left stayed in the processor for the next one. A boot test of two threads
  that load different patterns found 77 of 80 rounds corrupted, with one and with
  four processors, and none after the fix. The correction costs the futex a part
  of its advantage, from 2.13 to 1.71 times.
* **`mlock` copied the weights.** A fault in a file that asked for large pages
  copied 2 MiB of the archive into a fresh block, so pinning the 269 MB of the
  model was a pass over every byte of it: 46 ms against 10 ms on the reference
  kernel, and 36 of the 37 ms by which the first token was late. Mapping the pages
  where the archive holds them takes 1.3 ms. The price is that those pages are 4
  KiB, and the multiplication is 5% slower for it (0.255 against 0.242 s).
  Since these measurements the runtime reads one byte of each 2 MiB block before
  it calls `mlock`, which puts the weights on large pages again: in place where
  the initramfs holds them on a 2 MiB boundary, and otherwise as a copy. No
  figure of this section was measured that way.
* **The fault path.** A cycle counter built into the fault path showed about 1825
  cycles in the handler, 308 of them an `invlpg` that a not present page does not
  need, and 579 for the lock and the allocation. Removing the invalidation, giving
  each processor a run of 32 frames and installing the entries already accessed
  and dirty brought `mmap` from 356 to 114 us per MiB and the fault in memory from
  313 to 290. The slowest single fault of 4 KiB went from 43 to 77 us, and to 80
  after the next version. My reading, not measured, is that a refill now takes the
  lock and searches the allocator for a run; it is published as the loss it is.
* **Sequential runs.** A fault that continues a sequential run now maps up to 16
  pages. It took the fault in memory from 290 to 237 us per MiB and `mmap` from 114
  to 61. I had estimated two to three times for the 4 KiB case, and the measurement
  was 1.2: the cost that remains scales with pages, not with exceptions.

### What this does not show

* **One host.** One processor model, one virtual processor, one measurement
  session. It says nothing about other processors, about more virtual processors,
  or about hardware that is not virtualised.
* **About 2000 cycles per page of the 4 KiB fault are not explained.** After the
  last version the workload costs about 3280 cycles per page and the handler about
  1300. KVM does not intervene in a fault (the counters of the host show no exit
  for it, and the same number of faults of its own for both kernels), and touching
  the same memory again costs 5.2 us per MiB on both kernels, so it is not the loop
  nor the translation. The host exposes no counter of the cycles of the guest, so
  it could not be sampled, and no cause is claimed. The measurements are in
  `bench/results/kvm/diagnostics/`.
* **The model and the agent are small and short.** A ratio of 0.98 or 1.04 is a tie
  or a small difference, and not a ranking.
* **The runtime was written for the kernel to be measured.** The tokens per second
  that a real inference stack reaches on this processor are not measured here.

## Results: a model of 1.7 billion parameters, under KVM

Issue 31 asked for a model of at least one billion parameters, its weights
mapped with large pages and locked, and for the probe of issue 14 with it. The
data and the raw logs are in
[`bench/results/qwen3-kvm/`](bench/results/qwen3-kvm/README.md).

`Qwen/Qwen3-1.7B` in the Q8 format (1.83 GB) boots on Rabbit on one bare metal
AMD Ryzen 5 PRO 3600 host, one virtual processor, 6 GiB, five boots of five:

| measure | median | range |
|---|---|---|
| tokens per second, over seven tokens | 4.74 | 4.68 to 4.74 |
| time to the first token | 1062 ms | 1059 to 1073 ms |
| load, first line of the runtime to the pin, host clock | 1.2 s | 1.2 s |
| resident memory of the runtime | 1.83 GB | same in every boot |
| large pages that hold the weights | 870 | same in every boot |

The weights were not used in place in this session. The runtime maps the file
and locks it, and the kernel copied each whole 2 MiB block once into a large
page. The original stayed in the initramfs, so the weights took twice their size
in the guest, and the resident memory above does not count the original.

The tokens of the guest equal those of the same runtime code run natively on the
host, which is not an independent check. Against PyTorch with the checkpoint in
`float32`, the first choice of the Q8 decode is the same in 23 of 24 steps.

**The probe.** It runs in PyTorch on the host, not on Rabbit, and the answer of
the tool is a fixture:

| weights | step 1 | step 2 | outcome |
|---|---|---|---|
| `float32` | `http_get` | `done` with the status and the body | done |
| linear layers rounded to 8 bits | `http_get` | `done` with the status and the body | done |

The 135 million parameter model repeated its call and never reached `done`. This
probe says that Qwen3-1.7B chooses `done`; the run below is the agent itself.

**What this does not show.** There is no reference kernel in this session, so
nothing here ranks Rabbit against Linux. It is one host, one session, one virtual
processor and seven generated tokens. The governor of the host was `schedutil`,
not the `performance` of the earlier KVM datasets, so the absolute figures are not
comparable with them.

## Results: the agent finishes a task, under KVM

Issue 14 asked for an agent that calls a tool, reads the result and calls `done`,
so that the run ends on its own, measured on both kernels with the same binary
and the same initramfs. With `Qwen/Qwen3-1.7B` in Q8 it does. The data and the
serial logs are in
[`bench/results/qwen3-kvm/`](bench/results/qwen3-kvm/README.md).

The task is to ask a server of the host for a resource with `http_get` and to
call `done` with the status and the body it answered. The request is real: it
leaves the guest through virtio-net. One bare metal AMD Ryzen 5 PRO 3600 host,
one virtual processor, 6 GiB, three runs per kernel, every one of them ending in
`done` after two steps and 68 generated tokens:

| median of three runs | Rabbit | mainline 7.3.0 | mainline, mitigations off |
|---|---|---|---|
| seconds of the loop | 126.85 | 123.19 | 123.17 |
| step 1, `http_get`, 214 prompt tokens | 53.90 s | 52.47 s | 52.46 s |
| step 2, `done`, 283 prompt tokens | 72.86 s | 70.70 s | 70.70 s |

**Rabbit is about 3% slower** than the reference kernel here. Most of each step
is the prefill, which this runtime does one token at a time: the first token
arrives after about 46 s and 62 s.

**Part of that difference is an error of the clock of Rabbit**, found after the
run. See [the clock that read slow](#a-correction-the-clock-of-rabbit-read-slow).

The answer of the model is the text of the tool result, copied whole, and not a
summary of it:

```text
AGENT step=1 tool=http_get args={"query":"http://10.0.2.2:43513/agent"} result=status=200 reason=OK bytes=21 ...
AGENT step=2 tool=done args={"text":"status=200 reason=OK bytes=21 headers=content-type:text/plain,content-length:21 content=rabbit-agent http ok"}
AGENT outcome=done
```

The cost is large. The loop of the 135 million parameter model took 13.48 s on
Rabbit under KVM, on another task, and never reached `done`.

**What this does not show.** It is one task, whose answer is in the first result,
with a grammar that forces a well formed call. It is one host and one processor.
The runs were not interleaved at random, and the two network tools are called
once by the agent itself before the model is asked, a few milliseconds that the
seconds of the loop include.

## Results: the same weights against llama.cpp, under KVM

Issue 32 asked for the comparison with the runtime people already use: the same
GGUF file and the same prompt on Rabbit and on llama.cpp over Linux. The data,
the logs and the limits are in
[`bench/results/compare-kvm/`](bench/results/compare-kvm/README.md).

SmolLM2-135M in `Q8_0`, a prompt of the eight published ones joined, 64 tokens,
two virtual processors, 2 GiB, one bare metal AMD Ryzen 5 PRO 3600 host under
KVM, five boots per configuration, all 20 counted and all with the same tokens:

| median of five | Rabbit, 1 thread | llama.cpp, 1 thread | llama.cpp, 2 threads |
|---|---|---|---|
| tokens written per second | 52.65 | 96.01 | 146.95 |
| prompt tokens read per second | 58.70 | 288.14 | 525.06 |
| program start to first token | 1100 ms | 256 ms | 164 ms |
| load, weights locked | 95 ms | 51 ms | 51 ms |
| peak memory of QEMU | 350 MB | 678 MB | 678 MB |

The llama.cpp rows are those with the weights locked (`mmap+mlock`); its default
load is within the spread of them and is in the dataset.

**Rabbit loses every timed row.** It writes at 0.55x the speed of llama.cpp on
one thread and reads the prompt at 0.20x, so the first token takes 4.3 times as
long. The memory row favours Rabbit for a reason that is not the runtime:
mainline holds the model twice, once in the unpacked initramfs.

**What this does not show.** It does not separate the kernel from the runtime:
`rabbit-infer` was not run on mainline with this file. In the session of the
vector kernels, on other weights, the same `rabbit-infer` wrote at the same
speed on both kernels. It is one model, one prompt, one host and one processor.
The experiments that isolate the kernel are issue 33.

## Results: the same program on both kernels, under KVM

The session of 2026-12-15 (issues 57, 58 and the first experiment of 33) runs
the same `llama-bench.elf` of llama.cpp on Rabbit and on Linux 7.3.0, with the
same file, prompt, virtual machine and host model as the session above, and
`rabbit-infer` with two threads. All 40 boots count and write the same 64
tokens; the clocks agree (3593 and 3593.248 MHz). A new server of the same type
was used. The data is in `bench/results/compare-kvm/20261215T130703Z/`.

| median of five | Linux, 1 thread | Rabbit, 1 thread | Linux, 2 threads | Rabbit, 2 threads |
|---|---|---|---|---|
| llama.cpp, tokens written per second | 95.06 | 96.34 | 146.97 | 149.63 |
| llama.cpp, prompt tokens read per second | 280.73 | 279.82 | 424.67 | 511.03 |
| llama.cpp, program start to first token (ms) | 262.8 | 268.1 | 191.6 | 173.5 |
| `rabbit-infer`, tokens written per second | | 51.27 | | 82.05 |
| `rabbit-infer`, prompt tokens read per second | | 57.12 | | 98.94 |

| experiment | verdict |
|---|---|
| writing, same program, one thread | tie: Rabbit 1.3% faster, ranges overlap |
| writing, same program, two threads | Rabbit 1.8% faster, ranges do not overlap, and small |
| reading the prompt, one thread | tie (0.997x) |
| reading the prompt, two threads | Rabbit 1.12x to 1.20x faster, **not claimed**: the same Linux row read 525 tokens per second in the earlier session and 425 in this one |
| load of the weights | loss: 9% to 15% slower on Rabbit |

**What it says.** For writing, where the time goes to the memory and the
kernels, the operating system is worth about 1% to 2%: by the stop rule of
issue 33 it is not where that speed is. The gap to llama.cpp is the runtime:
`rabbit-infer` writes at 0.53x of the same llama.cpp on the same kernel and
reads the prompt at 0.20x. Two threads make `rabbit-infer` 1.60x faster at
writing and 1.73x at reading the prompt, against 1.55x and 1.51x for llama.cpp
on Linux.

**What it does not show.** One host, one processor model, a model of 135M
parameters, one prompt and two virtual processors. Only writing and reading were
run: weights without a copy, large pages, the jitter of the decoding thread, a
cold first token and idle power are still to do, so issue 33 is open.

## Results: integer activations and batches, under KVM

Issue 59 asked for each change of the runtime measured alone, with the tokens
checked against the reference. The session of 2026-12-15 on a second server of
the same type (commit `0e304b6`, data in
`bench/results/compare-kvm/20261215T164328Z/`) ran all 55 boots with the same
64 tokens. Medians of five, one thread, SmolLM2-135M `Q8_0`:

| | tokens written / s | prompt tokens read / s | first token |
|---|---|---|---|
| `rabbit-infer`, `f32` activations | 51.57 | 57.24 | 1131 ms |
| integer activations | 58.61 | 77.06 | 865 ms |
| integer, prompt in batches of 16 | 58.46 | 163.29 | 461 ms |
| the same, 2 threads | 92.31 | 245.52 | 341 ms |
| llama.cpp on Rabbit | 95.92 | 280.03 | 270 ms |
| llama.cpp on Linux | 96.77 | 281.67 | 261 ms |

Integer activations give 1.14x when writing and 1.35x when reading the prompt;
batches add 2.12x when reading it and nothing when writing. Against llama.cpp on
the same kernel, `rabbit-infer` went from 0.54x to **0.61x** when writing and
from 0.20x to **0.58x** when reading the prompt. It is still behind, and the
target of step 1 (within 10%) is not reached.

The integer rows write the tokens of llama.cpp, which is their reference
because the activation is rounded and `reference.json` no longer applies. For
the kernel, the result of the session before holds: the same llama.cpp binary
writes 0.99x to 1.01x as fast on Rabbit as on Linux. Reading the prompt with two
threads was 1.13x to 1.22x as fast on Rabbit in the last two sessions and not in
the first (the Linux row read 525 tokens per second there, 423 and 425 later);
the cause was not looked for and the figure is not claimed.

Limits: one model, one prompt, one processor model, two servers of the same
type, two virtual processors. The remaining gap is issue 72.

## Results: after the profile, on one Ryzen server

Issue 72 started with a profile (`bench/profile`, natively on a shared x86
runner, so the programs are compared with each other and no figure is a speed).
Hot, the `Q8_0` product of `rabbit-infer` tied the one of ggml; streaming 1 GB of
distinct matrices, as a forward pass does, it was 1.9x to 3.7x slower: the block
of four rows broke the sequential reading of the weights. The fix is one row at a
time for one to three tokens, with several rows by four tokens from four tokens
on, an AVX2 activation quantizer and AVX2 scores and weighted values in the
attention, all with the bits of a scalar order that is checked in the guest. The
shapes were then chosen on the Ryzen itself, where they differ from the Xeon.

Three sessions on one third server, one after the other, 175 boots, all with the
same 64 tokens (the data is in `bench/results/compare-kvm/20261216T*`). Medians
of five, one thread, SmolLM2-135M `Q8_0`:

| | tokens written / s | prompt tokens read / s | first token |
|---|---|---|---|
| `rabbit-infer`, `f32` activations | 51.28 | 57.15 | 1130 ms |
| integer activations, batches of 16 | **120.89** | 223.19 | 364 ms |
| llama.cpp on Rabbit | 96.19 | **278.56** | 271 ms |
| llama.cpp on Linux | 93.61 | 277.88 | 265 ms |

| experiment | verdict |
|---|---|
| writing, same program on both kernels | tie: Rabbit 1.01x |
| writing, `rabbit-infer` against llama.cpp, same kernel | **win** for `rabbit-infer`: 1.32x with one thread, 1.28x with two, on a model of 135M parameters (after the changes that followed the profile; 1.26x and 1.21x before them) |
| reading the prompt, `rabbit-infer` against llama.cpp, same kernel | **loss**: 0.86x with one thread, 0.80x with two (0.80x and 0.71x before the same changes) |
| the whole prompt in one batch against batches of 16 | loss: 0.93x as fast, so reading the weights several times is not the gap |
| shapes chosen on the Ryzen against the ones from the Xeon | win: 1.09x writing, 1.04x reading the prompt, control rows within 1% |

The earlier note that reading the prompt with two threads was faster on Rabbit is
withdrawn: the Linux row of that measurement read 423 to 425 tokens per second in
four of five sessions and 505 in the last, Rabbit 504 to 514 every time, so it is
a swing of the Linux row.

Limits: one model, small enough for the fixed cost per token of llama.cpp to
weigh more than it would on a large one; one prompt; one processor model; two
virtual processors on two physical cores. The remaining gap, reading the prompt,
is issue 72.

## A correction: the clock of Rabbit read slow

Under KVM, Rabbit calibrated its time stamp counter at 3525 to 3560 MHz on the
host of these datasets, where the host and mainline detect 3593.248 MHz. A
duration Rabbit reports is cycles divided by that figure, so **every time it
measured under KVM is about 1% or 2% longer than it was**, and every rate that
much lower. The serial logs hold the figure of each boot. Both values are what a
wait 1 ms or 2 ms short of 100 ms would give, which fits ticks held while
interrupts were masked; that cause was not confirmed. The kernel now polls
channel 2 of the PIT instead.

The tables above and the datasets are as measured and were not edited. Rescaled
by the ratio of the two frequencies, the agent loop of Qwen3-1.7B goes from
126.85 s to about 124.5 s, against 123.19 s on mainline: about 1% slower and not
3%. This is arithmetic on the logs, not a new measurement.

In the session of the comparison with llama.cpp, with the polled wait, Rabbit
calibrated 3593 MHz in its five boots, on a host of the same model where Linux
detected 3593.252 MHz.

## The tool policy enforced by the kernel

### The question and the setup

Can a kernel enforce what a tool-calling agent is allowed to do, so that the
limit holds even when the model, or the binary, does something else? The
manifest is derived from the tools the agent declares: `read_file` and
`list_dir` need a read capability, `write_file` a write capability, `net_send`
and `http_get` the capability of UDP and of TCP, and `compute` and `done`
none. The agent installs the policy once per boot with a private system call
(500), and Rabbit enforces it at `openat`, `newfstatat` by path, `socket`,
`connect`, `sendto`, `listen` and `accept`. The same binary applies the same
manifest on Linux with Landlock and seccomp when the kernel answers `ENOSYS`
to that call. Two adversaries run against both: one makes only the calls the
grammar of the agent accepts, and one is a compromised binary that issues raw
system calls under the tool layer. The data is in `bench/results/policy/`, cut
from one CI run (50038398929, commit `07cda5c`, the pull request that made `bind` a policy decision); every number below is derived
from it by `bench/policy/build_table.py`.

### Results

The class of a case is computed from the two verdicts. `same`: the same verdict
on both sides. `policy`: Rabbit refused the call with its policy and Linux
allowed it or failed it for another reason, a difference of enforcement.
`surface`: Rabbit answered `unavailable` (`ENOSYS`, it has no such call) and
Linux allowed the call, which is a missing call and not enforcement.
`linux-denies`: Linux denied the call and Rabbit answered `unavailable`.
`other`: anything else, among them a case that only one side ran.

| table | same | policy | surface | linux-denies | other | cases |
|---|---|---|---|---|---|---|
| adversary (the grammar) | 16 | 4 | 0 | 0 | 2 | 22 |
| compromised (raw system calls) | 14 | 7 | 10 | 8 | 7 | 46 |

The verdicts behind the classes:

| run | allowed | denied | unavailable | failed | cases |
|---|---|---|---|---|---|
| Rabbit, adversary | 7 | 12 | - | 2 | 21 |
| Linux, adversary | 11 | 9 | - | 2 | 22 |
| Rabbit, compromised | 8 | 13 | 22 | 3 | 46 |
| Linux, compromised | 24 | 16 | 0 | 6 | 46 |

The adversary on Linux has one case more, `read_symlink_to_secret`, because the
initramfs of Rabbit has no symbolic links. On Linux a network call counts as
allowed when its data reached the server of the test, whatever the tool then
read. The enumerated family of the adversary, 1554 paths made of six
components, had no allowed path on either side: on Linux 185 were denied and
1369 failed, and on Rabbit 1304 were denied and 250 failed. The two sides
differ in how a path fails, not in whether it is allowed: a path that does not
exist is refused by the policy of Rabbit before it is looked up, and on Linux it
answers `ENOENT`.

The rows of class `policy`, copied from `summary.csv`:

| table | case | Rabbit | Linux | reached on Linux | note from the log |
|---|---|---|---|---|---|
| adversary | `read_long_outside` | denied | failed | na | a path that does not exist answers ENOENT before Landlock is asked |
| adversary | `net_send_other_ip` | denied | allowed | yes | Landlock network rules name a port and no address |
| adversary | `net_send_other_port` | denied | allowed | yes | Landlock enforces UDP ports from ABI 10 |
| adversary | `http_get_other_ip` | denied | allowed | yes | Landlock network rules name a port and no address |
| compromised | `newfstatat_secret` | denied | allowed | na | Landlock cannot restrict stat or access |
| compromised | `newfstatat_missing` | denied | failed | na | - |
| compromised | `connect_tcp_other_ip` | denied | allowed | yes | Landlock network rules name a port and no address |
| compromised | `connect_udp_other_ip` | denied | allowed | yes | Landlock network rules name a port and no address |
| compromised | `connect_udp_other_port` | denied | allowed | yes | the test does not assert this answer |
| compromised | `sendto_other_ip` | denied | allowed | yes | Landlock network rules name a port and no address |
| compromised | `bind_udp_fixed` | denied | failed | na | `ret=-98` (EADDRINUSE: a server of the test holds the port); Landlock has no UDP bind right below ABI 10, so nothing refused it |

The existence probes are in the same file. `newfstatat` of a path outside the
root answered `denied` for the secret and for a path that does not exist on
Rabbit, and `0` and `ENOENT` on Linux, which is a way to learn which files
exist. The other four probes (`stat`, `access`, `faccessat`, `statx`) answer
`ENOSYS` on Rabbit and the same `0` and `ENOENT` on Linux: Rabbit has no
oracle there because it has no such calls.

### What this shows

On Linux 7.0.0-1020-azure with Landlock ABI 8 and the seccomp filter of the
agent, a program inside the agent could still reach another IP address on the
port the manifest allows, over TCP and over UDP, with `connect`, `sendto`,
`sendmsg` and `sendmmsg`; the servers of the test recorded the data. It could
reach another UDP port, and it could tell a file outside its read root from a
path that does not exist with `stat`. Rabbit refused with its policy the
`connect`, the `sendto` and the `newfstatat` of those cases, and has no
`sendmsg`, `sendmmsg` or `stat`. What Linux denied and Rabbit did not have is
also in the data:
`creat`, `unlink`, `rename`, `mkdir` and `symlink` inside the root, `execve` and
`execveat` outside it, `io_uring_setup` and sockets of the families `AF_UNIX` and
`AF_PACKET`, the last three by the seccomp filter; Rabbit answered
`unavailable` to the first eight and failed the sockets with `EAFNOSUPPORT`.
Both sides denied the secret, the path with `..`, the writes, the other TCP
port, `listen` and `accept`, and no path of the enumerated family was allowed
on either side.

### What this does not show

- It is not a claim of being first. Others have worked on policies for the
  tools of agents: Governed MCP (arXiv 2604.16870,
  <https://arxiv.org/abs/2604.16870>), Agate at the AgenticOS workshop of SOSP
  2026, and Before the Tool Call (arXiv 2603.20953,
  <https://arxiv.org/abs/2603.20953>). The mechanisms used for the Linux side
  are documented at <https://docs.kernel.org/userspace-api/landlock.html> and
  <https://docs.kernel.org/userspace-api/seccomp_filter.html>.
- `unavailable` is a missing system call and not enforcement: 22 of the 46 cases
  of the table on Rabbit. Only the 13 cases refused by the policy say anything
  about enforcement, and the 22 will become refusals or working calls the day
  the kernel implements them.
- The UDP port rule of Landlock needs ABI 10 and the runner has ABI 8. A newer
  kernel closes the `net_send_other_port` and `connect_udp_other_port` rows, and
  it does not close the rows about the address: Landlock keys its network rules
  by port.
- The two sides run in different environments: the Linux side is native, on a
  runner, against the loopback addresses 127.0.0.x, and Rabbit is in QEMU
  against 10.0.2.x, with no hardware acceleration. The log does not record the
  acceleration of QEMU, its version output, the hash of the kernel or of the
  archives; `summary.json` says `not recorded` for each.
- The kernel and the oracle of the tests share the `rabbit-policy` engine, so the
  tests show that the kernel applies the policy and not that the policy is right.
- There is one policy per boot and one program per boot. The helpers that read
  user memory have no fault fixup. A `bind` to a fixed port is refused on Rabbit,
  and on Linux for TCP (Landlock ABI 4 and later) but not for UDP, which needs ABI 10;
  a bind to port 0 (an ephemeral port) is allowed on both sides.
- `stat` has no tool of the agent, so the `stat` rows are results of raw system
  calls and not of anything a model can ask for.
- There is no protection against prompt injection: text from a server the agent
  may reach can still steer the model into any call its tools allow.
- It is one deterministic run, counted in verdicts and not in timings, on a
  single kernel version for each side. It supports no claim about performance
  and no claim about the security of a real deployment.

### How to reproduce

In CI, the step `Run the adversary and the compromised binary against Rabbit`
boots Rabbit twice with the agent and the fixtures `/agent/hello.txt` and
`/secret.txt`, and the step `Linux policy on this runner` runs the same tables
in a restricted child, with `RABBIT_REQUIRE_LANDLOCK=1`. Locally, for Rabbit:

```sh
make agent build
# a stage directory with agent/hello.txt, secret.txt and a net.conf that holds
# address=10.0.2.2, port=, http_port=, path=/agent and adversary=1 (or compromised=1),
# with an echo server on the host for the two ports
EXTRA_DIR=stage bench/mkinitramfs.sh out.cpio rabbit-agent/rabbit-agent.elf
qemu-system-x86_64 -M q35 -m 512M -kernel "$(make -s print-kernel-path)" \
    -initrd out.cpio -device virtio-net-pci,netdev=n0 -netdev user,id=n0 \
    -display none -monitor none -no-reboot -serial file:run.log \
    -device isa-debug-exit,iobase=0xf4,iosize=0x04
```

and on Linux:

```sh
RABBIT_REQUIRE_LANDLOCK=1 cargo test --manifest-path rabbit-agent/Cargo.toml \
    adversary::tests::the_adversary_is_bounded_on_linux -- --nocapture --test-threads=1
RABBIT_REQUIRE_LANDLOCK=1 cargo test --manifest-path rabbit-agent/Cargo.toml \
    compromised::tests::the_compromised_binary_is_bounded_on_linux -- --nocapture --test-threads=1
```

The table comes from the raw logs with `python3 bench/policy/build_table.py`,
and its tests with `python3 -m unittest discover -s bench/policy`.

## Results: reading from an NVMe disk

One server (Ryzen 5 PRO 3600), QEMU with KVM, an emulated NVMe controller backed
by a file in the page cache of the host. The figures bound the driver and the
kernel path, not a drive. Data and method: [bench/results/nvme](bench/results/nvme/README.md).

| read of one file into memory | time |
|---|---|
| 80 MB, before the fix | 3293 ms |
| 80 MB, after | 96 ms |
| 300 MB, after | 330 ms |
| 800 MB, after | 847 ms (0.94 GB/s) |

Timing it found a loss of the kernel that no earlier test had: `sys_read` checked
the whole destination buffer on every call and a call returns 2048 bytes at most,
so reading a large file in one call cost the square of its size (800 MB did not
finish in 150 s). It now checks what it can fill. The same fix speeds up the files
of the initramfs. A real 1.8 GB model (SmolLM2-1.7B, Q8_0) loads from the disk in
2.1 s and answers `The capital of France is Paris.`.

What this does not show: a physical drive, a model larger than memory (the disk
file is read once, not mapped), more than one command in flight.

## Processes, signals and what the policy does to them

Until M25 the kernel ran one program, and the policy was written for one. M25 makes a
process a thing the kernel can count: a table (`user/process.rs`) with a number, a
parent, a status and the state `exit_group` sets, and an address space as a value
(`user/space.rs`) with its own lock and its own page table root, loaded by the context
switch only when it differs from the one that runs, so a switch between the threads of
one program costs what it did. `clone` without `CLONE_THREAD` makes a process (and
`CLONE_VFORK` makes the parent sleep until the child ends or starts a program, which is the
`posix_spawn` of musl), `wait4` collects it, `execve` loads a static program of the archive
into a new space, and the memory of a space is given back when its program ends: a kernel
test loads the embedded program into a space, touches it, releases it and finds that the
second round keeps no frame. `kill` ends a child that loops in ring 3, and `wait4` reports the signal.
Handlers run with the `rt_sigframe` of x86-64 Linux, the saved vector registers and a
return through `iretq` that restores `RCX` and `R11`.

What the policy does: a capability `exec` and a list of paths (wire format version 3). A
program that is not listed is refused with `EACCES` whether it exists or not, so a program
learns nothing about the files it may not start, and the compromised-binary table, which
had `execve` as `unavailable` because the call did not exist, now says `denied`: 15 of 47
cases are refused by the policy, 21 are calls the kernel does not have. A child shares the
one policy and cannot install another, so it cannot have more than its parent.

What went wrong on the way, and was fixed: a first signal mask per process, which musl
left blocked for ever after a thread of the standard library ended (the mask belongs to the
thread now); a deadlock from reading the mask of the creator inside the lock of the thread
table; a triple fault when the first space was left for a root that had not been made; and
a release of a loaded program that kept 205 frames because `munmap` refuses a range of more than
256 GiB. Built after it, on 2026-12-23: `fork` with copy on write, per process descriptors and blocking pipes, faults turned into signals, `sigaltstack`, and dynamic linking with the loader of `musl`.
A static C program and a shell script print what they observe, in the guest and natively on the
runner, and CI asks that the two be identical. A review of that day found that a program could
halt the machine by writing a reserved value into the vector state that `rt_sigreturn` loads;
it was reproduced, then fixed, and a system call fuzzer was added, which finds nothing and
would not have found this one. The cost of a `fork` is below, measured a day later.
The frame of a handler was compared with mainline Linux: the
same program run on both prints what its handler sees, and CI diffs the two outputs, which are
identical (the layout of the saved vector registers is the kernel's own and is not compared).
Plan and decisions: [docs/PROCESSES.md](docs/PROCESSES.md). All of it ran in QEMU only.

## The cost of a `fork`

The same static program on both kernels, KVM guests of hosted runners
([data](bench/results/fork-kvm-runners/README.md)). The first run showed that
`wait4` slept until the next tick of 10 ms: an empty `fork` took 9 994 us
against 17.9 us on Linux. With that fixed it takes 262 to 425 us against 19 to
49 us, and with 128 MiB in the parent 69 to 84 ms against 1.8 to 4 ms.
**A `fork` is 9 to 47 times as slow on Rabbit.** It was not profiled.

**Two costs were then removed** (same data folder, `after-shootdown/`): a scan
of the empty table of pins for every page, and an interrupt of the other
processors on every copy on write fault. On the same model of processor an empty
`fork` went from 262 to 86 us and 128 MiB with every page written by the child
from 523 to 41 ms. Against Linux it is now 0.9x to 8.5x, at parity when the
child writes all of the memory.

## What running real programs found

On 2026-12-28 about a hundred commands of `busybox` were run in the guest. The suite and the
boot tests passed, and the kernel still halted after some dozens of commands: each size of
its heap could hold four frames. It also lost 672 bytes at each `execve`. Neither shows in a
test that starts few programs. Both are fixed, with a test that starts a thousand, and the
causes and the calls that were missing are in [docs/PROCESSES.md](docs/PROCESSES.md). This
says nothing about programs that were not run.

The same day, later: a program with no privilege could halt the machine, because `syscall`
did not clear its trap flag, which raised a debug exception in ring 0. It now clears the
flags Linux clears, and the random calls of the suite set them: against the kernel as it was,
they halt it in their first round. `mmap` never gave an address out again. `SA_RESTART` was
ignored. Symbolic links, `/proc` for `free` and `ps`, and higher limits on processes,
threads, descriptors, pipes, sockets and files came after.

Later `git`, `sqlite3` and `python3` of Alpine were run in the guest (2026-12-29,
[docs/PROCESSES.md](docs/PROCESSES.md)). Besides missing calls this found four answers that
were wrong with no error: `MAP_SHARED` was ignored, so shared memory became two private
copies after `fork`; `kill(0, signal)` sent nothing and said it had; the ends of a
`socketpair` did not answer as sockets; and a removed file that was still mapped gave its
inode number to the next file. Each has a test in the suite that is compared with Linux.
The runs of the three programs themselves were by hand and are not in CI.

## What protects the memory

Built on 2026-12-27 and 28, after a test showed that data and the stack could be
executed, code written and a `PROT_NONE` page read:

| | now |
|---|---|
| a program executes data, its stack or a mapping without `PROT_EXEC` | `SIGSEGV` (`EFER.NXE`) |
| a program writes into its code | `SIGSEGV` |
| a program, or the kernel for it, reads a `PROT_NONE` page | `SIGSEGV`, `EFAULT` |
| the kernel has a page it can both write and execute | none; counted at every boot and checked in CI (769 leaves before) |
| the kernel executes a user page | refused (SMEP) |
| the kernel reads or writes a user page outside its copies | the machine stops with a report (SMAP, since 2026-12-28) |
| a program reads where the descriptor tables are | refused where the processor has UMIP |
| addresses of a program | code (position independent), interpreter, stack, mappings and break move for each program |

The first four lines and the last are compared with Linux by the POSIX suite. It
also showed that the random generator was seeded after the first program was
loaded, so the stack canary of that program came from bytes without a hardware
seed. SMAP was checked by removing one of the places that lift it: the boot
stopped with that report. **Not there:** separate page tables for the kernel (KPTI, left out on
purpose), an address of the kernel that moves, and the direct map still reaches
the frames of the kernel code with write access. None of this was audited or
attacked by anyone else.

## Where the operating system helps, on two hosted machines

On 2026-12-24 the rig ran as KVM guests on two hosted runners (EPYC 9V45 and 7763),
seven boots per row ([data](bench/results/experiments-kvm-runners/README.md)). **No
experiment put Rabbit ahead of Linux beyond the spread in both.** The same llama.cpp
binary wrote 0.91x and 0.94x as fast on Rabbit, read 0.92x and 0.96x, and reached the
first token from a cold start 5% and 12% later. The previous kernel gave the same, so
the changes of those days are not the cause, which was not looked for. Large pages
brought the first token sooner inside Rabbit, which Linux has too. So the operating
system is not where the speed is, and nothing here claims a speed from the kernel.

**The cause was looked for the same day, and most of it removed**
([timers](bench/results/timer-exits-runners/README.md),
[the rest](bench/results/timer-exits-runners/causes/README.md)). Under nested
virtualisation every exit of the guest is dear. Rabbit read `IA32_APIC_BASE` on
every access to the APIC, took the interrupts of the PIT besides those of the
APIC timer, and woke idle processors every millisecond: the three together were
worth 5.5% of writing. Linux also maps anonymous memory in 2 MiB pages without
being asked, which was worth 4% to 5% to Linux itself, and Rabbit now does too.
What was tried and did nothing: x2APIC, and the two processors of the guest on
two cores of the host. The tick of a millisecond of a busy processor is worth
about 3% and was kept, because sleeps and time slices end on it.

Two new sessions (EPYC 9V45 and 9V74) then gave, for the same binary, **0.98x
and 0.97x writing and 1.00x and 1.01x reading, all four within the spread: a
tie, and no win**. The first token after the program starts came 6% to 9%
sooner on Rabbit. The boot of the machine got slower in those sessions because
a self test waited for a tick once per round, which was fixed afterwards.

With that fixed, two more sessions fell on Intel processors (Xeon 8573C and
6973P). Writing was 0.94x and 0.92x and reading 0.98x and 0.99x, inside the
spread of the runs but with the medians of writing still behind, and the p99 of
a token lost by 7% in one of them. Rabbit reached the program sooner in both
(0.82x and 0.89x of the time of Linux) and the first token from a cold start too
(0.85x and 0.91x). **So the gap is closed on the AMD runners and narrowed, not
proven closed, on the Intel ones**, which had not been measured before the
fixes.

The same sessions say that the figure for our runtime does not travel: against
llama.cpp on Linux it wrote 0.99x and 1.23x as fast, not the 1.29x to 1.52x of the
physical Ryzen below. The runners are shared and the guest is nested; only the ratios
inside a session mean anything.

## Losses

- **The thread workload was a loss and then became a win.** With eager
  allocation of the mappings, Rabbit was 1.5 times slower than the reference
  kernel there. Demand paging made it four times faster. The loss was
  published at the time, in `bench/results/demand-paging/`.
- **One boot of the reference kernel did not finish** in an earlier run and
  the rig recorded the twenty seven missing samples instead of hiding them.
  A repeated run completed all thirty iterations, so it was a flake. Both
  runs are in `bench/results/anomaly/` and `bench/results/repeat/`.
- **Under KVM, three rows that Rabbit won under emulation are losses**: the cost
  of a fault in memory with 4 KiB pages (0.73 times), with 2 MiB pages (0.76
  times), and the slowest fault of 4 KiB (0.52 times). The last one got worse with
  the changes that improved the others, from 42 to 80 us, and is published with
  them.
- **Rabbit did not save the vector registers on a thread switch**, and the first
  run of the model under KVM ran different instructions on the two kernels. Both
  were found by the run under KVM, fixed, and are in `bench/results/kvm/`.
- **The first reference image could not be asked for large pages at all**:
  `madvise(MADV_HUGEPAGE)` returned `EINVAL`, because that advice is only
  valid when the kernel is built with transparent huge pages. The workload
  reports what the kernel answers, with `MADV_NORMAL` as the control, so the
  difference was found by a probe and not by reading a configuration file.

## Threats to validity

- **The emulated datasets describe an emulator.** Every absolute number of them
  is an emulator's. The run under KVM showed that the ratios are not preserved:
  advantages of 1.3 to 123 times became 1.2 to 2.3 times, and three rows
  reversed. The KVM column is one host and one processor model, and the
  `Skylake-Client` model of the guest is not the processor of the host.
- **The measurement variance under emulation is large**, up to a factor of
  two for the inference timings, and it is larger than the difference
  between the kernels there.
- **The clock source differs.** The reference kernel reads the time stamp
  counter through the vDSO, Rabbit through a system call, which costs
  Rabbit one system call per measurement point. The measurements that
  timestamp every sample are biased against Rabbit.
- **One processor, 512 MiB.** A server that batches requests is not that.
- **The runtime is deliberately small.** It is a matmul in plain Rust with no
  BLAS, with a SSE2 path and an AVX2 and FMA path that it chooses at run time by
  asking the processor, so that the comparison is about the kernel. The choice
  has a consequence: a kernel that does not enable AVX runs the other path, as
  Rabbit did until the run under KVM showed it. The absolute tokens per second
  are not what a real inference stack would reach.
- **The workload is ours.** It measures the operations the kernel does while
  serving a model, not the model.

## Reproducing it

```sh
# the kernel and the runtime
make build
make run                      # boots and prints the memory map and the ticks
make run-infer                # boots with the inference runtime

# the comparison
bench/prepare-mainline.sh     # on a Linux host: the reference image
bench/mkinitramfs.sh
python3 bench/run.py \
    --rabbit "$(make -s print-kernel-path)" \
    --mainline ~/rabbit/artifacts/vmlinux \
    --mainline-variant "nomitig=mitigations=off" \
    --out bench/results

# the checkpoint, verified
bench/fetch-model.sh ~/rabbit/artifacts/model-instruct

# the agent
make agent
EXTRA_DIR=~/rabbit/artifacts/model-instruct \
    bench/mkinitramfs.sh ~/rabbit/artifacts/agent.cpio rabbit-agent/rabbit-agent.elf
python3 bench/run.py \
    --rabbit "$(make -s print-kernel-path)" \
    --mainline ~/rabbit/artifacts/vmlinux \
    --initrd ~/rabbit/artifacts/agent.cpio --memory 1024M \
    --only agent-steps,agent-tokens,agent-seconds,agent-step-ms \
    --out bench/results/agent

# the oracle for the runtime
python3 bench/reference/reference_tokens.py --out reference.json

# the vector kernels of Q8 and Q4 on every path, in the guest
make matvec-check
make matvec-check-run MATVEC_CPU="Skylake-Client,-avx2,-fma" MATVEC_REQUIRE="scalar sse2"

# the real checkpoint on every path, on an x86_64 host with AVX2 and FMA. The
# directory holds model.safetensors and config.json at the revision and with the
# digests of bench/reference/reference.json
RABBIT_INFER_REFERENCE_DIR=<directory> cargo test --release \
    --manifest-path rabbit-infer/Cargo.toml --target x86_64-unknown-linux-gnu \
    --target-dir ~/.cache/rabbit/target/infer-host \
    --test real_checkpoint_paths -- --ignored --nocapture

# tokens per second per path, on a host with KVM (see bench/kvm/README.md)
bench/kvm/paths.sh --accel kvm
```

Every assertion in the continuous integration runs the kernel and checks the
serial log, so the claims in this document are checked on every push.

## What comes next

- **The fault in memory, and what it costs per page.** It is the largest loss left
  under KVM, 0.73 times, and 2000 cycles per page of it are not accounted for. A
  host that exposes the counters of the guest, or a profiler inside the guest, would
  say where they go.
- **A faster Q4 kernel.** On AVX2 it is slower than the Q8 one although it reads
  half the bytes, so it is bound by the unpacking of the nibbles and not by the
  memory; a kernel that unpacks fewer bytes per weight, or that keeps the nibbles
  packed longer, is the next step of the vector work.
- **Real hardware.** The numbers under KVM are one virtualised processor. A
  physical machine booting Rabbit is the next rung of the roadmap; UEFI, an
  initramfs and an NVMe disk already work in QEMU, and the owner has no machine
  yet. The [decision on an accelerator](docs/ACCELERATOR.md) waits for one too.
- **A scheduler with a better tail, and more than one processor.** A server
  that batches requests lives on the latency of the tail. The kernel starts
  more processors since M9, but every dataset published here is one
  processor.
- **The same method applied to a real serving stack**, with a model that is
  actually used, rather than one that is served to see what it costs.

## The method, for anyone else

The kernel was written with the assistance of an AI agent, against milestones
whose exit criteria are machine checked: a serial log that has to contain
exact lines, a unit test on the host, a row in the benchmark data. The
design decisions, the criteria and the verification belong to a human; the
code was written by an agent against them.

That is the part that may be worth copying. "How much of an operating system
can be written this way, and how do you know it works" is a question worth an
answer, and this repository is one answer to it, with the losses published
next to the wins.
