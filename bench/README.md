# The Rabbit benchmark rig

This directory compares Rabbit with mainline Linux under identical conditions:
one workload binary, one initramfs, one QEMU configuration, and only the kernel
image differs. It exists to publish reproducible relative numbers, not to claim
that either kernel is faster on real hardware.

## Quick start

Build the kernel and the workload, then run the Rabbit side alone:

```sh
make build
make bench
bench/mkinitramfs.sh
bench/run.py --rabbit-only
```

`run.py` builds the initramfs itself when `bench/initramfs.cpio` is missing. The
Rabbit image defaults to `make -s print-kernel-path`, so the shortest form is:

```sh
bench/run.py --rabbit-only
```

When the mainline image exists, pass both kernels:

```sh
bench/run.py --rabbit target/.../rabbit-kernel --mainline /path/to/bzImage
```

The reference image has to carry the Xen PVH note, or QEMU refuses a 64-bit
ELF kernel. `bench/prepare-mainline.sh` builds one with `CONFIG_PVH=y`.
It builds the tag of `LINUX_REF`, `v7.3` by default, with the virtio network
driver, which the measurements of the agent against the network need. The
datasets published before this were built without asking for that driver.

The methodology requires the mitigation configuration of the reference kernel
to be published next to the default one, so add it as a variant:

```sh
bench/run.py --rabbit target/.../rabbit-kernel \
             --mainline artifacts/vmlinux \
             --mainline-variant "nomitig=mitigations=off"
```

A default mainline kernel reloads CR3 on every system call to isolate the
page tables. Under emulation that flush invalidates the translator cache and
inflates the cost of a system call by two orders of magnitude, which says
nothing about the kernel. The variant disables the mitigations on the
reference side, which is the fair comparison against a kernel that never
implements them.

Every run writes into `bench/results/` by default (or `--out DIR`):

```text
rabbit.csv        one row per sample of the Rabbit run
rabbit.log        the serial log of the Rabbit run
rabbit.qemu.log   what the emulator said, kept for the runs that fail
mainline.csv       the same for mainline, when it was run
mainline.log
summary.csv        median, p99 and standard deviation per workload
summary.json       the summary plus the run metadata
```

## The model and the agent

The rig also measures the runtime and the agent, with an initramfs that
carries the checkpoint:

```sh
bench/fetch-model.sh ~/rabbit/artifacts/model-instruct
make agent
EXTRA_DIR=~/rabbit/artifacts/model-instruct \
    bench/mkinitramfs.sh ~/rabbit/artifacts/agent.cpio rabbit-agent/rabbit-agent.elf
bench/run.py --rabbit target/.../rabbit-kernel \
             --mainline artifacts/vmlinux \
             --initrd ~/rabbit/artifacts/agent.cpio --memory 1024M \
             --only agent-steps,agent-tokens,agent-seconds,agent-step-ms
```

The agent prints one line per step and one summary line, and the rig turns
them into four measurements: the steps the loop took, the tokens the model
generated, the seconds the run lasted, and the milliseconds of a step. The
initramfs of the agent carries 270 megabytes of weights, so the guest needs
at least a gigabyte of memory.

The agent runs no tool where nothing enforces its policy, and the reference
Linux is built without Landlock. The rig passes `-- --allow-unenforced` to the
agent on the mainline kernels only, so the agent goes on there with no limit on
its tools and says so on an `AGENT WARNING` line. It does that for the agent
round trip (`agent-net`, `agent-http`) and, for an archive given with
`--initrd`, when `--only` names an `agent-` row.

### The quantized checkpoint

The runtime carries a quantized checkpoint of the same model. The tool writes
it, and the rig boots it next to the floating point one:

```sh
cargo run --release --manifest-path rabbit-infer/Cargo.toml \
    --bin rabbit-infer-quantize -- \
    --in ~/rabbit/artifacts/model --out ~/rabbit/artifacts/model-q4

# One archive per checkpoint: the runtime opens /model.safetensors under the
# root, so the quantized archive replaces the weights and keeps the rest.
make infer
EXTRA_DIR=~/rabbit/artifacts/model \
    bench/mkinitramfs.sh ~/rabbit/artifacts/float.cpio rabbit-infer/rabbit-infer.elf
EXTRA_DIR=~/rabbit/artifacts/model-q4 \
    bench/mkinitramfs.sh ~/rabbit/artifacts/quant.cpio rabbit-infer/rabbit-infer.elf

bench/run.py --rabbit-only \
    --initrd ~/rabbit/artifacts/float.cpio \
    --initrd-quant ~/rabbit/artifacts/quant.cpio \
    --only infer-ttft,infer-tps --memory 1200M
```

`--initrd-quant` boots the same image a second time with the quantized archive
and records `infer-quant-ttft`, `infer-quant-tps`, `boot-quant-seconds` and
`boot-quant-rss-mb` next to the floating point rows of the same CSV. `boot-rss-mb`
is the resident memory of the QEMU process, so the pair shows what the format
saves in the guest.

The quantized rows exist only when the option is given, so a run without it
does not report them as missing.

## What an archive holds

`bench/initramfs-entries.py` prints every entry of an archive with its type,
its mode and, for a device, its major and minor numbers:

```sh
python3 bench/initramfs-entries.py bench/initramfs.cpio
```

It exists because of a failure that cost an afternoon: the archive was built
by a `cpio` that writes the name of an entry without the leading `./`, the
patch that turns the two empty files into device nodes did not match, and
`/dev/console` stayed a plain file. The program of the guest then wrote its
output into a file that nobody read, and the run looked like a guest that
says nothing. The rig now refuses an archive whose console is not the
console device, and this tool shows what the archive really holds.

## QEMU configuration

Both kernels always run with the same flags:

```text
-M q35 -cpu Skylake-Client -smp 1 -m 512M
-kernel <image> -initrd bench/initramfs.cpio
-append "console=ttyS0"
-display none -monitor none -no-reboot
-serial file:<log>
-device isa-debug-exit,iobase=0xf4,iosize=0x04
```

- `-cpu Skylake-Client` is fixed. `-cpu host` changes between machines and
  invalidates the comparison.
- One vCPU and 512 MiB are what every published dataset uses. The kernel
  starts more processors since M9, but no multi-processor dataset is published,
  and a multi-vCPU mainline run would measure a different machine.
- `-append "console=ttyS0"` is needed by mainline; Rabbit ignores the command
  line.
- The initramfs is an uncompressed `cpio` `newc` archive. Mainline accepts it
  directly and Rabbit parses the same bytes, so no decompressor is involved.
- `--accel` selects `tcg` (default), `kvm` or `hvf`. Both kernels use the same
  accelerator in a run, and `summary.json` records which one it was.
  `kvm` is refused up front on a host that cannot run it.
- `--cpu` names the CPU model of the guest, `Skylake-Client` by default and the
  same for both kernels. `host` is refused. `summary.json` records the model and
  the CPU of the host.
- `--no-build` builds nothing and measures the `--rabbit` image and the `--initrd`
  archive as given, which a host without a toolchain needs. It refuses the network
  measurements. The session of issue 10 is in `bench/kvm/`.

## The workload

`rabbit-bench` is a static Rust binary for `x86_64-unknown-linux-musl`. It is
packed twice into the archive, at `/bench` (the name Rabbit prefers) and at
`/init` (the name mainline runs as PID 1). The bytes are identical, so neither
kernel needs a special path. The archive also carries `/dev/console` and
`/dev/null`: mainline opens the console before it execs `/init`, and a kernel
that boots an initramfs does not mount devtmpfs on its own, so those nodes must
come from the archive or the workload would run without descriptors 0 to 2.
`mkinitramfs.sh` creates them as empty files and rewrites their mode and device
numbers in the finished `newc` archive, because creating a device node needs
root on both macOS and Linux.

There is one measurement more, and it is not made by that binary: the round
trip over the network. The program of `rabbit-netclient/` opens a socket of
the ABI, sends a datagram to a server on the host and waits for the answer,
and the rig records the time it took. The server binds a port the kernel of
the host chooses, so two runs never collide, and the port reaches the guest
through `/net.conf` in the initramfs, because neither kernel passes arguments
to the program it runs. The line of the program has a fixed shape:

```text
NET OK rt=599 retries=3 answer=ping-0
```

and a failure says where it failed:

```text
NET FAIL stage=warmup retries=646163 error=no answer
```

The same exchange over a stream is the row `net-stream`. Its program is
`rabbit-netstream/`: the same shape of binary and the same archive layout, one
stream socket of the ABI instead of a datagram socket, and one request per
sample. The server of the host answers on a stream with the bytes it received,
so the line of the program reports what it compared:

```text
NET STREAM OK rt=1442 retries=0 answer=stream-0
```

The rig boots each client the same number of times with the same QEMU flags, so
`net` and `net-stream` are two rows of one table measured under one
configuration. Both are `us/roundtrip`, and a boot that produced no answer keeps
its missing samples with the reason, exactly like the datagram.

The binary runs eight measurements, prints one `RESULT <workload> <value> <unit>`
line per measured quantity and sample, and ends with `BENCH DONE`. The rig
adds eight more rows of its own, taken from the emulator rather than from the
guest: the time to the first token and the tokens per second of the runtime,
the four measurements of the agent loop, and the wall clock and the resident
memory of the whole boot.

| Workload | What it measures | Unit |
|---|---|---|
| `syscall` | A tight `getpid` loop: system call entry and return | ns per call |
| `mmap` | `mmap` an anonymous region, touch every page, `munmap` | ns per MiB |
| `weights` | Map a large fixed region and touch every page | ns per MiB |
| `weights-tail` | The slowest single page of the `weights` sample | ns per page |
| `weights-huge` | The same region, asked for 2 MiB pages with `madvise` | ns per MiB |
| `weights-huge-tail` | The slowest single page of the `weights-huge` sample | ns per page |
| `futex` | Two threads ping-pong through one futex word | ns per round trip |
| `threads` | Four threads doing fixed arithmetic, spawn to join | ns for the whole run |

The `huge` variant asks the kernel for large pages with `madvise` and prints
the answer of the kernel to the advice, so a kernel without large pages says
so instead of being measured on something else.

`weights` stands in for faulting model weights in, which is the kernel cost that
dominates loading a model. The operation benchmark does not read a file, so the
proxy is the anonymous equivalent (the file backed case is measured by the
inference dataset): a 256 MiB region mapped with `MAP_FIXED` at a fixed
address, with one byte read and written in every 4 KiB page. It is a proxy, not
a file-backed load, and the numbers have to be read as such. The region takes
half of the 512 MiB guest: the full 512 MiB cannot be faulted in when the kernel
and the initramfs live in the same memory.

Both kernels fault the region lazily, so the comparison is like for like: the
mapping reserves address space and the frames arrive when the program touches
them. `weights-tail` records the slowest single page of the walk, which is the
tail a server has to keep inside its latency budget. Every `weights` sample
prints both lines.

Threads are created with a direct `clone` system call, not `std::thread`, so
the binary runs on both kernels: Rabbit implements the sharing flags the
workload passes, and mainline implements all of them.

Every workload prints a line even when the kernel refuses a call. A failure
looks like:

```text
RESULT syscall ERR -38
```

The number is the negated Linux error number. The harness stores it in the
`error` column with `status=error`; nothing is discarded or retried. A sample
that never printed because the guest died is recorded as `status=missing`.

The sample counts are fixed in the binary: 30 samples for each of `syscall`,
`mmap`, `futex` and `threads`, 20 000 `getpid` calls per syscall sample, four MiB
per mmap sample, eight futex round trips per sample, and 200 000 arithmetic
steps per worker thread. `weights` prints five samples instead, because one
sample already touches 65 536 pages and five of them finish in a few seconds
under TCG; the harness knows the expected count per workload. They are large
enough to dominate the clock and small enough to finish in a few seconds under
TCG.

## Reading the CSV

`rabbit.csv` and `mainline.csv` have one row per sample:

```text
kernel,workload,iteration,value,unit,status,error
rabbit,syscall,0,421,ns/op,ok,
rabbit,mmap,0,18234,ns/MiB,ok,
```

- `value` is empty for `error` and `missing` rows.
- `iteration` counts from zero inside each workload.
- `status` is `ok`, `error` or `missing`.
- `error` holds the negated Linux error number of an `error` row.

`summary.csv` has one row per kernel and workload with `samples`, `errors`,
`missing`, `median`, `p99` and `stddev`. `p99` is the nearest-rank 99th
percentile and `stddev` is the population standard deviation. `summary.json`
adds the QEMU version, the host, the SHA-256 of both kernel images and of the
initramfs, the exact command line of each run, the accelerator and the start
time.

## What the numbers mean

The comparison is between two kernels running the same binary under the same
emulation. It is not a comparison between a kernel and a distribution, and it
does not predict the performance of either on real hardware.

A host without hardware acceleration runs QEMU in TCG mode. Every guest
instruction, including every system call trap, is translated, so absolute
numbers describe the emulator. A TCG run still supports a relative statement
because both kernels see identical emulation. `summary.json` records the
accelerator, and the report must state it.

The boot is timed and recorded, as `boot-seconds` and `boot-rss-mb`, but it is
not a comparison of the kernel alone: the two kernels reach the first result
by different paths, and the reference kernel panics when its PID 1 leaves.
The number is published with that caveat, next to the measurements that are
comparisons.

## The policy

`bench/policy/` holds the scripts of the policy dataset in `bench/results/policy/`:
the raw lines of the adversaries on Rabbit and on Linux, cut from a CI log by
`extract_ci_log.py`, and the table that `build_table.py` derives from them. Its
README says where each line comes from and what is not in the log.
