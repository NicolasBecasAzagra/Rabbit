# The KVM session

Issue 10, closed by the data in `bench/results/kvm/`: the rig run with `--accel kvm`
on a host with `/dev/kvm`, and a table with two columns, one under emulation (a relative comparison) and one under
KVM (the only one that can support a statement about wall clock time).

This directory holds the scripts of that session. Nothing in it spends money by
itself: `run-session.sh` runs on the rented host once the owner has started it,
and it never powers the machine off.

| file | where it runs | what it does |
|---|---|---|
| `bundle.sh` | the machine with the toolchain | packs the rig at a commit, the kernel images, the three archives and `SHA256SUMS` into one tar |
| `preflight.sh` | the rented host, first | refuses a host without VT-x or AMD-V, without a usable `/dev/kvm`, that is itself a virtual machine, with a damaged bundle, or where the Rabbit kernel does not boot under KVM |
| `run-session.sh` | the rented host | the preflight, `host-info.txt`, then the datasets `operations`, `inference` and `agent`, with a time budget |
| `build_table.py` | the machine of the owner | derives `rows.csv` and `ratios.csv` from pairs of datasets, one under TCG and one under KVM |
| `repeat.sh` | the rented host | repeats the session for one or more guest CPU models, each repetition in its own directory |
| `paths.sh` | the rented host | tokens per second per code path and per weight format, one boot per run, with the path asked for in `/infer.path` |
| `paths.py` | the rented host (`paths.sh` calls it at the end); the owner can rerun it later on a copy of the directory | derives `runs`, `table` and `ratios` from the logs of `paths.sh`, counting each run under the path the guest reported |
| `qwen3.py` | the rented host (`run-session.sh qwen3` calls it); `--dry-run` and the rehearsal also on the machine of the owner | the Qwen3-1.7B session of issue 31, one time boxed step after another |
| `stages.py` | the machine of the owner | derives the progress of the kernel, stage by stage, from the runs of `bench/results/kvm/stages/`, and refuses a stage that does not match its manifest |

## What is measured

| dataset | initramfs | memory | workloads | emulated side |
|---|---|---|---|---|
| `operations` | `ops.cpio` | 512M | the operation workloads and the boot rows | `bench/results/vps-1cpu/` |
| `inference` | `infer.cpio` | 1024M | `infer-ttft`, `infer-tps` | `bench/results/inference-native/` |
| `agent` | `agent.cpio` | 1024M | the agent rows | `bench/results/agent/` |

The network rows are not part of the session. Each of them builds a client and an
archive that carries the port of the run, so they need the toolchain on the host,
and `--no-build` refuses them.

## Rules the data follows

* Every dataset carries `accel` in `summary.json`, and `build_table.py` refuses a
  column whose metadata does not say the mode of that column.
* The guest CPU is `Skylake-Client` unless the preflight shows that QEMU cannot
  present it. `--cpu host` is refused. The model used, the host CPU and the
  warnings of QEMU (`*.qemu.log`) are published with the data.
* A ratio above 1 means Rabbit is better. A ratio below 1 is a loss and stays in
  the table. When the direction of a ratio changes between the two modes, the
  `direction` column says `reverses`, and README, REPORT, the website and the
  issues are updated with it.
* A host that is itself a virtual machine fails the preflight: the number would
  be nested virtualisation and not bare metal.

## The session, in order

On the machine with the toolchain, from a clean checkout:

```sh
bench/kvm/bundle.sh KERNEL VMLINUX OPS_CPIO INFER_CPIO AGENT_CPIO rabbit-kvm.tar
scp rabbit-kvm.tar USER@HOST:                 # key based SSH only
```

On the rented host:

```sh
sudo apt-get update && sudo apt-get install -y qemu-system-x86 python3
tar -xf rabbit-kvm.tar && cd rabbit-kvm
sh bench/kvm/preflight.sh                      # stop here if it says FAILED
bench/kvm/run-session.sh                       # MAX_MINUTES=150 by default
```

Back on the machine of the owner:

```sh
scp USER@HOST:rabbit-kvm/results/kvm-*.tar.gz .
# unpack it into bench/results/kvm-<date>/, then
# several runs of one dataset are merged: list them all after the emulated one
python3 bench/kvm/build_table.py --out bench/results/kvm-<date> \
    --pair operations=bench/results/vps-1cpu,RUN1/operations,RUN2/operations \
    --pair inference=bench/results/inference-native,RUN1/inference,RUN2/inference \
    --pair agent=bench/results/agent,RUN1/agent,RUN2/agent
```

Destroy the server in the panel of the provider when the tar is on your machine,
and check that it no longer runs.

## Rehearsal without paying

`ACCEL=tcg bench/kvm/run-session.sh` runs the whole script on any Linux host with
QEMU, skips the KVM preflight and writes datasets that say `tcg`. It is the way
to check the script before the paid host exists. The tests of the table run with
`python3 -m unittest discover -s bench/kvm`.

## The code paths and the weight formats

`paths.sh` measures the tokens per second of the runtime for each of the three
code paths (`scalar`, `sse2`, `avx2`) and each of the three weight formats
(`bf16`, `q8`, `q4`), so that one rental day can produce the dataset of issue 29.
For each cell it builds an initramfs with the model staged as `/model.safetensors`
and the word of the path in `/infer.path`, and boots the Rabbit kernel `--reps`
times (5 by default) with the QEMU recipe of `bench/run.py`: `-enable-kvm` under
KVM, `-cpu Skylake-Client` unless `--cpu` says otherwise (`host` is refused),
`taskset -c 2,3`. `--accel kvm` is checked by `run.check_kvm_host()`, the same
function as the rig, and is refused on a host that cannot run it. With
`--mainline BZIMAGE` the avx2 archive of each format is booted on the mainline
image too (with `mitigations=off`, as in the datasets; `--mainline-append` changes
it), which gives the ratio between the two operating system kernels. The runs are
interleaved (repetition, format, path), so a drift of the host is spread over
every cell.

Without `/infer.path` the runtime prints one extra line, `INFER path_limit none`,
on every run, and nothing else changes: the limit stays off. With it, the runtime
limits the path of the three products to the word and prints
`INFER path_limit` (what was asked) and, further on, `INFER path` (what will run). A processor
that lacks the path lowers it, and an unknown word stops the run with
`INFER error unknown path`. The tables use the `INFER path` line.

On the machine with the toolchain (`make infer`, `bench/fetch-model.sh`, the
quantizer for `DIR-q8` and `DIR-q4`, the kernel images from the session bundle):

```sh
tar -cf paths-kvm.tar --exclude=bench/results bench rabbit-infer/rabbit-infer.elf COMMIT \
    -C ~/rabbit artifacts/model-instruct artifacts/model-instruct-q8 \
    artifacts/model-instruct-q4 artifacts/rabbit-kernel artifacts/vmlinux
```

On the rented host, after `preflight.sh` passed (no toolchain is needed: the
archives are built by `bench/mkinitramfs.sh`, which needs `cpio` and `python3`):

```sh
bench/kvm/paths.sh --model artifacts/model-instruct --accel kvm \
    --infer rabbit-infer/rabbit-infer.elf --rabbit artifacts/rabbit-kernel \
    --mainline artifacts/vmlinux --out results/paths-kvm --memory 1024M
```

Without `--out` the run goes to `$PATHS_OUT/paths-<UTC timestamp>`, with
`PATHS_OUT` defaulting to `$HOME/.cache/rabbit`, outside the tree so the repository
stays clean. A relative `--out` resolves from the root of the repository.

Disk: each of the nine archives embeds its own copy of the weights, and
`bench/mkinitramfs.sh` makes one transient copy of the model it is packing in
`TMPDIR`. With the 135M checkpoint (`model.safetensors` of 269 MB for `bf16`, about
143 MB for `q8` and 76 MB for `q4`) the archives are 3 x (269 + 143 + 76) = about
1.5 GB, and with the transient copy and the logs the run needs about 1.8 GB free
under `--out`. The script computes the same figure from the sizes of the model
files and `df`, and stops before building anything, with the numbers, if the disk
is smaller; `TMPDIR` is checked for the transient copy alone. `--keep-archives`
keeps the 1.5 GB after the run.

Before the first boot the script checks the core list once (`taskset -c 2,3 true`
under KVM on Linux) and stops if the host lacks those cores. It records the CPU
governor in `host-info.txt`. Under KVM with a governor other than `performance` it
does not refuse: it warns on stderr, writes `governor_warning=yes` in every row of
`index.csv`, and `paths.py` carries the caveat in the note of every row of the table
and at the head of `tables.md`.

The exit status of `paths.sh` is nonzero when no run counted or any cell of the
table has no counted run (`paths.py` reports `counted X of Y runs`); the tables are
written all the same.

Expect nine boots per repetition of Rabbit plus three of mainline, sixty in all
with five repetitions. The time per boot has not been measured under KVM; plan an
hour as an estimate and let the first run replace it. Nothing is powered off.

| file in `--out` | what it is |
|---|---|
| `meta.txt`, `host-info.txt` | mode, guest CPU, host CPU, QEMU, the sha256 of the kernels and of the runtime |
| `commands.txt` | the exact QEMU command of every run |
| `logs/*.serial.log`, `logs/*.qemu.log` | what the guest and the emulator said, one pair per run |
| `index.csv` | what `paths.sh` ran: format, requested path, kernel, repetition, QEMU status, outcome, `governor_warning`. The outcome is `finished` (`INFER OK` seen; QEMU was stopped by the script, status `stopped`, or the guest left by itself and the debug-exit status stays), `failed` (`INFER ERR` or `INFER error`), `exited` (QEMU ended with no marker, a real exit whose status says why) or `timeout` |
| `runs.csv` | per run: reported path (`not reported` when the guest printed no `INFER path`), `INFER path_limit`, weights, ttft, tok/s, tokens, golden check, `reference_match` (true, false or unknown, from `INFER golden ... match=`), `mismatch` (the reported path or `path_limit` differs from the request), why a run does not count |
| `table.csv`, `ratios.csv`, `tables.md` | median, min..max, ttft and `reference_match` per cell; path against scalar per format (above 1 is faster); Rabbit against mainline on avx2 |

Under `--accel tcg` the same files carry `-emulator-not-a-speed` in their names and
the header of `tables-emulator-not-a-speed.md` says it. A TCG rehearsal proves
the machinery and nothing about speed: never quote it as a rate.

What each table can and cannot support:

* The path against scalar says what the vector kernels of the runtime are worth for
  one format on this host. It is a statement about the runtime, not about the
  operating system, and it does not count for the stop rule of the fair comparison
  of Rabbit with mainline.
* Rabbit against mainline on the same path and format is the comparison of the two
  operating system kernels with the runtime held fixed. It is valid only when both
  report the same path; otherwise the row says `not comparable`.
* If the decode is bound by the bandwidth of memory the avx2 paths may tie with
  sse2, and a q4 copy may gain more from its size than from its kernel. A tie is
  a result, and the `reading` column calls it so when the ranges of the runs
  overlap (with fewer than three runs it gives no reading).
* Everything is one host, one guest CPU model and one virtual processor.

What the first KVM run must also do, with the real checkpoint and not the small
CI model: compare the greedy tokens of every path and format against
`bench/reference/reference.json` (the `tokens` column of `runs.csv` against
`new_tokens`), because the speed of a path that decodes other tokens is not a speed
of the same work. For `bf16` the runtime also prints `INFER golden`, and the
`golden` and `reference_match` columns carry it. The comparison with the float
reference is information, not a condition: the runtime exits with status 1 and
prints `INFER ERR runtime: generated tokens differ from the reference` after the
speed lines when the tokens differ from it, which is expected for q4 (see
`REPORT.md`, "Results: quantization") and is a statement about the quantization,
not about the path. What decides is whether a run does the same work as the others
of its format. A run counts when (a) the guest reported its path, (b) it printed
`INFER ttft_ms` and `INFER tok_per_s`, (c) the timeout did not kill it, (d) its
`INFER tokens` equal those of the scalar path of the same format (taken from the
counted scalar runs of that format) and (e) it printed no `INFER ERR` or
`INFER error` line other than that reference mismatch; a nonzero exit status alone
does not exclude it. A run whose tokens differ from the scalar path is listed under
"Runs that do not count" with the reason `tokens differ from the scalar path`. If
the scalar runs of a format disagree with each other, the cells say
`scalar runs disagree` and none of that format counts; if a format has no counted
scalar run, the others count and the cells say `no scalar reference`. The
checkpoint has to be the one that `reference.json`
names (`bench/fetch-model.sh` fetches the Instruct variant by default, so check the
revision), and a quantized format that differs from the reference has to be
explained by the quantization, not hidden.

```sh
python3 - results/paths-kvm/runs.csv <<'PY'
import csv, json, sys
want = " ".join(map(str, json.load(open("bench/reference/reference.json"))["new_tokens"]))
for r in csv.DictReader(open(sys.argv[1])):
    print(r["format"], r["requested"], r["reported"], r["kernel"], r["rep"], r["tokens"] == want)
PY
```

The tests of the deriver run with `python3 -m unittest discover -s bench/kvm`.

## The Qwen3 session

Issue 31: Qwen3-1.7B in the Q8 format on Rabbit under KVM, its weights mapped
with large pages and locked, and the agent probe of issue 14. One session on one
rented host. It ran once, on 2026-12-13, and
[its results](../results/qwen3-kvm/README.md) took a few minutes of session time.
The durations and sizes in this section are the estimates and time boxes written
before that run.

### What the owner does

1. Rent a bare metal x86_64 host with KVM, like the Scaleway Elastic Metal of the
   earlier sessions (Ryzen 5 PRO 3600). It needs VT-x or AMD-V with `/dev/kvm`,
   not a virtual machine, Ubuntu 24.04 (QEMU 8.2 and Python 3.12), at least 8 GB
   of memory and 25 GB of free disk. Take 16 GB or more: below 12 GB the PyTorch
   reference falls back to `bfloat16` and the probe, in `float32`, may not fit.
2. Put it in `~/.ssh/config` under the alias `baremetal` (key based SSH only) and
   say that it is up.
3. When the session ends and the results are on your machine, delete the server
   in the panel of the provider and check that it no longer runs. Nothing powers
   it off.

### What runs

On the machine with the toolchain, from a clean checkout:

```sh
make build        # kernel, runtime, and the static x86_64 quantizer and decoder
M=$HOME/.cache/rabbit/target/infer/x86_64-unknown-linux-musl/release
make agent
bench/kvm/bundle.sh qwen3 "$(make -s print-kernel-path)" rabbit-infer/rabbit-infer.elf \
    $M/rabbit-infer-quantize $M/rabbit-infer-golden rabbit-agent/rabbit-agent.elf \
    $HOME/.cache/rabbit/rabbit-qwen3.tar
scp $HOME/.cache/rabbit/rabbit-qwen3.tar baremetal:
```

On the host. The session runs under `nohup`, so a dropped connection does not
end it:

```sh
sudo apt-get update && sudo apt-get install -y qemu-system-x86 python3 python3-venv cpio curl \
    git build-essential flex bison libssl-dev libelf-dev bc
# A new server resynchronises its disks for hours, which disturbs the numbers.
# This stops it until the next boot; the server is deleted after the session.
echo frozen | sudo tee /sys/block/md1/md/sync_action
mkdir -p ~/qwen3 && tar -xf rabbit-qwen3.tar -C ~/qwen3 && cd ~/qwen3/rabbit-kvm
# The reference kernel, outside the session: about 15 minutes, not measured yet.
LINUX_TREE=~/linux sh bench/prepare-mainline.sh ~/qwen3/rabbit-kvm/artifacts
nohup bench/kvm/run-session.sh qwen3 > session.log 2>&1 &
tail -f session.log
```

Never run `rabbit-infer.elf` on the host itself: it asks the machine to power off
when it leaves, and as root the host does. The native decode of the session is
`rabbit-infer-golden`, which does not.

| step | what it does | estimate | time box |
|---|---|---|---|
| `preflight` | KVM, the tools, CPUs 2 and 3, memory, disk, QEMU version, the initrd limit of QEMU, a boot | 1 min | 10 min |
| `hostinfo` | `host-info.txt` and the digests of the programs | 1 min | 2 min |
| `model` | `bench/fetch-qwen3.sh`, about 4.1 GB, every file verified | 2 to 10 min | 60 min |
| `quantize` | Q8 twice, the second over the first; the two SHA-256 have to be equal | 3 to 10 min | 40 min |
| `native` | `rabbit-infer-golden` decodes eight tokens after three prompts and keeps the logits | 1 to 5 min | 30 min |
| `initramfs` | the archive, with the native tokens of the first prompt in `config.json` | 2 to 5 min | 15 min |
| `boots` | five boots with `-m 6G`, `-cpu Skylake-Client`, `taskset -c 2,3` | 5 to 15 min | 15 min each |
| `venv` | `torch==2.9.1` (CPU wheels) and `transformers==4.57.6` | 3 to 5 min | 20 min |
| `torch` | reference logits on the same tokens against the native Q8 logits | 3 to 10 min | 40 min |
| `probe` | `bench/reference/agent_probe.py`, in float32 and with its eight bit rounding | 10 to 30 min | 60 min for both |
| `agent-archive` | the agent with the Q8 files, their merges and the endpoints | 2 to 5 min | 15 min |
| `agent` | the agent on Rabbit, mainline and mainline with mitigations off, three times; not measured yet | 15 to 30 min | 60 min |

In all about 30 to 90 minutes. The worst case is 150 minutes: one deadline covers
the whole session, `MAX_MINUTES=N` or `--max-minutes N` changes it, and the time
boxes, which add up to almost 6 hours, are cut by what is left of it. At the
deadline the running command is stopped, the boots and steps that did not start
are not run, and the logs written so far are packed, which takes seconds more.
The time to set up the host and copy the files is outside it. A step that fails or runs out of time keeps the
logs of the earlier ones, the steps that need it are skipped, and the results are
packed. Running the command again makes a new results directory and reuses the
verified download. `--dry-run` prints every command and runs nothing.

Disk: 4.1 GB of checkpoint, 1.8 GB of Q8 (twice that while the second conversion
writes), an archive of 1.8 GB (about 5.5 GB while it is built) and about 2 GB of
Python packages: about 13 GB at the peak. The agent archive adds about 4 GB
and the tree of the reference kernel a few more. Memory: the guest has 6 GiB and the
weights take twice their size in it, once in the archive and once in the large
pages.

### How the results come back

```sh
scp 'baremetal:qwen3/rabbit-kvm/bench/results/qwen3-kvm/*.tar.gz' .
tar -xzf <UTC timestamp>.tar.gz -C bench/results/qwen3-kvm/     # in the checkout
```

Before they are packed, the home directory is written as `~` in every file, the
tar carries no owner and `uname` is run without the host name. git ignores
`bench/results/qwen3-kvm/`: read the files, then remove that line of `.gitignore`
to publish them.

| file | what it is |
|---|---|
| `steps.csv`, `logs/` | status, seconds and log of every step |
| `preflight/`, `host-info.txt`, `binaries.sha256`, `pip-freeze.txt` | what the numbers were produced on |
| `quantize-*.txt`, `q8-*.sha256` | the two conversions |
| `native-decode.txt`, `prompts.txt`, `guest-config.json` | the golden tokens and what the guest was given |
| `boot-*.serial.log`, `boots.csv`, `summary.csv` | per boot: exit status, load time, tokens, time to first token, tokens per second, pin, large blocks and large pages, resident and free bytes; then median and range of the boots that count |
| `torch.json` | per step: first choice of each side, rank, logit differences, cosine, divergence |
| `probe-q0.*`, `probe-q8.*` | the transcript and the outcome of the probe |

A boot counts when QEMU left with status 33, the log has `INFER OK`, the tokens
equal the native ones and `large_blocks` is above zero. `large_blocks` is what
the pin asked for; `file_large_pages` is what the kernel gave. `ttft_ms` does not
include the load: the runtime checks every quantized block when it binds the
model, which fills the large pages before its clock starts. `load_s`, on the clock
of the host with a resolution of about 0.2 s, covers it, from the first line of
the runtime to the pin. `resident_bytes` is the memory of the program and leaves
out the original of the weights in the initramfs. The tokens per
second cover seven tokens, which is what a guest without arguments generates.
`torch` compares a Q8 decode with a floating point reference, so a difference is
expected; the step fails below half equal first choices, a floor for a broken
decoder and not a statement of accuracy.

What the session does not cover:

* The probe is the host side one: PyTorch runs the checkpoint, not Rabbit. The
  `agent` step is the run inside the guest.

### What closes issue 14

Read `agent-<n>/rabbit-agent.log` and `agent-<n>/mainline-agent.log`
and `agent-<n>/mainline-nomitig-agent.log`:

* `AGENT outcome=done` on Rabbit, after a tool call whose result it read.
* The transcript with `AGENT cost` for every step, on both kernels.
* The same `sha256` of the archive in every `summary.json`.
* The cost next to the gain: the seconds of this model against those of the
  135 million parameter one.

A run that ends in `repeated` or `max_steps` is a result and is published as
one; the issue then stays open.
* SmolLM3-3B, the other candidate of issue 31: no fetch script and no support in
  the runtime.
* Mainline: the boots are Rabbit only.

### Rehearsal on this machine

```sh
make infer-big-dummy       # the kernel, the programs, the model and one boot
D=$HOME/.cache/rabbit/target/infer-big-dummy
bench/kvm/run-session.sh qwen3 --accel tcg --dummy $D/bf16 --work $D
```

It uses a synthetic model of the Qwen3 layout (16 of the 28 layers, about 1.2 GB
in Q8) with the tokenizer files of `~/.cache/rabbit/qwen3-tokenizer`, a guest of
3 GiB, one boot, and writes its results under `~/.cache/rabbit/qwen3-rehearsal/`. It
downloads and installs nothing, so it has no `venv`, `torch` or `probe` step
(`--torch-python` adds `torch` with an environment that exists). Without
`--dummy` and `--work` it writes its own copy under
`~/.cache/rabbit/qwen3-rehearsal/work` and needs about 6 GB of free disk.
`make infer-big-dummy` leaves about 4.7 GB in `~/.cache/rabbit/target/infer-big-dummy`.
Its numbers are no speed.
