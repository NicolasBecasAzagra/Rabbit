# The comparison with llama.cpp (issue 32)

The same GGUF file and the same prompt, on Rabbit and on llama.cpp over
mainline Linux, in the same virtual machine shape on the same host. The first
result is in [`bench/results/compare-kvm/`](../results/compare-kvm/README.md).

## What is compared

| config | kernel | runtime | threads | load |
|---|---|---|---|---|
| `rabbit` | Rabbit | `rabbit-infer` | 1 | maps and locks the weights |
| `rabbit-tN` | Rabbit | `rabbit-infer` | one per processor | maps and locks the weights |
| `rabbit-i8` | Rabbit | `rabbit-infer`, integer activations, one token at a time | 1 | as `rabbit` |
| `rabbit-i8-b16` | Rabbit | `rabbit-infer`, integer activations, prompt in batches of 16, with the kernel shape 0 (two rows by four tokens) | 1 | as `rabbit` |
| `rabbit-i8-b64-nopin` | Rabbit | `rabbit-i8-b64` with no pin of the weights: the first token pays for the page faults (a cold start, issue 33) | 1 | maps, does not lock |
| `rabbit-i8-b64-4k` | Rabbit | `rabbit-i8-b64` with the weights on 4 KiB pages, no large pages (issue 33) | 1 | as `rabbit` |
| `rabbit-i8-b16-k42`, `-k43`, `-k41`, `-k32`, `-k34` | Rabbit | `rabbit-i8-b16` with the Q8_0 kernel of four rows with the scales converted together by two, three and one token, and of three rows by two and by four tokens (issue 72); the default is two rows by four | 1 | as `rabbit` |
| `rabbit-i8-b64-profile` | Rabbit | `rabbit-i8-b64` with the clock of every phase on; its serial log keeps the `INFER profile` lines | 1 | as `rabbit` |
| `rabbit-i8-b16-tN` | Rabbit | `rabbit-infer`, the same | one per processor | as `rabbit` |
| `rabbit-i8-b64`, `rabbit-i8-b64-tN` | Rabbit | the whole prompt of 59 tokens in one batch (64), as llama.cpp reads it, and the panel kernel of four rows by two tokens (shape 6) | 1, one per processor | as `rabbit` |
| `rabbit-i8-default` | Rabbit | `rabbit-infer` with the integer activations and nothing else in the config: the batch of the runtime (128) and the panel kernel (shape 6) | 1 | as `rabbit` |
| `llama-t1-mlock` | mainline | llama.cpp | 1 | `mmap+mlock` |
| `llama-tN-mlock` | mainline | llama.cpp | one per processor | `mmap+mlock` |
| `llama-tN-default` | mainline | llama.cpp | one per processor | the default of llama.cpp |
| `rabbit-llama-t1-mlock`, `-tN-mlock`, `-tN-default` | Rabbit | the same llama.cpp binary | as the `llama` rows | as the `llama` rows |

The model is SmolLM2-135M in `Q8_0`, the prompt is the eight prompts of
`bench/gguf/smollm2/prompts.txt` joined into one, and each run generates up to
64 tokens. The metrics are in the docstring of `compare.py`.

## Where the two differ

These are differences of the runtimes, not of the kernels, so a row does not
measure an operating system alone (that is issue 33):

* `rabbit-infer` shares only the rows of each matrix product between its
  threads; llama.cpp also splits the rest of its graph. A `rabbit-tN` row does
  not count unless it writes the tokens of `rabbit`.
* Rabbit reads the prompt one token at a time; llama.cpp reads it in batches.
* llama.cpp quantizes the activations before it multiplies; Rabbit keeps them in
  `float32`. So the tokens can differ, and `agree_prefix` says how many of the
  first ones are the same as in `llama-t1-mlock`.
* llama.cpp keeps its key and value cache in `f16` and may use flash attention;
  Rabbit keeps the cache in `float32`.
* Peak memory is that of QEMU. Mainline unpacks the initramfs into a file
  system, so the model is in its guest twice; Rabbit maps it where it is.
* llama.cpp is built for SSE4.2, AVX, AVX2, FMA, F16C and BMI2, without
  OpenMP and without AVX-512.

## A session

On the machine with the toolchain, from a clean checkout:

```sh
make build
bench/kvm/bundle.sh compare "$(make -s print-kernel-path)" rabbit-infer/rabbit-infer.elf \
    $HOME/.cache/rabbit/rabbit-compare.tar
scp $HOME/.cache/rabbit/rabbit-compare.tar baremetal:
```

On a bare metal x86_64 host with Ubuntu 24.04, as root or as a user that can
write `/dev/kvm`:

```sh
sudo apt-get update && sudo apt-get install -y qemu-system-x86 python3 python3-venv cpio curl \
    git build-essential cmake flex bison libssl-dev libelf-dev bc
# A new server resynchronises its disks for hours, which disturbs the numbers.
echo frozen | sudo tee /sys/block/md1/md/sync_action
mkdir -p ~/compare && tar -xf rabbit-compare.tar -C ~/compare && cd ~/compare/rabbit-kvm
nohup bench/compare/session.sh > session.log 2>&1 &
tail -f session.log
```

The host builds the reference kernel and llama.cpp and downloads the model; the
time it takes has not been measured. Then copy
`bench/results/compare-kvm/<UTC>.tar.gz` back and delete the server: nothing
powers it off.

`CORES` picks the host cores as a comma list (default `2,3`, so the guest has two processors) and
`RUNS` the boots per configuration (default 5).

## The same binary on Rabbit

The `llama-bench.elf` of `prepare-llama.sh`, unchanged, also runs as the program
of Rabbit (issue 57). Its arguments go after `--` on the kernel command line, as
on Linux:

```sh
qemu-system-x86_64 ... -kernel rabbit-kernel -initrd llama.cpio -append "-- 2 mmap"
```

`same_tokens.py` boots it with 1, 2 and 4 threads, one load mode each, and asks
for the 64 tokens the same binary writes as a process on Linux. The workflow runs
it under TCG with the synthetic model and with SmolLM2-135M `Q8_0`. An emulator
says nothing about speed, and it has not been measured under KVM.

What the binary asked for that Rabbit did not serve:

| asked for | before | now |
|---|---|---|
| arguments | only the program name | the words after `--` |
| registers at entry | `rdx` held the stack, which glibc calls at exit | all zero |
| `openat` with `AT_FDCWD` as a 32 bit value | refused | served |
| `mmap` of a whole file whose size is not a multiple of a page | `EINVAL` | the last page is a copy with zeros after the end |
| `clone` with `CLONE_PARENT_SETTID` | `EINVAL` | served |
| `clone3` | unimplemented | `ENOSYS`, and glibc uses `clone` |
| `fadvise64`, `sync` | unimplemented | 0, there is nothing to do |
| `reboot` | unimplemented | `EPERM` |
| `readlinkat` | unimplemented | `ENOSYS` |
| `rseq` | 0, without keeping the area | `ENOSYS` |
| `set_tid_address` | always 1 | the thread identifier |

It also looks for `/proc/cpuinfo` and `/proc/self/status`, which do not exist on
Rabbit, and goes on without them. `maxrss_kb` is 0 there, because `getrusage`
reports zeros.

## What the rows say

* `llama-*` against `rabbit-llama-*` is one program on two kernels, so the
  difference is the operating system (issue 33). A `rabbit-llama` row does not
  count unless it writes the tokens of `llama-t1-mlock`.
* `rabbit-*` against `rabbit-llama-*` is two runtimes on one kernel.
* `rabbit`, `rabbit-i8` and `rabbit-i8-b16` measure each change of issue 59 alone:
  the activation as integers, then the prompt in batches. A `rabbit-i8*` row
  does not count unless it writes the tokens of `llama-t1-mlock`, because the
  integer activation rounds and the tokens are no longer those of `reference.json`.
* A host with only one processor leaves out the rows with more threads.
* The `llama` rows on mainline run as PID 1 of a kernel that has a file system
  and a scheduler for ordinary software; the same binary on Rabbit finds no
  `/proc` and reports no peak memory of its own.

## Before publishing

* Every boot that did not count stays in `runs.csv`; say why it failed.
* `tsc_mhz` of Rabbit has to agree with mainline's. A difference means the clock
  of Rabbit is wrong again and its times cannot be used.
* Say that the acceleration was KVM, name the host and commit the serial logs.
* A row where Rabbit is slower is published like any other.

## Rehearsal

The workflow `bench-compare.yml` runs both sides under TCG with the synthetic
model and the kernel of the runner. Its numbers are not a speed.

## Choosing the rows of a run

`compare.py --only NAME,NAME` runs just those rows (it needs `llama-t1-mlock` for the
token agreement) and `--extra NAME=JSON` adds a Rabbit row whose JSON is what it adds
to its `config.json`, so a sweep over the batch, the thread count or the kernel shape
needs no change of the code and no rebuild. A name that no row has stops the run.

## The session for step 1 (issues 33 and 72)

One session on a Ryzen server answers what is left of step 1. Every Rabbit row
writes the tokens of llama.cpp; a row that does not is not counted. What to read in
`table.md`, `runs.csv` and the serial logs:

| question | where |
|---|---|
| Reading the prompt against llama.cpp on the same kernel, and writing | `prefill_tps` and `decode_tps` of `rabbit-i8-default` against `rabbit-llama-t1-mlock` |
| Which shape of the Q8_0 kernel is the fastest from end to end | `prefill_tps` of `rabbit-i8-b16`, `-k42`, `-k43`, `-k41`, `-k32` and `-k34` (all with batches of 16); and `kernels/q8bench.md`, which tries the shapes hot and cold on the product alone |
| Where the rest of the prompt time goes | the `INFER profile` lines of `rabbit-i8-b64-profile` (`bench/profile/tables.py`) |
| First token from a cold start | `first_ms` of `rabbit-i8-b64-nopin` against `rabbit-i8-b64`, and `file_faults` |
| Large pages | `prefill_tps`, `decode_tps` and `file_faults` of `rabbit-i8-b64-4k` against `rabbit-i8-b64`; `file_large_pages` and `file_in_place` say how many were large and mapped in place |
| Weights without a copy | `copy_bytes` of every Rabbit row: zero means every weight was read in place |
| Jitter of the decoding thread | `decode_p50_ms`, `decode_p99_ms` and `decode_max_ms` |

Idle power needs a physical machine and is not measured here. The default of the
kernel is changed only from this table, and the figures are quoted with the host
they come from.

## Other models, and measuring on a Zen 2 host

`--model-dir` takes any folder with `model.gguf` and `vocab.json` (and
`tokenizer_config.json` for a Qwen3, which `compare.py` puts in the initramfs of
Rabbit when it is there), and `--prompts` the token ids of the prompt: the ids of
the SmolLM2 tokenizer do not mean the same in Qwen3, so a Qwen3 needs its own file.
`--memory 8192M` for a model above 1 GB: mainline unpacks the initramfs and holds
the model twice. An initramfs of more than 2 GiB does not boot in QEMU, which is the
limit of the models of this bench (the Q8_0 of Qwen3-1.7B is 2.17 GB).

The results of `bench/results/compare-kvm/models-20261218/` show what to take care of:

* compare only the rows of one session: the same binary read 1.108x at the start of
  a day and 1.05x some hours later, with llama.cpp at the same speed;
* put the governor on `performance` before a session;
* run the tools of the bench on cores that are not the second thread of the cores of the
  guest (on a Ryzen 5 PRO 3600 cpu `n` and `n + 6` share a core: 2 and 8, 3 and 9);
* after a reboot or a reload of `kvm`, `chmod 666 /dev/kvm`.
