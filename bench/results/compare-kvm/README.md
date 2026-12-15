# Rabbit and llama.cpp on the same weights, under KVM

Two sessions on the same model, each in its own folder: the first (issue 32)
compared two different programs; the second (issues 57, 58 and part of 33) runs
**the same llama.cpp binary on both kernels**, and `rabbit-infer` with two
threads.

## Session of 2026-12-15: the same program on both kernels

| | |
|---|---|
| date | 2026-12-15 |
| machine | one bare metal host (Scaleway Elastic Metal EM-A215R-HDD, a new server), AMD Ryzen 5 PRO 3600, 16 GB, Ubuntu 24.04, Linux 6.8.0-146, QEMU 8.2.2 |
| acceleration | KVM. Both kernels run in virtual machines; neither runs on the hardware directly |
| governor | not reported by the host; the disk resynchronisation frozen by hand |
| guest | `Skylake-Client`, two virtual processors, 2 GiB, `taskset -c 2,3` (two physical cores) |
| reference | Linux 7.3.0 built by `bench/prepare-mainline.sh`, default mitigations |
| code | commit `5fcac1088a4668df784318d3702aa455f0a75d09` |
| data | `20261215T130703Z/` |

All 40 boots count: five per configuration, interleaved, all with 64 tokens and
all the same ones. The clocks agree: Rabbit calibrated 3593 MHz, Linux detected
3593.248 MHz.

Medians of five (range in `summary.csv`):

| config | tokens written / s | prompt tokens read / s | first token, ms |
|---|---|---|---|
| llama.cpp on Linux, 1 thread | 95.06 | 280.73 | 262.8 |
| **the same binary on Rabbit**, 1 thread | 96.34 | 279.82 | 268.1 |
| llama.cpp on Linux, 2 threads | 146.97 | 424.67 | 191.6 |
| **the same binary on Rabbit**, 2 threads | 149.63 | 511.03 | 173.5 |
| `rabbit-infer` on Rabbit, 1 thread | 51.27 | 57.12 | 1134.2 |
| `rabbit-infer` on Rabbit, 2 threads | 82.05 | 98.94 | 695.2 |

(`mmap+mlock` rows. The default load is in `summary.csv`.)

### What it says

* **Writing: the kernel is worth about 1 to 2 %.** The same program writes
  1.3 % faster on Rabbit with one thread and 1.8 % with two. With one thread the
  ranges overlap. That is the stop rule of issue 33 for this metric: the
  operating system is not where the speed of writing is.
* **Reading the prompt:** equal with one thread (0.997x). With two threads
  Rabbit reads 1.12x to 1.20x faster, and the first token comes 5 to 10 % sooner.
  This is **not claimed as a win**: the same Linux row read 525 tokens per second
  in the session of 2026-12-14 and 425 in this one, so one session does not
  separate a gain of the kernel from the state of a host. The cause was not
  looked for. It is the first thing to repeat.
* **Load** is 9 to 15 % slower on Rabbit (57 ms against 52 ms).
* **The gap to llama.cpp is the runtime.** `rabbit-infer` writes at 0.53x and
  reads the prompt at 0.20x of the same llama.cpp on the same kernel, with one
  thread, and at 0.55x and 0.19x with two.
* **Threads in `rabbit-infer`** (issue 58): two threads write 1.60x as fast and
  read the prompt 1.73x as fast as one. llama.cpp gets 1.55x and 1.51x on Linux.
* Peak memory of QEMU is 416 MB for llama.cpp on Rabbit and 676 MB on Linux,
  which holds the model twice in its unpacked initramfs. It is not a difference
  of the runtimes.
* One host, one processor model, one model of 135M parameters, one prompt, two
  virtual processors on two physical cores. Writing and reading only: the other
  experiments of issue 33 were not run.

## Session of 2026-12-14: two different programs

The dataset of issue 32: SmolLM2-135M in GGUF `Q8_0` decoded by `rabbit-infer`
on Rabbit and by llama.cpp on mainline Linux, in the same virtual machine shape.
**llama.cpp is faster in every timed column.**

| | |
|---|---|
| date | 2026-12-14 |
| machine | one bare metal host (Scaleway Elastic Metal EM-A215R-HDD), AMD Ryzen 5 PRO 3600, 16 GB, Ubuntu 24.04, Linux 6.8.0-146, QEMU 8.2.2 |
| acceleration | KVM. Both kernels run in virtual machines; neither runs on the hardware directly |
| governor | `performance`, and the disk resynchronisation frozen by hand |
| guest | `Skylake-Client`, two virtual processors, 2 GiB, `taskset -c 2,3` |
| reference | Linux 7.3.0 built by `bench/prepare-mainline.sh`, default mitigations |
| llama.cpp | commit of `bench/gguf/provenance.json`, built by `bench/compare/prepare-llama.sh` |
| code | commit `60fd270514b755b63d676fc2a764a6a89d26b866` |
| runbook | [`bench/compare/README.md`](../../compare/README.md) |

The model file was converted on the host and its SHA-256 (`model.sha256`) differs
from the one of `bench/gguf/provenance.json`; the reason was not looked for.
Both sides read the same file.

## Result

All 20 boots count: five per configuration, interleaved. All generated 64 tokens
and all the same ones as `llama-t1-mlock`. Medians and ranges are in
`20261214T152653Z/summary.csv`, the rows in `runs.csv`, the table in `table.md`.

## Reading it

* Both clocks agree: Rabbit calibrated 3593 MHz and Linux 3593.252 MHz.
* The two sides are different programs, not only different kernels: llama.cpp
  quantizes the activations and reads the prompt in one batch, Rabbit keeps
  `float32` and reads one token at a time. This session cannot say how much of
  the gap belongs to the kernel, because `rabbit-infer` was not run on mainline
  with this file.
* `peak_rss_mb` is the memory of QEMU. Mainline unpacks the initramfs, so the
  model is in its guest twice. That is not a difference of the runtimes.
* One host, one processor model, one model of 135M parameters, one prompt.
