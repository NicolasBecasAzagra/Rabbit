# Rabbit and llama.cpp on the same weights, under KVM

Eight sessions on the same model, each in its own folder: the first (issue 32)
compared two different programs; the second (issues 57, 58 and part of 33) runs
**the same llama.cpp binary on both kernels**, and `rabbit-infer` with two
threads; the third (issue 59) measures integer activations and batches in
`rabbit-infer`, alone and together, and repeats the rows of the second; the
last three (issue 72), on a third server of the same type, measure the changes
that followed a profile, back to back on one machine.

## Sessions of 2026-12-16, evening: where the load and the prompt go (issue 72)

A fourth server (EM-A610R-NVMe, Ryzen 5 PRO 3600, 32 GB, Ubuntu 24.04), KVM, same
guest shape, the disk resynchronisation frozen by hand. Two sessions back to back
on it, 5 boots per row, every row counted (same 64 tokens as llama.cpp).

| folder | commit | what it is |
|---|---|---|
| `20261216T183603Z/` | `01d88d9` | the profile: `INFER load_split`, a `transpose` phase and the row `rabbit-i8-b16-profile`. No change of speed |
| `20261216T185135Z/` | `bf90075` | the scales of a tensor checked without a copy per block, and one table of rotary angles per token |

Medians of five, one thread, `rabbit-i8-b16`, against llama.cpp on the same kernel
(`rabbit-llama-t1-mlock`) of the same session:

| | before | after | llama.cpp on Rabbit |
|---|---|---|---|
| load, ms | 97.2 | 48.9 | 56.7 / 56.5 |
| of which `Model::new`, ms | 59.5 | 10.5 | |
| tokens written / s | 124.1 (1.27x) | 129.0 (1.32x) | 97.8 / 97.5 |
| prompt tokens read / s | 230.6 (0.81x) | 245.8 (0.86x) | 284.5 / 284.5 |
| first token (load included), ms | 353 (1.34x) | 289 (1.09x) | 264 / 264 |

What the profile of the first session said (row with the clocks on, which cost
about 8% of the speed, so shares are approximate): of the prompt, 83% is the Q8_0
products, 6.4% was the rotary embedding, 3.7% silu, 2.1% the transpose, 3.7%
attention. Of the 97 ms of load, 59 ms was `Model::new`, which checked the scale of
each of 4.2 million blocks through a function that copies; the vocabulary, the
first suspect, was 6 ms. Both changes were made from that. In the second session
the rotary phase takes 2.0 ms instead of 16.7 (one boot), and `Model::new` 10.5 ms.

What it does not say: the prompt is still at 0.86x, so the 10% target of step 1 is
not met for reading. The products alone take about as long as llama.cpp's whole
prompt, so removing the work around them cannot close the gap. One small model,
KVM, not a physical machine. The two sessions ran on the same server one after the
other; the llama.cpp rows agree within 1%, which is the control. The llama.cpp row
on Linux swung between 252 and 286 tokens per second in the first session.

## Sessions of 2026-12-16: after the profile (issue 72)

| | |
|---|---|
| machine | a third server of the same type (EM-A215R-HDD, Ryzen 5 PRO 3600, 16 GB, Ubuntu 24.04, Linux 6.8.0-146, QEMU 8.2.2), KVM, same guest shape; the three sessions ran on it one after the other |
| governor | not reported by the host; the disk resynchronisation frozen by hand |
| `20261216T110357Z/` | commit `e3f9719`: the kernel reads the weights one row at a time with prefetch 16 below four tokens and four rows by four tokens from four tokens on, AVX2 activation quantizer and attention |
| `20261216T113045Z/` | commit `2e24cb4`: shapes chosen on this Ryzen, one row with prefetch 32 below four tokens and two rows by four tokens from four tokens on |
| `20261216T121712Z/` | commit `76a0094`: the same code, plus rows with the whole prompt in one batch |

All 175 boots count (55, 55 and 65), all with 64 tokens and all the same ones;
every `rabbit-i8*` row is checked against llama.cpp. Rabbit calibrated 3593 MHz
and Linux 3593.248 MHz. Each folder also has `kernels/q8bench.md`: the product of
`Q8_0` of `rabbit-infer` against the one of ggml on this processor, one thread,
with the shapes of the kernel that were tried and a cold sweep of 1 GB.

Medians of five, one thread unless it says otherwise (last session):

| config | tokens written / s | prompt tokens read / s | first token, ms |
|---|---|---|---|
| `rabbit-infer`, `f32` activations | 51.28 | 57.15 | 1130 |
| integer activations | 121.47 | 156.29 | 476 |
| integer, prompt in batches of 16 | 120.89 | 223.19 | 364 |
| integer, the whole prompt in one batch | 121.13 | 208.34 | 383 |
| integer, batches of 16, 2 threads | 179.57 | 365.13 | 261 |
| llama.cpp on Rabbit | 96.19 | 278.56 | 271 |
| llama.cpp on Rabbit, 2 threads | 148.85 | 511.06 | 176 |
| llama.cpp on Linux | 93.61 | 277.88 | 265 |
| llama.cpp on Linux, 2 threads | 145.88 | 504.99 | 185 |

### What it says

* **Writing: `rabbit-infer` is faster than llama.cpp on the same kernel.**
  1.26x with one thread (121 against 96 tokens per second) and 1.21x with two.
  This is **one small model** (135M parameters), where the fixed cost per token
  of llama.cpp weighs more than on a large one; it is not claimed for others.
* **Reading the prompt: still behind.** 0.80x with batches of 16 and 0.71x with
  two threads; the first token takes 1.34 and 1.48 times as long. The target of
  step 1 (within 10%) is reached when writing and **not** when reading.
* **The whole prompt in one batch was slower** than batches of 16 (208 against
  223 tokens per second). The idea that the remaining gap is reading the weights
  several times is refuted. Where the rest goes was not profiled on this
  processor.
* **What the changes gave**, same server, same day: the first session here
  against the second (shapes chosen on the Ryzen) 1.09x writing and 1.04x
  reading the prompt, with the control rows (`f32`, llama.cpp) within 1%. The
  third session repeats the second within 1%.
* **The kernel, again:** the same llama.cpp binary writes 1.01x as fast on Rabbit
  as on Linux. For reading the prompt with two threads the Linux row read 423 to
  425 tokens per second in four of the last five sessions and 505 in this one,
  and 525 in the session of 2026-12-14; Rabbit read 504 to 514 every time. So the
  advantage seen before is a swing of the Linux row between two values, not a
  steady difference. It is not claimed and its cause was not looked for.
* **On this processor** (kernel benchmarks, one thread): one row at a time with
  prefetch 32 reads 1 GB of weights at 0.73x to 0.76x the time of ggml, four rows
  at a time at 1.5x; for 16 tokens two rows by four tokens is within 4% to 8% of
  ggml. A Xeon runner preferred other shapes, so the choice depends on the
  processor.
* One model, one prompt, one processor model, two virtual processors on two
  physical cores.

## Session of 2026-12-15, second: integer activations and batches

| | |
|---|---|
| machine | a second server of the same type as the session before (EM-A215R-HDD, Ryzen 5 PRO 3600, 16 GB, Ubuntu 24.04, Linux 6.8.0-146, QEMU 8.2.2), KVM, same guest shape |
| governor | not reported by the host; the disk resynchronisation frozen by hand |
| code | commit `0e304b66b227c3410e8cd4e21f1fbcf6f0f3e334` |
| data | `20261215T164328Z/` (the empty folder `20261215T164315Z/` is a launch that stopped because `/dev/kvm` was not writable) |

All 55 boots count (eleven configurations, five rounds, interleaved), all with
64 tokens and all the same ones, including every integer row, which are checked
against llama.cpp. Rabbit calibrated 3592 to 3593 MHz and Linux detected
3593.250 MHz. Medians of five, one thread unless it says otherwise:

| config | tokens written / s | prompt tokens read / s | first token, ms |
|---|---|---|---|
| `rabbit-infer`, `f32` activations | 51.57 | 57.24 | 1131 |
| `rabbit-infer`, integer activations | 58.61 | 77.06 | 865 |
| `rabbit-infer`, integer, prompt in batches of 16 | 58.46 | 163.29 | 461 |
| `rabbit-infer`, the same, 2 threads | 92.31 | 245.52 | 341 |
| llama.cpp on Rabbit | 95.92 | 280.03 | 270 |
| llama.cpp on Rabbit, 2 threads | 149.53 | 514.30 | 174 |
| llama.cpp on Linux | 96.77 | 281.67 | 261 |
| llama.cpp on Linux, 2 threads | 147.60 | 422.70 | 192 |

### What it says

* **Each change alone** (issue 59). Integer activations: writing 1.14x, reading
  the prompt 1.35x. The prompt in batches of 16, on top of them: reading 2.12x,
  writing unchanged (a batch only helps the prompt). Both together: reading
  2.85x, first token 2.45x sooner, writing 1.13x.
* **Against llama.cpp on the same kernel, one thread:** writing 0.54x before and
  **0.61x** now, reading the prompt 0.20x before and **0.58x** now, first token
  4.2 times as long before and **1.7 times** now. With two threads: 0.62x, 0.48x
  and 2.0 times. **Rabbit is still behind**; the target of the roadmap (within
  10%) is not reached. Where the rest goes was not profiled.
* **Threads in `rabbit-infer`** keep paying: two threads write 1.58x and read the
  prompt 1.50x as fast, with integer activations and batches.
* **The kernel, again:** the same llama.cpp binary writes 0.99x (one thread) to
  1.01x (two) as fast on Rabbit as on Linux, as in the session before. Reading
  the prompt with two threads is 1.22x (`mmap+mlock`) and 1.13x (default) as fast
  on Rabbit, on this second server too, with the same Linux figure as in the
  session before (423 and 425 tokens per second). The session of 2026-12-14
  read 525 on Linux, so the effect is seen in the last two sessions and not in
  the first one. The cause was not looked for, and it is still not claimed.
* One model, one prompt, two virtual processors on two physical cores, two
  servers of the same type. Integer rows write the tokens of llama.cpp for this
  prompt; that is not a proof for other models or prompts.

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
