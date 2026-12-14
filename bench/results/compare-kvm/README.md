# Rabbit and llama.cpp on the same weights, under KVM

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
