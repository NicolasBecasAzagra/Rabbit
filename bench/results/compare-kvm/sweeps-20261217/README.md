# Sweeps of 2026-12-17 and 18, Ryzen 5 PRO 3600 (KVM)

Seven boots per row, one thread, SmolLM2-135M Q8_0, guest on cores 2 and 3. Each
folder holds `table.md`, `summary.csv` and `runs.csv` of one run of
`bench/compare/compare.py --only ... --extra ...`. Every row carries llama.cpp on
Linux (`llama-t1-mlock`) and on Rabbit (`rabbit-llama-t1-mlock`) as the reference.

| folder | what ran | `b64-p42` reading against llama.cpp on Rabbit |
|---|---|---|
| `v5` | panel kernel, results written in token order, odd tail of three tokens | 300.49 against 290.65 tok/s, 1.034x |
| `v6` | v5 plus rope with AVX2, padded softmax tail and one store per tile | 301.18 against 290.99 tok/s, 1.035x; writing 134.22 against 97.77, 1.37x |

The rope, softmax and store changes did not move the reading: the multiply ports
of the product are the ceiling both programs share. The binaries are the commits
of `perf/kernel-experiments` that became the panel kernel (shape 6).

## 2026-12-18: the accumulators were on the stack

| folder | what ran | `b64-p42` reading against llama.cpp on Rabbit |
|---|---|---|
| `v9` | v6 plus the panel read where it is used, with a prefetch of the next group of rows that was then dropped | 323.56 against 290.60 tok/s, 1.113x |
| `v10` | the same without the prefetch (the commit of this folder) | 320.71 against 289.90 tok/s, 1.106x; against llama.cpp on Linux 290.79, 1.103x; writing 134.20 against 97.72, 1.373x |

Where it came from, in the order it was found:

* `ablations/ab1` (no attention) 308.46, `ab2` (no rope) 301.71, `ab0` (the base)
  301.09 tok/s: attention is 2.4% of the reading and the rope 0.2%, so the gap was
  not there. `ab3` (no products) reads 4397 tok/s, 14.6 ms: the rest of the work
  is 14.6 ms of the 212 ms, so the products ran at 34 GMAC/s where a hot
  microbenchmark of the same instructions reaches 38.
* The disassembly of the panel kernel showed it: 112 accesses to the stack with
  vectors, each product loading its accumulator, adding and storing it back.
  Reading the panel where it is used leaves 12 and the reading went up by 6%.
* Tried and not kept: scales of eight blocks per multiply (279 tok/s), 16 bit
  operands with `madd` (293), four rows by three tokens (239), batches of 32
  (287), a prefetch of the next group of rows (+0.3%, noise), the rope and the
  softmax tail with AVX2 (no change).

The profile row of `v10` reads slower (286.74) because the clocks of every phase
cost time in the Rabbit kernel; it is for the shares, not for the speed.
