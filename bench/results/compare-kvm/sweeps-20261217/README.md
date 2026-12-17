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
