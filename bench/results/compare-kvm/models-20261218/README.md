# Four models against llama.cpp, 2026-12-18 and 19, Ryzen 5 PRO 3600 (KVM)

The comparison of `sweeps-20261217/`, on more models, with the Rabbit runtime of the
branch `feat/gguf-qwen3`: one thread, a guest of 8 GiB with two virtual processors on
cores 2 and 3, the eight prompts of `bench/gguf/smollm2/prompts.txt` read as one
prompt of 59 tokens (for the Qwen3 models, the same eight sentences with the
tokenizer of Qwen3, `prompts_q3.txt` of the session), 64 tokens written. Every
row of every model ran in the same session, interleaved, with llama.cpp (pinned
commit `79c69f4b`) next to Rabbit.

## The result

`final-performance-governor/` is the session that counts: the frequency governor
of the host on `performance`, three to seven boots per row, medians.

| model | reading, Rabbit / llama.cpp on Rabbit | (against llama.cpp on Linux) | writing, Rabbit / llama.cpp on Rabbit | tokens |
|---|---|---|---|---|
| SmolLM2-135M (7 boots) | 304.4 / 289.5 tok/s = **1.051x** | 1.050x | 132.2 / 97.4 = **1.357x** | 64 of 64 equal |
| SmolLM2-360M (5) | 111.0 / 104.5 = **1.062x** | 1.053x | 53.5 / 38.6 = **1.388x** | 64 of 64 equal |
| Qwen3-0.6B (5) | 77.3 / 74.2 = **1.042x** | 1.038x | 32.0 / 24.1 = **1.327x** | 64 of 64 equal |
| SmolLM2-1.7B (3) | 22.4 / 21.95 = **1.021x** | 1.013x | 11.7 / 8.75 = **1.335x** | 64 of 64 equal |

* Writing is 1.33x to 1.39x on the four. Reading is 1.02x to 1.06x: the floor of 5%
  of step 1 is met on two of the four (the 135M by a point, the 360M) and not on
  the Qwen3-0.6B (1.042x) and the 1.7B (1.021x).
* The same session with the governor of saving (`session-schedutil/`) gave 1.047x,
  1.055x, 1.046x and 1.020x: the same figures within a point.
* **The tokens are the tokens of llama.cpp on every boot of every row**, the 1.7B
  included, which before the changes of this branch wrote another text from the
  first token (`before-exact-attention/`, where a near tie of 0.027 in the logits
  was broken the other way).
* Qwen3-1.7B has no row: the file of Q8_0 is 2.17 GB and QEMU does not take an
  initramfs of more than 2 GiB (`initrd is too large`). It is checked below.

The best session of the development (`sweeps-20261217/v10`, `v11`, the same
binary before the attention was made exact) gave 1.108x on the 135M. The same
binary measured again hours later gave 1.07x to 1.05x, with llama.cpp unchanged at
290 tok/s. The cause was not found: the frequency of the cores, the page cache and
the fragmentation of the memory were looked at, and the governor and the
compaction of the memory were tried. What is published is the ratio of each
session, never a figure of one session against another, and the range.

## The bits

`exactness.txt` is `rabbit-infer-golden --int8-batch 64` against `llama_golden` of
the same llama.cpp, on the files of the table and on Qwen3-1.7B: eight prompts of 16
steps, and the prompt of 59 tokens of the bench with 64 steps on the three SmolLM2.
Every case is `equal`, with **`max_top_logit_diff=0`**: the logits are the same
`f32` bit for bit, not the same tokens by luck.

What makes them the same, in the order it was found with
`bench/gguf/llama_trace.cpp` (a hash of every tensor of the first blocks in
llama.cpp) and the `trace` feature of `rabbit-infer` (the same hashes in Rabbit):

1. the RMSNorm adds the squares in a `double`, as ggml does (`src/math.rs`);
2. the angles of RoPE are the recurrence of ggml (`theta *= theta_scale`), the
   rotation is the fused `fmsub` and `fmadd` that its build with FMA compiles, and
   the sine and the cosine are those of glibc 2.39, ported to `src/glibc.rs` and
   checked against 1658 answers of the real library;
3. the cache holds binary16 and the attention is the row of the flash attention
   of ggml (`ggml_vec_dot_f16_f32`, the running softmax with the `expf` of glibc,
   ported and checked against 300015 answers, the fused accumulation of the
   values), `src/fattn.rs`, checked against a graph of ggml with 8 cases
   (`bench/gguf/ggml_flash_vectors.cpp`);
4. the Q8_0 products, the SwiGLU and the softmax were already the bits of ggml.

**Where it stops.** llama.cpp runs another kernel (tiles of 64 rows and 64 positions)
for a batch of 64 or more rows, and another (split over the positions) when a
token has 512 positions or more behind it. These are not emulated: there Rabbit is
as close as before, not bit for bit. The prompt of the bench is under both limits.

## What was tried and did not move the speed

* The chunk of the panel kernel of 64 and of 80 blocks instead of 48
  (`chunk-size/`, three models, the same session): the same figures within noise.
* The attention made exact costs 0.4% (`attention-ablation/`, the same session:
  without it 315.1, with the approximate one 307.5, with the exact one 306.2 tok/s on
  the 135M). The cost of rounding the keys and values to binary16 is inside the noise.
* On the 1.7B the products are 99% of the prompt and run at about 37 GMAC/s, the
  speed of the integer multiplies of Zen 2 that llama.cpp shares; what separates the
  two is the overhead per call that llama.cpp has on small models. A kernel that does
  fewer instructions per product was tried (16 bit operands, `xor` and `sub` for the
  sign, scales of eight blocks by one multiply, a prefetch of the next group) and
  none was faster.

## Measuring this host

* Run the tools of the bench (the golden harnesses, the tracer) on cores 4 and 5,
  never on 8 and 9: they are the second thread of cores 2 and 3, where the guest
  runs, and made a sweep read 5% low.
* `echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor`
  before a session: the governor of saving leaves the cores at 2.2 GHz and a
  boot of 200 ms of Rabbit can measure part of the climb.
* After a reboot of the host or a reload of `kvm`, `chmod 666 /dev/kvm`.

## Folders

| folder | what it is |
|---|---|
| `final-performance-governor/` | the result of the table: `table.md`, `summary.csv`, `runs.csv` of each model |
| `session-schedutil/` | the same session with the governor of saving |
| `chunk-size/` | the chunk of 48, 64 and 80 blocks, 135M, 360M and Qwen3-0.6B |
| `attention-ablation/` | `abx_v11` approximate attention, `abx_base` exact, `abx_r` without rounding the cache, `abx_a` without the attention row (output not valid) |
| `exactness.txt` | the golden comparison against llama.cpp, per model |
| `sources-*/` | the hashes of the source files and of the GGUF of each model |
| `before-exact-attention/` | the sessions before the attention was exact: the 360M and 1.7B first measured, the isolation of the tokens of the 1.7B and its profile |

## The files

`HuggingFaceTB/SmolLM2-360M` at `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`,
`HuggingFaceTB/SmolLM2-1.7B` at `effd688a12921b4cc83e3312b6feb579f70f9c71`,
`Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca` and
`Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, converted to F16 by
the converter of the pinned llama.cpp and quantized to Q8_0 by its quantizer, as
`bench/compare/prepare-model.sh` does for the 135M. Rabbit reads the Qwen3 files
through the GGUF reader (`general.architecture` `qwen3`, with the width of the head
that the file declares); the Qwen3 models need `tokenizer_config.json` in the
initramfs, which `compare.py` now adds when the model folder has it.

One host, one processor, one thread, one family of models and Qwen3.
