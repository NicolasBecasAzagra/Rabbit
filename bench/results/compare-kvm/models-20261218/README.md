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

**The batches of 64 rows or more.** llama.cpp runs another kernel for them: tiles of
64 rows and 64 positions, the scores and the values as matrix products with one fused
multiply add per term (`simd_gemm`), the softmax of a tile of 64 at a time. It is
`src/fattn_tiled.rs`, checked against five cases of ggml (`bench/gguf/ggml_flash_vectors.cpp
tiled`; one is a decode step over 520 positions, the split over the cache, which gives
the bits of the row kernel) and against 11 prompts of 63 to 1100 tokens on five
models, below. Which kernel a token has depends on how many rows its batch has:
llama.cpp reads a prompt in batches of at most 512 rows (`n_ubatch`), so the first 512
tokens of a prompt of 575 are tiled and the last 63 are not, and Rabbit follows the
same partition. `llama_golden.cpp` now sets `n_ubatch` to 512, the default; before it
read the whole prompt as one batch.

## A longer prompt: 512 tokens

The first measurement of this folder, with a prompt of 59 tokens, flatters the
reading. With a prompt of 512 tokens (`p512.txt`, the standard length of
`llama-bench -p 512`) the same Rabbit **was slower than llama.cpp on the 135M: 265.8
against 285.3 tok/s, 0.93x** (`prompt-512/before-tiled-135/`), because 22% of the time
went to the attention (`profile-before-tiled-135/`: 430 of 1960 ms), one row at a time,
where llama.cpp runs matrix products. The tiled kernel (bit for bit) and three details of its implementation (the keys of
the tile transposed with 8 by 8 blocks of registers, the values of the tile packed,
because the rows of the cache of the Qwen3 are 4096 bytes apart and fall in the same
sets of the L1, which made the values of a head 8 times slower, and the rows left over
from the blocks of six in one block) gave the first rows below. Then the batch: Rabbit
read the weights once per 64 tokens, eight times for the prompt, and llama.cpp once
per 512; with 128 the prompt costs four passes and the default of the runtime is now
128 (`batch-size/` has 64, 128 and 256 on three models: 256 is better on the small
ones and worse on the 1.7B; the bits do not depend on it). All in one session each,
three boots per row, the row `rabbit-i8-default` (the runtime with nothing but
`int8` in its config):

| model | reading, Rabbit / llama.cpp on Linux | / llama.cpp on Rabbit | with batch 64 | writing, Rabbit / llama.cpp on Linux | tokens |
|---|---|---|---|---|---|
| SmolLM2-135M | 308.4 / 282.8 tok/s = **1.091x** | 1.100x | 1.058x | 101.8 / 73.2 = **1.390x** | 64 of 64 equal |
| SmolLM2-360M | 111.3 / 103.5 = **1.075x** | 1.084x | 1.062x | 43.5 / 28.5 = **1.524x** | 64 of 64 equal |
| Qwen3-0.6B | 78.1 / 72.8 = **1.073x** | 1.087x | 1.038x | 25.7 / 19.9 = **1.293x** | 64 of 64 equal |
| SmolLM2-1.7B | 23.1 / 22.0 = **1.051x** | 1.047x | 1.026x | 10.4 / 6.9 = **1.495x** | 64 of 64 equal |

(One boot of llama.cpp on the 360M did not print its tokens to the log, `tokens` 0 in
`runs.csv`; its speeds were measured and are counted.) The step of 5% is met on the
four at 512 tokens, by 5.1% on the 1.7B, which is at the speed of the integer
multiplies of Zen 2.

The prompt of 59 tokens with the final build, five boots per row (it fits one batch,
so the batch does not change it): 135M 302.5 / 288.6 = **1.048x** and Qwen3-0.6B
76.5 / 74.6 = **1.025x** (`prompt-512/59-batch128-*`; with batch 64 the same session
gave 1.043x and 1.042x). The Qwen3-0.6B moved 1.7 points between two sessions and the
135M five thousandths, which is the size of the differences between sessions that
this folder documents: **reading a short prompt is 1.02x to 1.06x, and the 5% is not
firm there**. What makes the short prompt harder is that the weights are read once
and the time is the products (86% on the Qwen3-0.6B), at the speed that llama.cpp
shares; at 512 tokens what separates the two is the tiled attention and how many
times the weights stream.

`exactness-long-prompts.txt` (batch 64) and `exactness-long-prompts-batch128.txt` (the default of the runtime): eleven prompts of 63, 64, 65, 100, 300, 512, 513, 575,
576, 640 and 1100 tokens (`prompts_tiled.txt`, the ids of `p512.txt` followed by ids
of a generator), 16 steps each, five models: every one is `equal` with
`max_top_logit_diff=0`. Before the tiled kernel the same comparison on the 135M gave
differences of up to 0.61 in the logits from 64 tokens, and one prompt (576 tokens)
took another token at the second step.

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
| `exactness.txt` | the golden comparison against llama.cpp, per model (prompts of fewer than 64 tokens) |
| `exactness-long-prompts.txt`, `prompts_tiled.txt` | the same with 11 prompts of 63 to 1100 tokens on five models, and the prompts |
| `prompt-512/` | the reading of a prompt of 512 tokens: `before-tiled-135/` (0.93x), `profile-before-tiled-135/`, `512-batch64-*` (the tiled attention, batch 64), `batch-size/` (64, 128 and 256), and the final `512-batch128-*` and `59-batch128-*` of the table |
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
