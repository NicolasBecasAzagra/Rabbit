# Three sizes of SmolLM2, 2026-12-18, Ryzen 5 PRO 3600 (KVM)

The same comparison as `sweeps-20261217/`, one thread, guests of 8 GiB, the eight
prompts of `bench/gguf/smollm2/prompts.txt` read as one prompt of 59 tokens, 64
tokens written, with the binary of PR 99 (the panel kernel, shape 6, the default).
The 135M figures are `sweeps-20261217/v10`. The 360M and 1.7B files were made like
the 135M one (`bench/compare/prepare-model.sh`: F16 by the converter of the pinned
llama.cpp, `Q8_0` by its quantizer) from these revisions:

| model | revision | file |
|---|---|---|
| `HuggingFaceTB/SmolLM2-360M` | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | 386 MB, hidden 960, 32 layers, GQA 15/5 |
| `HuggingFaceTB/SmolLM2-1.7B` | `effd688a12921b4cc83e3312b6feb579f70f9c71` | 1.82 GB, hidden 2048, 24 layers, 32 heads without grouping, FFN 8192 |

The hashes of the sources and of the files are in `m360/` and `m17/`. They are the
only models of the architecture Rabbit's GGUF reader accepts (`llama`) that this
family offers; Qwen3 enters Rabbit by safetensors and has no row here.

| model | reading, Rabbit / llama.cpp on Rabbit | writing | the load, ms |
|---|---|---|---|
| 135M (7 boots) | 320.71 / 289.90 tok/s = **1.106x** (1.103x against llama.cpp on Linux) | 134.20 / 97.72 = **1.373x** | 50 against 261 |
| 360M (5 boots) | 110.45 / 105.10 tok/s = **1.051x** (1.048x on Linux) | 53.94 / 38.64 = **1.396x** | 72 against 105 |
| 1.7B (3 boots) | 22.46 / 21.99 tok/s = **1.021x** (1.028x on Linux) | 11.69 / 8.69 = **1.345x** | 164 against 113 |

(The 135M load of the table is the one of `sweeps-20261217/v10`; the 1.7B maps 1.8 GB
and pins it, which costs its load more than llama.cpp's.)

## What this says, and what it does not

* Writing is 1.35x to 1.40x on the three. Reading is 1.11x, 1.05x and 1.02x: the
  advantage shrinks as the model grows. The floor of step 1 (5%) is met on the 135M,
  is at the edge on the 360M (1.051x with five boots, within what the boots of a
  row differ by) and is not met on the 1.7B.
* Why it shrinks: the profile rows (`pm360/`, `pm17/`) put 99% of the 1.7B prompt in
  the Q8_0 products, which run at about 37 GMAC/s, as in the 135M. llama.cpp's
  per-call overhead weighs on a small model and not on a big one, and what is left
  is the speed of the integer multiplies both programs share on Zen 2.
* **The tokens of the 1.7B differ from llama.cpp's from the first one**
  (`iso17/runs.csv`, `agree_prefix` 0 of 64 on every Rabbit row, with batch 1, the
  old shapes, the panel and the binary of before the panel fix). The 135M and the
  360M give 64 of 64. `golden-m17/` and the notes below say why it is not a defect
  of a kernel: with the tool of `bench/gguf/` on this file, the float path of Rabbit
  agrees with llama.cpp on the eight prompts of 16 steps except one near tie, and
  the integer path too (7 equal and 1 near tie); and on the prompt of 59 tokens the
  best two logits of llama.cpp at the first step are 0.027 apart and Rabbit puts the
  same two tokens the other way round (its margin is 0.088). The logit noise of the
  runtime against llama.cpp is 0.1 to 0.17 on this model (the 0.085 cap of the
  harness is for the weights of the 135M), so a near tie flips. The time to read the
  prompt does not depend on what is written, but the writing rows of the 1.7B are
  two different texts of 64 tokens, and this is the reason they are not compared as
  "the same tokens".
* One host, one processor, one thread, one family of models.

Rows: `m360`, `m17` the three rows of each model; `pm360`, `pm17` one boot with the
clocks of every phase (for the shares, not for the speed); `iso17`, `iso17v6`
the rows that isolated the token difference; `golden-m17` the output of
`llama_golden` (`g_llama.json`, `g8_llama.json`) and of `rabbit-infer-golden`
(`g_rabbit.json` float, one prompt of 8 steps; `g8_r.json` integer with batches of
64, eight prompts of 16 steps).
