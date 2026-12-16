| rows x cols | tokens | rabbit-infer, us | ggml, us | rabbit-infer / ggml | of which quantizing, us |
|---|---|---|---|---|---|
| 192 x 576 | 1 | 5.2 | 6.1 | 0.86x | 0.2 |
| 192 x 576 | 16 | 57.0 | 56.7 | 1.01x | 2.4 |
| 576 x 576 | 1 | 15.4 | 16.4 | 0.94x | 0.2 |
| 576 x 576 | 16 | 166.4 | 157.4 | 1.06x | 2.4 |
| 576 x 1536 | 1 | 37.8 | 38.9 | 0.97x | 0.4 |
| 576 x 1536 | 16 | 437.3 | 403.4 | 1.08x | 6.0 |
| 1536 x 576 | 1 | 41.3 | 42.6 | 0.97x | 0.2 |
| 1536 x 576 | 16 | 441.4 | 410.7 | 1.07x | 2.4 |
| 49152 x 576 | 1 | 1444.8 | 1890.9 | 0.76x | 0.2 |
| 49152 x 576 | 16 | 14084.4 | 14697.2 | 0.96x | 2.4 |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 576 x 576, 16 tokens, hot:

| shape | us | against ggml |
|---|---|---|
| rows 2, tokens 4, prefetch 32 | 164.1 | 1.04x |
| rows 2, tokens 4, prefetch 16 | 164.1 | 1.04x |
| rows 2, tokens 4, prefetch 8 | 164.7 | 1.05x |
| rows 2, tokens 2, prefetch 16 | 170.8 | 1.09x |
| rows 4, tokens 4, prefetch 16 | 171.7 | 1.09x |
| rows 1, tokens 4, prefetch 16 | 177.5 | 1.13x |
| rows 4, tokens 1, prefetch 0 | 186.2 | 1.18x |
| rows 1, tokens 8, prefetch 16 | 188.4 | 1.20x |
| rows 2, tokens 8, prefetch 16 | 191.4 | 1.22x |
| rows 2, tokens 1, prefetch 16 | 195.0 | 1.24x |
| rows 1, tokens 2, prefetch 16 | 200.6 | 1.27x |
| rows 1, tokens 1, prefetch 0 | 230.7 | 1.47x |
| rows 1, tokens 1, prefetch 16 | 236.9 | 1.51x |
| rows 1, tokens 1, prefetch 32 | 237.1 | 1.51x |
| rows 1, tokens 1, prefetch 64 | 237.1 | 1.51x |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 576 x 1536, 16 tokens, hot:

| shape | us | against ggml |
|---|---|---|
| rows 2, tokens 4, prefetch 16 | 431.8 | 1.07x |
| rows 2, tokens 4, prefetch 32 | 432.0 | 1.07x |
| rows 2, tokens 4, prefetch 8 | 432.0 | 1.07x |
| rows 2, tokens 2, prefetch 16 | 439.2 | 1.09x |
| rows 4, tokens 4, prefetch 16 | 449.8 | 1.12x |
| rows 1, tokens 4, prefetch 16 | 457.0 | 1.13x |
| rows 4, tokens 1, prefetch 0 | 483.3 | 1.20x |
| rows 1, tokens 8, prefetch 16 | 485.0 | 1.20x |
| rows 2, tokens 1, prefetch 16 | 497.8 | 1.23x |
| rows 2, tokens 8, prefetch 16 | 505.0 | 1.25x |
| rows 1, tokens 2, prefetch 16 | 510.0 | 1.26x |
| rows 1, tokens 1, prefetch 0 | 578.7 | 1.43x |
| rows 1, tokens 1, prefetch 16 | 585.8 | 1.45x |
| rows 1, tokens 1, prefetch 32 | 586.8 | 1.45x |
| rows 1, tokens 1, prefetch 64 | 588.1 | 1.46x |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 1024 distinct copies of 1536 x 576, one token:

| shape | us | against ggml |
|---|---|---|
| rows 1, tokens 1, prefetch 64 | 43.5 | 0.73x |
| rows 1, tokens 1, prefetch 32 | 45.2 | 0.75x |
| rows 1, tokens 1, prefetch 16 | 50.2 | 0.84x |
| rows 1, tokens 4, prefetch 16 | 50.7 | 0.85x |
| rows 1, tokens 2, prefetch 16 | 50.9 | 0.85x |
| rows 1, tokens 1, prefetch 0 | 57.8 | 0.96x |
| rows 2, tokens 1, prefetch 16 | 62.1 | 1.04x |
| rows 2, tokens 2, prefetch 16 | 64.0 | 1.07x |
| rows 2, tokens 4, prefetch 32 | 66.7 | 1.11x |
| rows 2, tokens 4, prefetch 8 | 67.8 | 1.13x |
| rows 4, tokens 4, prefetch 16 | 74.4 | 1.24x |
| rows 2, tokens 8, prefetch 16 | 80.9 | 1.35x |
| rows 2, tokens 4, prefetch 16 | 81.8 | 1.36x |
| rows 4, tokens 1, prefetch 0 | 91.7 | 1.53x |
| rows 1, tokens 8, prefetch 16 | 96.9 | 1.62x |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 1536 x 576, 16 tokens, hot:

| shape | us | against ggml |
|---|---|---|
| rows 2, tokens 4, prefetch 16 | 438.9 | 1.07x |
| rows 2, tokens 4, prefetch 8 | 439.1 | 1.07x |
| rows 2, tokens 4, prefetch 32 | 439.5 | 1.07x |
| rows 2, tokens 2, prefetch 16 | 455.7 | 1.11x |
| rows 4, tokens 4, prefetch 16 | 458.6 | 1.12x |
| rows 1, tokens 4, prefetch 16 | 474.0 | 1.15x |
| rows 4, tokens 1, prefetch 0 | 499.3 | 1.22x |
| rows 1, tokens 8, prefetch 16 | 504.0 | 1.23x |
| rows 2, tokens 8, prefetch 16 | 511.5 | 1.25x |
| rows 2, tokens 1, prefetch 16 | 524.4 | 1.28x |
| rows 1, tokens 2, prefetch 16 | 536.0 | 1.31x |
| rows 1, tokens 1, prefetch 0 | 616.4 | 1.50x |
| rows 1, tokens 1, prefetch 16 | 631.2 | 1.54x |
| rows 1, tokens 1, prefetch 32 | 632.2 | 1.54x |
| rows 1, tokens 1, prefetch 64 | 634.4 | 1.54x |
