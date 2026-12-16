| rows x cols | tokens | rabbit-infer, us | ggml, us | rabbit-infer / ggml | of which quantizing, us |
|---|---|---|---|---|---|
| 192 x 576 | 1 | 5.4 | 6.3 | 0.86x | 0.2 |
| 192 x 576 | 16 | 58.8 | 58.5 | 1.01x | 2.4 |
| 576 x 576 | 1 | 15.9 | 16.8 | 0.94x | 0.2 |
| 576 x 576 | 16 | 171.8 | 162.2 | 1.06x | 2.4 |
| 576 x 1536 | 1 | 38.7 | 40.0 | 0.97x | 0.4 |
| 576 x 1536 | 16 | 450.8 | 415.4 | 1.09x | 6.1 |
| 1536 x 576 | 1 | 42.4 | 43.8 | 0.97x | 0.2 |
| 1536 x 576 | 16 | 455.1 | 423.6 | 1.07x | 2.4 |
| 49152 x 576 | 1 | 1484.8 | 1942.2 | 0.76x | 0.2 |
| 49152 x 576 | 16 | 14514.8 | 15159.2 | 0.96x | 2.4 |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 576 x 576, 16 tokens, hot:

| shape | us | against ggml |
|---|---|---|
| rows 2, tokens 4, prefetch 32 | 169.5 | 1.04x |
| rows 2, tokens 4, prefetch 16 | 169.8 | 1.05x |
| rows 2, tokens 4, prefetch 8 | 170.0 | 1.05x |
| rows 2, tokens 2, prefetch 16 | 175.2 | 1.08x |
| rows 4, tokens 4, prefetch 16 | 176.2 | 1.09x |
| rows 1, tokens 4, prefetch 16 | 182.6 | 1.13x |
| rows 4, tokens 1, prefetch 0 | 192.1 | 1.18x |
| rows 1, tokens 8, prefetch 16 | 194.1 | 1.20x |
| rows 2, tokens 8, prefetch 16 | 196.8 | 1.21x |
| rows 2, tokens 1, prefetch 16 | 202.3 | 1.25x |
| rows 1, tokens 2, prefetch 16 | 206.6 | 1.27x |
| rows 1, tokens 1, prefetch 0 | 237.8 | 1.47x |
| rows 1, tokens 1, prefetch 64 | 244.0 | 1.50x |
| rows 1, tokens 1, prefetch 16 | 244.2 | 1.50x |
| rows 1, tokens 1, prefetch 32 | 244.2 | 1.51x |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 576 x 1536, 16 tokens, hot:

| shape | us | against ggml |
|---|---|---|
| rows 2, tokens 4, prefetch 8 | 446.3 | 1.07x |
| rows 2, tokens 4, prefetch 16 | 446.6 | 1.08x |
| rows 2, tokens 4, prefetch 32 | 446.7 | 1.08x |
| rows 2, tokens 2, prefetch 16 | 452.4 | 1.09x |
| rows 4, tokens 4, prefetch 16 | 463.3 | 1.12x |
| rows 1, tokens 4, prefetch 16 | 472.2 | 1.14x |
| rows 4, tokens 1, prefetch 0 | 497.5 | 1.20x |
| rows 1, tokens 8, prefetch 16 | 501.7 | 1.21x |
| rows 2, tokens 1, prefetch 16 | 510.8 | 1.23x |
| rows 2, tokens 8, prefetch 16 | 521.5 | 1.26x |
| rows 1, tokens 2, prefetch 16 | 525.5 | 1.27x |
| rows 1, tokens 1, prefetch 0 | 595.2 | 1.43x |
| rows 1, tokens 1, prefetch 32 | 602.1 | 1.45x |
| rows 1, tokens 1, prefetch 16 | 602.2 | 1.45x |
| rows 1, tokens 1, prefetch 64 | 604.0 | 1.45x |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 1024 distinct copies of 1536 x 576, one token:

| shape | us | against ggml |
|---|---|---|
| rows 1, tokens 1, prefetch 64 | 44.8 | 0.73x |
| rows 1, tokens 1, prefetch 32 | 46.0 | 0.75x |
| rows 1, tokens 1, prefetch 16 | 50.9 | 0.83x |
| rows 1, tokens 4, prefetch 16 | 51.3 | 0.83x |
| rows 1, tokens 2, prefetch 16 | 51.6 | 0.84x |
| rows 1, tokens 1, prefetch 0 | 58.6 | 0.95x |
| rows 2, tokens 1, prefetch 16 | 64.6 | 1.05x |
| rows 2, tokens 2, prefetch 16 | 65.5 | 1.06x |
| rows 2, tokens 4, prefetch 32 | 68.3 | 1.11x |
| rows 4, tokens 4, prefetch 16 | 76.7 | 1.25x |
| rows 2, tokens 4, prefetch 8 | 81.2 | 1.32x |
| rows 2, tokens 8, prefetch 16 | 82.9 | 1.35x |
| rows 2, tokens 4, prefetch 16 | 85.0 | 1.38x |
| rows 4, tokens 1, prefetch 0 | 93.1 | 1.51x |
| rows 1, tokens 8, prefetch 16 | 98.9 | 1.61x |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 1536 x 576, 16 tokens, hot:

| shape | us | against ggml |
|---|---|---|
| rows 2, tokens 4, prefetch 32 | 453.7 | 1.07x |
| rows 2, tokens 4, prefetch 16 | 453.8 | 1.07x |
| rows 2, tokens 4, prefetch 8 | 454.4 | 1.07x |
| rows 2, tokens 2, prefetch 16 | 468.3 | 1.11x |
| rows 4, tokens 4, prefetch 16 | 472.4 | 1.12x |
| rows 1, tokens 4, prefetch 16 | 487.8 | 1.15x |
| rows 4, tokens 1, prefetch 0 | 515.4 | 1.22x |
| rows 1, tokens 8, prefetch 16 | 520.2 | 1.23x |
| rows 2, tokens 8, prefetch 16 | 527.5 | 1.25x |
| rows 2, tokens 1, prefetch 16 | 540.7 | 1.28x |
| rows 1, tokens 2, prefetch 16 | 550.9 | 1.30x |
| rows 1, tokens 1, prefetch 0 | 636.4 | 1.50x |
| rows 1, tokens 1, prefetch 16 | 652.1 | 1.54x |
| rows 1, tokens 1, prefetch 32 | 652.2 | 1.54x |
| rows 1, tokens 1, prefetch 64 | 653.4 | 1.54x |
