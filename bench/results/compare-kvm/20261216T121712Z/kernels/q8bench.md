| rows x cols | tokens | rabbit-infer, us | ggml, us | rabbit-infer / ggml | of which quantizing, us |
|---|---|---|---|---|---|
| 192 x 576 | 1 | 5.4 | 6.2 | 0.86x | 0.2 |
| 192 x 576 | 16 | 58.9 | 58.5 | 1.01x | 2.4 |
| 576 x 576 | 1 | 15.8 | 16.8 | 0.94x | 0.2 |
| 576 x 576 | 16 | 172.0 | 162.3 | 1.06x | 2.4 |
| 576 x 1536 | 1 | 38.7 | 40.0 | 0.97x | 0.4 |
| 576 x 1536 | 16 | 451.8 | 415.2 | 1.09x | 6.1 |
| 1536 x 576 | 1 | 42.2 | 43.8 | 0.96x | 0.2 |
| 1536 x 576 | 16 | 455.4 | 423.4 | 1.08x | 2.4 |
| 49152 x 576 | 1 | 1484.9 | 1941.6 | 0.76x | 0.2 |
| 49152 x 576 | 16 | 14551.4 | 15175.3 | 0.96x | 2.4 |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 576 x 576, 16 tokens, hot:

| shape | us | against ggml |
|---|---|---|
| rows 2, tokens 4, prefetch 32 | 169.2 | 1.04x |
| rows 2, tokens 4, prefetch 8 | 169.5 | 1.04x |
| rows 2, tokens 4, prefetch 16 | 169.7 | 1.05x |
| rows 2, tokens 2, prefetch 16 | 175.4 | 1.08x |
| rows 4, tokens 4, prefetch 16 | 176.1 | 1.09x |
| rows 1, tokens 4, prefetch 16 | 182.3 | 1.12x |
| rows 4, tokens 1, prefetch 0 | 192.2 | 1.18x |
| rows 1, tokens 8, prefetch 16 | 194.3 | 1.20x |
| rows 2, tokens 8, prefetch 16 | 197.2 | 1.22x |
| rows 2, tokens 1, prefetch 16 | 202.3 | 1.25x |
| rows 1, tokens 2, prefetch 16 | 206.1 | 1.27x |
| rows 1, tokens 1, prefetch 0 | 237.9 | 1.47x |
| rows 1, tokens 1, prefetch 16 | 244.1 | 1.50x |
| rows 1, tokens 1, prefetch 64 | 244.2 | 1.50x |
| rows 1, tokens 1, prefetch 32 | 244.2 | 1.51x |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 576 x 1536, 16 tokens, hot:

| shape | us | against ggml |
|---|---|---|
| rows 2, tokens 4, prefetch 16 | 444.9 | 1.07x |
| rows 2, tokens 4, prefetch 8 | 445.0 | 1.07x |
| rows 2, tokens 4, prefetch 32 | 445.9 | 1.07x |
| rows 2, tokens 2, prefetch 16 | 451.7 | 1.09x |
| rows 4, tokens 4, prefetch 16 | 462.5 | 1.11x |
| rows 1, tokens 4, prefetch 16 | 469.9 | 1.13x |
| rows 4, tokens 1, prefetch 0 | 497.1 | 1.20x |
| rows 1, tokens 8, prefetch 16 | 498.9 | 1.20x |
| rows 2, tokens 1, prefetch 16 | 510.2 | 1.23x |
| rows 2, tokens 8, prefetch 16 | 519.7 | 1.25x |
| rows 1, tokens 2, prefetch 16 | 524.8 | 1.26x |
| rows 1, tokens 1, prefetch 0 | 594.3 | 1.43x |
| rows 1, tokens 1, prefetch 32 | 601.7 | 1.45x |
| rows 1, tokens 1, prefetch 16 | 601.8 | 1.45x |
| rows 1, tokens 1, prefetch 64 | 604.2 | 1.46x |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 1024 distinct copies of 1536 x 576, one token:

| shape | us | against ggml |
|---|---|---|
| rows 1, tokens 1, prefetch 64 | 44.9 | 0.73x |
| rows 1, tokens 1, prefetch 32 | 46.5 | 0.76x |
| rows 1, tokens 1, prefetch 16 | 51.7 | 0.84x |
| rows 1, tokens 4, prefetch 16 | 52.2 | 0.85x |
| rows 1, tokens 2, prefetch 16 | 52.5 | 0.85x |
| rows 1, tokens 1, prefetch 0 | 59.0 | 0.96x |
| rows 2, tokens 1, prefetch 16 | 64.4 | 1.05x |
| rows 2, tokens 2, prefetch 16 | 65.6 | 1.07x |
| rows 2, tokens 4, prefetch 32 | 68.5 | 1.11x |
| rows 2, tokens 4, prefetch 8 | 69.6 | 1.13x |
| rows 4, tokens 4, prefetch 16 | 77.3 | 1.26x |
| rows 2, tokens 8, prefetch 16 | 82.9 | 1.35x |
| rows 2, tokens 4, prefetch 16 | 83.8 | 1.36x |
| rows 4, tokens 1, prefetch 0 | 93.7 | 1.52x |
| rows 1, tokens 8, prefetch 16 | 98.9 | 1.61x |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 1536 x 576, 16 tokens, hot:

| shape | us | against ggml |
|---|---|---|
| rows 2, tokens 4, prefetch 16 | 453.3 | 1.07x |
| rows 2, tokens 4, prefetch 32 | 453.5 | 1.07x |
| rows 2, tokens 4, prefetch 8 | 453.9 | 1.07x |
| rows 2, tokens 2, prefetch 16 | 467.6 | 1.10x |
| rows 4, tokens 4, prefetch 16 | 471.4 | 1.11x |
| rows 1, tokens 4, prefetch 16 | 486.7 | 1.15x |
| rows 4, tokens 1, prefetch 0 | 514.5 | 1.22x |
| rows 1, tokens 8, prefetch 16 | 518.0 | 1.22x |
| rows 2, tokens 8, prefetch 16 | 527.1 | 1.24x |
| rows 2, tokens 1, prefetch 16 | 540.2 | 1.28x |
| rows 1, tokens 2, prefetch 16 | 550.7 | 1.30x |
| rows 1, tokens 1, prefetch 0 | 635.5 | 1.50x |
| rows 1, tokens 1, prefetch 16 | 650.9 | 1.54x |
| rows 1, tokens 1, prefetch 32 | 651.5 | 1.54x |
| rows 1, tokens 1, prefetch 64 | 652.9 | 1.54x |
