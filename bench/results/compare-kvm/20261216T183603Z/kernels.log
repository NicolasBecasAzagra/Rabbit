| rows x cols | tokens | rabbit-infer, us | ggml, us | rabbit-infer / ggml | of which quantizing, us |
|---|---|---|---|---|---|
| 192 x 576 | 1 | 5.3 | 6.1 | 0.86x | 0.2 |
| 192 x 576 | 16 | 57.6 | 57.0 | 1.01x | 2.4 |
| 576 x 576 | 1 | 15.5 | 16.4 | 0.94x | 0.2 |
| 576 x 576 | 16 | 168.3 | 158.3 | 1.06x | 2.4 |
| 576 x 1536 | 1 | 38.0 | 39.1 | 0.97x | 0.4 |
| 576 x 1536 | 16 | 440.8 | 407.2 | 1.08x | 5.9 |
| 1536 x 576 | 1 | 41.5 | 42.9 | 0.97x | 0.2 |
| 1536 x 576 | 16 | 444.2 | 414.1 | 1.07x | 2.4 |
| 49152 x 576 | 1 | 1449.3 | 1894.6 | 0.76x | 0.2 |
| 49152 x 576 | 16 | 14229.2 | 14812.5 | 0.96x | 2.4 |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 576 x 576, 16 tokens, hot:

| shape | us | against ggml |
|---|---|---|
| rows 2, tokens 4, prefetch 16 | 165.9 | 1.05x |
| rows 2, tokens 4, prefetch 8 | 166.1 | 1.05x |
| rows 2, tokens 4, prefetch 32 | 166.3 | 1.05x |
| rows 2, tokens 2, prefetch 16 | 172.4 | 1.09x |
| rows 4, tokens 4, prefetch 16 | 173.0 | 1.09x |
| rows 1, tokens 4, prefetch 16 | 179.3 | 1.13x |
| rows 4, tokens 1, prefetch 0 | 187.7 | 1.19x |
| rows 1, tokens 8, prefetch 16 | 190.5 | 1.20x |
| rows 2, tokens 8, prefetch 16 | 193.1 | 1.22x |
| rows 2, tokens 1, prefetch 16 | 197.1 | 1.25x |
| rows 1, tokens 2, prefetch 16 | 202.8 | 1.28x |
| rows 1, tokens 1, prefetch 0 | 233.5 | 1.47x |
| rows 1, tokens 1, prefetch 16 | 239.4 | 1.51x |
| rows 1, tokens 1, prefetch 64 | 239.6 | 1.51x |
| rows 1, tokens 1, prefetch 32 | 239.7 | 1.51x |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 576 x 1536, 16 tokens, hot:

| shape | us | against ggml |
|---|---|---|
| rows 2, tokens 4, prefetch 16 | 436.3 | 1.07x |
| rows 2, tokens 4, prefetch 8 | 436.7 | 1.07x |
| rows 2, tokens 4, prefetch 32 | 436.8 | 1.07x |
| rows 2, tokens 2, prefetch 16 | 443.4 | 1.09x |
| rows 4, tokens 4, prefetch 16 | 454.9 | 1.12x |
| rows 1, tokens 4, prefetch 16 | 461.7 | 1.13x |
| rows 4, tokens 1, prefetch 0 | 488.1 | 1.20x |
| rows 1, tokens 8, prefetch 16 | 490.4 | 1.20x |
| rows 2, tokens 1, prefetch 16 | 501.2 | 1.23x |
| rows 2, tokens 8, prefetch 16 | 510.8 | 1.25x |
| rows 1, tokens 2, prefetch 16 | 515.9 | 1.27x |
| rows 1, tokens 1, prefetch 0 | 584.8 | 1.44x |
| rows 1, tokens 1, prefetch 32 | 590.8 | 1.45x |
| rows 1, tokens 1, prefetch 16 | 591.3 | 1.45x |
| rows 1, tokens 1, prefetch 64 | 593.2 | 1.46x |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 1024 distinct copies of 1536 x 576, one token:

| shape | us | against ggml |
|---|---|---|
| rows 1, tokens 1, prefetch 64 | 44.2 | 0.74x |
| rows 1, tokens 1, prefetch 32 | 45.6 | 0.76x |
| rows 1, tokens 1, prefetch 16 | 50.5 | 0.84x |
| rows 1, tokens 4, prefetch 16 | 51.1 | 0.85x |
| rows 1, tokens 2, prefetch 16 | 51.3 | 0.85x |
| rows 1, tokens 1, prefetch 0 | 57.9 | 0.96x |
| rows 2, tokens 1, prefetch 16 | 63.0 | 1.05x |
| rows 2, tokens 2, prefetch 16 | 64.2 | 1.07x |
| rows 2, tokens 4, prefetch 32 | 67.0 | 1.12x |
| rows 2, tokens 4, prefetch 8 | 68.4 | 1.14x |
| rows 4, tokens 4, prefetch 16 | 75.2 | 1.25x |
| rows 2, tokens 8, prefetch 16 | 81.4 | 1.35x |
| rows 2, tokens 4, prefetch 16 | 82.4 | 1.37x |
| rows 4, tokens 1, prefetch 0 | 92.2 | 1.53x |
| rows 1, tokens 8, prefetch 16 | 97.5 | 1.62x |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 1536 x 576, 16 tokens, hot:

| shape | us | against ggml |
|---|---|---|
| rows 2, tokens 4, prefetch 16 | 443.9 | 1.07x |
| rows 2, tokens 4, prefetch 8 | 444.4 | 1.07x |
| rows 2, tokens 4, prefetch 32 | 444.4 | 1.07x |
| rows 2, tokens 2, prefetch 16 | 459.2 | 1.11x |
| rows 4, tokens 4, prefetch 16 | 463.9 | 1.12x |
| rows 1, tokens 4, prefetch 16 | 478.9 | 1.16x |
| rows 4, tokens 1, prefetch 0 | 505.6 | 1.22x |
| rows 1, tokens 8, prefetch 16 | 509.5 | 1.23x |
| rows 2, tokens 8, prefetch 16 | 517.6 | 1.25x |
| rows 2, tokens 1, prefetch 16 | 531.1 | 1.28x |
| rows 1, tokens 2, prefetch 16 | 541.8 | 1.31x |
| rows 1, tokens 1, prefetch 0 | 623.9 | 1.51x |
| rows 1, tokens 1, prefetch 16 | 639.4 | 1.54x |
| rows 1, tokens 1, prefetch 32 | 640.7 | 1.55x |
| rows 1, tokens 1, prefetch 64 | 642.1 | 1.55x |
