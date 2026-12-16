| rows x cols | tokens | rabbit-infer, us | ggml, us | rabbit-infer / ggml | of which quantizing, us |
|---|---|---|---|---|---|
| 192 x 576 | 1 | 5.5 | 6.3 | 0.87x | 0.2 |
| 192 x 576 | 16 | 61.6 | 58.8 | 1.05x | 2.5 |
| 576 x 576 | 1 | 16.0 | 16.9 | 0.95x | 0.2 |
| 576 x 576 | 16 | 180.2 | 163.2 | 1.10x | 2.5 |
| 576 x 1536 | 1 | 38.9 | 40.2 | 0.97x | 0.4 |
| 576 x 1536 | 16 | 476.2 | 417.7 | 1.14x | 6.1 |
| 1536 x 576 | 1 | 42.7 | 44.0 | 0.97x | 0.2 |
| 1536 x 576 | 16 | 477.9 | 426.0 | 1.12x | 2.5 |
| 49152 x 576 | 1 | 1659.9 | 1947.7 | 0.85x | 0.2 |
| 49152 x 576 | 16 | 16201.1 | 15155.0 | 1.07x | 2.5 |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 576 x 576, 16 tokens, hot:

| shape | us | against ggml |
|---|---|---|
| rows 2, tokens 4, prefetch 16 | 171.1 | 1.05x |
| rows 2, tokens 2, prefetch 16 | 177.5 | 1.09x |
| rows 4, tokens 4, prefetch 16 | 177.9 | 1.09x |
| rows 1, tokens 4, prefetch 16 | 184.2 | 1.13x |
| rows 4, tokens 1, prefetch 0 | 193.8 | 1.19x |
| rows 1, tokens 8, prefetch 16 | 195.6 | 1.20x |
| rows 2, tokens 8, prefetch 16 | 198.4 | 1.22x |
| rows 2, tokens 1, prefetch 16 | 204.7 | 1.25x |
| rows 1, tokens 2, prefetch 16 | 208.0 | 1.27x |
| rows 1, tokens 1, prefetch 0 | 239.7 | 1.47x |
| rows 1, tokens 1, prefetch 16 | 246.1 | 1.51x |
| rows 1, tokens 1, prefetch 32 | 246.2 | 1.51x |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 576 x 1536, 16 tokens, hot:

| shape | us | against ggml |
|---|---|---|
| rows 2, tokens 4, prefetch 16 | 450.6 | 1.08x |
| rows 2, tokens 2, prefetch 16 | 455.5 | 1.09x |
| rows 4, tokens 4, prefetch 16 | 471.4 | 1.13x |
| rows 1, tokens 4, prefetch 16 | 474.8 | 1.14x |
| rows 4, tokens 1, prefetch 0 | 501.8 | 1.20x |
| rows 1, tokens 8, prefetch 16 | 504.8 | 1.21x |
| rows 2, tokens 1, prefetch 16 | 513.8 | 1.23x |
| rows 2, tokens 8, prefetch 16 | 525.6 | 1.26x |
| rows 1, tokens 2, prefetch 16 | 528.7 | 1.27x |
| rows 1, tokens 1, prefetch 0 | 600.6 | 1.44x |
| rows 1, tokens 1, prefetch 16 | 608.1 | 1.46x |
| rows 1, tokens 1, prefetch 32 | 608.7 | 1.46x |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 1024 distinct copies of 1536 x 576, one token:

| shape | us | against ggml |
|---|---|---|
| rows 1, tokens 1, prefetch 32 | 46.6 | 0.76x |
| rows 1, tokens 1, prefetch 16 | 52.0 | 0.84x |
| rows 1, tokens 4, prefetch 16 | 52.3 | 0.85x |
| rows 1, tokens 2, prefetch 16 | 52.7 | 0.85x |
| rows 1, tokens 1, prefetch 0 | 59.2 | 0.96x |
| rows 2, tokens 1, prefetch 16 | 65.5 | 1.06x |
| rows 2, tokens 2, prefetch 16 | 66.2 | 1.07x |
| rows 4, tokens 4, prefetch 16 | 77.5 | 1.26x |
| rows 2, tokens 4, prefetch 16 | 85.4 | 1.38x |
| rows 2, tokens 8, prefetch 16 | 85.4 | 1.38x |
| rows 4, tokens 1, prefetch 0 | 94.5 | 1.53x |
| rows 1, tokens 8, prefetch 16 | 100.1 | 1.62x |

Shapes of the kernel of `rabbit-infer` (rows, tokens, blocks prefetched), 1536 x 576, 16 tokens, hot:

| shape | us | against ggml |
|---|---|---|
| rows 2, tokens 4, prefetch 16 | 457.6 | 1.07x |
| rows 2, tokens 2, prefetch 16 | 472.8 | 1.11x |
| rows 4, tokens 4, prefetch 16 | 477.0 | 1.12x |
| rows 1, tokens 4, prefetch 16 | 492.6 | 1.16x |
| rows 4, tokens 1, prefetch 0 | 518.5 | 1.22x |
| rows 1, tokens 8, prefetch 16 | 522.9 | 1.23x |
| rows 2, tokens 8, prefetch 16 | 532.5 | 1.25x |
| rows 2, tokens 1, prefetch 16 | 545.4 | 1.28x |
| rows 1, tokens 2, prefetch 16 | 555.5 | 1.30x |
| rows 1, tokens 1, prefetch 0 | 640.8 | 1.50x |
| rows 1, tokens 1, prefetch 16 | 656.7 | 1.54x |
| rows 1, tokens 1, prefetch 32 | 656.9 | 1.54x |
