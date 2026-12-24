| experiment | row | against | metric | median [min, max] | median [min, max] | verdict |
|---|---|---|---|---|---|---|
| same binary, writing | rabbit-llama-t1-mlock | llama-t1-mlock | decode_tps | 75.52 [73.25, 77.87] | 83.33 [83.16, 85.61] | loss (0.91x) |
| same binary, reading | rabbit-llama-t1-mlock | llama-t1-mlock | prefill_tps | 248.55 [247.18, 250.26] | 270.69 [269.8, 271.92] | loss (0.92x) |
| jitter of a token, p50 | rabbit-llama-t1-mlock | llama-t1-mlock | decode_p50_ms | 13.29 [12.81, 13.55] | 11.93 [11.63, 12.03] | loss (1.11x) |
| jitter of a token, p99 | rabbit-llama-t1-mlock | llama-t1-mlock | decode_p99_ms | 14.39 [14.17, 16.72] | 12.88 [12.7, 14.07] | loss (1.12x) |
| jitter of a token, worst | rabbit-llama-t1-mlock | llama-t1-mlock | decode_max_ms | 14.74 [14.29, 21.44] | 12.92 [12.82, 14.11] | loss (1.14x) |
| start of the program to the first token | rabbit-llama-t1-mlock | llama-t1-mlock | first_ms | 307.8 [304.38, 314.45] | 296.88 [294.46, 299.42] | loss (1.04x) |
| boot of the machine to the program | rabbit-llama-t1-mlock | llama-t1-mlock | boot_ms | 1806.1 [1791.3, 1817] | 1715.8 [1699.4, 1749.1] | loss (1.05x) |
| cold start to the first token | rabbit-llama-t1-mlock | llama-t1-mlock | power_ms | 2113.9 [2099.9, 2126.3] | 2014.5 [1996, 2046.6] | loss (1.05x) |
| Rabbit: weights pinned before, first token | rabbit-i8-b64 | rabbit-i8-b64-nopin | first_ms | 300.32 [295.79, 302.27] | 300.2 [296.8, 301.85] | tie (1.00x) |
| Rabbit: large pages, first token | rabbit-i8-b64 | rabbit-i8-b64-4k | first_ms | 300.32 [295.79, 302.27] | 325.44 [324.25, 332.15] | win (0.92x) |
| Rabbit: large pages, writing | rabbit-i8-b64 | rabbit-i8-b64-4k | decode_tps | 102.09 [100.06, 104.33] | 96.06 [94.21, 99.39] | win (1.06x) |
| Rabbit: large pages, reading | rabbit-i8-b64 | rabbit-i8-b64-4k | prefill_tps | 274.69 [271.25, 278.19] | 276.47 [273.59, 277.75] | tie (0.99x) |
