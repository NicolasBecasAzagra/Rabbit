| experiment | row | against | metric | median [min, max] | median [min, max] | verdict |
|---|---|---|---|---|---|---|
| same binary, writing | rabbit-llama-t1-mlock | llama-t1-mlock | decode_tps | 56.89 [53.54, 58.63] | 61.61 [54.21, 65.78] | tie (0.92x) |
| same binary, reading | rabbit-llama-t1-mlock | llama-t1-mlock | prefill_tps | 288.09 [287.62, 289.33] | 291.15 [256.77, 293.7] | tie (0.99x) |
| jitter of a token, p50 | rabbit-llama-t1-mlock | llama-t1-mlock | decode_p50_ms | 17.66 [16.88, 18.76] | 16.15 [14.97, 18.5] | tie (1.09x) |
| jitter of a token, p99 | rabbit-llama-t1-mlock | llama-t1-mlock | decode_p99_ms | 19.82 [19.41, 20.28] | 18.52 [18.32, 19.34] | loss (1.07x) |
| jitter of a token, worst | rabbit-llama-t1-mlock | llama-t1-mlock | decode_max_ms | 20.27 [19.57, 20.48] | 18.88 [18.42, 19.5] | loss (1.07x) |
| start of the program to the first token | rabbit-llama-t1-mlock | llama-t1-mlock | first_ms | 264.76 [263.73, 265.54] | 256.37 [254.96, 292.23] | tie (1.03x) |
| boot of the machine to the program | rabbit-llama-t1-mlock | llama-t1-mlock | boot_ms | 1294.7 [1289.7, 1304.3] | 1454.5 [1428.4, 1597.1] | win (0.89x) |
| cold start to the first token | rabbit-llama-t1-mlock | llama-t1-mlock | power_ms | 1559.5 [1555.2, 1569.4] | 1710.2 [1683.6, 1889.3] | win (0.91x) |
| Rabbit: weights pinned before, first token | rabbit-i8-b64 | rabbit-i8-b64-nopin | first_ms | 286.65 [285.13, 288.55] | 286.44 [283.99, 325.21] | tie (1.00x) |
| Rabbit: large pages, first token | rabbit-i8-b64 | rabbit-i8-b64-4k | first_ms | 286.65 [285.13, 288.55] | 311.06 [306.31, 356.12] | win (0.92x) |
| Rabbit: large pages, writing | rabbit-i8-b64 | rabbit-i8-b64-4k | decode_tps | 82.2 [79.07, 86.12] | 76.49 [71.3, 83.62] | tie (1.07x) |
| Rabbit: large pages, reading | rabbit-i8-b64 | rabbit-i8-b64-4k | prefill_tps | 293.6 [292.25, 295.39] | 294.29 [258.52, 297.23] | tie (1.00x) |
