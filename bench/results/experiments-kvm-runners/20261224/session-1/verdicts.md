| experiment | row | against | metric | median [min, max] | median [min, max] | verdict |
|---|---|---|---|---|---|---|
| same binary, writing | rabbit-llama-t1-mlock | llama-t1-mlock | decode_tps | 143.09 [137.76, 147.38] | 152.21 [147.57, 155.48] | loss (0.94x) |
| same binary, reading | rabbit-llama-t1-mlock | llama-t1-mlock | prefill_tps | 396.8 [393.98, 401.34] | 414.94 [407.67, 419.35] | loss (0.96x) |
| jitter of a token, p50 | rabbit-llama-t1-mlock | llama-t1-mlock | decode_p50_ms | 6.94 [6.74, 7.14] | 6.56 [6.4, 6.74] | tie (1.06x) |
| jitter of a token, p99 | rabbit-llama-t1-mlock | llama-t1-mlock | decode_p99_ms | 7.74 [7.49, 12.49] | 7.53 [7.32, 8.29] | tie (1.03x) |
| jitter of a token, worst | rabbit-llama-t1-mlock | llama-t1-mlock | decode_max_ms | 7.81 [7.65, 19.4] | 7.99 [7.71, 9.84] | tie (0.98x) |
| start of the program to the first token | rabbit-llama-t1-mlock | llama-t1-mlock | first_ms | 192.19 [190.05, 196.12] | 204.85 [197.29, 206.66] | win (0.94x) |
| boot of the machine to the program | rabbit-llama-t1-mlock | llama-t1-mlock | boot_ms | 1653.9 [1630.3, 1675] | 1447.2 [1421.3, 1451.5] | loss (1.14x) |
| cold start to the first token | rabbit-llama-t1-mlock | llama-t1-mlock | power_ms | 1849.4 [1820.8, 1871.2] | 1647.7 [1625.6, 1657.7] | loss (1.12x) |
| Rabbit: weights pinned before, first token | rabbit-i8-b64 | rabbit-i8-b64-nopin | first_ms | 198.57 [197.25, 200.3] | 198.49 [197.39, 200.45] | tie (1.00x) |
| Rabbit: large pages, first token | rabbit-i8-b64 | rabbit-i8-b64-4k | first_ms | 198.57 [197.25, 200.3] | 228.3 [225.24, 233.02] | win (0.87x) |
| Rabbit: large pages, writing | rabbit-i8-b64 | rabbit-i8-b64-4k | decode_tps | 150.86 [134.3, 151.59] | 149.67 [146.07, 152.39] | tie (1.01x) |
| Rabbit: large pages, reading | rabbit-i8-b64 | rabbit-i8-b64-4k | prefill_tps | 428.29 [423.09, 430.59] | 427.26 [419.64, 430.36] | tie (1.00x) |
