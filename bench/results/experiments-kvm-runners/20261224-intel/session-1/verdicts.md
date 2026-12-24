| experiment | row | against | metric | median [min, max] | median [min, max] | verdict |
|---|---|---|---|---|---|---|
| same binary, writing | rabbit-llama-t1-mlock | llama-t1-mlock | decode_tps | 51.45 [50.39, 53.9] | 54.55 [52.72, 55.42] | tie (0.94x) |
| same binary, reading | rabbit-llama-t1-mlock | llama-t1-mlock | prefill_tps | 220.97 [218.7, 222.22] | 224.44 [218.12, 225.5] | tie (0.98x) |
| jitter of a token, p50 | rabbit-llama-t1-mlock | llama-t1-mlock | decode_p50_ms | 19.48 [18.51, 19.83] | 18.42 [17.97, 18.96] | tie (1.06x) |
| jitter of a token, p99 | rabbit-llama-t1-mlock | llama-t1-mlock | decode_p99_ms | 20.36 [19.75, 20.99] | 19.37 [19.06, 20.66] | tie (1.05x) |
| jitter of a token, worst | rabbit-llama-t1-mlock | llama-t1-mlock | decode_max_ms | 20.92 [19.87, 21.55] | 19.65 [19.14, 22.26] | tie (1.06x) |
| start of the program to the first token | rabbit-llama-t1-mlock | llama-t1-mlock | first_ms | 339.89 [337.72, 341.66] | 331.72 [330.35, 340.57] | tie (1.02x) |
| boot of the machine to the program | rabbit-llama-t1-mlock | llama-t1-mlock | boot_ms | 1416.8 [1407.3, 1417.7] | 1737.2 [1731.3, 1759.3] | win (0.82x) |
| cold start to the first token | rabbit-llama-t1-mlock | llama-t1-mlock | power_ms | 1756.6 [1745.1, 1758.4] | 2072.6 [2063, 2091] | win (0.85x) |
| Rabbit: weights pinned before, first token | rabbit-i8-b64 | rabbit-i8-b64-nopin | first_ms | 378.19 [375.2, 383.6] | 377.46 [374.82, 385.64] | tie (1.00x) |
| Rabbit: large pages, first token | rabbit-i8-b64 | rabbit-i8-b64-4k | first_ms | 378.19 [375.2, 383.6] | 400.31 [394.81, 405.34] | win (0.94x) |
| Rabbit: large pages, writing | rabbit-i8-b64 | rabbit-i8-b64-4k | decode_tps | 69.08 [65.66, 72.11] | 68.41 [67.33, 71.31] | tie (1.01x) |
| Rabbit: large pages, reading | rabbit-i8-b64 | rabbit-i8-b64-4k | prefill_tps | 219.4 [215.42, 220.04] | 219.09 [216.26, 221.89] | tie (1.00x) |
