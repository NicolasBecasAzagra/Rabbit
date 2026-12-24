| experiment | row | against | metric | median [min, max] | median [min, max] | verdict |
|---|---|---|---|---|---|---|
| same binary, writing | rabbit-llama-t1-mlock | llama-t1-mlock | decode_tps | 111.77 [108.48, 113.77] | 114.83 [97.06, 117.95] | tie (0.97x) |
| same binary, reading | rabbit-llama-t1-mlock | llama-t1-mlock | prefill_tps | 311.84 [307.06, 313.92] | 307.79 [303.58, 311.67] | tie (1.01x) |
| jitter of a token, p50 | rabbit-llama-t1-mlock | llama-t1-mlock | decode_p50_ms | 8.94 [8.76, 9.24] | 8.68 [8.47, 10.3] | tie (1.03x) |
| jitter of a token, p99 | rabbit-llama-t1-mlock | llama-t1-mlock | decode_p99_ms | 9.82 [9.34, 12.45] | 9.55 [9.1, 10.99] | tie (1.03x) |
| jitter of a token, worst | rabbit-llama-t1-mlock | llama-t1-mlock | decode_max_ms | 10.45 [9.69, 16.29] | 9.83 [9.44, 11] | tie (1.06x) |
| start of the program to the first token | rabbit-llama-t1-mlock | llama-t1-mlock | first_ms | 239.95 [238.06, 244.31] | 254.87 [252.09, 261.58] | win (0.94x) |
| boot of the machine to the program | rabbit-llama-t1-mlock | llama-t1-mlock | boot_ms | 1870.7 [1860.8, 1881.1] | 1471.4 [1458.5, 1498.5] | loss (1.27x) |
| cold start to the first token | rabbit-llama-t1-mlock | llama-t1-mlock | power_ms | 2108.7 [2100.7, 2125.4] | 1725.4 [1714.4, 1760] | loss (1.22x) |
| Rabbit: weights pinned before, first token | rabbit-i8-b64 | rabbit-i8-b64-nopin | first_ms | 241.79 [241.25, 244.32] | 240.89 [239.44, 242.34] | tie (1.00x) |
| Rabbit: large pages, first token | rabbit-i8-b64 | rabbit-i8-b64-4k | first_ms | 241.79 [241.25, 244.32] | 271.93 [270.97, 288.9] | win (0.89x) |
| Rabbit: large pages, writing | rabbit-i8-b64 | rabbit-i8-b64-4k | decode_tps | 127.52 [126.12, 129.63] | 125.98 [120.98, 126.96] | tie (1.01x) |
| Rabbit: large pages, reading | rabbit-i8-b64 | rabbit-i8-b64-4k | prefill_tps | 328.83 [324.93, 330.6] | 329.18 [325.52, 330.25] | tie (1.00x) |
