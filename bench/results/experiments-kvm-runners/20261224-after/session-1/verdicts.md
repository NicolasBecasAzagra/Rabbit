| experiment | row | against | metric | median [min, max] | median [min, max] | verdict |
|---|---|---|---|---|---|---|
| same binary, writing | rabbit-llama-t1-mlock | llama-t1-mlock | decode_tps | 159.05 [156.03, 162.97] | 161.68 [155.5, 166.49] | tie (0.98x) |
| same binary, reading | rabbit-llama-t1-mlock | llama-t1-mlock | prefill_tps | 424.08 [418.29, 439.73] | 423.07 [419.77, 441.74] | tie (1.00x) |
| jitter of a token, p50 | rabbit-llama-t1-mlock | llama-t1-mlock | decode_p50_ms | 6.27 [6.15, 6.35] | 6.14 [5.91, 6.46] | tie (1.02x) |
| jitter of a token, p99 | rabbit-llama-t1-mlock | llama-t1-mlock | decode_p99_ms | 6.93 [6.6, 9.84] | 7.3 [6.8, 11.68] | tie (0.95x) |
| jitter of a token, worst | rabbit-llama-t1-mlock | llama-t1-mlock | decode_max_ms | 7.04 [6.7, 13.4] | 7.5 [7.39, 12.14] | tie (0.94x) |
| start of the program to the first token | rabbit-llama-t1-mlock | llama-t1-mlock | first_ms | 178.95 [172.61, 181.65] | 195.69 [185.46, 198.45] | win (0.91x) |
| boot of the machine to the program | rabbit-llama-t1-mlock | llama-t1-mlock | boot_ms | 1800.4 [1772.4, 1821.3] | 1412.7 [1407.2, 1431.1] | loss (1.27x) |
| cold start to the first token | rabbit-llama-t1-mlock | llama-t1-mlock | power_ms | 1981.6 [1945.7, 2000.9] | 1609.7 [1597.9, 1626.8] | loss (1.23x) |
| Rabbit: weights pinned before, first token | rabbit-i8-b64 | rabbit-i8-b64-nopin | first_ms | 185.63 [184.82, 189.41] | 184.6 [182.05, 189.37] | tie (1.01x) |
| Rabbit: large pages, first token | rabbit-i8-b64 | rabbit-i8-b64-4k | first_ms | 185.63 [184.82, 189.41] | 214.74 [211.06, 221.77] | win (0.86x) |
| Rabbit: large pages, writing | rabbit-i8-b64 | rabbit-i8-b64-4k | decode_tps | 165.23 [150.59, 166.76] | 163.79 [150.68, 167.38] | tie (1.01x) |
| Rabbit: large pages, reading | rabbit-i8-b64 | rabbit-i8-b64-4k | prefill_tps | 454.77 [445.89, 462.02] | 454.74 [432.19, 462.16] | tie (1.00x) |
