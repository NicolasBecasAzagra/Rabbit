Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 3/3 | 54.34 (54.32 to 54.51) | 1850.53 (1841.96 to 1852.67) | 285.05 (284.71 to 286.44) | 72.15 (71.95 to 72.21) | 915.80 (914.40 to 917.00) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 3/3 | 71.83 (71.80 to 71.86) | 1891.06 (1880.89 to 1893.69) | 281.44 (281.03 to 283.02) | 73.63 (73.56 to 73.91) | 443.40 (443.30 to 443.40) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| b64-p42 | 3/3 | 84.22 (83.91 to 84.44) | 1781.88 (1781.15 to 1782.76) | 301.63 (301.44 to 301.67) | 101.63 (101.60 to 101.87) | 377.70 (377.70 to 378.30) | 13.23 (13.18 to 13.25) | 10.94 (10.88 to 11.63) | 9.94 (9.84 to 9.98) | 83.96 (83.64 to 84.20) | 9.85 (9.83 to 9.85) | 10.05 (9.99 to 10.06) | 10.05 (9.99 to 10.06) | 395352.00 (395352.00 to 395352.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
