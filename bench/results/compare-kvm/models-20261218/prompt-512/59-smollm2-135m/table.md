Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 5/5 | 53.01 (52.31 to 53.26) | 256.94 (255.31 to 258.30) | 289.67 (287.40 to 290.64) | 95.98 (95.79 to 98.07) | 888.20 (885.80 to 891.60) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 5/5 | 75.75 (74.55 to 76.14) | 280.83 (278.77 to 281.80) | 287.64 (286.64 to 288.90) | 97.54 (97.11 to 97.67) | 419.40 (419.30 to 419.60) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| b64-p42 | 5/5 | 53.59 (53.49 to 53.70) | 248.74 (247.71 to 249.08) | 302.18 (301.98 to 303.93) | 132.38 (132.31 to 132.61) | 361.90 (361.90 to 362.10) | 13.16 (13.06 to 13.41) | 11.25 (11.23 to 11.34) | 9.98 (9.92 to 10.12) | 53.34 (53.25 to 53.46) | 7.50 (7.50 to 7.51) | 9.54 (9.50 to 9.57) | 9.54 (9.50 to 9.57) | 113832.00 (113832.00 to 113832.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
