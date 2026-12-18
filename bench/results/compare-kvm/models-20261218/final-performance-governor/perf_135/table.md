Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 7/7 | 52.62 (52.41 to 53.02) | 256.57 (255.39 to 257.01) | 289.85 (288.65 to 290.81) | 96.06 (95.61 to 98.24) | 889.60 (887.80 to 891.80) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 7/7 | 74.68 (74.47 to 75.11) | 278.49 (277.37 to 279.68) | 289.49 (288.36 to 290.93) | 97.43 (97.15 to 97.74) | 419.20 (419.00 to 419.50) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| b64-p42 | 7/7 | 53.04 (52.85 to 53.47) | 246.79 (246.10 to 249.31) | 304.36 (300.58 to 306.12) | 132.23 (131.37 to 132.46) | 361.90 (361.70 to 362.00) | 13.10 (13.00 to 13.13) | 11.29 (11.26 to 11.56) | 9.77 (9.62 to 9.93) | 52.81 (52.61 to 53.24) | 7.52 (7.50 to 7.55) | 9.58 (9.49 to 9.71) | 9.58 (9.49 to 9.71) | 113832.00 (113832.00 to 113832.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
