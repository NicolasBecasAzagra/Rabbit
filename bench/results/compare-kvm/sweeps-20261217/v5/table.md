Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 7/7 | 51.22 (50.74 to 71.66) | 253.97 (252.35 to 278.40) | 291.51 (285.38 to 292.65) | 96.58 (94.80 to 97.92) | 677.80 (673.50 to 680.20) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 7/7 | 57.21 (56.91 to 57.72) | 260.25 (259.51 to 260.95) | 290.65 (289.96 to 291.54) | 97.78 (97.23 to 98.35) | 417.00 (416.90 to 417.40) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| b64-p42 | 7/7 | 49.92 (49.66 to 50.35) | 246.17 (245.44 to 247.23) | 300.49 (299.20 to 301.89) | 134.54 (134.41 to 135.14) | 359.70 (359.50 to 359.90) | 13.52 (13.41 to 13.62) | 9.70 (9.55 to 10.15) | 7.60 (7.58 to 7.69) | 49.67 (49.43 to 50.10) | 7.43 (7.39 to 7.44) | 8.13 (8.09 to 8.14) | 8.13 (8.09 to 8.14) | 113832.00 (113832.00 to 113832.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |
| p-b64-p42 | 7/7 | 50.02 (49.86 to 51.31) | 268.18 (267.14 to 269.99) | 271.42 (269.75 to 271.67) | 132.68 (132.40 to 133.09) | 359.70 (359.40 to 359.80) | 13.55 (13.41 to 13.67) | 10.06 (9.65 to 11.09) | 7.60 (7.58 to 7.61) | 49.78 (49.62 to 51.05) | 7.54 (7.51 to 7.55) | 8.18 (8.04 to 8.20) | 8.18 (8.04 to 8.20) | 113832.00 (113832.00 to 113832.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
