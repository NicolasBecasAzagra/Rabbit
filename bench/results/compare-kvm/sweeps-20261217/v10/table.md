Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 7/7 | 51.03 (50.67 to 52.06) | 253.98 (253.18 to 254.96) | 290.79 (290.23 to 291.42) | 96.23 (95.16 to 96.37) | 677.90 (677.40 to 679.70) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 7/7 | 57.31 (56.89 to 57.56) | 260.87 (259.77 to 261.49) | 289.90 (289.32 to 291.16) | 97.72 (97.54 to 97.98) | 417.20 (416.90 to 417.30) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| b64-p42 | 7/7 | 49.76 (49.51 to 50.19) | 234.14 (232.02 to 234.38) | 320.71 (319.51 to 323.27) | 134.20 (133.92 to 134.69) | 359.70 (359.60 to 359.80) | 13.45 (13.42 to 13.54) | 10.20 (10.02 to 10.67) | 7.12 (6.90 to 7.19) | 49.52 (49.27 to 49.93) | 7.44 (7.42 to 7.46) | 8.10 (8.09 to 8.14) | 8.10 (8.09 to 8.14) | 113832.00 (113832.00 to 113832.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |
| p-b64-p42 | 7/7 | 49.68 (49.26 to 50.25) | 255.17 (253.68 to 256.34) | 286.74 (285.58 to 289.66) | 132.51 (132.16 to 132.85) | 359.70 (359.60 to 359.90) | 13.51 (13.46 to 13.82) | 9.98 (9.83 to 10.30) | 7.09 (6.93 to 7.24) | 49.44 (49.01 to 50.02) | 7.54 (7.52 to 7.56) | 8.18 (8.00 to 8.46) | 8.18 (8.00 to 8.46) | 113832.00 (113832.00 to 113832.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
