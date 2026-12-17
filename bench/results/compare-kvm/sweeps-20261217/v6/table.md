Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 7/7 | 51.26 (50.85 to 57.70) | 254.00 (252.36 to 261.27) | 291.00 (289.60 to 293.36) | 96.74 (96.09 to 98.86) | 677.80 (677.50 to 681.60) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 7/7 | 57.16 (56.91 to 57.38) | 260.12 (259.47 to 260.92) | 290.99 (289.75 to 291.63) | 97.77 (97.35 to 98.23) | 417.10 (416.90 to 417.20) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| b64-p42 | 7/7 | 50.31 (49.92 to 50.73) | 246.21 (245.25 to 247.47) | 301.18 (299.61 to 302.13) | 134.22 (134.08 to 134.66) | 359.70 (359.40 to 359.70) | 13.38 (13.36 to 13.46) | 9.89 (9.71 to 10.58) | 7.75 (7.70 to 8.12) | 50.07 (49.67 to 50.49) | 7.44 (7.42 to 7.46) | 8.12 (8.10 to 8.33) | 8.12 (8.10 to 8.33) | 113832.00 (113832.00 to 113832.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |
| p-b64-p42 | 7/7 | 50.42 (49.80 to 51.23) | 267.42 (265.61 to 268.30) | 272.06 (271.01 to 274.05) | 132.54 (132.03 to 132.90) | 359.70 (359.50 to 359.90) | 13.39 (13.32 to 13.47) | 10.19 (9.60 to 11.08) | 7.77 (7.71 to 7.98) | 50.18 (49.56 to 50.98) | 7.54 (7.52 to 7.57) | 8.18 (8.03 to 8.21) | 8.18 (8.03 to 8.21) | 113832.00 (113832.00 to 113832.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
