Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 7/7 | 51.15 (50.63 to 60.88) | 253.61 (252.39 to 263.43) | 291.41 (288.95 to 292.77) | 96.30 (95.54 to 98.30) | 677.80 (677.60 to 679.80) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 7/7 | 57.22 (57.09 to 57.40) | 260.27 (259.79 to 260.87) | 290.60 (289.71 to 291.21) | 97.31 (96.83 to 97.58) | 417.20 (417.00 to 417.40) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| b64-p42 | 7/7 | 49.77 (49.68 to 50.09) | 232.03 (230.79 to 232.97) | 323.56 (322.61 to 326.31) | 134.28 (133.91 to 134.65) | 359.80 (359.50 to 359.90) | 13.52 (13.45 to 13.61) | 9.92 (9.83 to 10.03) | 7.43 (7.16 to 7.56) | 49.52 (49.44 to 49.85) | 7.44 (7.43 to 7.46) | 8.11 (8.00 to 8.15) | 8.11 (8.00 to 8.15) | 113832.00 (113832.00 to 113832.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
