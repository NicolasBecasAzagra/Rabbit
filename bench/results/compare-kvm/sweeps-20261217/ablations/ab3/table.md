Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b64-p42 | 3/3 | 51.00 (49.84 to 51.14) | 64.55 (63.22 to 64.91) | 4397.41 (4243.38 to 4410.23) | 134.19 (134.03 to 134.22) | 359.70 (359.60 to 359.80) | 13.45 (13.41 to 13.51) | 10.87 (9.74 to 10.90) | 7.56 (7.56 to 7.78) | 50.76 (49.60 to 50.88) | 7.44 (7.43 to 7.44) | 8.39 (8.38 to 8.43) | 8.39 (8.38 to 8.43) | 113220.00 (113220.00 to 113220.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
