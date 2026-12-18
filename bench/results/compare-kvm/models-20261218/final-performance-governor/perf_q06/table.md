Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 5/5 | 153.40 (151.84 to 154.89) | 865.34 (862.88 to 865.92) | 74.47 (74.41 to 74.60) | 23.83 (23.81 to 24.48) | 2832.00 (2830.40 to 2835.80) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 5/5 | 194.22 (193.15 to 196.29) | 908.72 (905.41 to 912.66) | 74.16 (73.98 to 74.41) | 24.14 (24.11 to 24.20) | 1731.30 (1731.30 to 1731.40) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| b64-p42 | 5/5 | 127.64 (125.95 to 135.16) | 821.07 (807.84 to 824.13) | 77.27 (76.10 to 77.72) | 32.02 (31.97 to 32.07) | 1657.50 (1657.30 to 1657.70) | 18.69 (18.56 to 18.79) | 51.56 (51.37 to 59.78) | 36.50 (35.72 to 37.24) | 126.16 (124.48 to 133.66) | 31.15 (31.06 to 31.21) | 33.02 (32.95 to 33.91) | 33.02 (32.95 to 33.91) | 404736.00 (404736.00 to 404736.00) | 759.00 (759.00 to 759.00) | 383.00 (383.00 to 383.00) | 383.00 (383.00 to 383.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
