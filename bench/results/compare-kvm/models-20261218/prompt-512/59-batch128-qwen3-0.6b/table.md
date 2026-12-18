Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rabbit-i8-default | 5/5 | 127.64 (122.70 to 129.92) | 897.85 (893.30 to 901.29) | 76.47 (76.33 to 77.24) | 31.98 (31.94 to 32.02) | 1659.70 (1659.40 to 1659.80) | 18.66 (18.57 to 18.70) | 54.34 (49.20 to 56.93) | 34.03 (33.23 to 34.35) | 126.19 (121.22 to 128.45) | 31.12 (31.09 to 31.16) | 36.38 (36.20 to 36.44) | 36.38 (36.20 to 36.44) | 411264.00 (411264.00 to 411264.00) | 759.00 (759.00 to 759.00) | 383.00 (383.00 to 383.00) | 383.00 (383.00 to 383.00) |
| llama-t1-mlock | 5/5 | 153.83 (153.12 to 154.29) | 944.78 (943.07 to 945.81) | 74.59 (74.53 to 74.69) | 23.72 (23.69 to 24.34) | 2835.90 (2831.60 to 2837.40) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 5/5 | 194.13 (193.56 to 194.57) | 988.34 (986.90 to 991.45) | 74.29 (74.04 to 74.37) | 24.07 (24.06 to 24.08) | 1731.40 (1731.20 to 1731.40) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
