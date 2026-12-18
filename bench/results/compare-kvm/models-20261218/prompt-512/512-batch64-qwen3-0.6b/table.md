Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 3/3 | 160.73 (160.29 to 162.34) | 7193.51 (7164.94 to 7206.08) | 72.80 (72.67 to 73.12) | 19.88 (19.84 to 20.31) | 2916.70 (2914.80 to 2917.90) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 3/3 | 216.00 (214.81 to 216.12) | 7339.58 (7334.95 to 7339.76) | 71.88 (71.87 to 71.91) | 19.94 (19.93 to 19.94) | 1811.30 (1811.30 to 1811.50) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| b64-p42 | 3/3 | 155.58 (155.49 to 156.02) | 6930.75 (6924.83 to 6933.15) | 75.57 (75.55 to 75.64) | 25.56 (25.54 to 25.58) | 1759.70 (1759.50 to 1759.80) | 17.33 (17.27 to 17.41) | 51.31 (51.23 to 51.34) | 35.58 (35.54 to 35.66) | 154.10 (153.96 to 154.52) | 39.06 (38.92 to 39.09) | 41.85 (41.73 to 42.55) | 41.85 (41.73 to 42.55) | 934592.00 (934592.00 to 934592.00) | 759.00 (759.00 to 759.00) | 383.00 (383.00 to 383.00) | 383.00 (383.00 to 383.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
