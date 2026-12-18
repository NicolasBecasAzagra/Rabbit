Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 5/5 | 154.15 (153.00 to 154.42) | 945.31 (941.55 to 946.90) | 74.58 (74.40 to 74.82) | 23.81 (23.72 to 24.39) | 2833.70 (2832.10 to 2834.00) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 5/5 | 193.93 (193.86 to 196.12) | 988.05 (987.90 to 990.63) | 74.30 (74.25 to 74.31) | 24.07 (24.06 to 24.16) | 1731.40 (1731.30 to 1731.60) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| b64-p42 | 5/5 | 125.30 (124.74 to 126.86) | 885.70 (883.73 to 886.47) | 77.73 (77.49 to 77.77) | 32.09 (32.01 to 32.09) | 1659.70 (1659.60 to 1659.80) | 17.34 (17.29 to 17.49) | 51.61 (51.42 to 53.29) | 35.61 (35.36 to 35.72) | 123.83 (123.29 to 125.41) | 31.03 (30.98 to 31.10) | 36.00 (35.93 to 36.11) | 36.00 (35.93 to 36.11) | 411264.00 (411264.00 to 411264.00) | 759.00 (759.00 to 759.00) | 383.00 (383.00 to 383.00) | 383.00 (383.00 to 383.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
