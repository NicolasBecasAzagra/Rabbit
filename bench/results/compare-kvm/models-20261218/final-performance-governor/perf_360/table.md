Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 5/5 | 66.44 (66.30 to 66.80) | 626.46 (624.22 to 627.74) | 105.37 (105.11 to 105.83) | 38.03 (37.95 to 39.00) | 1584.50 (1583.80 to 1586.00) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 5/5 | 105.36 (104.51 to 106.32) | 669.96 (664.81 to 672.22) | 104.53 (104.26 to 105.30) | 38.57 (38.45 to 38.59) | 885.30 (885.10 to 885.50) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| b64-p42 | 5/5 | 71.46 (71.01 to 73.92) | 603.20 (599.75 to 607.86) | 110.96 (109.98 to 112.20) | 53.54 (53.44 to 53.64) | 830.40 (830.30 to 830.70) | 14.11 (14.04 to 14.17) | 25.72 (24.69 to 28.48) | 11.84 (11.80 to 13.85) | 70.80 (70.33 to 73.24) | 18.64 (18.62 to 18.70) | 20.44 (19.39 to 20.51) | 20.44 (19.39 to 20.51) | 189720.00 (189720.00 to 189720.00) | 313.00 (313.00 to 313.00) | 184.00 (184.00 to 184.00) | 184.00 (184.00 to 184.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
