Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 5/5 | 80.06 (66.02 to 83.54) | 638.86 (626.09 to 670.80) | 105.34 (100.47 to 106.26) | 37.45 (37.33 to 38.86) | 1583.80 (1582.20 to 1587.90) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 5/5 | 104.60 (104.22 to 104.92) | 666.11 (660.44 to 668.05) | 105.10 (104.77 to 106.07) | 38.64 (38.53 to 38.66) | 885.50 (885.20 to 885.90) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| b64-p42 | 5/5 | 71.82 (70.91 to 72.17) | 605.87 (602.20 to 612.17) | 110.45 (109.20 to 111.05) | 53.94 (53.82 to 54.05) | 830.20 (830.10 to 830.40) | 14.33 (14.20 to 14.83) | 24.74 (24.58 to 24.93) | 13.13 (12.36 to 13.29) | 71.14 (70.25 to 71.49) | 18.52 (18.47 to 18.58) | 19.48 (19.31 to 19.60) | 19.48 (19.31 to 19.60) | 189720.00 (189720.00 to 189720.00) | 313.00 (313.00 to 313.00) | 184.00 (184.00 to 184.00) | 184.00 (184.00 to 184.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
