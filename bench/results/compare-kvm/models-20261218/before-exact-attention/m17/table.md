Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 3/3 | 196.32 (143.18 to 221.90) | 2891.55 (2843.77 to 2915.28) | 21.85 (21.70 to 22.10) | 8.59 (8.58 to 8.85) | 5742.80 (5738.90 to 5756.00) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 3/3 | 113.17 (112.43 to 113.72) | 2795.62 (2794.88 to 2799.96) | 21.99 (21.96 to 22.00) | 8.69 (8.69 to 8.72) | 3665.40 (3665.20 to 3665.40) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| b64-p42 | 3/3 | 163.92 (162.78 to 165.84) | 2790.53 (2775.29 to 2791.31) | 22.46 (22.45 to 22.61) | 11.69 (11.69 to 11.72) | 3709.90 (3709.80 to 3710.00) | 13.25 (13.14 to 13.28) | 116.50 (114.78 to 117.95) | 11.88 (11.58 to 11.93) | 160.17 (158.99 to 162.22) | 84.98 (84.83 to 85.06) | 95.22 (90.84 to 100.36) | 95.22 (90.84 to 100.36) | 404736.00 (404736.00 to 404736.00) | 889.00 (889.00 to 889.00) | 868.00 (868.00 to 868.00) | 868.00 (868.00 to 868.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
