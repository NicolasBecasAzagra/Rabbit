Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rabbit-i8-default | 3/3 | 82.27 (82.16 to 83.26) | 1742.35 (1739.26 to 1746.11) | 308.42 (307.90 to 308.97) | 101.79 (101.70 to 101.84) | 380.00 (380.00 to 380.20) | 13.22 (13.12 to 13.22) | 10.61 (10.49 to 11.69) | 8.89 (8.86 to 8.95) | 82.02 (81.92 to 83.02) | 9.83 (9.83 to 9.84) | 10.13 (10.09 to 10.15) | 10.13 (10.09 to 10.15) | 392904.00 (392904.00 to 392904.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |
| llama-t1-mlock | 3/3 | 54.26 (54.06 to 54.73) | 1865.04 (1857.98 to 1873.20) | 282.75 (281.45 to 283.93) | 73.24 (72.36 to 73.33) | 915.80 (915.00 to 917.30) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 3/3 | 72.20 (71.76 to 72.22) | 1898.43 (1890.56 to 1905.63) | 280.36 (279.26 to 281.50) | 73.71 (73.68 to 73.80) | 443.20 (443.00 to 443.20) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
