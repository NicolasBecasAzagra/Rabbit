Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rabbit-i8-default | 3/3 | 161.32 (160.30 to 161.38) | 6716.08 (6705.26 to 6746.84) | 78.11 (77.75 to 78.23) | 25.69 (25.56 to 25.72) | 1763.70 (1763.50 to 1765.60) | 18.66 (18.66 to 18.67) | 57.17 (56.30 to 57.60) | 33.96 (33.62 to 34.01) | 159.76 (158.79 to 159.96) | 38.68 (38.68 to 38.72) | 42.14 (41.32 to 42.26) | 42.14 (41.32 to 42.26) | 917184.00 (917184.00 to 917184.00) | 759.00 (759.00 to 759.00) | 383.00 (383.00 to 383.00) | 383.00 (383.00 to 383.00) |
| llama-t1-mlock | 3/3 | 161.71 (161.40 to 163.59) | 7195.34 (7192.38 to 7209.28) | 72.79 (72.67 to 72.82) | 19.87 (19.84 to 20.25) | 2916.60 (2916.10 to 2919.60) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 3/3 | 216.18 (213.59 to 216.31) | 7340.28 (7316.96 to 7345.83) | 71.87 (71.81 to 72.08) | 19.93 (19.91 to 19.95) | 1811.40 (1811.30 to 1811.40) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
