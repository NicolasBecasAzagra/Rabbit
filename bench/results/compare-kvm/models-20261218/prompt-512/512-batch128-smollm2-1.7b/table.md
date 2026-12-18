Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rabbit-i8-default | 3/3 | 193.31 (188.46 to 211.85) | 22374.79 (22363.23 to 22405.51) | 23.09 (23.05 to 23.10) | 10.36 (10.34 to 10.41) | 3889.80 (3889.60 to 3890.00) | 13.11 (13.04 to 13.13) | 117.31 (112.48 to 136.40) | 9.38 (9.17 to 9.51) | 189.69 (184.69 to 208.14) | 96.39 (96.07 to 96.64) | 101.06 (100.54 to 101.25) | 101.06 (100.54 to 101.25) | 1396992.00 (1396992.00 to 1396992.00) | 889.00 (889.00 to 889.00) | 868.00 (868.00 to 868.00) | 868.00 (868.00 to 868.00) |
| llama-t1-mlock | 3/3 | 158.50 (158.30 to 159.26) | 23461.51 (23433.25 to 23463.41) | 21.97 (21.97 to 22.00) | 6.93 (6.85 to 7.00) | 5918.80 (5918.00 to 5919.20) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 3/3 | 136.80 (136.08 to 138.26) | 23343.71 (23332.16 to 23363.74) | 22.06 (22.05 to 22.07) | 6.86 (6.85 to 6.89) | 3819.30 (3819.10 to 3819.50) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
