Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 3/3 | 145.66 (144.41 to 147.07) | 2810.75 (2804.31 to 2816.82) | 22.14 (22.10 to 22.18) | 8.79 (8.61 to 8.89) | 5739.50 (5737.70 to 5739.80) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 3/3 | 113.07 (112.89 to 114.06) | 2800.84 (2800.70 to 2801.58) | 21.95 (21.95 to 21.96) | 8.75 (8.71 to 8.75) | 3665.40 (3665.30 to 3665.60) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| b64-p42 | 3/3 | 160.80 (160.39 to 172.27) | 2798.16 (2791.55 to 2803.01) | 22.42 (22.37 to 22.43) | 11.68 (11.64 to 11.68) | 3711.80 (3711.70 to 3712.00) | 13.08 (13.04 to 13.09) | 115.09 (114.75 to 126.22) | 10.12 (10.03 to 10.36) | 157.18 (156.77 to 168.65) | 85.41 (85.40 to 85.69) | 89.79 (89.75 to 90.10) | 89.79 (89.75 to 90.10) | 404736.00 (404736.00 to 404736.00) | 889.00 (889.00 to 889.00) | 868.00 (868.00 to 868.00) | 868.00 (868.00 to 868.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
