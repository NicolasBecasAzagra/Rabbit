Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rabbit-i8-default | 3/3 | 103.96 (101.85 to 104.22) | 4702.65 (4679.58 to 4703.26) | 111.32 (111.28 to 111.90) | 43.46 (43.37 to 43.54) | 868.30 (868.20 to 868.40) | 14.23 (14.13 to 14.27) | 27.16 (25.04 to 27.78) | 12.22 (12.02 to 12.27) | 103.29 (101.20 to 103.51) | 22.97 (22.94 to 23.02) | 24.39 (24.33 to 24.40) | 24.39 (24.33 to 24.40) | 654840.00 (654840.00 to 654840.00) | 313.00 (313.00 to 313.00) | 184.00 (184.00 to 184.00) | 184.00 (184.00 to 184.00) |
| llama-t1-mlock | 3/3 | 69.98 (69.58 to 69.99) | 5015.54 (5000.78 to 5018.66) | 103.53 (103.45 to 103.84) | 28.52 (28.23 to 29.42) | 1629.90 (1629.40 to 1630.20) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 3/3 | 108.57 (108.12 to 109.59) | 5092.00 (5079.09 to 5109.97) | 102.73 (102.39 to 103.01) | 28.52 (28.52 to 28.73) | 927.20 (927.10 to 927.30) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
