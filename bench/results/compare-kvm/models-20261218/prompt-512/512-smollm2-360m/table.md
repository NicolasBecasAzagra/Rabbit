Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 3/3 | 69.47 (69.23 to 69.73) | 5006.53 (4981.83 to 5011.75) | 103.70 (103.60 to 104.22) | 28.97 (28.59 to 29.67) | 1629.60 (1625.70 to 1630.10) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 3/3 | 108.23 (108.12 to 108.58) | 5076.02 (5066.41 to 5095.26) | 103.06 (102.67 to 103.26) | 28.41 (28.38 to 28.53) | 927.30 (927.10 to 927.40) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| b64-p42 | 3/3 | 101.22 (101.09 to 101.39) | 4750.07 (4748.88 to 4805.84) | 110.14 (108.83 to 110.16) | 43.09 (42.97 to 43.09) | 862.50 (862.30 to 862.50) | 13.15 (13.00 to 13.15) | 24.75 (24.56 to 25.04) | 12.92 (12.90 to 13.17) | 100.52 (100.42 to 100.69) | 23.06 (23.05 to 23.17) | 26.69 (25.51 to 26.99) | 26.69 (25.51 to 26.99) | 658920.00 (658920.00 to 658920.00) | 313.00 (313.00 to 313.00) | 184.00 (184.00 to 184.00) | 184.00 (184.00 to 184.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
