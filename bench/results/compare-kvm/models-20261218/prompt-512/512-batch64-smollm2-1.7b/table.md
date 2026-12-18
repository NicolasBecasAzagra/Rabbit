Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 3/3 | 160.72 (159.03 to 162.20) | 23484.14 (23442.78 to 23488.55) | 21.95 (21.95 to 21.99) | 6.88 (6.75 to 6.94) | 5919.80 (5919.50 to 5919.80) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 3/3 | 137.43 (137.07 to 138.28) | 23359.48 (23355.83 to 23388.20) | 22.05 (22.02 to 22.05) | 6.86 (6.85 to 6.87) | 3819.20 (3819.10 to 3819.20) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| b64-p42 | 3/3 | 192.43 (191.56 to 207.27) | 22936.58 (22925.88 to 22937.49) | 22.52 (22.51 to 22.53) | 10.37 (10.36 to 10.37) | 3881.90 (3881.70 to 3882.00) | 13.14 (13.07 to 13.26) | 115.04 (114.66 to 130.65) | 10.27 (10.26 to 10.30) | 188.70 (187.94 to 203.52) | 96.45 (96.39 to 96.50) | 99.71 (99.51 to 99.95) | 99.71 (99.51 to 99.95) | 1405696.00 (1405696.00 to 1405696.00) | 889.00 (889.00 to 889.00) | 868.00 (868.00 to 868.00) | 868.00 (868.00 to 868.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
