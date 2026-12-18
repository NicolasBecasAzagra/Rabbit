Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b64-p42 | 5/5 | 50.11 (49.77 to 51.00) | 241.56 (241.28 to 241.94) | 308.46 (307.62 to 309.04) | 142.45 (142.16 to 142.79) | 359.80 (359.60 to 359.80) | 13.54 (13.45 to 14.07) | 9.87 (9.68 to 10.43) | 7.61 (7.43 to 7.66) | 49.87 (49.53 to 50.76) | 6.98 (6.96 to 6.99) | 7.83 (7.82 to 7.89) | 7.83 (7.82 to 7.89) | 113832.00 (113832.00 to 113832.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
