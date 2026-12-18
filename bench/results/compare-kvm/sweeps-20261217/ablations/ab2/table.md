Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b64-p42 | 5/5 | 50.44 (50.31 to 50.59) | 246.02 (245.30 to 246.40) | 301.71 (300.89 to 302.73) | 134.51 (134.34 to 134.94) | 359.60 (359.40 to 359.90) | 13.47 (13.40 to 13.69) | 9.98 (9.95 to 10.14) | 7.83 (7.82 to 8.09) | 50.18 (50.07 to 50.33) | 7.42 (7.41 to 7.45) | 8.09 (7.96 to 8.13) | 8.09 (7.96 to 8.13) | 113832.00 (113832.00 to 113832.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
