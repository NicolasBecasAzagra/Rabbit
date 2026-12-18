Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rabbit-llama-t1-mlock | 0/5 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| b64-p42 | 5/5 | 50.17 (50.10 to 51.77) | 246.28 (245.59 to 248.09) | 301.09 (300.54 to 301.80) | 134.49 (133.87 to 134.56) | 359.80 (359.40 to 359.90) | 13.43 (13.32 to 13.57) | 10.14 (9.75 to 11.24) | 7.72 (7.70 to 7.87) | 49.92 (49.83 to 51.53) | 7.43 (7.42 to 7.46) | 8.14 (8.10 to 8.25) | 8.14 (8.10 to 8.25) | 113832.00 (113832.00 to 113832.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
