Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p-b64-p42 | 1/1 | 72.41 (72.41 to 72.41) | 632.31 (632.31 to 632.31) | 105.38 (105.38 to 105.38) | 53.35 (53.35 to 53.35) | 830.50 (830.50 to 830.50) | 14.24 (14.24 to 14.24) | 25.39 (25.39 to 25.39) | 13.18 (13.18 to 13.18) | 71.73 (71.73 to 71.73) | 18.73 (18.73 to 18.73) | 19.36 (19.36 to 19.36) | 19.36 (19.36 to 19.36) | 189720.00 (189720.00 to 189720.00) | 313.00 (313.00 to 313.00) | 184.00 (184.00 to 184.00) | 184.00 (184.00 to 184.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
