Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p-b64-p42 | 1/1 | 84.00 (84.00 to 84.00) | 2061.51 (2061.51 to 2061.51) | 258.91 (258.91 to 258.91) | 101.54 (101.54 to 101.54) | 380.00 (380.00 to 380.00) | 14.57 (14.57 to 14.57) | 9.54 (9.54 to 9.54) | 9.89 (9.89 to 9.89) | 83.76 (83.76 to 83.76) | 9.85 (9.85 to 9.85) | 10.16 (10.16 to 10.16) | 10.16 (10.16 to 10.16) | 395352.00 (395352.00 to 395352.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
