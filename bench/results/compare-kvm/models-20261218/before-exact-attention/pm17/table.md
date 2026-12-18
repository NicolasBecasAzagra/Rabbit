Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p-b64-p42 | 1/1 | 162.37 (162.37 to 162.37) | 2806.03 (2806.03 to 2806.03) | 22.32 (22.32 to 22.32) | 11.62 (11.62 to 11.62) | 3710.10 (3710.10 to 3710.10) | 13.12 (13.12 to 13.12) | 115.14 (115.14 to 115.14) | 11.56 (11.56 to 11.56) | 158.73 (158.73 to 158.73) | 85.55 (85.55 to 85.55) | 93.59 (93.59 to 93.59) | 93.59 (93.59 to 93.59) | 404736.00 (404736.00 to 404736.00) | 889.00 (889.00 to 889.00) | 868.00 (868.00 to 868.00) | 868.00 (868.00 to 868.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
