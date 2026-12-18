Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 1/1 | 144.89 (144.89 to 144.89) | 2828.49 (2828.49 to 2828.49) | 21.98 (21.98 to 21.98) | 8.62 (8.62 to 8.62) | 5740.00 (5740.00 to 5740.00) | - | - | - | - | - | - | - | - | - | - | - |
| p42 | 1/1 | 160.90 (160.90 to 160.90) | 2975.18 (2975.18 to 2975.18) | 20.96 (20.96 to 20.96) | 11.69 (11.69 to 11.69) | 3709.90 (3709.90 to 3709.90) | 13.02 (13.02 to 13.02) | 112.53 (112.53 to 112.53) | 12.74 (12.74 to 12.74) | 157.28 (157.28 to 157.28) | 85.38 (85.38 to 85.38) | 90.95 (90.95 to 90.95) | 90.95 (90.95 to 90.95) | 404736.00 (404736.00 to 404736.00) | 889.00 (889.00 to 889.00) | 868.00 (868.00 to 868.00) | 868.00 (868.00 to 868.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
