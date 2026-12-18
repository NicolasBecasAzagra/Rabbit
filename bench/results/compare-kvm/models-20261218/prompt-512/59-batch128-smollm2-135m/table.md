Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rabbit-i8-default | 5/5 | 52.32 (51.89 to 52.84) | 247.53 (246.88 to 248.56) | 302.52 (301.43 to 302.76) | 132.16 (131.61 to 132.36) | 363.90 (363.80 to 366.30) | 13.16 (13.14 to 13.25) | 11.31 (11.04 to 12.00) | 9.02 (8.86 to 9.10) | 52.08 (51.64 to 52.59) | 7.47 (7.47 to 7.49) | 9.02 (9.00 to 9.11) | 9.02 (9.00 to 9.11) | 113832.00 (113832.00 to 113832.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |
| llama-t1-mlock | 5/5 | 52.98 (52.73 to 53.07) | 257.18 (256.40 to 257.69) | 288.58 (288.10 to 290.17) | 96.33 (95.52 to 97.99) | 888.70 (887.80 to 891.70) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 5/5 | 75.61 (74.75 to 75.71) | 280.44 (279.38 to 280.90) | 288.17 (287.40 to 288.32) | 97.42 (97.31 to 97.55) | 419.40 (419.00 to 419.50) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
