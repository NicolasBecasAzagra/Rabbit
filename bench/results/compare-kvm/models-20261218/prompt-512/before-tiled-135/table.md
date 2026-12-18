Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb | load_open_ms | load_model_ms | load_vocab_ms | load_total_ms | decode_p50_ms | decode_p99_ms | decode_max_ms | copy_bytes | file_faults | file_large_pages | file_in_place |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-t1-mlock | 3/3 | 54.17 (53.96 to 54.53) | 1848.73 (1841.34 to 1851.34) | 285.31 (284.95 to 286.45) | 72.62 (72.16 to 73.44) | 914.00 (913.90 to 914.10) | - | - | - | - | - | - | - | - | - | - | - |
| rabbit-llama-t1-mlock | 3/3 | 71.68 (71.56 to 71.87) | 1871.34 (1869.05 to 1895.15) | 284.53 (280.76 to 284.86) | 73.67 (73.62 to 73.87) | 443.20 (443.10 to 443.50) | - | - | - | - | - | - | - | - | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| b64-p42 | 3/3 | 83.78 (83.72 to 84.04) | 2010.54 (2010.07 to 2016.65) | 265.77 (264.88 to 265.80) | 101.92 (101.60 to 102.26) | 379.80 (379.80 to 380.00) | 13.19 (13.13 to 13.30) | 10.99 (10.90 to 11.15) | 9.67 (9.66 to 9.89) | 83.53 (83.48 to 83.79) | 9.81 (9.76 to 9.82) | 10.11 (10.07 to 10.27) | 10.11 (10.07 to 10.27) | 395352.00 (395352.00 to 395352.00) | 95.00 (95.00 to 95.00) | 69.00 (69.00 to 69.00) | 69.00 (69.00 to 69.00) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
