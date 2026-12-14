Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb |
|---|---|---|---|---|---|---|
| rabbit | 5/5 | 95.36 (95.17 to 95.68) | 1100.31 (1098.20 to 1107.03) | 58.70 (58.34 to 58.83) | 52.65 (52.21 to 52.74) | 349.80 (349.70 to 349.80) |
| llama-t1-mlock | 5/5 | 51.34 (51.02 to 51.60) | 256.10 (255.77 to 257.47) | 288.14 (286.59 to 288.45) | 96.01 (94.60 to 98.06) | 677.90 (677.60 to 679.40) |
| llama-t2-mlock | 5/5 | 51.26 (51.17 to 51.47) | 163.63 (162.83 to 166.13) | 525.06 (514.15 to 528.38) | 146.95 (145.71 to 148.24) | 677.70 (677.40 to 678.70) |
| llama-t2-default | 5/5 | 48.34 (47.76 to 48.79) | 162.49 (158.89 to 165.19) | 516.86 (504.12 to 530.91) | 147.47 (145.17 to 148.23) | 677.80 (677.50 to 681.30) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
