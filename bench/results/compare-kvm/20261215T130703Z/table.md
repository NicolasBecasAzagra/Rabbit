Acceleration: kvm.

| config | counted | load_ms | first_ms | prefill_tps | decode_tps | peak_rss_mb |
|---|---|---|---|---|---|---|
| rabbit | 5/5 | 99.76 (98.39 to 117.19) | 1134.18 (1128.74 to 1150.64) | 57.12 (56.16 to 57.26) | 51.27 (51.02 to 51.43) | 346.90 (346.50 to 347.70) |
| rabbit-t2 | 5/5 | 98.88 (98.70 to 99.80) | 695.18 (693.67 to 708.14) | 98.94 (96.99 to 99.17) | 82.05 (80.66 to 82.19) | 346.90 (346.60 to 347.00) |
| llama-t1-mlock | 5/5 | 52.57 (52.34 to 53.69) | 262.79 (262.26 to 264.14) | 280.73 (278.67 to 281.37) | 95.06 (94.36 to 96.57) | 676.20 (676.10 to 677.10) |
| llama-t2-mlock | 5/5 | 52.72 (52.45 to 67.41) | 191.56 (189.78 to 211.11) | 424.67 (410.58 to 430.22) | 146.97 (146.19 to 147.53) | 676.40 (676.10 to 677.00) |
| llama-t2-default | 5/5 | 49.26 (49.05 to 53.57) | 188.97 (186.09 to 194.54) | 426.26 (405.80 to 431.20) | 147.30 (146.27 to 150.31) | 676.40 (676.00 to 680.30) |
| rabbit-llama-t1-mlock | 5/5 | 57.20 (57.13 to 57.54) | 268.05 (267.50 to 269.67) | 279.82 (278.14 to 280.51) | 96.34 (96.02 to 96.56) | 415.80 (415.70 to 415.90) |
| rabbit-llama-t2-mlock | 5/5 | 57.84 (57.54 to 58.02) | 173.45 (172.17 to 173.96) | 511.03 (506.77 to 516.07) | 149.63 (149.46 to 149.89) | 415.70 (415.70 to 415.80) |
| rabbit-llama-t2-default | 5/5 | 56.62 (56.48 to 56.91) | 180.25 (179.60 to 181.09) | 477.22 (473.83 to 480.88) | 149.57 (149.28 to 149.66) | 415.70 (415.30 to 415.80) |

peak_rss_mb is the memory of QEMU. Mainline unpacks the initramfs into a file system, so the model is in its guest twice; Rabbit maps it where it is. That difference is not one of the runtimes.
