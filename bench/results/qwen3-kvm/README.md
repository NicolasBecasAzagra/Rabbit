# Qwen3-1.7B on Rabbit, under KVM

The dataset of issue 31: `Qwen/Qwen3-1.7B` (revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`) in the Q8 format on Rabbit, with the
probe of issue 14. One session, one host. It supports no statement about other
hardware and none about Linux, which was not measured.

| | |
|---|---|
| date | 2026-12-13 |
| machine | one bare metal host (Scaleway Elastic Metal EM-A215R-HDD), AMD Ryzen 5 PRO 3600, 16 GB, two disks in RAID 1, Ubuntu 24.04, Linux 6.8.0-146, QEMU 8.2.2 |
| governor | `schedutil`, left as the image had it |
| guest | `Skylake-Client`, one virtual processor, 6 GiB, `taskset -c 2,3` |
| code | commit `16aa6fea216df7b3dfe903376a6d3333e9a99ac4` |
| runbook | [`bench/kvm/README.md`](../../kvm/README.md), "The Qwen3 session" |

The resynchronisation of the disks was frozen by hand before the session started
(`echo frozen > /sys/block/md1/md/sync_action`). No file of the session records it.

## Result

All ten steps ended `ok` and all five boots count. The two Q8 conversions have the
same SHA-256. Medians and ranges are in `20261213T143700Z/summary.csv`, the rows
in `boots.csv`, and the report has the summary and its limits
([`REPORT.md`](../../../REPORT.md#results-a-model-of-17-billion-parameters-under-kvm)).

## Reading the files

* `large_pages` is zero and `file_large_pages` is 870: the large pages hold the
  blocks of a mapped file, not anonymous memory. The kernel copies each block into
  its large page, so the weights take twice their size in the guest.
* `golden_match` compares with the same runtime code run natively on the host.
  The independent comparison is `torch.json`, against `float32`: 23 of 24 first
  choices are equal.
* `probe-q0` and `probe-q8` are PyTorch on the host. The answers of the tools are
  fixtures written in `bench/reference/agent_probe.py`; no request left the host.
  The tool is chosen among the declared ones and the arguments are not constrained.
* QEMU masked features of `Skylake-Client` that the host lacks and recorded the
  warnings.
