# Reading a file from the NVMe disk

Measured on 2026-12-19 on the Ryzen server (Ubuntu, QEMU with KVM, `-cpu host`,
3 GiB of guest memory), kernel and user program of this commit. The disk is a
QEMU emulated NVMe controller backed by a raw file in the page cache of the
host, so these figures bound the driver and the kernel path, not a drive.

The user program reads `/disk/known.bin` in one `read_exact` into a buffer it
allocated once, and takes the time with `Instant` (`read_ms` of the `DISK OK`
line, which `make run-nvme` prints).

| file | before the fix of the range check | after |
|---|---|---|
| 3 MB (TCG on the Mac) | 49 ms | 16 ms |
| 20 MB | 231 ms | not measured |
| 80 MB | 3293 ms | 96 ms |
| 300 MB | 45 299 ms | 330 ms |
| 800 MB | not finished in 150 s | 847 ms (0.94 GB/s) |

## What the fix was

`sys_read` checked that the whole destination range was mapped and writable on
every call, while it returns at most one buffer of the kernel (2048 bytes). A
program that reads a large file with one call made each of its roughly
N/2048 calls walk the rest of the buffer, so the cost grew with N squared. The
call now checks only the part it can fill, and a bad address further in is
reported by the call that reaches it, as on Linux. It changes every large read,
not only the disk's: the file of the initramfs had the same cost.

## What it does not say

- It is the emulated controller: a real drive adds its own latency and its
  limit of bandwidth.
- The read is sequential, 64 KiB per command, one command in flight.
- The hash of the content is checked on every run (`make run-nvme`), so the
  speed is not bought with wrong bytes.
