# The cost of a `fork`, on hosted runners with KVM

`bench/fork/fork_bench.c`, the same static program on mainline Linux 7.3.0 and
on Rabbit, on 4 KiB pages: `fork`, `_exit` and `wait`, and the same when the
child writes a byte in every page. The guest is nested: only the ratios inside
one session mean something.

## `before/`: the kernel that slept through a `wait4`

One session of 2026-12-24 on an Intel Xeon 6975P-C runner (run
[51567421722](https://github.com/NicolasBecasAzagra/Rabbit/actions/runs/51567421722);
its other session ran out of the 90 minutes of the job). Every figure of Rabbit
is a multiple of 10 ms: `wait4` slept until the next tick. The table is
`before/table.md`.

## `after/`: with the wait fixed

Two sessions of 2026-12-24 (run
[51586715975](https://github.com/NicolasBecasAzagra/Rabbit/actions/runs/51586715975)),
an Intel Xeon 6975P-C and an AMD EPYC 9V45, seven boots per kernel.

| parent memory | child writes | Linux, Xeon | Rabbit, Xeon | Linux, EPYC | Rabbit, EPYC |
|---|---|---|---|---|---|
| 0 MiB | nothing | 19 us | 262 us (13.7x) | 49 us | 425 us (8.8x) |
| 1 MiB | nothing | 57 us | 898 us (15.8x) | 85 us | 1 095 us (12.9x) |
| 1 MiB | every page | 331 us | 6.0 ms (18.2x) | 396 us | 9.9 ms (25.0x) |
| 16 MiB | nothing | 235 us | 11.1 ms (47.2x) | 563 us | 9.2 ms (16.4x) |
| 16 MiB | every page | 4.8 ms | 67 ms (13.9x) | 6.3 ms | 134 ms (21.3x) |
| 128 MiB | nothing | 1.8 ms | 84 ms (45.8x) | 4.0 ms | 69 ms (17.3x) |
| 128 MiB | every page | 50 ms | 523 ms (10.4x) | 50 ms | 1 047 ms (21.0x) |

**A `fork` of Rabbit is 9 to 47 times as slow as one of Linux.** Where the time
goes was not profiled. Two things in the code would be the first to look at:
`fork` walks every page of the parent several times, and each copy on write
fault interrupts the other processors and waits for them.
