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

## `after-shootdown/`: with a cheaper `fork`

Run [52175589411](https://github.com/NicolasBecasAzagra/Rabbit/actions/runs/52175589411),
an Intel Xeon Platinum 8573C and a 6975P-C. Two costs were found and removed:
`fork` asked for every page whether a pin holds it, and each answer scanned the
empty table of pins; and every copy on write fault interrupted the other
processors, which did not run the program.

| parent memory | child writes | 8573C: Rabbit / Linux | 6975P-C: Rabbit / Linux | 6975P-C: Rabbit, before and now |
|---|---|---|---|---|
| 0 MiB | nothing | 8.45x | 4.97x | 262 us, 86 us |
| 1 MiB | every page | 6.14x | 6.17x | 6.0 ms, 2.1 ms |
| 16 MiB | nothing | 3.22x | 3.50x | 11.1 ms, 0.81 ms |
| 16 MiB | every page | 1.21x | 1.02x | 67 ms, 4.8 ms |
| 128 MiB | nothing | 3.57x | 3.29x | 84 ms, 6.0 ms |
| 128 MiB | every page | 0.93x | 0.90x | 523 ms, 41 ms |

The "before" column is the 6975P-C session of `after/`, on another day and
another machine of the same model.
