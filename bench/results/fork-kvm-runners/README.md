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
