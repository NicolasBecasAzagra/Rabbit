# Where the rest of the gap comes from

A third probe of 2026-12-24, two sessions on AMD EPYC 9V74 runners with KVM (run
[51572840714](https://github.com/NicolasBecasAzagra/Rabbit/actions/runs/51572840714)),
on the kernel that has the three timer changes of the folder above. Five boots
per row, interleaved; ratios are medians against the Linux of the same session.

| row | session 1 | session 2 |
|---|---|---|
| Linux | 1.000x | 1.000x |
| Linux with `transparent_hugepage=never` | 0.957x | 0.954x |
| Rabbit (`idle`) | 0.918x | 0.918x |
| Rabbit with x2APIC | 0.923x | 0.911x |
| Rabbit with a tick of 10 ms instead of 1 ms | 0.950x | 0.949x |
| Rabbit with both | 0.949x | 0.951x |

* **x2APIC does nothing here.** It was on: the exits for a store into the APIC
  window (reason 1024) fell from 18 008 to 2 958 in one boot and writes of an MSR
  (124) took their place. The speed did not move.
* **Large pages are worth 4% to 5% to Linux.** Rabbit used none for anonymous
  memory unless asked.
* **The tick of a busy processor is worth about 3%.** It was not changed: a
  sleep and the slice of a thread end on that tick.

`x2apic.patch` is the change that was tried and not kept; `exits.sh` and
`probe-workflow.yml` are the harness.
