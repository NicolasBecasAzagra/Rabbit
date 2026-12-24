# What the periodic timers cost under nested virtualisation

One probe of 2026-12-24, two sessions on hosted `ubuntu-24.04` runners with KVM,
both AMD EPYC 9V74 (run
[51568241029](https://github.com/NicolasBecasAzagra/Rabbit/actions/runs/51568241029)).
The same `llama-bench.elf` on mainline Linux 7.3.0 and on four Rabbit kernels,
SmolLM2-135M in `Q8_0`, one thread, 1024 tokens asked, five boots each,
interleaved. `exits.hist` counts the KVM exits of each boot by reason. The guest
has two processors, on the two threads of one core of the host; the rows
`-apart` put them on two cores.

| kernel | writing, session 1 | session 2 | exits per boot |
|---|---|---|---|
| Linux | 89.27 tok/s | 89.09 tok/s | 135 000 |
| Rabbit before (`main`) | 0.855x | 0.859x | 213 000 |
| the APIC base read once (`cache`) | 0.865x | 0.870x | 166 000 |
| and no PIT (`nopit`) | 0.875x | 0.878x | 137 000 |
| and no timer on an idle processor (`idle`) | 0.903x | 0.904x | 106 000 |
| Linux, processors apart | 0.999x | 1.000x | 135 000 |
| `idle`, processors apart | 0.895x | 0.906x | 107 000 |

Ratios are medians against the Linux of the same session. Each commit is a
separate step of the same pull request, so each row adds to the one above.

**What it shows.** Rabbit writes about 5.5% faster than before with these three
changes. Exits that Linux does not have are part of the gap, and not all of it:
Rabbit ends with fewer exits than Linux and is still 10% slower. Sharing a core
is not the cause. **Not shown:** where the rest comes from. A row meant to turn
large pages off in Linux did not run (the option was given to the program and not
to the kernel), so that is untested.
