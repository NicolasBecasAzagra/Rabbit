# Where the operating system can make inference faster (issue 33)

Two sessions of 2026-12-24 on hosted `ubuntu-24.04` runners with KVM (run
[51497448731](https://github.com/NicolasBecasAzagra/Rabbit/actions/runs/51497448731)):
`session-1` on an AMD EPYC 9V45, `session-2` on an AMD EPYC 7763. Each boots, seven
times each and interleaved, mainline Linux 7.3.0 and Rabbit with the same llama.cpp
binary, and Rabbit with its own runtime with and without one option. SmolLM2-135M in
`Q8_0`, one thread, 128 tokens asked. The tables are `verdicts.md` and `table.md` of
each session; the serial logs of every boot are next to them.

A verdict is a win or a loss only when the ranges of the seven boots of both sides do
not overlap, and it counts only if both sessions say it.

**What these figures are not.** The runner is shared and the guest runs inside a
virtual machine (nested KVM), so only the ratios inside one session mean something.
The same figures of a physical Ryzen ([compare-kvm](../compare-kvm/README.md)) differ.

## The experiments

| hypothesis | metric | 9V45 | 7763 | verdict |
|---|---|---|---|---|
| the same binary writes faster on Rabbit | tokens per second | 0.94x | 0.91x | **loss** |
| the same binary reads the prompt faster on Rabbit | tokens per second | 0.96x | 0.92x | **loss** |
| the scheduler of Rabbit gives the decoding thread less jitter | p99 of a token | 1.03x (tie) | 1.12x | no gain |
| a cold start reaches the first token sooner | QEMU start to first token | 1.12x longer | 1.05x longer | **loss** |
| of which the program, once started | program start to first token | 0.94x (win) | 1.04x (loss) | not reproduced |
| of which the boot of the machine | QEMU start to the program | 1.14x longer | 1.05x longer | **loss** |
| Rabbit: large pages for the weights start sooner | first token | gain | gain | **win**, inside Rabbit |
| Rabbit: large pages write faster | tokens per second | 1.01x (tie) | 1.06x | not reproduced |
| Rabbit: large pages read faster | tokens per second | 1.00x | 0.99x | tie |
| Rabbit: pinning the weights first changes the first token | first token | 1.00x | 1.00x | tie |

The weights are mapped and not copied on both kernels, so no row compares that with a
copy. The first token of a cold start includes the self tests that Rabbit runs before
its program, which were not measured apart.

**Not measured:** idle power, which needs a physical machine, and a cold start from the
power button.

## The stop rule

No experiment shows Rabbit ahead of Linux beyond the spread in both sessions. On these
machines the same program is slower on Rabbit by 4% to 9%. **The operating system is
not where the speed is**: the project keeps the goal of trust, and claims no speed from
the kernel. The one gain that reproduced, large pages, is something Linux has too.

The loss is not from the changes of 2026-12-23 and 24: the same sessions with the
kernel of commit `742c942` gave the same ratios (run
[51494059860](https://github.com/NicolasBecasAzagra/Rabbit/actions/runs/51494059860),
EPYC 7763 and 9V74, not kept in the tree). Its cause was not looked for. On the
physical Ryzen of December the two kernels wrote within 2% of each other.

## Our runtime against llama.cpp, on these machines

The headline of the project (1.29x to 1.52x as fast writing) was measured on the
physical Ryzen. Here `rabbit-i8-b64` against llama.cpp on Linux wrote **0.99x** (9V45)
and **1.23x** (7763) as fast, and read 1.03x and 1.01x. The claim holds for that machine
and not for every processor. llama.cpp is built without AVX-512, and so is this row.
