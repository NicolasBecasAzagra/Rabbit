# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

The primary visitor, confirmed by the owner, is a person who hires or collaborates: an engineering manager, a tech lead, a recruiter or a possible collaborator who arrives from a LinkedIn post. They skim for seconds and decide whether the author's technical judgment is credible; the job is to assess rigour and depth quickly and then, if interested, verify. Engineers who check numbers against the raw data and builders of local agents are likely secondary visitors, but this is not confirmed.

## Product Purpose

Rabbit is a from-scratch x86_64 kernel written in Rust that speaks the Linux userspace ABI, with an inference runtime and an agent on top. The site presents the project, its measured results, the roadmap and the documentation. Success is that a visitor leaves convinced the work is real, rigorous and honestly reported, and knows how to reach the repository and the author.

## Positioning

Confirmed by the owner: Rabbit is a kernel and operating system for local AI, and the goal the owner wants to reach is to be the fastest in the world at it. That is a goal, not a result: no dataset supports a speed claim beyond ratios measured on one host, under QEMU TCG and inside a KVM virtual machine, so the site states it as the aim, next to what is measured today and what is still open (a boot on a physical machine, an accelerator, more than one host and one thread in the comparison with llama.cpp), and never as a current fact. What a neighbour could not truthfully copy is the method and the evidence: the same static binary runs on Rabbit and on mainline Linux, the raw data is committed, the losses are published, and one of the results is a tool policy enforced by the kernel and measured against Linux with Landlock and seccomp (bench/results/policy/, REPORT.md).

## Operating Context

The site is an Astro project in website/, deployed to GitHub Pages from main on every push, in English. The docs pages are synced from the markdown files of the repository. Numbers come from datasets under bench/results/ and from CI logs. The audience arrives from a LinkedIn post.

## Capabilities and Constraints

- Today the kernel boots in virtual machines only, serves models up to Qwen3-1.7B on the CPU, and runs an agent whose tool calls are forced by a grammar. Figures measured under KVM on a physical server lead; those measured under QEMU TCG, an emulator, are labelled as emulation.
- The tool policy is measured: Rabbit refuses calls outside the manifest of the tools of the agent, and on a Linux 7.0 kernel with Landlock ABI 8 plus seccomp the same agent could still reach another IP on the allowed port, send UDP to another port and stat files outside its read root.
- Terminology: an `unavailable` answer (ENOSYS) is a system call the kernel does not have, never enforcement; 8 of the 47 raw calls of the compromised binary on Rabbit are of that kind (28 are refused), as of 2026-12-28 on a CI runner (bench/results/policy/ci-runner-2026-12-28/); the measurement of 2026-12-19, which summary.json and the site page still show, is older.
- The agent finishes one task with Qwen3-1.7B under KVM on one host, 3% slower than on Linux as measured, about 1% with a clock error of Rabbit taken out; the 135M and 360M models fail the probe.
- Undecided: how strongly the site states the positioning "a kernel for local agents" given the evidence. Every statement of that positioning must be bounded by what the datasets show, and the limits stay visible next to it.

## Brand Commitments

- Daylight: a cool blue-white page (#EEF3FB), white surfaces, navy (#0C1A40) for text and slabs, cobalt (#2B47F5) as the accent, teal (#007A6E) for ahead or allowed and orange (#C4400F) for behind or blocked. Headings in Bricolage Grotesque, prose in Inter, code and data in JetBrains Mono. The word Rabbit and a rabbit asleep, two ears and a face cut out of the head, are the mark. It comes from the rabbit in text of the first terminal.
- Honesty rules, binding for all site work: no invented numbers; every benchmark figure says where it was measured ("QEMU TCG, an emulator", or a KVM virtual machine on a physical server), and Rabbit is never said to run on bare metal; ENOSYS answers are called unavailable, never protection; never claim to be the first or the only one, and cite prior art (Governed MCP arXiv 2604.16870, Agate at the AgenticOS workshop of SOSP 2026, Before the Tool Call arXiv 2603.20953).
- Only real data and logs: the boot log, tables and charts come from files of the repository, never illustrative.

## Evidence on Hand

- REPORT.md, docs/ARCHITECTURE.md, docs/BENCHMARKING.md and the datasets under bench/results/, including bench/results/policy/ with raw logs, summary.csv, totals.csv and summary.json (CI run 44360523565, commit f94d73a).
- The real boot log in docs/BOOT.md and the CI logs of the repository.
- The repository: github.com/NicolasBecasAzagra/Rabbit, with releases, milestones and issues.
- The author's real contact addresses, given by the owner: GitHub https://github.com/NicolasBecasAzagra and LinkedIn https://www.linkedin.com/in/nicolasbecas. No other social address exists.
- Absences future work must not fabricate: a boot of Rabbit directly on hardware, users or testimonials, photographs, any other contact address, and any performance claim beyond the datasets.

## Product Principles

- Evidence before claim: every statement links to the file that supports it.
- The losses and the limits are content, placed next to the results they qualify.
- Say what is missing next to what exists.
- A visitor can verify in one click: raw data and the script that derives each table are one link away.
- The mark stays quiet and exact: the data carries the weight.

## Accessibility & Inclusion

WCAG AA contrast on the page, the white surfaces and the navy slabs, visible keyboard focus, state never carried by colour alone (a word, a drawn sign, fill, outline and hatch), and every animation resolved to its final state under prefers-reduced-motion.
