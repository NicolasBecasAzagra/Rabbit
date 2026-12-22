# The film of the website

`website/public/video/rabbit.mp4`, 69.9 seconds, 1920x1080, **without a voice**: the
words are on the screen and the sound is design (hits, risers, ticks, clicks, a buzz for each
refusal, a bell for each success, a gesture of air for each transition). Made on 2026-12-22
(version 5). The page lists what each scene shows, for whoever cannot see it.

It is built outside the repository, in a folder with [HyperFrames](https://github.com/heygen-com/hyperframes)
(HTML rendered to video, Apache-2.0). Two scripts here make it:

| file | what it does |
|---|---|
| `build_v5.py` | writes the HyperFrames composition, and `events.json`, the list of every sound with the time it sits at, so the picture and the sound come from one source |
| `mix_v5.py` | makes each sound with `ffmpeg` (sines, chirps, noise) and mixes them to about -18 LUFS with a peak under -2 dBFS |

How: `python3 build_v5.py`, `npx hyperframes render --quality delivery`, `python3 mix_v5.py mix.wav`,
and `ffmpeg` joins the two (`-c:v libx264 -crf 24 -c:a aac`, 7 MB for the web).
Nothing in the sound is music or a sample from anyone.

## How it is designed

The method follows what the community skill `cinematic-hyperframes` (MIT, looties-io) teaches,
read from its source and not installed: a rhythm map before any animation, a chapter card
before each section, calm after each payoff, and a transition that says what changes. The
kinetic type follows the rules of the HyperFrames skill that the project already carries
(`references/film.md`): three to seven words for each card, a count up of 1.2 to 1.6 s that lands on
a hit and holds. There are two such cards, with real numbers: "Same files. One thread." and a
count up to 1.52x (the best writing ratio of the table), and "A 1.8 GB model. From a disk." and a
count up to 2.1 s (the `INFER load_ms` of the run).

| seconds | scene | the transition into the next one |
|---|---|---|
| 0 to 6 | a dark open, the ears rise, the title lands | a shutter that closes on the open |
| 6 to 15.5 | the rules: a tool declares, the kernel refuses (a stamp, a buzz for each refusal) | a whip across, with streaks |
| 15.5 to 18.7 | kinetic type: "Same files. One thread.", then 1.52x counts up | the card leaves upward |
| 18.7 to 31.2 | the speed: the bars race and the numbers count up; "bit for bit" is the payoff | an iris into the result |
| 31.2 to 42.7 | a task of six steps on a rail; the last line is a burst | a flash, like a power on |
| 42.7 to 45.9 | kinetic type: "A 1.8 GB model. From a disk.", then 2.1 s counts up | the card leaves upward |
| 45.9 to 56.4 | the boot, and the model types its answer | a slow dissolve: calm |
| 56.4 to 62.9 | what it has not done: said plainly, without a hit | an iris to the colour of the name |
| 62.9 to 69.9 | the name lands | |

## What on the screen is real

Every line of a terminal is a real line, and a line cut for the screen ends with `…`:

| scene | lines | where they come from |
|---|---|---|
| the rules | `POLICY deny bind …`, `LISTEN other-port refused …` | `make run-listen` of this commit; `RAW case=bind_tcp_…` is in `bench/results/policy/rabbit-compromised.log` |
| the speed | the bars and the `GOLDEN … max_top_logit_diff=0` line | `bench/results/compare-kvm/models-20261218/` (`README.md` and `exactness.txt`) |
| the task | `TASK step=…` | `bench/results/task/` (the Rabbit run) |
| the disk | `rabbit-uefi: …` | the log of `make run-uefi-user` |
| the disk | `[nvme] …`, `INFER …` | the run of SmolLM2-1.7B from an emulated NVMe disk on the server, 2026-12-19 (`bench/results/nvme/README.md` has its figures; the raw log of that run was not kept) |

The film says "in QEMU" where it matters: no physical machine has booted Rabbit.

## Version 4, with a voice (superseded)

`narration-text.json`, `build_v4.py` and `mix_v4.py` made the film of 2026-12-20 with a voice
(the `say` command of macOS, voice Daniel). They stay for the record; the film on the site is
version 5.
