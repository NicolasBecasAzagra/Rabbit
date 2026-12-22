# The film of the website

`website/public/video/rabbit.mp4`, 40.7 seconds, 1920x1080 at 60 frames a second, **without a
voice**: the words are on the screen, one short line at a time, and the sound is a few dry effects.
Made on 2026-12-22 (version 6). The page lists what each scene shows, for whoever cannot see it.

It is built outside the repository, in a folder with [HyperFrames](https://github.com/heygen-com/hyperframes)
(HTML rendered to video, Apache-2.0). Two scripts here make it:

| file | what it does |
|---|---|
| `build_v6.py` | writes the HyperFrames composition, and `events.json`, the list of every sound with the time it sits at, so the picture and the sound come from one source |
| `mix_v6.py` | makes each sound with `ffmpeg` (sines and noise) and mixes them to about -18 LUFS with a true peak of -1.5 dBTP |

How: `python3 build_v6.py`, `npx hyperframes render --quality delivery --fps 60`, `python3 mix_v6.py mix.wav`, and
`ffmpeg` joins the two (`-c:v libx264 -crf 22 -c:a aac`, 4 MB). Nothing in the sound is music or a
sample from anyone.

## How it is directed

The direction follows the method of [`cinetic`](https://github.com/Leonxlnx/cinetic) (MIT, by Leonxlnx),
which was installed in the folder of the film (not in this repository) and whose `review.py` checked
the export. What it asked, and where it shows:

* **Short.** About 40 seconds and not 70: a sentence shortened until an image can finish it. The first
  version of this film, with a voice, lasted 78 s; the second silent one, 70 s, with heavy kinetic type;
  both said too much.
* **One line.** One centred line of one to five words in regular weight (500), no kicker above it, no
  capitals for effect, no stack of giant words; a phrase reads 1.2 to 1.8 s and a word arrives in under 0.25 s.
* **Alternation.** Type, evidence, type, evidence; the bars that fill and the answer that types are the
  two memorable motions, one on each side of the middle.
* **Hard cuts with a gesture.** An iris (in the colour of the scene that follows), a push and a
  zoom-through; no cross-fade, no flash, no shake, no empty frame.
* **One accent.** Blue, on a tenth of the frame or less. No green, no purple. The refusals are warm.
* **Sound.** Few, short, dry, quiet: a click for each line of a terminal, a tick where a phrase lands,
  a dull knock where a number settles, a short "thock" for each refusal and two ticks going up when a
  step is done. No bell, no riser, no whoosh, nothing on the ending, and a bed that is felt and not heard
  and leaves before the last second. About 1.7 effects a second.

`review.py` of `cinetic` on the export: 60.0 fps, 2442 frames, no irregular timestamp, no doubled frame, no
local flash, no error; audio at -18.3 LUFS integrated and -1.5 dBTP, inside its web target (-14 to -19 LUFS,
true peak under -1 dBTP).

| seconds | scene | the gesture into the next one |
|---|---|---|
| 0 to 5 | the ears rise; "A computer you own, for AI agents." then "Its kernel keeps them to their rules." | a push |
| 5 to 12 | the rules: a tool declares, the kernel refuses (a dull knock for each refusal) | an iris |
| 12 to 18.5 | the speed: bars that fill, numbers that count up; the line of `GOLDEN` | a zoom-through |
| 18.5 to 25 | a task of four verbs on a line that lights, the last line `ok=true` | an iris |
| 25 to 31.5 | the boot, and the model types its answer | an iris |
| 31.5 to 36.5 | "Not yet.", and three things said once each | an iris |
| 36.5 to 40.7 | the name and the address, and silence | |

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
version 6.
