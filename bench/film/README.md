# The film of the website

`website/public/video/rabbit.mp4`, 78 seconds, 1920x1080, with a voice, captions
(`rabbit.vtt`) and a transcript on the page. Made on 2026-12-20.

It is built outside the repository, in a folder with [HyperFrames](https://github.com/heygen-com/hyperframes)
(HTML rendered to video, Apache-2.0). Two scripts here make it:

| file | what it does |
|---|---|
| `narration-text.json` | the words of the voice, scene by scene |
| `build_v4.py` | writes the HyperFrames composition from the length of each spoken part, so the picture follows the voice |
| `mix_v4.py` | mixes the sound: the voice, a soft whoosh at each wipe, a blip for each terminal line, two low notes |

How: the voice is recorded with the `say` command of macOS (voice Daniel, rate 168)
into one file per scene, `build_v4.py` reads their lengths, HyperFrames renders the
picture, `mix_v4.py` mixes the sound, and `ffmpeg` joins the two (`-c:v copy -c:a aac`).
Nothing in the sound is music or a sample from anyone: the effects are sines and
noise made by `ffmpeg`.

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
