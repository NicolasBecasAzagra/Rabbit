# The film of the website

`website/public/video/rabbit.mp4`, 42.5 seconds, 1920x1080 at 60 frames a second, **without a
voice**: the words are on the screen, one short line at a time, and the sound is designed for
it. Made on 2026-12-22 (version 7). The page lists what each scene shows, for whoever cannot see
it. The first scene builds the cover and holds it, and that same image is the poster of the film,
the head of the README (`website/public/cover.png`) and, in a 2:1 shape, `website/public/social.png`
for the social preview of the repository (uploaded by hand in *Settings*, *Social preview*).

It is built outside the repository, in a folder with [HyperFrames](https://github.com/heygen-com/hyperframes)
(HTML rendered to video, Apache-2.0). Two scripts here make it:

| file | what it does |
|---|---|
| `build_v7.py` | writes the HyperFrames composition and `events.json`, the list of every sound with the time it sits at, so the picture and the sound come from one source |
| `mix_v7.py` | makes every sound with numpy (formulas, no recording, no sample) and mixes it: a send to a reverb, a bed ducked by the effects, a soft ceiling, then `ffmpeg` sets the loudness (-16 LUFS target) |

How: `python3 build_v7.py`, `npx hyperframes render --quality delivery --fps 60`, `python3 mix_v7.py mix.wav`,
and `ffmpeg` joins the two (`-c:v libx264 -crf 22 -c:a aac`, 4.5 MB).

## The look is the brand

The site calls its look **Daylight** (`DESIGN.md`) and so does the film: a cool blue-white page
(#EEF3FB) and a slightly deeper one (#E2E9F7) that alternate from scene to scene, white surfaces, navy
slabs for the terminals, cobalt for the ears and the actions, teal for what is ahead and allowed,
orange for what is refused; Bricolage Grotesque at weight 750 for the lines, Inter for prose,
JetBrains Mono for logs and figures; flat, with no shadows; and a state is a word and a sign (a cross,
a check, an up triangle, a hollow square), never a colour alone. There is no dark scene. (Version 6
was dark and the owner said it should follow the brand.)

## The camera and the cuts follow `cinetic`

The camera, the length and the cuts follow the method of [`cinetic`](https://github.com/Leonxlnx/cinetic)
(MIT, by Leonxlnx; installed in the folder of the film and not in this repository, and its `review.py`
checks the export): short, one idea for each scene, type and evidence in turn, hard cuts with a gesture
(an iris with a ring, a push, a zoom-through), no cross-fade, no flash, no shake, no empty frame. Where
the method and the brand differ (it asks for no green and a light weight), the brand wins.

## The sound

The first silent versions sounded sad, and the bed was strange: a low drone in a minor feel, and a few
synthetic blips. What changed, after reading how product films are scored and how a xylophone is made:

| what was read | what the film does |
|---|---|
| A UI sound is short and its loudest part is on the frame where the action begins; two or three layers are enough; the same action has the same sound ([Material Design, *Applying sound to UI*](https://m2.material.io/design/sound/applying-sound-to-ui.html) and the guides of product films) | every event of the picture has its sound on its frame: a word that lands is a pluck, a line of a terminal is a key, a step that is done is a pluck one step higher |
| A major pentatonic scale reads as happy, and a bright timbre says good news while a soft one says routine | all the notes are C major pentatonic, so any two agree: the tagline is a run up the scale, each bar of the chart is the next note, and a payoff is a chord of the scale with a run above it; a refusal is a low, soft knock and not a buzz |
| A marimba is a percussive attack on a few partials that die at different speeds, a low modulation of brightness ([Max/MSP, *Frequency Modulation*](https://docs.cycling74.com/learn/articles/06_synthesischapter05)) | `pluck` has partials at 1, 4 and 10 times the pitch, each with its own decay, and a few milliseconds of noise for the stroke |
| Effects that follow the tempo of the animation make a rhythm | picture and sound share 120 BPM: every scene starts on a beat and every event on an eighth; a quiet groove of shakers, and a soft kick from the third scene, runs under the evidence and stops for "Not yet." |
| Space makes a sound feel finished | a send to a short reverb made here (noise that dies away, different on each ear) for the notes and the chords |
| Effects must not hide the bed | the bed (a soft major add9 chord, slowly beating) is ducked by every effect, and is much quieter than in version 6 |

About three effects a second, with a rise and a fall: the opening builds the cover note by note, the rules
are low and dry, the chart is a run up the scale, the task lights four steps, the boot ends on a chord,
"Not yet." is soft and slow, and the name lands on the largest chord.

The loudness is -16.9 LUFS integrated with a true peak of -1.4 dBTP. `review.py` of `cinetic` on the
export: 60.0 fps, no irregular timestamp, no doubled frame, no local flash, no error.
The sound was checked by its spectrogram and by its level for each second.

| seconds | scene | the gesture into the next one |
|---|---|---|
| 0 to 6 | the cover builds: ears, "Rabbit", the tagline note by note, three claims | an iris |
| 6 to 13 | the rules: a tool declares, the kernel refuses (a soft knock for each refusal) | a push |
| 13 to 20 | the speed: bars that fill, each its own note, numbers that count up; the line of `GOLDEN` | a zoom-through |
| 20 to 26.5 | a task of four verbs on a line that lights, the last line `ok=true` | an iris |
| 26.5 to 33 | the boot, and the model types its answer | a push up |
| 33 to 38 | "Not yet.", and three things said once each | an iris |
| 38 to 42.5 | the name and the address | |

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

## Earlier versions (superseded)

`narration-text.json`, `build_v4.py` and `mix_v4.py` made the film of 2026-12-20 with a voice (the `say`
command of macOS, voice Daniel). `build_v6.py` and `mix_v6.py` made the dark, silent version of
2026-12-22, with a few ffmpeg sounds and a drone. They stay for the record; the film on the site is version 7.
