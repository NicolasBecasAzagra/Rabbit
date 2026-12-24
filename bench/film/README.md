# The film of the website

`website/public/video/rabbit.mp4`, 45.5 seconds, 1920x1080 at 60 frames a second, **without a
voice**: the words are on the screen, one short line at a time, and the sound is designed for
it. Made on 2026-12-22 (version 10, "a camera that follows") and corrected on 2026-12-24 (version 11:
`fork` and dynamic linking are built, so they left the list of what is not, and the speed
figures name the processor). The page lists what each scene shows, for whoever cannot see
it. The first scene builds the cover and holds it, and that same image is the poster of the film,
the head of the README (`website/public/cover.png`) and, in a 2:1 shape, `website/public/social.png`
for the social preview of the repository (uploaded by hand in *Settings*, *Social preview*).

It is built outside the repository, in a folder with [HyperFrames](https://github.com/heygen-com/hyperframes)
(HTML rendered to video, Apache-2.0). Two scripts here make it:

| file | what it does |
|---|---|
| `build_v11.py` | writes the HyperFrames composition and `events.json`, the list of every sound with the time it sits at, so the picture and the sound come from one source |
| `mix_v11.py` | makes every sound with numpy (formulas, no recording, no sample) and mixes it: a send to a reverb, a bed ducked by the effects, a soft ceiling, then `ffmpeg` sets the loudness (-16 LUFS target) |

How: `python3 build_v11.py`, `npx hyperframes render --quality delivery --fps 60`, `python3 mix_v11.py mix.wav`,
and `ffmpeg` joins the two (`-c:v libx264 -crf 24 -c:a aac`, 11.7 MB).

## The look is the brand

The site calls its look **Daylight** (`DESIGN.md`) and so does the film: a cool blue-white page
(#EEF3FB) and a slightly deeper one (#E2E9F7) that alternate from scene to scene, white surfaces, navy
slabs for the terminals, cobalt for the ears and the actions, teal for what is ahead and allowed,
orange for what is refused; Bricolage Grotesque at weight 750 for the lines, Inter for prose,
JetBrains Mono for logs and figures; flat, with no shadows; and a state is a word and a sign (a cross,
a check, an up triangle, a hollow square), never a colour alone. There is no dark scene.

## A camera that follows (version 10)

The owner asked for a dynamic zoom: the camera follows the text as it is written, goes to the data and zooms out to
show the whole. Every scene has a list of camera shots (`FOCUS` in `build_v11.py`): a push onto the headline that
pans along it letter by letter, a shot on each panel or log while it fills, and a return to the open frame before
the cut. Rules that came from watching it: a headline is whole in the frame or out of it, never cut in half; a
terminal is shown whole (the zoom is nearly none there) so its lines can be read; the speed scene lasts 9 s and the
boot 7.5 s so that the two panels, the line of `GOLDEN` and the answer have time on the screen. Each large zoom has a
soft breath of air on the sound track. The cover returns to the open frame before 5.3 s, so the poster stays clean.

## A world in 3D (version 9)

The owner asked for depth: a background, zooms, a camera, as in the launch film of a funded startup. A first
try with floating cubes was rejected ("cubes with no meaning"), so the 3D is the product itself. Research
(agency work on infrastructure launch films, the isometric "stack" components of SaaS sites) agrees on two
devices, **layers pulled apart in isometric view** and **cards with a real thickness**, and the film uses both
with CSS 3D (`perspective`, `preserve-3d`, `translateZ`), which GSAP can seek frame by frame:

* **The stack of Rabbit** on the cover and the close: four slabs that build from the bottom in isometric view,
  one per layer of the repository (NVMe disk with UEFI boot, `rabbit-kernel`, `rabbit-infer`, the agent). The
  kernel, the core, has the cobalt edge.
* **The name and the ears extruded**: a stack of layers in depth, cobalt at the back and ink in front, that turns
  into place while the name arrives.
* **Cards with thickness**: the rules, the terminals, the two chart panels and the answer are slabs with a side
  that the orbit of the camera shows.
* **A chart in 3D**: each bar is a box with a top and a right face; the camera looks from above to show them.
* **Four cubes on the rail of the task**: each step turns its cube and it takes the cobalt.
* **Hollow wire boxes** in the orange of "refused" for what is not done yet, turning slowly.
* **The camera**: an orbit and a dolly in every scene, a fly-through at every cut (the scene flies out toward the
  viewer and the next one flies in from afar), a small impact on each big hit, and a floor in perspective with
  beams of light that run toward the viewer along its lines.

Version 8 (below) is what this builds on.

## Fine tech (version 8)

The owner asked for a finer, more professional finish. What was researched, and what was done:

* **The vocabulary of a pro tool.** The HyperFrames registry (about 450 blocks and components; 14 shader
  transitions such as a cinematic zoom, a whip pan, a radial split, an SDF iris and a light leak, and 13
  families of CSS transitions) and the method of [`cinetic`](https://github.com/Leonxlnx/cinetic) show the
  grammar: a cut is a gesture with a meaning, depth is polish and not spectacle, and each motion has a cause
  on the screen. The film builds its own versions of those gestures in CSS (the catalog blocks need a
  composition split in files, which was not worth it): pixel **tiles** (the cover into the rules), a **whip**
  with blur, a **zoom-through**, vertical **slats** (the task into the boot), a **push up** and an **iris with a
  ring**. No cross-fade, no shake.
* **The frame of a technical drawing.** A blueprint grid (a fine one every 96 px and a major one every 480)
  that drifts the other way from the camera, registration marks in the four corners, a timecode and a progress
  line that count the film (not on the cover, which is the first scene, so that the cover is clean).
* **Letters out of a mask.** Each word of a line arrives letter by letter, from below, with a turn and a
  little blur, on the beat of its note.
* **Depth.** The camera pushes in all the time; the grid moves under it; the terminals turn into place in
  perspective (a 16 degree turn and 140 px of depth) and keep a slow tilt.
* **Things that are drawn.** A trace joins the refused rule to its log, with a packet that runs along it; a
  packet runs along the rail of the task from step to step; a scan crosses the boot log; the chart has its
  axis and its tie marked at 1.0x; a sheen crosses a surface at each payoff.

## The camera and the cuts follow `cinetic`

The camera, the length and the cuts follow the method of `cinetic` (MIT, by Leonxlnx; installed in the folder
of the film and not in this repository, and its `review.py` checks the export). Where the method and the
brand differ (it asks for no green and a light weight), the brand wins.

## The sound (version 8)

Every sound is a formula rendered with numpy: no recording and no sample of anyone. (The free CC0 libraries
that exist, such as Lots of Sounds and the packs of Kenney, were looked at; the host of Kenney refused the
automatic download, and their licences have to be checked file by file, so they are not used.) The palette:

| voice | what it is | where it is used |
|---|---|---|
| `pluck` | a marimba: partials at 1, 4 and 10 times the pitch, each with its own decay, and a few ms of noise for the stroke | every word that lands, every bar of the chart, every step of the task; all in C major pentatonic |
| `bell` | an FM bell: a carrier with a modulator at 3.5 times, whose index dies away ([Max/MSP, *Frequency Modulation*](https://docs.cycling74.com/learn/articles/06_synthesischapter05)) | the good news: the cover, the refusal that ends, the payoffs |
| `boom` | a sub with a pitch drop, saturated, and a burst of noise, with a long reverb | the payoffs and the cuts |
| `swept_noise` | noise shaped in the frequency domain by a band that moves (a log-Gaussian on a short-time Fourier transform) | the whooshes, the risers and the scans: a band of air that rises or falls |
| `servo` | a few harmonics gliding up with a little vibrato | a slab that settles, the ears that rise |
| `latch` | two clicks 14 ms apart and a body of 190 Hz | a card that lands |
| `blip`, `blips` | short FM blips, in the scale | data: the packet on a trace, the steps of the rail |
| `glitch` | a click repeated four times, each shorter and lower | the tile cut, and a refusal |
| `bonk` | a soft low knock, bent down a little | a refusal (it is not a buzz) |
| `key` | a dry tick in the 1 to 4 kHz band | a line of a terminal, a letter typed |
| the groove | shakers on the eighths and a soft kick on the beats from the third scene | under the evidence; it stops for "Not yet." |
| the bed | a major add9 chord, very quiet and slowly beating, ducked by every effect | the whole film |

The same grid of 120 BPM holds picture and sound: every scene starts on a beat and every event on an eighth,
and both come from one list. The space is a hall reverb made by convolution with decaying noise. About four
events a second, 172 in all; the dynamics are wide (a crest of 18 dB), the loudness is -16.9 LUFS integrated
with a true peak of -1.4 dBTP. `review.py` of `cinetic` on the export: 60 fps, 2550 frames, no irregular
timestamp, no doubled frame, no local flash, no error.

| seconds | scene | the cut into the next one |
|---|---|---|
| 0 to 6 | the cover builds: ears, "Rabbit", the tagline note by note, three claims | pixel tiles |
| 6 to 13 | the rules: a trace to the log, a slab in perspective, a soft knock for each refusal | a whip |
| 13 to 22 | the speed: bars that rise as boxes, each its own note, numbers that count up, a tie marked at 1.0x, time to read both panels; then the line of `GOLDEN` | a zoom-through |
| 22 to 28.5 | a task of four verbs on a rail with a packet; the last line `ok=true` | vertical slats |
| 28.5 to 36 | the boot, a scan across the log, and the model types its answer | a push up |
| 36 to 41 | "Not yet.", and three things said once each | an iris with a ring |
| 41 to 45.5 | the name and the address | |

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
command of macOS, voice Daniel). `build_v6.py` and `mix_v6.py` made the dark, silent version of 2026-12-22, with a few
ffmpeg sounds and a drone; `build_v7.py` and `mix_v7.py` made the version in the brand with the first
designed sound. They stay for the record; the film on the site is version 10 (`build_v9.py` and `mix_v9.py` made the one without the camera that follows).
