"""The Rabbit film, version 7: the brand (Daylight), a rhythm, and a sound that is glad.

* The look is the one of the site (DESIGN.md): a cool blue-white page (#EEF3FB), white surfaces,
  navy slabs for the terminals, cobalt for the ears and the actions, teal for what is ahead or
  allowed, orange for what is refused; Bricolage Grotesque at weight 750 for the lines, Inter for
  prose, JetBrains Mono for logs and figures; flat, no shadows; a state is a word and a sign.
* The first scene builds the cover and holds it: the same image is the poster of the film, the
  head of the README and the preview of the site.
* The picture and the sound share a grid of 120 BPM (a beat of 0.5 s, an eighth of 0.25 s): every
  scene starts on a beat and every event sits on an eighth, so the effects fall as a rhythm. Each
  event is written once, here, with its sound, and `mix_v7.py` makes the sound from the list.
* The direction follows `cinetic` for the camera and the cuts (iris, push, zoom-through, no
  cross-fade, no flash, no shake) and the research on sound for product films (below).

Every terminal line is a real line of the repository or of a boot of it (a line cut for the
screen ends with an ellipsis) and every number is in a dataset. Writes video7/index.html and
v7/events.json.
"""
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).parent
PAGE, RAISED, WHITE, INK, SOFT = "#EEF3FB", "#E2E9F7", "#FFFFFF", "#0C1A40", "#4A5A82"
COBALT, TEAL, ORANGE, HAIR = "#2B47F5", "#007A6E", "#C4400F", "#CBD5EE"
ON_NAVY_OK, ON_NAVY_DENY, ON_NAVY_DIM = "#7DE8DA", "#FFB38F", "#8C9CCB"
W, H = 1920, 1080
PAD = 150
BEAT = 0.5

IDS = ["s1", "s2", "s3", "s4", "s5", "s6", "s7"]
LENGTH = {"s1": 6.0, "s2": 7.0, "s3": 7.0, "s4": 6.5, "s5": 6.5, "s6": 5.0, "s7": 4.5}
starts, t = {}, 0.0
for sid in IDS:
    starts[sid] = t
    t += LENGTH[sid]
TOTAL = round(t, 2)
BG_OF = {"s1": PAGE, "s2": RAISED, "s3": PAGE, "s4": RAISED, "s5": PAGE, "s6": RAISED, "s7": PAGE}

events = []


def sound(at, kind, gain=0.0, **extra):
    events.append({"t": round(at, 3), "kind": kind, "gain": gain, **extra})


def ears(eid):
    return f'<div class="ears" id="{eid}"><i></i><i></i></div>'


def line(lid, text, cls=""):
    spans = "".join(f'<span class="w" id="{lid}{i}">{w}</span> ' for i, w in enumerate(text.split()))
    return f'<div class="line {cls}" id="{lid}">{spans}</div>', len(text.split())


def term(tid, rows, cls=""):
    body = "".join(f'<div class="ln {c}" id="{tid}{i}"><b>{sign}</b>{l}</div>'
                   for i, (l, c, sign) in enumerate(rows))
    return f'<div class="term {cls}" id="{tid}">{body}</div>'


def bar(bid, label, value):
    width = min(100, (value - 0.9) / (1.6 - 0.9) * 100)
    return (f'<div class="bar" id="{bid}"><span class="bl">{label}</span>'
            f'<div class="track"><b id="{bid}f" style="width:{width:.1f}%"></b><u></u></div>'
            f'<em><s>&#9650;</s><span id="{bid}v">{value:.3f}x</span></em></div>')


sections, counts = {}, {}

# ---- s1: the cover, built in front of the viewer, and held
tag1, counts["tag"] = line("tg", "A computer you own, for AI agents.", "tagline")
sections["s1"] = f"""<div class="stage">{ears("e1")}<div class="name" id="nm">Rabbit</div>{tag1}
<div class="chips"><div class="chip" id="c0">up to <b>1.52x</b> writing vs llama.cpp</div>
<div class="chip" id="c1">refuses what a tool did not <b>declare</b></div>
<div class="chip" id="c2">boots by <b>UEFI</b>, reads <b>NVMe</b></div></div>
<div class="foot" id="ft">a Rust kernel with the Linux ABI &middot; measured in QEMU and under KVM</div></div>"""

# ---- s2: the rules, and a real refusal
h2, counts["h2"] = line("h2", "A tool may do only what it declared.", "top")
rules = "".join(
    f'<div class="rule" id="r{i}"><span class="tool">{t}</span><span class="law{c}">{sign}{law}</span></div>'
    for i, (t, law, c, sign) in enumerate([("read_file", "one folder", "", ""), ("http_get", "one server", "", ""),
                                           ("anything else", "refused", " no", "&#10005; ")]))
sections["s2"] = f"""{h2}<div class="duo"><div class="rules">{rules}</div>
{term("t2", [
    ("POLICY deny bind reason=BindNotListed proto=tcp port=8081", "deny", "&#10005; "),
    ("LISTEN other-port refused errno=Some(13)", "deny", "&#10005; "),
    ("RAW case=bind_tcp_fixed syscall=bind ret=-13 verdict=denied reached=na", "deny", "&#10005; "),
    ("RAW case=bind_tcp_ephemeral syscall=bind ret=0 verdict=allowed reached=na", "ok", "&#10003; "),
], "side")}</div>"""

# ---- s3: the speed, as data
h3, counts["h3"] = line("h3", "Same files. One thread.", "top")
sections["s3"] = f"""{h3}<div class="bars"><div class="grp" id="gw"><h3>Writing</h3>
{bar("bw0", "SmolLM2 135M", 1.390)}{bar("bw1", "SmolLM2 360M", 1.524)}{bar("bw2", "Qwen3 0.6B", 1.293)}{bar("bw3", "SmolLM2 1.7B", 1.495)}</div>
<div class="grp" id="gr"><h3>Reading 512 tokens</h3>
{bar("br0", "SmolLM2 135M", 1.091)}{bar("br1", "SmolLM2 360M", 1.075)}{bar("br2", "Qwen3 0.6B", 1.073)}{bar("br3", "SmolLM2 1.7B", 1.051)}</div></div>
{term("m3", [("GOLDEN prompts=8 steps=16 equal=8 near_tie=0 fail=0 max_top_logit_diff=0", "ok", "&#10003; ")], "strip")}
<p class="cap" id="n3">Against llama.cpp on Linux, 1.0x is a tie. The same logits, bit for bit.</p>"""

# ---- s4: a task, four verbs
h4, counts["h4"] = line("h4", "Fetch. Keep. Read. List.", "top")
sections["s4"] = f"""{h4}<div class="rail" id="rail"><i id="rn0"></i><i id="rn1"></i><i id="rn2"></i><i id="rn3"></i><b id="railfill"></b></div>
{term("m4", [
    ("TASK step=1 tool=http_get result=status=200 reason=OK bytes=14 … content=hello over tls retries=0", "ok", "&#10003; "),
    ("TASK step=2 tool=write_file result=bytes=34", "ok", "&#10003; "),
    ("TASK step=3 tool=read_file result=bytes=34 read=34 content=fetched over https: hello over tls", "ok", "&#10003; "),
    ("TASK step=4 tool=list_dir result=entries=2 answer.txt, hello.txt", "ok", "&#10003; "),
    ("TASK done ok=true", "last", "&#10003; "),
], "wide")}
<p class="cap" id="n4">Over HTTPS, with the certificate checked. On Rabbit and on Linux.</p>"""

# ---- s5: the boot, and an answer
h5, counts["h5"] = line("h5", "From a disk, in two seconds.", "top")
sections["s5"] = f"""{h5}{term("m5", [
    ("rabbit-uefi: entering PVH entry at 0x100000", "dim", ""),
    ("[nvme] disk: 3557376 blocks of 512 bytes, 1737 MiB", "ok", "&#10003; "),
    ("INFER model=/disk/model.gguf weights=Q8B32 tensors=218", "ok", "&#10003; "),
    ("INFER load_ms 2131.202", "ok", "&#10003; "),
], "wide")}
<div class="answer" id="ans"><span id="anstxt"></span><span class="caret" id="caret"></span></div>
<p class="cap" id="n5">SmolLM2-1.7B, 1.82 GB, in QEMU with an emulated disk. No physical machine has booted it yet.</p>"""

# ---- s6: what is not done, said once each
h6, counts["h6"] = line("h6", "Not yet.", "top")
nots = "".join(f'<div class="not" id="nt{i}"><i></i><span>{t}</span></div>'
               for i, t in enumerate(["a physical machine", "an accelerator", "fork, and dynamic linking"]))
sections["s6"] = f"""{h6}<div class="nots">{nots}</div>"""

# ---- s7: the name
sections["s7"] = f"""<div class="stage">{ears("e7")}<div class="name" id="nm7">Rabbit</div>
<div class="tag2" id="tg7">Run AI agents on your own machine.</div>
<div class="repo" id="rp">github.com/NicolasBecasAzagra/Rabbit</div></div>"""

fonts = "".join(
    f"@font-face{{font-family:'{fam}';font-weight:100 900;src:url(assets/fonts/{f}.woff2) format('woff2')}}"
    for fam, f in [("D", "bricolage-grotesque-latin"), ("T", "inter-latin"), ("M", "jetbrains-mono-latin")])

# An iris reveal needs the new scene to sit under the old one for the length of the iris, so
# the scenes alternate between two tracks and the new one starts 0.34 s early.
IRIS_IN = {"s2", "s5", "s7"}
IRIS_LEN = 0.34
clips = []
for k, sid in enumerate(IDS):
    early = IRIS_LEN if sid in IRIS_IN else 0.0
    clips.append(
        f'<section id="{sid}" class="clip scene" data-start="{starts[sid] - early:.2f}" '
        f'data-duration="{LENGTH[sid] + early:.2f}" data-track-index="{1 + k % 2}" style="background:{BG_OF[sid]};z-index:{k + 1}">'
        f'<div class="cam" id="cam{sid}">{sections[sid]}</div></section>')
clips = "".join(clips)
rings = "".join(f'<div class="ring" id="ring{sid}"></div>' for sid in sorted(IRIS_IN))

# ---------------------------------------------------------------- timeline

T = []


def js(text):
    T.append(text)


def q(x, step=0.25):
    """On the grid of eighths."""
    return round(round(x / step) * step, 3)


def words_in(lid, n, when, stagger=0.12, ease="expo.out"):
    for i in range(n):
        js(f"at('#{lid}{i}', {{ opacity: 0, y: 28 }}, {{ opacity: 1, y: 0, duration: 0.34, ease: '{ease}' }}, {when + i * stagger:.3f});")


# Notes of C major pentatonic, the scale of the film (a happy one, and never out of tune with itself).
N = {"C4": 261.63, "D4": 293.66, "E4": 329.63, "G4": 392.0, "A4": 440.0,
     "C5": 523.25, "D5": 587.33, "E5": 659.25, "G5": 783.99, "A5": 880.0,
     "C6": 1046.5, "D6": 1174.66, "E6": 1318.51, "G6": 1567.98}
RUN = ["C5", "D5", "E5", "G5", "A5", "C6", "D6", "E6"]

for sid in IDS:   # a camera that never stands still, and never lurches
    js(f"at('#cam{sid}', {{ scale: 1 }}, {{ scale: 1.03, duration: {LENGTH[sid]:.2f}, ease: 'none' }}, {starts[sid]:.2f});")

# s1 -----------------------------------------------------------------
s = starts["s1"]
js(f"hop('#e1', {s + 0.25:.2f});")
sound(s + 0.25, "rise", -14, pan=0)
sound(s + 0.75, "thump", -13)
js(f"show('#nm', {s + 1.0:.2f}, {{ y: 70, opacity: 0 }}, 'expo.out', 0.55);")
sound(s + 1.0, "chord", -14, wet=0.5)
for i in range(counts["tag"]):
    when = s + 1.5 + i * 0.25
    js(f"at('#tg{i}', {{ opacity: 0, y: 26 }}, {{ opacity: 1, y: 0, duration: 0.3, ease: 'expo.out' }}, {when:.2f});")
    sound(when, "pluck", -17, f=N[RUN[i]], pan=-0.25 + 0.5 * i / 6, wet=0.25)
for i, note in enumerate(["G5", "C6", "E6"]):
    when = s + 3.5 + i * 0.5
    js(f"show('#c{i}', {when:.2f}, {{ y: 30, opacity: 0, scale: .9 }}, 'back.out(1.6)', 0.4);")
    sound(when, "pop", -16, f=N[note] * 0.5, pan=-0.3 + 0.3 * i)
    sound(when + 0.02, "pluck", -16, f=N[note], pan=-0.3 + 0.3 * i, wet=0.3)
js(f"show('#ft', {s + 5.0:.2f}, {{ opacity: 0 }}, 'expo.out', 0.5);")
sound(s + 5.0, "arp", -18, wet=0.5)

# s2 -----------------------------------------------------------------
s = starts["s2"]
words_in("h2", counts["h2"], s + 0.5, stagger=0.1)
sound(s + 0.5 - 0.1, "swish", -22, dur=0.3)
sound(s + 0.5, "pluck", -18, f=N["G5"], wet=0.2)
for i, note in enumerate(["C5", "E5"]):
    js(f"show('#r{i}', {s + 2.0 + i * 0.25:.2f}, {{ x: -80, opacity: 0 }}, 'expo.out', 0.4);")
    sound(s + 2.0 + i * 0.25, "pop", -18, f=N[note] * 0.5, pan=-0.4)
js(f"show('#r2', {s + 2.5:.2f}, {{ x: -80, opacity: 0 }}, 'expo.out', 0.4);")
sound(s + 2.5, "bonk", -16, f=146.83, pan=-0.4)
js(f"show('#t2', {s + 3.0:.2f}, {{ x: 80, opacity: 0 }}, 'expo.out', 0.45);")
sound(s + 3.0 - 0.1, "swish", -22, dur=0.3)
for i, (when, f) in enumerate([(3.5, 146.83), (4.25, 130.81), (5.0, 110.0), (5.75, None)]):
    js(f"show('#t2{i}', {s + when:.2f}, {{ x: 24, opacity: 0 }}, 'power2.out', 0.25);")
    if f:
        js(f"at('#t2{i}', {{ backgroundColor: 'rgba(255,179,143,0)' }}, {{ backgroundColor: 'rgba(255,179,143,.22)', duration: 0.18, yoyo: true, repeat: 1 }}, {s + when:.2f});")
        sound(s + when, "bonk", -14, f=f, pan=0.35)
    else:
        sound(s + when, "up2", -14, pan=0.2, wet=0.35)
sound(s + 6.0, "sparkle", -22, wet=0.5)

# s3 -----------------------------------------------------------------
s = starts["s3"]
words_in("h3", counts["h3"], s + 0.5, stagger=0.25)
for i in range(counts["h3"]):
    sound(s + 0.5 + i * 0.25, "pluck", -17, f=N[["G5", "A5", "C6", "D6"][i]], pan=-0.2 + 0.13 * i, wet=0.2)
js(f"show('#gw', {s + 1.5:.2f}, {{ y: 40, opacity: 0 }}, 'expo.out', 0.45); show('#gr', {s + 1.75:.2f}, {{ y: 40, opacity: 0 }}, 'expo.out', 0.45);")
sound(s + 1.5, "pop", -18, f=392.0, pan=-0.4)
sound(s + 1.75, "pop", -18, f=523.25, pan=0.4)
bars = [("bw", [1.390, 1.524, 1.293, 1.495]), ("br", [1.091, 1.075, 1.073, 1.051])]
k = 0
for group, values in bars:
    for i in range(4):
        when = s + 2.25 + k * 0.25
        js(f"at('#{group}{i}f', {{ scaleX: 0 }}, {{ scaleX: 1, duration: 1.0, ease: 'expo.out' }}, {when:.2f});")
        js(f"count('#{group}{i}v', {values[i]}, {when:.2f}, 1.0);")
        sound(when, "pluck", -18, f=N[RUN[k]] * 0.5 if k < 4 else N[RUN[k - 4]], pan=-0.5 + 0.14 * k, wet=0.2)
        k += 1
sound(s + 2.0, "riser", -22, dur=0.5)
js(f"show('#m3', {s + 4.5:.2f}, {{ y: 30, opacity: 0 }}, 'expo.out', 0.4); show('#m30', {s + 4.75:.2f}, {{ x: 24, opacity: 0 }}, 'power2.out', 0.3);")
sound(s + 4.5, "chord", -13, wet=0.5)
sound(s + 4.75, "up2", -15, pan=0.2, wet=0.35)
js(f"show('#n3', {s + 5.5:.2f});")
sound(s + 5.5, "sparkle", -22, wet=0.5)

# s4 -----------------------------------------------------------------
s = starts["s4"]
for i, note in enumerate(["G5", "A5", "C6", "D6"]):
    js(f"at('#h4{i}', {{ opacity: 0, y: 28 }}, {{ opacity: 1, y: 0, duration: 0.34, ease: 'expo.out' }}, {s + 0.5 + i * 0.25:.2f});")
    sound(s + 0.5 + i * 0.25, "pluck", -17, f=N[note], pan=-0.3 + 0.2 * i, wet=0.2)
js(f"show('#rail', {s + 1.5:.2f}, {{ opacity: 0, scaleX: .3 }}, 'expo.out', 0.45); show('#m4', {s + 1.5:.2f}, {{ y: 40, opacity: 0 }}, 'expo.out', 0.45);")
sound(s + 1.5 - 0.1, "swish", -22, dur=0.3)
steps = [(2.0, "E5"), (2.75, "G5"), (3.5, "A5"), (4.25, "C6")]
for i, (when, note) in enumerate(steps):
    js(f"show('#m4{i}', {s + when:.2f}, {{ x: 24, opacity: 0 }}, 'power2.out', 0.25);")
    sound(s + when, "key", -22, pan=0.3)
    sound(s + when, "pluck", -16, f=N[note], pan=-0.3 + 0.2 * i, wet=0.25)
    js(f"tl.set('#rn{i}', {{ background: '{COBALT}' }}, {s + when:.2f});")
    js(f"tl.to('#rn{i}', {{ scale: 1.5, duration: 0.15, yoyo: true, repeat: 1 }}, {s + when:.2f});")
    js(f"tl.to('#railfill', {{ scaleX: {(i + 1) / 4:.2f}, duration: 0.4, ease: 'power2.out' }}, {s + when:.2f});")
js(f"show('#m44', {s + 5.0:.2f}, {{ x: 24, opacity: 0 }}, 'power2.out', 0.25);")
sound(s + 4.75, "riser", -22, dur=0.25)
sound(s + 5.0, "chord", -12, wet=0.5)
sound(s + 5.0, "arp", -17, wet=0.5)
js(f"show('#n4', {s + 5.5:.2f});")

# s5 -----------------------------------------------------------------
s = starts["s5"]
words_in("h5", counts["h5"], s + 0.5, stagger=0.25)
for i in range(counts["h5"]):
    sound(s + 0.5 + i * 0.25, "pluck", -18, f=N[["C5", "E5", "G5", "A5", "C6", "E6"][i]], pan=-0.25 + 0.1 * i, wet=0.2)
js(f"show('#m5', {s + 2.0:.2f}, {{ y: 40, opacity: 0 }}, 'expo.out', 0.45);")
sound(s + 2.0 - 0.1, "swish", -22, dur=0.3)
for i, when in enumerate([2.5, 3.0, 3.5, 4.0]):
    js(f"show('#m5{i}', {s + when:.2f}, {{ x: 24, opacity: 0 }}, 'power2.out', 0.25);")
    sound(s + when, "key", -22, pan=0.3)
answer = "The capital of France is Paris."
js(f"show('#ans', {s + 4.25:.2f}, {{ y: 30, opacity: 0 }}, 'expo.out', 0.4);")
js(f"at('#caret', {{ opacity: 0 }}, {{ opacity: 1, duration: 0.01 }}, {s + 4.25:.2f});")
js(f"typeText('#anstxt', {json.dumps(answer)}, {s + 4.5:.2f}, 1.25);")
for i, ch in enumerate(answer):
    if ch != " ":
        sound(s + 4.5 + (i / len(answer)) * 1.25, "key", -28, pan=0.0)
sound(s + 5.75, "chord", -13, wet=0.5)
sound(s + 5.75, "arp", -18, wet=0.5)
js(f"show('#n5', {s + 6.0:.2f});")

# s6 -----------------------------------------------------------------
s = starts["s6"]
words_in("h6", counts["h6"], s + 0.5, stagger=0.15)
sound(s + 0.5, "pluck", -20, f=N["G4"], wet=0.4)
for i, note in enumerate(["E4", "D4", "C4"]):
    when = s + 1.5 + i * 1.0
    js(f"show('#nt{i}', {when:.2f}, {{ y: 40, opacity: 0 }}, 'expo.out', 0.45);")
    sound(when, "pluck", -21, f=N[note], pan=-0.15 + 0.15 * i, wet=0.4)

# s7 -----------------------------------------------------------------
s = starts["s7"]
js(f"hop('#e7', {s + 0.25:.2f});")
sound(s + 0.25, "rise", -15)
sound(s + 0.75, "thump", -12)
js(f"show('#nm7', {s + 0.75:.2f}, {{ y: 70, opacity: 0 }}, 'expo.out', 0.55);")
sound(s + 0.75, "chord", -12, wet=0.55)
js(f"show('#tg7', {s + 1.5:.2f}, {{ y: 30, opacity: 0 }}, 'expo.out', 0.5); show('#rp', {s + 2.0:.2f}, {{ y: 30, opacity: 0 }}, 'expo.out', 0.5);")
sound(s + 1.5, "pluck", -18, f=N["G5"], wet=0.3)
sound(s + 2.0, "pluck", -18, f=N["C6"], wet=0.3)
sound(s + 2.5, "arp", -20, wet=0.6)

# transitions -----------------------------------------------------
b = [starts[sid] for sid in IDS[1:]]


def push(frm, to, boundary, dx=0, dy=0):
    js(f"tl.to('#cam{frm}', {{ x: {-dx}, y: {-dy}, filter: 'blur(8px)', duration: 0.28, ease: 'power3.in' }}, {boundary - 0.28:.2f});")
    js(f"at('#cam{to}', {{ x: {dx}, y: {dy}, filter: 'blur(8px)' }}, {{ x: 0, y: 0, filter: 'blur(0px)', duration: 0.4, ease: 'expo.out' }}, {boundary:.2f});")
    sound(boundary - 0.28, "swish", -16, dur=0.3)
    sound(boundary, "pop", -17, f=330)


def zoom(frm, to, boundary):
    js(f"tl.to('#cam{frm}', {{ scale: 1.22, filter: 'blur(5px)', duration: 0.3, ease: 'power3.in' }}, {boundary - 0.3:.2f});")
    js(f"at('#cam{to}', {{ scale: 0.86, filter: 'blur(10px)' }}, {{ scale: 1, filter: 'blur(0px)', duration: 0.45, ease: 'expo.out' }}, {boundary:.2f});")
    sound(boundary - 0.3, "swish", -16, dur=0.3)
    sound(boundary, "pop", -16, f=392)


def iris(frm, to, boundary):
    js(f"tl.set('#{to}', {{ clipPath: 'circle(0% at 50% 50%)' }}, 0);")
    js(f"tl.to('#{to}', {{ clipPath: 'circle(76% at 50% 50%)', duration: {IRIS_LEN}, ease: 'power3.in' }}, {boundary - IRIS_LEN:.2f});")
    js(f"at('#ring{to}', {{ scale: 0, opacity: 1 }}, {{ scale: 2.6, opacity: 0, duration: 0.6, ease: 'power2.out' }}, {boundary - IRIS_LEN:.2f});")
    sound(boundary - IRIS_LEN, "swish", -16, dur=0.34)
    sound(boundary, "pop", -15, f=440)


iris("s1", "s2", b[0])
push("s2", "s3", b[1], dx=220)
zoom("s3", "s4", b[2])
iris("s4", "s5", b[3])
push("s5", "s6", b[4], dy=140)
iris("s6", "s7", b[5])

# the rhythm and the bed (the mixer draws them from these spans) ----
sound(0.0, "bed", -41, dur=TOTAL)
sound(starts["s2"], "groove", -34, until=starts["s6"], thump_from=starts["s3"])

timeline = "\n".join(T)

html = f"""<!doctype html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width={W}, height={H}">
<script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>
<style>
{fonts}
*{{margin:0;padding:0;box-sizing:border-box}}
html,body{{width:{W}px;height:{H}px;overflow:hidden;background:{PAGE}}}
#root{{position:relative;width:{W}px;height:{H}px;overflow:hidden;font-family:T;color:{INK}}}
.scene{{position:absolute;inset:0;overflow:hidden}}
.cam{{position:absolute;inset:0;transform-origin:50% 50%}}
.stage{{position:absolute;inset:0;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center}}
.ears{{display:flex;gap:18px;height:128px;margin-bottom:30px}} .ears i{{display:block;width:32px;height:128px;border-radius:16px;background:{COBALT};transform-origin:50% 100%}}
.name{{font:750 230px/1 D;letter-spacing:-.04em;color:{INK}}}
.tagline,.tag2{{font:500 56px/1.25 T;margin-top:26px;color:{SOFT}}} .tag2{{font-size:48px}}
.chips{{display:flex;gap:20px;margin-top:64px;width:1840px;justify-content:center}}
.chip{{background:{WHITE};border:1px solid {HAIR};border-radius:99px;padding:20px 38px;font:400 26px M;color:{SOFT};white-space:nowrap}} .chip b{{font-weight:600;color:{INK}}}
.foot{{position:absolute;left:0;right:0;bottom:56px;text-align:center;font:400 28px M;color:#6B7AA3}}
.line{{font:750 84px/1.1 D;letter-spacing:-.028em;max-width:1500px}} .w{{display:inline-block}}
.line.top{{position:absolute;left:0;right:0;top:110px;text-align:center;max-width:none}}
.line.tagline{{font:500 56px/1.25 T;letter-spacing:0;color:{SOFT}}}
.duo{{position:absolute;left:{PAD}px;right:{PAD}px;top:310px;display:flex;gap:56px;align-items:flex-start}}
.rules{{width:640px;display:flex;flex-direction:column;background:{WHITE};border-radius:20px;padding:12px 28px}}
.rule{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid {HAIR};padding:24px 4px;font:30px M;color:{SOFT}}} .rule:last-child{{border-bottom:0}}
.law{{font:750 38px D;color:{INK}}} .law.no{{color:{ORANGE}}}
.term{{background:{INK};border-radius:20px;padding:36px 44px;font:400 27px/1.75 M;color:#D7E0FF;white-space:normal;word-break:break-word}}
.term.side{{flex:1;font-size:26px;line-height:1.7;word-break:break-all}}
.term.wide{{position:absolute;left:{PAD}px;right:{PAD}px;top:360px;font-size:30px;line-height:1.85}}
.term.strip{{position:absolute;left:{PAD}px;right:{PAD}px;bottom:150px;font-size:28px;padding:24px 40px}}
.ln{{border-radius:8px;padding:0 10px}} .ln b{{font-weight:700}} .ln.ok{{color:{ON_NAVY_OK}}} .ln.deny{{color:{ON_NAVY_DENY}}} .ln.dim{{color:{ON_NAVY_DIM}}} .ln.last{{color:{WHITE};font-weight:600}}
.cap{{position:absolute;left:0;right:0;bottom:58px;text-align:center;font:400 28px T;color:{SOFT}}}
.bars{{position:absolute;left:{PAD}px;right:{PAD}px;top:290px;display:flex;gap:40px}}
.grp{{flex:1;background:{WHITE};border-radius:20px;padding:34px 40px}} .grp h3{{font:750 40px D;letter-spacing:-.02em}}
.bar{{display:grid;grid-template-columns:260px 1fr 190px;align-items:center;gap:18px;margin-top:30px;font-size:29px}}
.track{{position:relative;height:36px;background:{PAGE};border-radius:99px;overflow:hidden}} .track b{{display:block;height:100%;background:{TEAL};border-radius:99px;transform-origin:left}}
.track u{{position:absolute;left:{(1.0 - 0.9) / (1.6 - 0.9) * 100:.1f}%;top:0;bottom:0;width:3px;background:{INK}}}
.bar em{{font:500 29px M;font-style:normal;text-align:right;color:{TEAL}}} .bar em s{{text-decoration:none;font-size:20px;margin-right:10px;vertical-align:2px}}
.rail{{position:absolute;left:{PAD + 160}px;right:{PAD + 160}px;top:270px;height:16px;display:flex;justify-content:space-between;align-items:center;transform-origin:center}}
.rail::before{{content:"";position:absolute;left:0;right:0;top:5px;height:4px;border-radius:2px;background:{HAIR}}}
.rail b{{position:absolute;left:0;top:5px;height:4px;width:100%;border-radius:2px;background:{COBALT};transform:scaleX(0);transform-origin:left}}
.rail i{{position:relative;z-index:2;display:block;width:22px;height:22px;border-radius:50%;background:{HAIR};border:5px solid {RAISED}}}
.answer{{position:absolute;left:{PAD}px;right:{PAD}px;top:780px;background:{WHITE};border-radius:20px;padding:30px 44px;text-align:center;font:750 58px D;letter-spacing:-.02em;color:{INK};opacity:0}}
.caret{{display:inline-block;width:5px;height:56px;background:{COBALT};vertical-align:-8px;margin-left:6px;opacity:0}}
.nots{{position:absolute;left:0;right:0;top:360px;display:flex;flex-direction:column;align-items:center;gap:34px}}
.not{{display:flex;gap:30px;align-items:center;font:750 62px D;letter-spacing:-.02em;color:{INK}}} .not i{{display:block;width:40px;height:40px;border:5px solid {ORANGE};border-radius:8px}}
.repo{{margin-top:48px;background:{INK};color:{WHITE};border-radius:99px;padding:22px 52px;font:400 32px M}}
.ring{{position:absolute;left:50%;top:50%;width:900px;height:900px;margin:-450px 0 0 -450px;border-radius:50%;border:8px solid {COBALT};opacity:0;z-index:60;pointer-events:none}}
</style></head><body>
<div id="root" data-composition-id="main" data-start="0" data-duration="{TOTAL}" data-width="{W}" data-height="{H}">
{clips}
{rings}
</div>
<script>
const tl = gsap.timeline({{ paused: true }});
const at = (sel, from, to, when) => tl.fromTo(sel, from, {{ ...to, immediateRender: from.opacity === 0 || from.scaleX === 0 || from.scaleY === 0 || from.x !== undefined || from.scale === 0 }}, when);
const show = (sel, when, from = {{ y: 40, opacity: 0 }}, ease = 'expo.out', dur = 0.5) =>
  at(sel, from, {{ x: 0, y: 0, scale: 1, opacity: 1, duration: dur, ease }}, when);
const hop = (id, when) => {{
  at(id + ' i', {{ scaleY: 0 }}, {{ scaleY: 1, duration: 0.5, ease: 'back.out(1.8)', stagger: 0.1 }}, when);
  tl.to(id, {{ y: -22, duration: 0.16, yoyo: true, repeat: 1, ease: 'power2.out' }}, when + 0.5);
}};
const count = (sel, target, when, dur) => {{
  const box = {{ v: 0.9 }};
  tl.to(box, {{ v: target, duration: dur, ease: 'expo.out', onUpdate: () => {{ document.querySelector(sel).textContent = box.v.toFixed(3) + 'x'; }} }}, when);
}};
const typeText = (sel, text, when, dur) => {{
  const box = {{ n: 0 }};
  tl.to(box, {{ n: text.length, duration: dur, ease: 'none', onUpdate: () => {{ document.querySelector(sel).textContent = text.slice(0, Math.round(box.n)); }} }}, when);
}};
{timeline}
window.__timelines = window.__timelines || {{}};
window.__timelines['main'] = tl;
</script></body></html>
"""

out = ROOT / "video7"
out.mkdir(exist_ok=True)
for name in ["hyperframes.json", "package.json", "meta.json"]:
    shutil.copy(ROOT / "video" / name, out / name)
(out / "assets").mkdir(exist_ok=True)
if not (out / "assets/fonts").exists():
    shutil.copytree(ROOT / "video/assets/fonts", out / "assets/fonts")
(out / "index.html").write_text(html)
(ROOT / "v7").mkdir(exist_ok=True)
(ROOT / "v7/events.json").write_text(json.dumps(
    {"total": TOTAL, "starts": starts, "events": sorted(events, key=lambda e: e["t"])}, indent=1))
print("scenes", {k: round(v, 1) for k, v in starts.items()}, "total", TOTAL, "events", len(events))
