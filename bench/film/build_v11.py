"""The Rabbit film, version 11: version 10 with what is built since taken off the list of what is not
(fork and dynamic linking), and the processor of the speed figures named. Writes video11/.

Version 10: a camera that follows.

Version 9 plus a dynamic zoom: the camera pushes in onto the text that is being written and follows it
letter by letter, goes to the data (each chart, each log line) and zooms out to show the whole.

Version 9: a real 3D world.

Version 8 plus a camera in space: a floor in perspective that runs toward the viewer, wireframe
cubes floating at different depths (parallax), blurred cubes in front (depth of field), a camera
that dollies and orbits, a fly-through at every cut and a wordmark extruded in 3D. The timing and
the sound grid of version 8 are unchanged.

Version 8, for the record: fine tech.

The brand (Daylight, DESIGN.md) and the grid of 120 BPM of version 7, with a finer picture and a
deeper sound:

* a frame of hairlines: a blueprint grid that drifts under the content (parallax), registration
  marks, a timecode and a progress line (they are not on the cover, which is the first scene);
* letters that arrive one by one out of a mask, words that come from the side, slabs that turn into
  place in perspective and keep a slow tilt, a trace drawn from a rule to its log with a packet
  that runs along it, a tie marker and an axis on the chart, a packet that runs along the rail of
  the task, a scan that crosses the boot log, and a sheen that crosses a surface at each payoff;
* six different cuts: pixel tiles, a whip, a zoom-through, vertical slats, a push up, an iris with a
  ring. None is a cross-fade.

Every terminal line is a real line of the repository or of a boot of it (a line cut for the screen
ends with an ellipsis) and every number is in a dataset. Writes video8/index.html and
v9/events.json (every sound with its time; `mix_v9.py` makes them).
"""
import json
import pathlib
import random
import shutil

ROOT = pathlib.Path(__file__).parent
PAGE, RAISED, WHITE, INK, SOFT = "#EEF3FB", "#E2E9F7", "#FFFFFF", "#0C1A40", "#4A5A82"
COBALT, TEAL, ORANGE, HAIR = "#2B47F5", "#007A6E", "#C4400F", "#CBD5EE"
ON_NAVY_OK, ON_NAVY_DENY, ON_NAVY_DIM = "#7DE8DA", "#FFB38F", "#8C9CCB"
W, H = 1920, 1080
PAD = 150

IDS = ["s1", "s2", "s3", "s4", "s5", "s6", "s7"]
LENGTH = {"s1": 6.0, "s2": 7.0, "s3": 9.0, "s4": 6.5, "s5": 7.5, "s6": 5.0, "s7": 4.5}
starts, t = {}, 0.0
for sid in IDS:
    starts[sid] = t
    t += LENGTH[sid]
TOTAL = round(t, 2)
BG_OF = {"s1": PAGE, "s2": RAISED, "s3": PAGE, "s4": RAISED, "s5": PAGE, "s6": RAISED, "s7": PAGE}

events = []


def sound(at, kind, gain=0.0, **extra):
    events.append({"t": round(at, 3), "kind": kind, "gain": gain, **extra})


EAR_L = 10


def ears(eid):
    layers = "".join(
        f'<i style="transform:translateZ({-(EAR_L - 1 - k) * 3}px);background:{mix_hex("#8FA2FF", COBALT, k / (EAR_L - 1))}"></i>'
        for k in range(EAR_L))
    return f'<div class="ears" id="{eid}"><span class="ear">{layers}</span><span class="ear">{layers}</span></div>'


def line(lid, text, cls=""):
    def word(w):
        return "".join(f'<span class="ch">{c}</span>' for c in w)
    spans = "".join(f'<span class="w" id="{lid}{i}">{word(w)}</span> ' for i, w in enumerate(text.split()))
    return f'<div class="line {cls}" id="{lid}">{spans}</div>', len(text.split())


def term(tid, rows, cls=""):
    body = "".join(f'<div class="ln {c}" id="{tid}{i}"><b>{sign}</b>{l}</div>'
                   for i, (l, c, sign) in enumerate(rows))
    return (f'<div class="term {cls}" id="{tid}">'
            + slab(body, "#2B47F5", "#1A2D9E", extra=f'<div class="scan" id="{tid}scan"></div>') + "</div>")


def bar(bid, label, value):
    width = min(100, (value - 0.9) / (1.6 - 0.9) * 100)
    return (f'<div class="bar" id="{bid}"><span class="bl">{label}</span>'
            f'<div class="track"><b id="{bid}f" class="box" style="width:{width:.1f}%"><s class="ft"></s><s class="tp"></s><s class="sd"></s></b><u></u></div>'
            f'<em><s>&#9650;</s><span id="{bid}v">{value:.3f}x</span></em></div>')


def axis():
    tie = (1.0 - 0.9) / (1.6 - 0.9) * 100
    return (f'<div class="axis"><span></span><div class="scale"><i style="left:0">0.9x</i>'
            f'<i style="left:{tie:.1f}%">1.0x tie</i><i style="right:0">1.6x</i></div><span></span></div>')


def mix_hex(a, b, k):
    pa, pb = [int(a[i:i + 2], 16) for i in (1, 3, 5)], [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * k):02x}" for x, y in zip(pa, pb))


DEPTH_LAYERS = 14


def wordmark(wid):
    """The name, as a stack of layers in depth: cobalt at the back, ink in front."""
    back = "".join(
        f'<span class="l ex" id="{wid}x{k}" style="color:{mix_hex('#8FA2FF', COBALT, k / DEPTH_LAYERS)}">Rabbit</span>'
        for k in range(DEPTH_LAYERS))
    return f'<div class="name3" id="{wid}">{back}<span class="l fr" id="{wid}f">Rabbit</span></div>'


CUBE_FACES = ["translateZ(var(--h))", "rotateY(180deg) translateZ(var(--h))", "rotateY(90deg) translateZ(var(--h))",
              "rotateY(-90deg) translateZ(var(--h))", "rotateX(90deg) translateZ(var(--h))", "rotateX(-90deg) translateZ(var(--h))"]


def cube_faces():
    return "".join(f'<u style="transform:{t}"></u>' for t in CUBE_FACES)


def slab(inner, c0, c1, n=8, step=2.5, extra=""):
    """A card with a real thickness: layers behind the face, and a clip for the sheen."""
    layers = "".join(
        f'<i class="dl" style="transform:translateZ({-(n - k) * step:.1f}px);background:{mix_hex(c0, c1, k / (n - 1))}"></i>'
        for k in range(n))
    return f'{layers}<div class="in">{inner}</div><div class="shw"><div class="sheen"></div>{extra}</div>'


STACK = [("NVMe disk", "UEFI boot, no BIOS", "rgba(12,26,64,.55)"), ("rabbit-kernel", "Rust, the Linux ABI", "#2B47F5"),
         ("rabbit-infer", "Q8 weights, one thread", "rgba(12,26,64,.55)"), ("the agent", "grammar-constrained", "rgba(12,26,64,.55)")]


def stack3(sid):
    """The layers of Rabbit, exploded in isometric view: it is what the film is about."""
    parts = "".join(f'<div class="sl" id="sk{sid}{j}" style="--c:{c}"><b>{n}</b><span>{d}</span></div>'
                    for j, (n, d, c) in enumerate(STACK))
    return f'<div class="stack3" id="stk{sid}">{parts}</div>'


def stack_in(sid, j, when):
    js(f"tl.fromTo('#sk{sid}{j}', {{ z: {j * 130 - 420}, opacity: 0 }}, {{ z: {j * 130}, opacity: 1, duration: 0.7, ease: 'expo.out' }}, {when:.2f});")


sections, counts = {}, {}

# ---- s1: the cover, built in front of the viewer, and held
tag1, counts["tag"] = line("tg", "A computer you own, for AI agents.", "tagline")
sections["s1"] = f"""<div class="stage">{ears("e1")}{wordmark("nm")}{tag1}
<div class="chips"><div class="chip" id="c0"><div class="sheen"></div>up to <b>1.52x</b> writing vs llama.cpp</div>
<div class="chip" id="c1"><div class="sheen"></div>refuses what a tool did not <b>declare</b></div>
<div class="chip" id="c2"><div class="sheen"></div>boots by <b>UEFI</b>, reads <b>NVMe</b></div></div>
<div class="foot" id="ft">a Rust kernel with the Linux ABI &middot; measured in QEMU and under KVM</div></div>{stack3("s1")}"""

# ---- s2: the rules, and a real refusal
h2, counts["h2"] = line("h2", "A tool may do only what it declared.", "top")
rules = "".join(
    f'<div class="rule" id="r{i}"><span class="tool">{t}</span><span class="law{c}">{sign}{law}</span></div>'
    for i, (t, law, c, sign) in enumerate([("read_file", "one folder", "", ""), ("http_get", "one server", "", ""),
                                           ("anything else", "refused", " no", "&#10005; ")]))
sections["s2"] = f"""{h2}<div class="duo"><div class="rules">{slab(rules, "#A9B8E2", "#D5DDF2")}</div><i class="conn" id="conn"></i><i class="packet" id="pk2"></i>
{term("t2", [
    ("POLICY deny bind reason=BindNotListed proto=tcp port=8081", "deny", "&#10005; "),
    ("LISTEN other-port refused errno=Some(13)", "deny", "&#10005; "),
    ("RAW case=bind_tcp_fixed syscall=bind ret=-13 verdict=denied reached=na", "deny", "&#10005; "),
    ("RAW case=bind_tcp_ephemeral syscall=bind ret=0 verdict=allowed reached=na", "ok", "&#10003; "),
], "side")}</div>"""

# ---- s3: the speed, as data
h3, counts["h3"] = line("h3", "Same files. One thread.", "top")
sections["s3"] = f"""{h3}<div class="bars"><div class="grp" id="gw">{slab(f"""<h3>Writing</h3>
{bar("bw0", "SmolLM2 135M", 1.390)}{bar("bw1", "SmolLM2 360M", 1.524)}{bar("bw2", "Qwen3 0.6B", 1.293)}{bar("bw3", "SmolLM2 1.7B", 1.495)}{axis()}""", "#A9B8E2", "#D5DDF2")}</div>
<div class="grp" id="gr">{slab(f"""<h3>Reading 512 tokens</h3>
{bar("br0", "SmolLM2 135M", 1.091)}{bar("br1", "SmolLM2 360M", 1.075)}{bar("br2", "Qwen3 0.6B", 1.073)}{bar("br3", "SmolLM2 1.7B", 1.051)}{axis()}""", "#A9B8E2", "#D5DDF2")}</div></div>
{term("m3", [("GOLDEN prompts=8 steps=16 equal=8 near_tie=0 fail=0 max_top_logit_diff=0", "ok", "&#10003; ")], "strip")}
<p class="cap" id="n3">Against llama.cpp on Linux, on one Ryzen processor; 1.0x is a tie. The same logits, bit for bit.</p>"""

# ---- s4: a task, four verbs
h4, counts["h4"] = line("h4", "Fetch. Keep. Read. List.", "top")
sections["s4"] = f"""{h4}<div class="rail" id="rail"><i class="cb" id="rn0">{cube_faces()}</i><i class="cb" id="rn1">{cube_faces()}</i><i class="cb" id="rn2">{cube_faces()}</i><i class="cb" id="rn3">{cube_faces()}</i><b id="railfill"></b><em class="packet" id="pk4"></em></div>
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
<div class="answer" id="ans">{slab('<span id="anstxt"></span><span class="caret" id="caret"></span>', "#A9B8E2", "#D5DDF2")}</div>
<p class="cap" id="n5">SmolLM2-1.7B, 1.82 GB, in QEMU with an emulated disk. No physical machine has booted it yet.</p>"""

# ---- s6: what is not done, said once each
h6, counts["h6"] = line("h6", "Not yet.", "top")
nots = "".join(f'<div class="not" id="nt{i}"><i class="nc">{cube_faces()}</i><span>{t}</span></div>'
               for i, t in enumerate(["a physical machine", "an accelerator"]))
sections["s6"] = f"""{h6}<div class="nots">{nots}</div>"""

# ---- s7: the name
sections["s7"] = f"""<div class="stage">{ears("e7")}{wordmark("nm7")}
<div class="tag2" id="tg7">Run AI agents on your own machine.</div>
<div class="repo" id="rp">github.com/NicolasBecasAzagra/Rabbit</div></div>{stack3("s7")}"""

fonts = "".join(
    f"@font-face{{font-family:'{fam}';font-weight:100 900;src:url(assets/fonts/{f}.woff2) format('woff2')}}"
    for fam, f in [("D", "bricolage-grotesque-latin"), ("T", "inter-latin"), ("M", "jetbrains-mono-latin")])

beam_js = []


def world(sid):
    """A floor in perspective, with beams of light that run along its lines toward the viewer."""
    rnd = random.Random(sid)
    parts = [f'<div class="floor" id="fl{sid}">']
    for i, k in enumerate(rnd.sample(range(6, 21), 5)):
        parts.append(f'<i class="beam" id="bm{sid}{i}" style="left:{k * 120 - 3}px"></i>')
        beam_js.append((sid, i, rnd.uniform(2.2, 3.6), rnd.uniform(0, 2.0)))
    parts.append("</div>")
    return f'<div class="world">{"".join(parts)}</div>'


IRIS_IN = {"s7"}      # the new scene sits under the old one for the length of the iris
IRIS_LEN = 0.34
clips = []
for k, sid in enumerate(IDS):
    early = IRIS_LEN if sid in IRIS_IN else 0.0
    clips.append(
        f'<section id="{sid}" class="clip scene" data-start="{starts[sid] - early:.2f}" '
        f'data-duration="{LENGTH[sid] + early:.2f}" data-track-index="{1 + k % 2}" style="background:{BG_OF[sid]};z-index:{k + 1}">'
        f'<div class="gridbg" id="grid{sid}"></div><div class="cam" id="cam{sid}"><div class="focus" id="fc{sid}"><div class="persp"><div class="fly" id="fly{sid}">'
        f'<div class="rig3" id="rig{sid}">{world(sid)}{sections[sid]}</div></div></div></div></div></section>')
clips = "".join(clips)
rings = '<div class="ring" id="ringS7"></div>'
marks = "".join(f'<i class="mark {c}"></i>' for c in ("tl", "tr", "bl", "br"))
hud = ('<div class="hud" id="hud"><div class="hl"><i></i><i></i><span>rabbit</span></div>'
       '<div class="hr" id="clock">T+00:00.00</div></div><div class="prog"><b id="prog"></b></div>')
tiles = '<div class="tiles" id="tiles">' + "".join('<i class="tile"></i>' for _ in range(16 * 9)) + "</div>"
slats = '<div class="slats" id="slats">' + "".join('<i class="slat"></i>' for _ in range(12)) + "</div>"

# ---------------------------------------------------------------- timeline

T = []


def js(text):
    T.append(text)


N = {"C4": 261.63, "D4": 293.66, "E4": 329.63, "G4": 392.0, "A4": 440.0,
     "C5": 523.25, "D5": 587.33, "E5": 659.25, "G5": 783.99, "A5": 880.0,
     "C6": 1046.5, "D6": 1174.66, "E6": 1318.51, "G6": 1567.98}
RUN = ["C5", "D5", "E5", "G5", "A5", "C6", "D6", "E6"]


def chars_in(lid, i, when):
    js(f"chars('#{lid}{i}', {when:.3f});")


CAM = {  # rotateY, rotateX, rotateZ, dolly (z) at the start and at the end of each scene
    "s1": (8, 3, 0, 0, -3, 0, -.6, 70), "s2": (-7, 2, -.8, 0, 5, -1, .6, 90), "s3": (-8, 10, .6, 0, -3, 5, -.5, 100),
    "s4": (-5, 2, -.5, 0, 6, 0, .5, 110), "s5": (6, 0, .5, 0, -4, 2, -.5, 90), "s6": (-4, 1, 0, 0, 4, -1, 0, 60),
    "s7": (4, 1, 0, 0, 0, 0, 0, 120)}
FLY = 320
for sid in IDS:   # the camera never stands still: it orbits and dollies, and the grid drifts the other way
    ry0, rx0, rz0, z0, ry1, rx1, rz1, z1 = CAM[sid]
    early = IRIS_LEN if sid in IRIS_IN else 0.0
    st = starts[sid] - early
    dur = LENGTH[sid] + early
    js(f"tl.fromTo('#rig{sid}', {{ rotateY: {ry0}, rotateX: {rx0}, rotateZ: {rz0}, z: {z0} }}, {{ rotateY: {ry1}, rotateX: {rx1}, rotateZ: {rz1}, z: {z1}, duration: {dur:.2f}, ease: 'power1.out', immediateRender: false }}, {st:.2f});")
    js(f"at('#grid{sid}', {{ x: 0, y: 0 }}, {{ x: -64, y: -32, duration: {LENGTH[sid]:.2f}, ease: 'none' }}, {starts[sid]:.2f});")
    js(f"tl.fromTo('#fl{sid}', {{ backgroundPosition: '0px 1440px' }}, {{ backgroundPosition: '0px 0px', duration: {dur:.2f}, ease: 'none', immediateRender: false }}, {st:.2f});")
    fly_from, fly_dur = (-1000, 1.8) if sid == "s1" else (-FLY, 0.75)
    js(f"tl.fromTo('#fly{sid}', {{ z: {fly_from} }}, {{ z: 0, duration: {fly_dur}, ease: 'expo.out', immediateRender: true }}, {st:.2f});")
    if sid != IDS[-1]:
        nxt = starts[IDS[IDS.index(sid) + 1]]
        js(f"tl.to('#fly{sid}', {{ z: {FLY}, duration: 0.38, ease: 'power3.in' }}, {nxt - 0.38:.2f});")
for sid, i, period, delay in beam_js:
    st = starts[sid] - (IRIS_LEN if sid in IRIS_IN else 0.0)
    dur = LENGTH[sid] + (IRIS_LEN if sid in IRIS_IN else 0.0)
    reps = max(0, int(dur / period) - 1)
    js(f"tl.fromTo('#bm{sid}{i}', {{ y: {2300 - int(delay * 300)} }}, {{ y: -500, duration: {period:.2f}, ease: 'none', repeat: {reps}, immediateRender: false }}, {st:.2f});")
# layers in depth: headlines and captions float in front of the slabs
js("tl.set('.line.top', { z: 70 }, 0); tl.set('.cap', { z: 40 }, 0); tl.set('.chip', { z: 50 }, 0); tl.set('.foot', { z: 30 }, 0);")
js("tl.set('.answer', { z: 30 }, 0); tl.set('.not', { z: 60 }, 0); tl.set('.tag2', { z: 50 }, 0); tl.set('.repo', { z: 60 }, 0); tl.set('.tagline', { z: 50 }, 0);")
js("tl.set('.rules', { z: 25 }, 0); tl.set('.grp', { z: 20 }, 0); tl.set('.ears', { z: 40 }, 0);")
for wid in ("nm", "nm7"):
    for k in range(DEPTH_LAYERS):
        js(f"tl.set('#{wid}x{k}', {{ z: {-(DEPTH_LAYERS - k) * 3} }}, 0);")


def punch(sid, when):   # a small impact of the camera on a big hit
    js(f"tl.fromTo('#rig{sid}', {{ scale: 1 }}, {{ scale: 1.03, duration: 0.09, ease: 'power2.out', yoyo: true, repeat: 1, immediateRender: false }}, {when:.2f});")


def reveal_name(wid, sid, when, spin_to):
    js(f"at('#{wid} .l', {{ opacity: 0, y: 70 }}, {{ opacity: 1, y: 0, duration: 0.55, ease: 'expo.out' }}, {when:.2f});")
    js(f"tl.fromTo('#{wid}', {{ rotateY: -34 }}, {{ rotateY: {spin_to}, duration: 3.2, ease: 'power3.out', immediateRender: false }}, {when:.2f});")


# s1 -----------------------------------------------------------------
s = starts["s1"]
sound(s + 0.0, "blips", -26, n=4, pan=0.2)
sound(s + 0.0, "scan", -24, dur=0.45)
js(f"hop('#e1', {s + 0.25:.2f});")
sound(s + 0.25, "servo", -20, dur=0.4)
sound(s + 0.75, "thump", -12)
sound(s + 0.75, "boom", -17, wet=0.4)
reveal_name("nm", "s1", s + 1.0, -4)
punch("s1", s + 0.75)
sound(s + 0.0, "riser", -22, dur=1.5)
sound(s + 0.1, "whoosh", -22, dur=1.4)
sound(s + 1.0, "chord", -14, wet=0.5)
sound(s + 1.0, "bell", -23, f=N["C6"], wet=0.6)
for i in range(counts["tag"]):
    when = s + 1.5 + i * 0.25
    chars_in("tg", i, when)
    sound(when, "pluck", -17, f=N[RUN[i]], pan=-0.25 + 0.5 * i / 6, wet=0.25)
for i, note in enumerate(["G5", "C6", "E6"]):
    when = s + 3.5 + i * 0.5
    js(f"show('#c{i}', {when:.2f}, {{ y: 30, opacity: 0, scale: .9 }}, 'back.out(1.6)', 0.4); sheen('#c{i}', {when + 0.2:.2f});")
    sound(when, "latch", -24, pan=-0.3 + 0.3 * i)
    sound(when + 0.02, "pluck", -16, f=N[note], pan=-0.3 + 0.3 * i, wet=0.3)
js(f"show('#ft', {s + 5.0:.2f}, {{ opacity: 0 }}, 'expo.out', 0.5);")
for j in range(4):
    stack_in("s1", j, s + 3.5 + j * 0.5)
sound(s + 5.0, "arp", -18, wet=0.5)
sound(s + 5.0, "sparkle", -24, wet=0.6)

# s2 -----------------------------------------------------------------
s = starts["s2"]
sound(s + 0.1, "whoosh", -26, dur=0.3)
for i in range(counts["h2"]):
    chars_in("h2", i, s + 0.25 + i * 0.1)
sound(s + 0.25, "pluck", -18, f=N["G5"], wet=0.2)
for i, note in enumerate(["C5", "E5"]):
    js(f"show('#r{i}', {s + 2.0 + i * 0.25:.2f}, {{ x: -80, opacity: 0 }}, 'expo.out', 0.4);")
    sound(s + 2.0 + i * 0.25, "latch", -22, pan=-0.4)
    sound(s + 2.0 + i * 0.25, "pop", -20, f=N[note] * 0.5, pan=-0.4)
js(f"show('#r2', {s + 2.5:.2f}, {{ x: -80, opacity: 0 }}, 'expo.out', 0.4);")
sound(s + 2.5, "bonk", -16, f=146.83, pan=-0.4)
js(f"at('#conn', {{ scaleX: 0 }}, {{ scaleX: 1, duration: 0.3, ease: 'power2.out' }}, {s + 2.75:.2f});")
js(f"at('#pk2', {{ opacity: 0, x: 0 }}, {{ opacity: 1, x: 52, duration: 0.3, ease: 'power2.inOut' }}, {s + 2.75:.2f}); tl.to('#pk2', {{ opacity: 0, duration: 0.1 }}, {s + 3.1:.2f});")
sound(s + 2.75, "scan", -24, dur=0.3)
sound(s + 3.05, "blip", -22, f=N["G6"])
js(f"show('#t2', {s + 3.0:.2f}, {{ x: 80, opacity: 0 }}, 'expo.out', 0.45); tilt('#t2', {s + 3.0:.2f}); sheen('#t2', {s + 3.35:.2f});")
sound(s + 3.0, "servo", -22, dur=0.35)
sound(s + 3.3, "latch", -20, pan=0.3)
for i, (when, f) in enumerate([(3.5, 146.83), (4.25, 130.81), (5.0, 110.0), (5.75, None)]):
    js(f"show('#t2{i}', {s + when:.2f}, {{ x: 24, opacity: 0 }}, 'power2.out', 0.25);")
    if f:
        js(f"at('#t2{i}', {{ backgroundColor: 'rgba(255,179,143,0)' }}, {{ backgroundColor: 'rgba(255,179,143,.22)', duration: 0.18, yoyo: true, repeat: 1 }}, {s + when:.2f});")
        sound(s + when, "bonk", -14, f=f, pan=0.35)
        sound(s + when, "glitch", -26, pan=0.35)
    else:
        sound(s + when, "up2", -14, pan=0.2, wet=0.35)
        sound(s + when, "bell", -24, f=N["C6"], wet=0.5)
sound(s + 6.0, "sparkle", -24, wet=0.5)

# s3 -----------------------------------------------------------------
s = starts["s3"]
for i in range(counts["h3"]):
    chars_in("h3", i, s + 0.25 + i * 0.25)
    sound(s + 0.25 + i * 0.25, "pluck", -17, f=N[["G5", "A5", "C6", "D6"][i]], pan=-0.2 + 0.13 * i, wet=0.2)
js(f"show('#gw', {s + 1.5:.2f}, {{ y: 40, opacity: 0, rotateX: 12 }}, 'expo.out', 0.5); show('#gr', {s + 1.75:.2f}, {{ y: 40, opacity: 0, rotateX: 12 }}, 'expo.out', 0.5);")
sound(s + 1.5, "latch", -22, pan=-0.4)
sound(s + 1.75, "latch", -22, pan=0.4)
js(f"show('.axis', {s + 2.0:.2f}, {{ opacity: 0 }}, 'expo.out', 0.4);")
sound(s + 2.0, "blips", -27, n=3)
bars = [("bw", [1.390, 1.524, 1.293, 1.495]), ("br", [1.091, 1.075, 1.073, 1.051])]
k = 0
for group, values in bars:
    for i in range(4):
        when = s + 2.25 + k * 0.25
        js(f"at('#{group}{i}f', {{ scaleX: 0 }}, {{ scaleX: 1, duration: 1.0, ease: 'expo.out' }}, {when:.2f});")
        js(f"count('#{group}{i}v', {values[i]}, {when:.2f}, 1.0);")
        sound(when, "pluck", -18, f=N[RUN[k]] * 0.5 if k < 4 else N[RUN[k - 4]], pan=-0.5 + 0.14 * k, wet=0.2)
        k += 1
sound(s + 2.0, "riser", -24, dur=0.5)
js(f"show('#m3', {s + 6.0:.2f}, {{ y: 30, opacity: 0 }}, 'expo.out', 0.4); show('#m30', {s + 6.25:.2f}, {{ x: 24, opacity: 0 }}, 'power2.out', 0.3);")
js(f"sheen('#gw', {s + 6.0:.2f}); sheen('#gr', {s + 6.15:.2f});")
sound(s + 6.0, "boom", -12, wet=0.5)
punch("s3", s + 6.0)
sound(s + 6.0, "chord", -13, wet=0.5)
sound(s + 6.0, "bell", -22, f=N["E6"], wet=0.6)
sound(s + 6.25, "up2", -15, pan=0.2, wet=0.35)
js(f"show('#n3', {s + 7.0:.2f});")
sound(s + 7.0, "sparkle", -24, wet=0.5)

# s4 -----------------------------------------------------------------
s = starts["s4"]
for i, note in enumerate(["G5", "A5", "C6", "D6"]):
    chars_in("h4", i, s + 0.25 + i * 0.25)
    sound(s + 0.25 + i * 0.25, "pluck", -17, f=N[note], pan=-0.3 + 0.2 * i, wet=0.2)
js(f"show('#rail', {s + 1.5:.2f}, {{ opacity: 0, scaleX: .3 }}, 'expo.out', 0.45); show('#m4', {s + 1.5:.2f}, {{ y: 40, opacity: 0 }}, 'expo.out', 0.45); tilt('#m4', {s + 1.5:.2f});")
sound(s + 1.4, "servo", -22, dur=0.35)
sound(s + 1.65, "latch", -20)
steps = [(2.0, "E5"), (2.75, "G5"), (3.5, "A5"), (4.25, "C6")]
rail_w = W - 2 * (PAD + 160)
for i, (when, note) in enumerate(steps):
    js(f"show('#m4{i}', {s + when:.2f}, {{ x: 24, opacity: 0 }}, 'power2.out', 0.25);")
    sound(s + when, "key", -22, pan=0.3)
    sound(s + when, "pluck", -16, f=N[note], pan=-0.3 + 0.2 * i, wet=0.25)
    js(f"tl.set('#rn{i} u', {{ backgroundColor: '{COBALT}' }}, {s + when:.2f});")
    js(f"tl.fromTo('#rn{i}', {{ rotateY: 0, rotateX: 0 }}, {{ rotateY: 360, rotateX: 180, duration: 0.6, ease: 'back.out(1.4)', immediateRender: false }}, {s + when:.2f});")
    js(f"tl.to('#railfill', {{ scaleX: {(i + 1) / 4:.2f}, duration: 0.4, ease: 'power2.out' }}, {s + when:.2f});")
    js(f"tl.to('#pk4', {{ x: {rail_w * i / 3:.0f}, opacity: 1, duration: 0.3, ease: 'power2.inOut' }}, {s + when - 0.3:.2f});")
    sound(s + when - 0.3, "blip", -26, f=N[note] * 2)
js(f"show('#m44', {s + 5.0:.2f}, {{ x: 24, opacity: 0 }}, 'power2.out', 0.25); sheen('#m4', {s + 5.0:.2f});")
sound(s + 4.75, "riser", -24, dur=0.25)
sound(s + 5.0, "boom", -13, wet=0.5)
punch("s4", s + 5.0)
sound(s + 5.0, "chord", -12, wet=0.5)
sound(s + 5.0, "arp", -17, wet=0.5)
js(f"show('#n4', {s + 5.5:.2f});")

# s5 -----------------------------------------------------------------
s = starts["s5"]
for i in range(counts["h5"]):
    chars_in("h5", i, s + 0.25 + i * 0.25)
    sound(s + 0.25 + i * 0.25, "pluck", -18, f=N[["C5", "E5", "G5", "A5", "C6", "E6"][i]], pan=-0.25 + 0.1 * i, wet=0.2)
js(f"show('#m5', {s + 2.0:.2f}, {{ y: 40, opacity: 0 }}, 'expo.out', 0.45); tilt('#m5', {s + 2.0:.2f});")
sound(s + 1.9, "servo", -22, dur=0.35)
sound(s + 2.15, "latch", -20)
js(f"at('#m5scan', {{ y: -60, opacity: 1 }}, {{ y: 300, duration: 1.8, ease: 'power1.inOut' }}, {s + 2.3:.2f}); tl.to('#m5scan', {{ opacity: 0, duration: 0.2 }}, {s + 4.0:.2f});")
sound(s + 2.3, "scan", -22, dur=1.6)
for i, when in enumerate([2.5, 3.0, 3.5, 4.0]):
    js(f"show('#m5{i}', {s + when:.2f}, {{ x: 24, opacity: 0 }}, 'power2.out', 0.25);")
    sound(s + when, "key", -22, pan=0.3)
    sound(s + when, "blip", -26, f=N[["C6", "E6", "G6", "C6"][i]])
answer = "The capital of France is Paris."
js(f"show('#ans', {s + 5.25:.2f}, {{ y: 30, opacity: 0 }}, 'expo.out', 0.4);")
sound(s + 5.25, "latch", -20)
js(f"at('#caret', {{ opacity: 0 }}, {{ opacity: 1, duration: 0.01 }}, {s + 5.25:.2f});")
js(f"typeText('#anstxt', {json.dumps(answer)}, {s + 5.5:.2f}, 1.25);")
for i, ch in enumerate(answer):
    if ch != " ":
        sound(s + 5.5 + (i / len(answer)) * 1.25, "key", -28, pan=0.0)
js(f"sheen('#ans', {s + 6.75:.2f});")
sound(s + 6.75, "boom", -12, wet=0.5)
punch("s5", s + 6.75)
sound(s + 6.75, "chord", -13, wet=0.5)
sound(s + 6.75, "arp", -18, wet=0.5)
sound(s + 6.75, "bell", -23, f=N["G6"], wet=0.6)
js(f"show('#n5', {s + 7.0:.2f});")

# s6 -----------------------------------------------------------------
s = starts["s6"]
sound(s - 0.2, "air", -30, dur=0.8)
for i in range(counts["h6"]):
    chars_in("h6", i, s + 0.25 + i * 0.15)
sound(s + 0.25, "pluck", -20, f=N["G4"], wet=0.4)
for i, note in enumerate(["E4", "D4"]):
    when = s + 1.5 + i * 1.0
    js(f"show('#nt{i}', {when:.2f}, {{ y: 40, opacity: 0 }}, 'expo.out', 0.45);")
    sound(when, "pluck", -21, f=N[note], pan=-0.15 + 0.15 * i, wet=0.4)
    js(f"tl.fromTo('#nt{i} .nc', {{ rotateY: 20, rotateX: -15 }}, {{ rotateY: 380, rotateX: 165, duration: {LENGTH['s6'] - 1.5 - i:.1f}, ease: 'none', immediateRender: false }}, {when:.2f});")

# s7 -----------------------------------------------------------------
s = starts["s7"]
js(f"hop('#e7', {s + 0.25:.2f});")
sound(s + 0.25, "servo", -20, dur=0.4)
sound(s + 0.75, "thump", -12)
sound(s + 0.75, "boom", -10, wet=0.55)
reveal_name("nm7", "s7", s + 0.75, 3)
punch("s7", s + 0.75)
sound(s + 0.75, "chord", -12, wet=0.55)
sound(s + 0.75, "bell", -22, f=N["C6"], wet=0.7)
js(f"show('#tg7', {s + 1.5:.2f}, {{ y: 30, opacity: 0 }}, 'expo.out', 0.5); show('#rp', {s + 2.0:.2f}, {{ y: 30, opacity: 0 }}, 'expo.out', 0.5);")
sound(s + 1.5, "pluck", -18, f=N["G5"], wet=0.3)
sound(s + 2.0, "pluck", -18, f=N["C6"], wet=0.3)
sound(s + 2.5, "arp", -20, wet=0.6)
sound(s + 2.5, "sparkle", -26, wet=0.7)
for j in range(4):
    stack_in("s7", j, s + 1.5 + j * 0.25)
sound(s + 1.75, "latch", -22, pan=0.3)
sound(s + 2.25, "latch", -22, pan=0.3)

# the HUD: a clock that counts the film, a progress line, and the frame ---------------
js(f"at('#hud', {{ opacity: 0 }}, {{ opacity: 1, duration: 0.4 }}, {starts['s2'] + 0.3:.2f}); tl.to('#hud', {{ opacity: 0, duration: 0.3 }}, {starts['s7'] - 0.4:.2f});")
js(f"at('.prog', {{ opacity: 0 }}, {{ opacity: 1, duration: 0.4 }}, {starts['s2'] + 0.3:.2f}); tl.to('.prog', {{ opacity: 0, duration: 0.3 }}, {starts['s7'] - 0.4:.2f});")
js(f"clock({TOTAL});")

# transitions, six kinds ---------------------------------------------------
b = [starts[sid] for sid in IDS[1:]]


def tiles_cut(boundary):
    js(f"tl.set('.tile', {{ background: '{RAISED}' }}, 0);")
    js(f"at('.tile', {{ scale: 0 }}, {{ scale: 1.03, duration: 0.2, ease: 'power2.out', stagger: {{ amount: 0.22, grid: [9, 16], from: 'center' }} }}, {boundary - 0.44:.2f});")
    js(f"tl.to('.tile', {{ scale: 0, duration: 0.22, ease: 'power2.in', stagger: {{ amount: 0.26, grid: [9, 16], from: 'edges' }} }}, {boundary + 0.04:.2f});")
    sound(boundary - 0.48, "glitch", -20)
    sound(boundary - 0.5, "riser", -22, dur=0.45)
    sound(boundary + 0.02, "boom", -16, wet=0.4)
    sound(boundary + 0.06, "sparkle", -26, wet=0.6)


def push(frm, to, boundary, dx=0, dy=0):
    js(f"tl.to('#cam{frm}', {{ x: {-dx}, y: {-dy}, filter: 'blur(8px)', duration: 0.28, ease: 'power3.in' }}, {boundary - 0.28:.2f});")
    js(f"at('#cam{to}', {{ x: {dx}, y: {dy}, filter: 'blur(8px)' }}, {{ x: 0, y: 0, filter: 'blur(0px)', duration: 0.4, ease: 'expo.out' }}, {boundary:.2f});")
    sound(boundary - 0.3, "whoosh", -17, dur=0.5, up=(dy == 0))
    sound(boundary, "pop", -17, f=330)


def zoom(frm, to, boundary):
    js(f"tl.to('#cam{frm}', {{ scale: 1.22, filter: 'blur(5px)', duration: 0.3, ease: 'power3.in' }}, {boundary - 0.3:.2f});")
    js(f"at('#cam{to}', {{ scale: 0.86, filter: 'blur(10px)' }}, {{ scale: 1, filter: 'blur(0px)', duration: 0.45, ease: 'expo.out' }}, {boundary:.2f});")
    sound(boundary - 0.35, "whoosh", -16, dur=0.5)
    sound(boundary, "boom", -17, wet=0.4)


def slats_cut(boundary):
    js(f"at('.slat', {{ yPercent: -101 }}, {{ yPercent: 0, duration: 0.22, ease: 'power3.in', stagger: 0.024 }}, {boundary - 0.5:.2f});")
    js(f"tl.to('.slat', {{ yPercent: 101, duration: 0.26, ease: 'power3.out', stagger: 0.024 }}, {boundary + 0.02:.2f});")
    for i in range(8):
        sound(boundary - 0.5 + i * 0.05, "blip", -26, f=N[RUN[i]] * 2, pan=-0.5 + i * 0.14)
    sound(boundary - 0.35, "whoosh", -18, dur=0.4)
    sound(boundary, "boom", -15, wet=0.4)


def iris(to, boundary):
    js(f"tl.set('#{to}', {{ clipPath: 'circle(0% at 50% 50%)' }}, 0);")
    js(f"tl.to('#{to}', {{ clipPath: 'circle(76% at 50% 50%)', duration: {IRIS_LEN}, ease: 'power3.in' }}, {boundary - IRIS_LEN:.2f});")
    js(f"at('#ring{to.upper()}', {{ scale: 0, opacity: 1 }}, {{ scale: 2.6, opacity: 0, duration: 0.6, ease: 'power2.out' }}, {boundary - IRIS_LEN:.2f});")
    sound(boundary - IRIS_LEN - 0.3, "riser", -20, dur=0.6)
    sound(boundary, "bell", -20, f=N["C6"], wet=0.7)
    sound(boundary, "pop", -15, f=440)


tiles_cut(b[0])
push("s2", "s3", b[1], dx=220)
zoom("s3", "s4", b[2])
slats_cut(b[3])
push("s5", "s6", b[4], dy=140)
iris("s7", b[5])

# the camera follows: (start, target x, target y, zoom, duration, ease) relative to each scene
FOCUS = {
    "s1": [(0.85, 960, 500, 1.25, 0.6), (1.45, 600, 690, 1.45, 0.4), (1.85, 1320, 690, 1.45, 1.35, "power1.inOut"),
           (3.2, 480, 740, 1.4, 0.35), (3.55, 1440, 740, 1.4, 1.1, "power1.inOut"), (4.7, 960, 540, 1.0, 0.55, "power3.inOut")],
    "s2": [(0.05, 700, 190, 1.4, 0.4), (0.45, 1220, 190, 1.4, 0.9, "power1.inOut"), (1.5, 470, 530, 1.35, 0.5),
           (2.7, 1250, 520, 1.3, 0.5), (3.2, 1250, 560, 1.4, 2.3, "power1.inOut"), (5.75, 960, 540, 1.0, 0.6, "power3.inOut")],
    "s3": [(0.05, 700, 190, 1.4, 0.35), (0.4, 1220, 190, 1.4, 0.95, "power1.inOut"), (1.4, 960, 520, 1.0, 0.5),
           (2.0, 560, 520, 1.3, 0.5), (3.4, 1360, 520, 1.3, 0.6, "power2.inOut"), (5.6, 960, 830, 1.2, 0.6),
           (7.6, 960, 540, 1.0, 0.7, "power3.inOut")],
    "s4": [(0.05, 760, 190, 1.4, 0.3), (0.35, 1160, 190, 1.4, 0.7, "power1.inOut"), (1.5, 960, 500, 1.03, 0.6),
           (2.1, 960, 560, 1.03, 2.6, "power1.inOut"), (5.0, 960, 540, 1.0, 0.7, "power3.inOut")],
    "s5": [(0.05, 700, 190, 1.4, 0.4), (0.45, 1220, 190, 1.4, 1.05, "power1.inOut"), (1.8, 960, 540, 1.03, 0.6),
           (5.05, 700, 830, 1.5, 0.4), (5.45, 1230, 830, 1.5, 1.1, "none"), (6.6, 960, 540, 1.0, 0.45, "power3.inOut")],
    "s6": [(0.1, 960, 200, 1.5, 0.6), (1.3, 960, 430, 1.5, 0.5),
           (3.95, 960, 540, 1.0, 0.6, "power3.inOut")],
    "s7": [(0.7, 960, 520, 1.3, 0.6), (1.4, 960, 690, 1.45, 0.5), (1.95, 960, 780, 1.45, 0.4),
           (2.5, 960, 540, 1.0, 0.9, "power3.inOut")],
}
for sid, keys in FOCUS.items():
    prev_end, prev_k = 0.0, 1.0
    for key in keys:
        t0, tx, ty, k, dur = key[:5]
        ease = key[5] if len(key) > 5 else "power2.inOut"
        assert t0 >= prev_end - 1e-6, (sid, t0, prev_end)
        assert t0 + dur <= LENGTH[sid] - 0.4, (sid, t0 + dur)
        tx = min(max(tx, 960 / k), 1920 - 960 / k)
        ty = min(max(ty, 540 / k), 1080 - 540 / k)
        if sid in ("s2", "s3", "s4", "s5") and 50 < ty - 540 / k < 300:   # the headline fits whole or is out, never cut in half
            ty = 50 + 540 / k
        js(f"tl.to('#fc{sid}', {{ x: {(960 - tx) * k:.0f}, y: {(540 - ty) * k:.0f}, scale: {k}, duration: {dur}, ease: '{ease}' }}, {starts[sid] + t0:.2f});")
        if abs(k - prev_k) >= 0.25:
            sound(starts[sid] + t0, "whoosh", -31, dur=0.4, up=(k > prev_k))
        prev_end, prev_k = t0 + dur, k

sound(0.0, "bed", -42, dur=TOTAL)
sound(starts["s2"], "groove", -35, until=starts["s6"], thump_from=starts["s3"])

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
.focus{{position:absolute;inset:0;transform-origin:50% 50%}}
.persp{{position:absolute;inset:0;perspective:1600px}}
.fly,.rig3,.world{{position:absolute;inset:0;transform-style:preserve-3d}} .world{{pointer-events:none}}
.floor{{position:absolute;left:-640px;top:1250px;width:3200px;height:2600px;transform-origin:50% 0;transform:rotateX(-89deg);
  background:linear-gradient(rgba(43,71,245,.30) 3px,transparent 3px) 0 0/600px 600px,linear-gradient(90deg,rgba(43,71,245,.30) 3px,transparent 3px) 0 0/600px 600px,
  linear-gradient(rgba(12,26,64,.16) 2px,transparent 2px) 0 0/120px 120px,linear-gradient(90deg,rgba(12,26,64,.16) 2px,transparent 2px) 0 0/120px 120px;
  -webkit-mask-image:linear-gradient(to bottom,#000 0,#000 20%,transparent 75%),linear-gradient(to right,transparent,#000 22%,#000 78%,transparent);-webkit-mask-composite:source-in;mask-image:linear-gradient(to bottom,#000 0,#000 20%,transparent 75%),linear-gradient(to right,transparent,#000 22%,#000 78%,transparent);mask-composite:intersect}}
.beam{{position:absolute;top:0;width:6px;height:620px;background:linear-gradient({COBALT},rgba(43,71,245,0));opacity:.6;transform:rotate(180deg)}}
.dl{{position:absolute;inset:0;display:block;border-radius:20px}} .in{{position:relative;transform-style:preserve-3d}}
.shw{{position:absolute;inset:0;overflow:hidden;border-radius:20px;pointer-events:none}}
.cb u,.nc u{{position:absolute;inset:0;display:block}} .cb,.nc{{--h:15px}}
.stack3{{position:absolute;left:1490px;top:560px;width:0;height:0;transform-style:preserve-3d;transform:rotateX(55deg) rotateZ(-16deg)}}
.sl{{position:absolute;left:-180px;top:-120px;width:360px;height:240px;border:3px solid var(--c);border-radius:20px;background:rgba(255,255,255,.84);padding:24px 28px;opacity:0;display:flex;flex-direction:column;justify-content:flex-end}}
.sl b{{display:block;font:750 38px/1.1 D;letter-spacing:-.02em;color:{INK}}} .sl span{{display:block;margin-top:8px;font:400 20px M;color:{SOFT}}}
.name3{{position:relative;transform-style:preserve-3d;font:750 230px/1 D;letter-spacing:-.04em}}
.name3 .l{{display:block;white-space:nowrap}} .name3 .ex{{position:absolute;left:0;top:0;right:0;text-align:center}} .name3 .fr{{position:relative;color:{INK}}}
.gridbg{{position:absolute;inset:-120px;background:
  linear-gradient(rgba(12,26,64,.10) 1px,transparent 1px) 0 0/480px 480px,
  linear-gradient(90deg,rgba(12,26,64,.10) 1px,transparent 1px) 0 0/480px 480px,
  linear-gradient(rgba(12,26,64,.045) 1px,transparent 1px) 0 0/96px 96px,
  linear-gradient(90deg,rgba(12,26,64,.045) 1px,transparent 1px) 0 0/96px 96px}}
.mark{{position:absolute;width:30px;height:30px;border:0 solid rgba(12,26,64,.35);z-index:90}}
.mark.tl{{left:40px;top:40px;border-left-width:2px;border-top-width:2px}} .mark.tr{{right:40px;top:40px;border-right-width:2px;border-top-width:2px}}
.mark.bl{{left:40px;bottom:40px;border-left-width:2px;border-bottom-width:2px}} .mark.br{{right:40px;bottom:40px;border-right-width:2px;border-bottom-width:2px}}
.hud{{position:absolute;left:0;right:0;top:34px;height:40px;z-index:91;opacity:0}}
.hud .hl{{position:absolute;left:96px;top:4px;display:flex;align-items:center;gap:6px;font:500 20px M;color:{SOFT}}}
.hud .hl i{{display:block;width:7px;height:20px;border-radius:4px;background:{COBALT}}} .hud .hl span{{margin-left:8px}}
.hud .hr{{position:absolute;right:96px;top:4px;font:500 20px M;color:{SOFT};font-variant-numeric:tabular-nums}}
.prog{{position:absolute;left:96px;right:96px;bottom:58px;height:2px;background:rgba(12,26,64,.12);z-index:91;opacity:0}}
.prog b{{display:block;height:100%;background:{COBALT};transform:scaleX(0);transform-origin:left}}
.stage{{position:absolute;inset:0;transform-style:preserve-3d;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center}}
.ears{{display:flex;gap:18px;height:128px;margin-bottom:30px;transform-style:preserve-3d}} .ear{{display:block;position:relative;width:32px;height:128px;transform-origin:50% 100%;transform-style:preserve-3d}} .ear i{{position:absolute;inset:0;display:block;border-radius:16px}}
.name{{font:750 230px/1 D;letter-spacing:-.04em;color:{INK}}}
.tagline,.tag2{{font:500 56px/1.25 T;margin-top:26px;color:{SOFT}}} .tag2{{font-size:48px}}
.chips{{display:flex;gap:20px;margin-top:64px;width:1840px;justify-content:center}}
.chip{{position:relative;overflow:hidden;background:{WHITE};border:1px solid {HAIR};border-radius:99px;padding:20px 38px;font:400 26px M;color:{SOFT};white-space:nowrap}} .chip b{{font-weight:600;color:{INK}}}
.foot{{position:absolute;left:0;right:0;bottom:76px;text-align:center;font:400 26px M;color:#6B7AA3}}
.line{{font:750 84px/1.1 D;letter-spacing:-.028em;max-width:1500px;perspective:900px}} .w{{display:inline-block;white-space:nowrap}} .ch{{display:inline-block}}
.line.top{{position:absolute;left:0;right:0;top:130px;text-align:center;max-width:none}}
.line.tagline{{font:500 56px/1.25 T;letter-spacing:0;color:{SOFT}}}
.sheen{{position:absolute;top:-20%;bottom:-20%;left:0;width:28%;transform:skewX(-20deg);background:linear-gradient(90deg,rgba(255,255,255,0),rgba(255,255,255,.55),rgba(255,255,255,0));opacity:0;pointer-events:none;z-index:5}}
.term .sheen{{background:linear-gradient(90deg,rgba(125,232,218,0),rgba(125,232,218,.20),rgba(125,232,218,0))}}
.duo{{position:absolute;left:{PAD}px;right:{PAD}px;top:330px;display:flex;gap:56px;align-items:flex-start}}
.rules{{width:640px;position:relative;transform-style:preserve-3d}} .rules .in{{display:flex;flex-direction:column;background:{WHITE};border-radius:20px;padding:12px 28px}}
.rule{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid {HAIR};padding:24px 4px;font:30px M;color:{SOFT}}} .rule:last-child{{border-bottom:0}}
.law{{font:750 38px D;color:{INK}}} .law.no{{color:{ORANGE}}}
.conn{{position:absolute;left:640px;top:227px;width:56px;height:3px;background:{COBALT};transform-origin:left;opacity:.85;transform:scaleX(0)}}
.packet{{position:absolute;left:640px;top:222px;width:12px;height:12px;border-radius:50%;background:{COBALT};opacity:0}}
.term{{position:relative;transform-style:preserve-3d;font:400 27px/1.75 M;color:#D7E0FF;white-space:normal;word-break:break-word}} .term .in{{background:{INK};border-radius:20px;padding:36px 44px}}
.term.side{{flex:1;font-size:26px;line-height:1.7;word-break:break-all}}
.term.wide{{position:absolute;left:{PAD}px;right:{PAD}px;top:380px;font-size:30px;line-height:1.85}}
.term.strip{{position:absolute;left:{PAD}px;right:{PAD}px;bottom:150px;font-size:28px;padding:24px 40px}}
.scan{{position:absolute;left:0;right:0;top:0;height:60px;background:linear-gradient(180deg,rgba(125,232,218,0),rgba(125,232,218,.28),rgba(125,232,218,0));opacity:0;pointer-events:none}}
.ln{{border-radius:8px;padding:0 10px}} .ln b{{font-weight:700}} .ln.ok{{color:{ON_NAVY_OK}}} .ln.deny{{color:{ON_NAVY_DENY}}} .ln.dim{{color:{ON_NAVY_DIM}}} .ln.last{{color:{WHITE};font-weight:600}}
.cap{{position:absolute;left:0;right:0;bottom:92px;text-align:center;font:400 26px T;color:{SOFT}}}
.bars{{position:absolute;left:{PAD}px;right:{PAD}px;top:290px;display:flex;gap:40px}}
.bars,.bar{{transform-style:preserve-3d}} .grp{{position:relative;flex:1;transform-style:preserve-3d}} .grp .in{{background:{WHITE};border-radius:20px;padding:34px 40px}} .grp h3{{font:750 40px D;letter-spacing:-.02em}}
.bar{{display:grid;grid-template-columns:260px 1fr 190px;align-items:center;gap:18px;margin-top:26px;font-size:29px}}
.track{{position:relative;height:36px;background:{PAGE};border-radius:8px;transform-style:preserve-3d}} .track b{{display:block;position:relative;height:100%;transform-origin:left;transform-style:preserve-3d}}
.box s{{position:absolute;display:block}} .box .ft{{inset:0;background:{TEAL};border-radius:3px;transform:translateZ(26px)}}
.box .tp{{left:0;right:0;top:-26px;height:26px;background:#3DB3A5;transform-origin:50% 100%;transform:translateZ(26px) rotateX(90deg)}}
.box .sd{{left:100%;top:0;bottom:0;width:26px;background:#005F55;transform-origin:0 50%;transform:translateZ(26px) rotateY(90deg)}}
.track u{{transform:translateZ(30px);position:absolute;left:{(1.0 - 0.9) / (1.6 - 0.9) * 100:.1f}%;top:0;bottom:0;width:3px;background:{INK}}}
.bar em{{font:500 29px M;font-style:normal;text-align:right;color:{TEAL};font-variant-numeric:tabular-nums}} .bar em s{{text-decoration:none;font-size:20px;margin-right:10px;vertical-align:2px}}
.axis{{display:grid;grid-template-columns:260px 1fr 190px;gap:18px;margin-top:14px;opacity:0}}
.scale{{position:relative;height:30px;border-top:1px solid {HAIR}}} .scale i{{position:absolute;top:6px;font:400 20px M;font-style:normal;color:{SOFT};white-space:nowrap}}
.scale i:nth-child(2){{transform:translateX(-18%)}}
.rail{{position:absolute;left:{PAD + 160}px;right:{PAD + 160}px;top:290px;height:16px;display:flex;justify-content:space-between;align-items:center;transform-origin:center}}
.rail::before{{content:"";position:absolute;left:0;right:0;top:5px;height:4px;border-radius:2px;background:{HAIR}}}
.rail b{{position:absolute;left:0;top:5px;height:4px;width:100%;border-radius:2px;background:{COBALT};transform:scaleX(0);transform-origin:left}}
.rail{{transform-style:preserve-3d}} .rail i.cb{{position:relative;z-index:2;display:block;width:30px;height:30px;transform-style:preserve-3d}} .rail .cb u{{border:2px solid {SOFT};background:{HAIR}}}
.rail .packet{{left:0;top:2px;z-index:3;opacity:0}}
.answer{{position:absolute;left:{PAD}px;right:{PAD}px;top:790px;text-align:center;font:750 58px D;letter-spacing:-.02em;color:{INK};opacity:0;transform-style:preserve-3d}} .answer .in{{background:{WHITE};border-radius:20px;padding:30px 44px}}
.caret{{display:inline-block;width:5px;height:56px;background:{COBALT};vertical-align:-8px;margin-left:6px;opacity:0}}
.nots{{position:absolute;left:0;right:0;top:380px;display:flex;flex-direction:column;align-items:center;gap:34px}}
.not{{display:flex;gap:30px;align-items:center;font:750 62px D;letter-spacing:-.02em;color:{INK}}} .nots,.not{{transform-style:preserve-3d}} .not i.nc{{position:relative;display:block;width:44px;height:44px;transform-style:preserve-3d;--h:22px}} .nc u{{border:3px solid {ORANGE};background:rgba(196,64,15,.10)}}
.repo{{margin-top:48px;background:{INK};color:{WHITE};border-radius:99px;padding:22px 52px;font:400 32px M}}
.ring{{position:absolute;left:50%;top:50%;width:900px;height:900px;margin:-450px 0 0 -450px;border-radius:50%;border:8px solid {COBALT};opacity:0;z-index:60;pointer-events:none}}
.tiles{{position:absolute;inset:0;z-index:70;display:grid;grid-template-columns:repeat(16,120px);grid-template-rows:repeat(9,120px);pointer-events:none}}
.tile{{display:block;width:120px;height:120px;outline:1px solid rgba(43,71,245,.22)}}
.slats{{position:absolute;inset:0;z-index:72;display:grid;grid-template-columns:repeat(12,160px);pointer-events:none}}
.slat{{display:block;width:160px;height:{H}px;background:{COBALT}}}
</style></head><body>
<div id="root" data-composition-id="main" data-start="0" data-duration="{TOTAL}" data-width="{W}" data-height="{H}">
{clips}
{rings}
{tiles}
{slats}
{marks}
{hud}
</div>
<script>
const tl = gsap.timeline({{ paused: true }});
const at = (sel, from, to, when) => tl.fromTo(sel, from, {{ ...to, immediateRender: from.opacity === 0 || from.scaleX === 0 || from.scaleY === 0 || from.x !== undefined || from.scale === 0 || from.yPercent !== undefined }}, when);
const show = (sel, when, from = {{ y: 40, opacity: 0 }}, ease = 'expo.out', dur = 0.5) =>
  at(sel, from, {{ x: 0, y: 0, scale: 1, rotateX: 0, opacity: 1, duration: dur, ease }}, when);
const chars = (sel, when) =>
  at(sel + ' .ch', {{ opacity: 0, y: 44, rotateX: -50, filter: 'blur(7px)' }}, {{ opacity: 1, y: 0, rotateX: 0, filter: 'blur(0px)', duration: 0.5, ease: 'expo.out', stagger: 0.014 }}, when);
const hop = (id, when) => {{
  at(id + ' .ear', {{ scaleY: 0 }}, {{ scaleY: 1, duration: 0.5, ease: 'back.out(1.8)', stagger: 0.1 }}, when);
  tl.to(id, {{ y: -22, duration: 0.16, yoyo: true, repeat: 1, ease: 'power2.out' }}, when + 0.5);
}};
// A slab that turns into place in perspective, then keeps a slow tilt.
const tilt = (sel, when) => {{
  tl.fromTo(sel, {{ rotateY: -16, z: -140, transformPerspective: 1400 }}, {{ rotateY: 0, z: 0, transformPerspective: 1400, duration: 0.7, ease: 'expo.out', immediateRender: false }}, when);
  tl.to(sel, {{ rotateY: 1.6, rotateX: -1.1, transformPerspective: 1400, duration: 2.6, ease: 'sine.inOut', yoyo: true, repeat: 1 }}, when + 0.7);
}};
// A sheen that crosses a surface once.
const sheen = (sel, when) => {{
  tl.fromTo(sel + ' .sheen', {{ xPercent: -150, opacity: 0 }}, {{ xPercent: 450, opacity: 1, duration: 0.7, ease: 'power2.inOut', immediateRender: false }}, when);
  tl.to(sel + ' .sheen', {{ opacity: 0, duration: 0.1 }}, when + 0.62);
}};
const count = (sel, target, when, dur) => {{
  const box = {{ v: 0.9 }};
  tl.to(box, {{ v: target, duration: dur, ease: 'expo.out', onUpdate: () => {{ document.querySelector(sel).textContent = box.v.toFixed(3) + 'x'; }} }}, when);
}};
const typeText = (sel, text, when, dur) => {{
  const box = {{ n: 0 }};
  tl.to(box, {{ n: text.length, duration: dur, ease: 'none', onUpdate: () => {{ document.querySelector(sel).textContent = text.slice(0, Math.round(box.n)); }} }}, when);
}};
// The clock of the film and its progress line, one tween for the whole length.
const clock = (total) => {{
  const box = {{ t: 0 }};
  const pad = (n, d) => String(Math.floor(n)).padStart(d, '0');
  tl.to(box, {{ t: total, duration: total, ease: 'none', onUpdate: () => {{
    const s = box.t;
    document.getElementById('clock').textContent = 'T+' + pad(s / 60, 2) + ':' + pad(s % 60, 2) + '.' + pad((s % 1) * 100, 2);
    document.getElementById('prog').style.transform = 'scaleX(' + (s / total) + ')';
  }} }}, 0);
}};
{timeline}
window.__timelines = window.__timelines || {{}};
window.__timelines['main'] = tl;
</script></body></html>
"""

out = ROOT / "video11"
out.mkdir(exist_ok=True)
for name in ["hyperframes.json", "package.json", "meta.json"]:
    shutil.copy(ROOT / "video" / name, out / name)
(out / "assets").mkdir(exist_ok=True)
if not (out / "assets/fonts").exists():
    shutil.copytree(ROOT / "video/assets/fonts", out / "assets/fonts")
(out / "index.html").write_text(html)
(ROOT / "v10").mkdir(exist_ok=True)
(ROOT / "v11/events.json").write_text(json.dumps(
    {"total": TOTAL, "starts": starts, "events": sorted(events, key=lambda e: e["t"])}, indent=1))
print("scenes", {k: round(v, 1) for k, v in starts.items()}, "total", TOTAL, "events", len(events))
