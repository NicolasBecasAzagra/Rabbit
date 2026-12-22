"""The Rabbit film, version 5: no voice. The picture carries the story and the sound is
design: hits, risers, ticks and clicks made with ffmpeg, no music and no sample.

Writes video5/index.html (1920x1080) and v5/events.json, the list of sound events
with the time of each, so the picture and the sound come from one source and cannot
drift. Every terminal line is a real line of the repository or of a boot of it (a line
cut for the screen ends with an ellipsis) and every number is in a dataset.

The rhythm map (seconds): a dark cold open, a chapter card before each section,
calm after each payoff, and a transition that says what changes:

  0.0  open       ears rise, the title lands                 shutter  -> 6.0
  6.0  rules      a tool declares, the kernel refuses        whip     -> 15.5
 15.5  speed      bars race, "bit for bit" is the payoff     iris     -> 28.0
 28.0  task       six real steps, the last one is a burst    flash    -> 39.5
 39.5  boot       UEFI, NVMe, the model answers              dissolve -> 50.0
 50.0  not yet    three things, said plainly, no hit         iris     -> 56.5
 56.5  close      the name lands
"""
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).parent
BG, WHITE, NAVY, SOFT, BLUE, TEAL, ORANGE, INK = (
    "#EEF3FB", "#FFFFFF", "#0C1A40", "#4A5A82", "#2B47F5", "#007A6E", "#C4400F", "#050B1F")
W, H = 1920, 1080
PAD = 120

IDS = ["s1", "s2", "s3", "s4", "s5", "s6", "s7"]
KINETIC = 3.2   # the kinetic card that opens the speed scene and the boot scene
LENGTH = {"s1": 6.0, "s2": 9.5, "s3": 12.5 + KINETIC, "s4": 11.5, "s5": 10.5 + KINETIC, "s6": 6.5, "s7": 7.0}
starts, t = {}, 0.0
for sid in IDS:
    starts[sid] = t
    t += LENGTH[sid]
TOTAL = round(t, 2)
BG_OF = {"s1": INK, "s2": NAVY, "s3": BG, "s4": BG, "s5": NAVY, "s6": BG, "s7": BLUE}

events = []


def sound(at, kind, gain=0.0, **extra):
    events.append({"t": round(at, 3), "kind": kind, "gain": gain, **extra})


def ears(eid, color):
    return (f'<div class="ears" id="{eid}"><i style="background:{color}"></i>'
            f'<i style="background:{color}"></i></div>')


def words(prefix, lines):
    out, n = [], 0
    for line in lines:
        spans = []
        for word in line.split():
            spans.append(f'<span class="w" id="{prefix}{n}">{word}</span>')
            n += 1
        out.append(f'<div>{" ".join(spans)}</div>')
    return "".join(out), n


def term(tid, lines, cls=""):
    rows = "".join(f'<div class="ln {c}" id="{tid}{i}">{l}</div>' for i, (l, c) in enumerate(lines))
    return f'<div class="term {cls}" id="{tid}">{rows}</div>'


def bar(bid, label, value, unit="x"):
    width = min(100, (value - 0.9) / (1.6 - 0.9) * 100)
    return (f'<div class="bar" id="{bid}"><span class="bl">{label}</span>'
            f'<div class="track"><b id="{bid}f" style="width:{width:.1f}%"></b><u></u></div>'
            f'<em id="{bid}v">{value:.3f}{unit}</em></div>')


h1, n1 = words("h1w", ["A computer", "you own, for", "AI agents."])
h2w, n2 = words("h2w", ["An agent runs tools", "because a model", "told it to."])
sections = {}

sections["s1"] = f"""<div class="grid"></div><div class="glow" id="g1"></div>
<div class="center">{ears("e1", BLUE)}<h1 class="hero light">{h1}</h1>
<p class="sub light" id="sub1">Fast. And its kernel keeps them to their rules.</p></div>"""

rules = "".join(
    f'<div class="rule" id="r{i}"><span class="tool">{t}</span><span class="law">{law}</span></div>'
    for i, (t, law) in enumerate([("read_file", "one folder"), ("http_get", "one server"),
                                  ("anything else", "refused")]))
sections["s2"] = f"""<div class="card" id="c2"><h2 class="chapter">{h2w}</h2></div>
<div class="split2" id="body2"><div class="left"><p class="kicker" id="k2">The kernel enforces the manifest</p>
<h2 class="head2" id="h2">What a tool declares is all it can do.</h2><div class="rules">{rules}</div></div>
{term("t2", [
    ("POLICY deny bind reason=BindNotListed proto=tcp port=8081", "deny"),
    ("LISTEN other-port refused errno=Some(13)", "deny"),
    ("RAW case=bind_tcp_fixed syscall=bind ret=-13 verdict=denied reached=na", "deny"),
    ("RAW case=bind_tcp_ephemeral syscall=bind ret=0 verdict=allowed reached=na", "ok"),
], "right")}</div><div class="stamp" id="stamp">REFUSED</div>"""

def kcard(cid, color, lines, number_id, label):
    rows = "".join(f'<div class="kl" id="{cid}l{i}">{l}</div>' for i, l in enumerate(lines))
    return (f'<div class="kcard" id="{cid}" style="background:{color}">'
            f'<div class="kwords" id="{cid}w">{rows}</div>'
            f'<div class="knum" id="{cid}n"><span id="{number_id}">0</span><small>{label}</small></div></div>')


sections["s3"] = kcard("k3", BLUE, ["Same files.", "One thread."], "k3v", "at best, writing, against llama.cpp") + f"""<header class="top" id="t3"><h2>Faster than llama.cpp, on one thread</h2>
<p>The same files, one host, Q8_0. Rabbit over llama.cpp on Linux: 1.0x is a tie.</p></header>
<div class="bars"><div class="grp" id="gw"><h3>Writing</h3>
{bar("bw0", "SmolLM2 135M", 1.390)}{bar("bw1", "SmolLM2 360M", 1.524)}{bar("bw2", "Qwen3 0.6B", 1.293)}{bar("bw3", "SmolLM2 1.7B", 1.495)}</div>
<div class="grp" id="gr"><h3>Reading a prompt of 512 tokens</h3>
{bar("br0", "SmolLM2 135M", 1.091)}{bar("br1", "SmolLM2 360M", 1.075)}{bar("br2", "Qwen3 0.6B", 1.073)}{bar("br3", "SmolLM2 1.7B", 1.051)}</div></div>
{term("m3", [("GOLDEN prompts=8 steps=16 equal=8 near_tie=0 fail=0 max_top_logit_diff=0", "ok")], "strip")}
<p class="note" id="n3">The same logits as llama.cpp, bit for bit. One thread, small models, one host: the gain is the runtime's, not the kernel's.</p>
<div class="ring" id="ring3"></div>"""

sections["s4"] = f"""<header class="top" id="t4"><h2>A task, start to finish</h2>
<p>Fetch over HTTPS, keep it, read it back, list the folder. The same program on Rabbit and on Linux.</p></header>
<div class="rail" id="rail"><i id="rn0"></i><i id="rn1"></i><i id="rn2"></i><i id="rn3"></i><b id="railfill"></b></div>
{term("m4", [
    ("TASK kernel=rabbit url=https://10.0.2.2:56582/agent root=/agent", "dim"),
    ("TASK step=1 tool=http_get result=status=200 reason=OK bytes=14 … content=hello over tls retries=0", "ok"),
    ("TASK step=2 tool=write_file result=bytes=34", "ok"),
    ("TASK step=3 tool=read_file result=bytes=34 read=34 content=fetched over https: hello over tls", "ok"),
    ("TASK step=4 tool=list_dir result=entries=2 answer.txt, hello.txt", "ok"),
    ("TASK done ok=true", "last"),
], "wide low")}
<p class="note" id="n4">TLS 1.3 with the certificate, its dates and its name checked. A wrong name and an expired certificate are refused.</p>
<div class="ring" id="ring4"></div>"""

sections["s5"] = kcard("k5", TEAL, ["A 1.8 GB model.", "From a disk."], "k5v", "to load it, in QEMU") + f"""<header class="top light" id="t5"><h2>It starts and reads like a computer</h2>
<p>UEFI, an initramfs, an NVMe disk with the model on it.</p></header>
{term("m5", [
    ("rabbit-uefi: initramfs 1434776 bytes at 0x3d937000", "dim"),
    ("rabbit-uefi: entering PVH entry at 0x100000", "dim"),
    ("[nvme] disk: 3557376 blocks of 512 bytes, 1737 MiB", "ok"),
    ("INFER root source=disk path=/disk", "ok"),
    ("INFER model=/disk/model.gguf weights=Q8B32 tensors=218", "ok"),
    ("INFER load_ms 2131.202", "ok"),
], "wide")}
<div class="answer" id="ans"><span class="q">INFER full_text</span> <span id="anstxt"></span><span class="caret" id="caret"></span></div>
<p class="note light" id="n5">SmolLM2-1.7B, 1.82 GB. In QEMU with KVM and an emulated controller. No physical machine has booted it yet.</p>"""

sections["s6"] = f"""<header class="top" id="t6"><h2>What it has not done</h2><p>Said plainly, with the plan in the repository.</p></header>
<div class="nots"><div class="not" id="nt0"><i></i><div><h3>Boot on a physical machine</h3><p>UEFI and NVMe work in QEMU. The network card and the first boot wait for a machine.</p></div></div>
<div class="not" id="nt1"><i></i><div><h3>Use an accelerator</h3><p>The decision is written: no driver until a machine with a device exists. docs/ACCELERATOR.md</p></div></div>
<div class="not" id="nt2"><i></i><div><h3>Fork a process, link a program</h3><p>Programs start with clone and execve under a policy. Fork with copy on write and dynamic linking are not built. docs/PROCESSES.md</p></div></div></div>"""

sections["s7"] = f"""<div class="glow white" id="g7"></div><div class="center mid">{ears("e7", WHITE)}<h1 class="name" id="nm">Rabbit</h1>
<p class="tag" id="tg">Run AI agents on your own machine.<br>The kernel keeps them to their rules.</p>
<p class="repo" id="rp">github.com/NicolasBecasAzagra/Rabbit</p></div>"""

fonts = "".join(
    f"@font-face{{font-family:'{fam}';font-weight:100 900;src:url(assets/fonts/{f}.woff2) format('woff2')}}"
    for fam, f in [("D", "bricolage-grotesque-latin"), ("T", "inter-latin"), ("M", "jetbrains-mono-latin")])

clips = "".join(
    f'<section id="{sid}" class="clip scene" data-start="{starts[sid]:.2f}" '
    f'data-duration="{LENGTH[sid]:.2f}" data-track-index="1" style="background:{BG_OF[sid]}">'
    f'<div class="cam" id="cam{sid}">{sections[sid]}</div></section>'
    for sid in IDS)

# One overlay for each transition, each a different gesture.
overlays = f"""
<div class="shut a" id="xa0" style="background:{BLUE}"></div><div class="shut b" id="xa1" style="background:{BLUE}"></div>
<div class="whip" id="xb" style="background:{BLUE}"><i></i><i></i><i></i></div>
<div class="iris" id="xc" style="background:{NAVY}"></div>
<div class="flash" id="xd"></div>
<div class="dissolve" id="xe" style="background:{BG}"></div>
<div class="iris" id="xf" style="background:{BLUE}"></div>"""

# ---------------------------------------------------------------- timelines

T = []   # javascript lines of the timeline


def js(line):
    T.append(line)


def scene(sid):
    return starts[sid]


# Slow camera push on every scene: it never stands still.
for sid in IDS:
    s0 = scene(sid)
    js(f"at('#cam{sid}', {{ scale: 1 }}, {{ scale: 1.045, duration: {LENGTH[sid]:.2f}, ease: 'none' }}, {s0:.2f});")

# --- s1: the open
s = scene("s1")
sound(s + 0.0, "drone", -26, dur=LENGTH["s1"] + 0.5)
js(f"hop('#e1', {s + 0.7:.2f});")
sound(s + 0.6, "riser", -22, dur=0.7)
sound(s + 1.3, "boom", -6)
js(f"at('#g1', {{ opacity: 0, scale: .6 }}, {{ opacity: 1, scale: 1, duration: 1.6, ease: 'expo.out' }}, {s + 1.3:.2f});")
for i in range(n1):
    when = s + 1.7 + i * 0.22
    js(f"show('#h1w{i}', {when:.2f}, {{ y: 110, opacity: 0, rotation: 6 }}, 'back.out(1.5)', 0.55);")
    sound(when, "tick", -24, f=900 + 140 * i)
js(f"show('#sub1', {s + 3.6:.2f}, {{ y: 40, opacity: 0 }}, 'expo.out', 0.8);")
sound(s + 3.6, "chime", -26)

# --- s2: the rules
s = scene("s2")
sound(s - 0.45, "whoosh", -14, dur=0.55)
js(f"show('#c2', {s + 0.0:.2f}, {{ opacity: 0 }}, 'none', 0.01);")
for i in range(n2):
    when = s + 0.3 + i * 0.16
    js(f"show('#h2w{i}', {when:.2f}, {{ y: 70, opacity: 0 }}, 'expo.out', 0.5);")
    sound(when, "click", -22)
js(f"tl.to('#c2', {{ opacity: 0, y: -60, duration: 0.45, ease: 'power2.in' }}, {s + 2.3:.2f});")
js(f"show('#body2', {s + 2.6:.2f}, {{ opacity: 0 }}, 'none', 0.01);")
js(f"show('#k2', {s + 2.7:.2f}); show('#h2', {s + 2.9:.2f}, {{ y: 80, opacity: 0 }}, 'expo.out', 0.8);")
sound(s + 2.7, "whoosh", -22, dur=0.4)
for i in range(3):
    js(f"show('#r{i}', {s + 3.4 + i * 0.35:.2f}, {{ x: -300, opacity: 0 }}, 'expo.out', 0.6);")
    sound(s + 3.4 + i * 0.35, "thud", -20)
js(f"show('#t2', {s + 4.4:.2f}, {{ x: 300, opacity: 0 }});")
sound(s + 4.4, "whoosh", -24, dur=0.4)
lines = [5.2, 6.2, 7.2, 8.2]
for i, when in enumerate(lines):
    js(f"show('#t2{i}', {s + when:.2f}, {{ x: 40, opacity: 0 }}, 'power2.out', 0.3);")
    if i < 3:
        js(f"tl.fromTo('#t2', {{ boxShadow: '0 0 0 0 rgba(255,120,60,0)' }}, {{ boxShadow: '0 0 0 14px rgba(255,120,60,.55)', duration: 0.12, yoyo: true, repeat: 1, immediateRender: false }}, {s + when:.2f});")
        sound(s + when, "deny", -12)
    else:
        sound(s + when, "ding", -14)
js(f"tl.to('#r2', {{ scale: 1.08, duration: 0.14, yoyo: true, repeat: 1 }}, {s + 8.7:.2f});")
js(f"at('#stamp', {{ opacity: 0, scale: 2.4, rotation: -14 }}, {{ opacity: 1, scale: 1, rotation: -8, duration: 0.22, ease: 'power4.in' }}, {s + 8.6:.2f});")
js(f"tl.to('#stamp', {{ opacity: 0, duration: 0.25 }}, {s + 9.1:.2f});")
sound(s + 8.8, "boom", -10)

# --- s3: the speed. A kinetic card first: two short lines slam in on the beat, and the
# number they stand for counts up and lands (3 to 7 words, a count of about 1.4 s, a hold).
s0 = scene("s3")
card = [("k3", s0, [0.05, 0.45], 1.2, 1.0, 1.524, 2, "x", "k3v")]
s = s0 + KINETIC
sound(s0 - 0.4, "whoosh", -12, dur=0.5)
js(f"show('#t3', {s + 0.4:.2f}); show('#gw', {s + 1.1:.2f}, {{ y: 60, opacity: 0 }});")
sound(s + 0.4, "click", -22)
sound(s + 1.7, "riser", -22, dur=1.6)
for i in range(4):
    when = s + 2.0 + i * 0.3
    js(f"show('#bw{i}', {when - 0.3:.2f}, {{ x: -120, opacity: 0 }});")
    js(f"at('#bw{i}f', {{ scaleX: 0 }}, {{ scaleX: 1, duration: 1.0, ease: 'expo.out' }}, {when:.2f});")
    js(f"count('#bw{i}v', {[1.390, 1.524, 1.293, 1.495][i]}, {when:.2f}, 1.0);")
    sound(when + 0.35, "tick", -16, f=330 + 70 * i)
js(f"show('#gr', {s + 5.5:.2f}, {{ y: 60, opacity: 0 }});")
sound(s + 5.5, "whoosh", -24, dur=0.4)
sound(s + 6.0, "riser", -22, dur=1.6)
for i in range(4):
    when = s + 6.3 + i * 0.3
    js(f"show('#br{i}', {when - 0.3:.2f}, {{ x: -120, opacity: 0 }});")
    js(f"at('#br{i}f', {{ scaleX: 0 }}, {{ scaleX: 1, duration: 1.0, ease: 'expo.out' }}, {when:.2f});")
    js(f"count('#br{i}v', {[1.091, 1.075, 1.073, 1.051][i]}, {when:.2f}, 1.0);")
    sound(when + 0.35, "tick", -16, f=330 + 70 * i)
js(f"show('#m3', {s + 9.6:.2f}, {{ y: 60, opacity: 0 }}); show('#m30', {s + 10.0:.2f}, {{ x: 40, opacity: 0 }});")
js(f"at('#ring3', {{ opacity: .9, scale: 0 }}, {{ opacity: 0, scale: 3.2, duration: 0.9, ease: 'power2.out' }}, {s + 10.0:.2f});")
sound(s + 9.9, "boom", -9)
sound(s + 10.05, "ding", -12)
js(f"show('#n3', {s + 10.8:.2f});")

# --- s4: the task
s = scene("s4")
sound(s - 0.4, "whoosh", -12, dur=0.5)
js(f"show('#t4', {s + 0.4:.2f}); show('#m4', {s + 1.0:.2f}, {{ y: 70, opacity: 0 }}, 'expo.out', 0.7); show('#rail', {s + 0.9:.2f}, {{ opacity: 0, scaleX: .2 }}, 'expo.out', 0.7);")
sound(s + 0.9, "click", -22)
rows = [1.6, 3.0, 4.4, 5.8, 7.2, 8.6]
for i, when in enumerate(rows):
    js(f"show('#m4{i}', {s + when:.2f}, {{ x: 40, opacity: 0 }}, 'power2.out', 0.35);")
    sound(s + when, "tick", -22, f=1200 + 60 * i)
for i, when in enumerate(rows[1:5]):
    js(f"tl.to('#rn{i}', {{ background: '{TEAL}', scale: 1.5, duration: 0.2, yoyo: true, repeat: 1 }}, {s + when:.2f});")
    js(f"tl.set('#rn{i}', {{ background: '{TEAL}' }}, {s + when + 0.4:.2f});")
    js(f"tl.to('#railfill', {{ scaleX: {(i + 1) / 4:.2f}, duration: 0.5, ease: 'power2.out' }}, {s + when:.2f});")
    sound(s + when + 0.05, "thud", -22)
js(f"at('#ring4', {{ opacity: .9, scale: 0 }}, {{ opacity: 0, scale: 3.4, duration: 1.0, ease: 'power2.out' }}, {s + 8.6:.2f});")
js(f"tl.to('#m45', {{ scale: 1.04, duration: 0.2, yoyo: true, repeat: 1 }}, {s + 8.6:.2f});")
sound(s + 8.6, "boom", -9)
sound(s + 8.7, "ding", -10)
sound(s + 8.95, "chime", -20)
js(f"show('#n4', {s + 9.8:.2f});")

# --- s5: the boot, opened by a kinetic card too
s0 = scene("s5")
card.append(("k5", s0, [0.05, 0.5], 1.2, 0.0, 2.131, 1, "s", "k5v"))
s = s0 + KINETIC
sound(s0 - 0.2, "flashsound", -12)
js(f"show('#t5', {s + 0.4:.2f}); show('#m5', {s + 0.8:.2f}, {{ y: 70, opacity: 0 }}, 'expo.out', 0.7);")
sound(s + 0.4, "click", -22)
rows5 = [1.2, 2.0, 2.9, 3.7, 4.5, 5.4]
for i, when in enumerate(rows5):
    js(f"show('#m5{i}', {s + when:.2f}, {{ x: 40, opacity: 0 }}, 'power2.out', 0.3);")
    sound(s + when, "tick", -22, f=1000 + 50 * i)
sound(s + 5.4, "riser", -20, dur=1.0)
answer = "The capital of France is Paris."
js(f"show('#ans', {s + 6.8:.2f}, {{ y: 50, opacity: 0 }}, 'expo.out', 0.5);")
js(f"typeText('#anstxt', {json.dumps(answer)}, {s + 7.1:.2f}, 1.3);")
for i in range(len(answer)):
    if answer[i] != " ":
        sound(s + 7.1 + (i / len(answer)) * 1.3, "click", -26)
js(f"at('#caret', {{ opacity: 0 }}, {{ opacity: 1, duration: 0.01 }}, {s + 7.0:.2f});")
sound(s + 8.5, "ding", -12)
sound(s + 8.5, "chime", -22)
js(f"show('#n5', {s + 9.0:.2f});")

# --- s6: calm
s = scene("s6")
sound(s - 0.25, "air", -22, dur=0.6)
js(f"show('#t6', {s + 0.3:.2f});")
for i in range(3):
    when = s + 1.0 + i * 1.1
    js(f"show('#nt{i}', {when:.2f}, {{ y: 90, opacity: 0 }}, 'back.out(1.2)', 0.7);")
    sound(when, "thud", -24)

# --- s7: the name
s = scene("s7")
sound(s - 0.5, "riser", -18, dur=0.9)
js(f"hop('#e7', {s + 0.2:.2f});")
js(f"at('#g7', {{ opacity: 0, scale: .5 }}, {{ opacity: 1, scale: 1.2, duration: 1.8, ease: 'expo.out' }}, {s + 0.9:.2f});")
js(f"show('#nm', {s + 0.9:.2f}, {{ y: 140, opacity: 0, scale: .86 }}, 'expo.out', 1.0);")
sound(s + 0.9, "boom", -5)
js(f"show('#tg', {s + 2.0:.2f}); show('#rp', {s + 2.9:.2f}, {{ y: 40, opacity: 0 }});")
sound(s + 2.0, "chime", -22)
sound(s + 2.9, "click", -20)

# --- the kinetic cards
for cid, c0, beats, count_at, v_from, v_to, digits, unit, number_id in card:
    for i, when in enumerate(beats):
        js(f"slam('#{cid}l{i}', {c0 + when:.2f});")
        sound(c0 + when, "thud", -9)
        sound(c0 + when + 0.02, "click", -16)
    js(f"tl.to('#{cid}w', {{ opacity: 0, scale: .92, duration: 0.22, ease: 'power2.in' }}, {c0 + count_at - 0.1:.2f});")
    js(f"at('#{cid}n', {{ opacity: 0, y: 60 }}, {{ opacity: 1, y: 0, duration: 0.3, ease: 'expo.out' }}, {c0 + count_at:.2f});")
    js(f"countFmt('#{number_id}', {v_from}, {v_to}, {c0 + count_at:.2f}, 1.4, {digits}, '{unit}');")
    sound(c0 + count_at, "riser", -18, dur=1.4)
    sound(c0 + count_at + 1.4, "boom", -6)
    sound(c0 + count_at + 1.42, "ding", -12)
    js(f"tl.to('#{cid}', {{ yPercent: -100, duration: 0.35, ease: 'power3.in' }}, {c0 + KINETIC - 0.35:.2f});")
    sound(c0 + KINETIC - 0.35, "whip", -16)

# --- the transitions
b = [starts[sid] for sid in IDS[1:]]
js(f"shutter({b[0]:.2f});")      # ears -> rules: the lid closes on the opening
js(f"whip({b[1]:.2f});")         # rules -> speed: pulled across
js(f"iris('#xc', {b[2]:.2f});")  # speed -> task: into the result
js(f"flash({b[3]:.2f});")        # task -> boot: a power on
js(f"dissolve({b[4]:.2f});")     # boot -> not yet: calm
js(f"iris('#xf', {b[5]:.2f});")  # not yet -> the name

timeline = "\n".join(T)

html = f"""<!doctype html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width={W}, height={H}">
<script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>
<style>
{fonts}
*{{margin:0;padding:0;box-sizing:border-box}}
html,body{{width:{W}px;height:{H}px;overflow:hidden;background:{INK}}}
#root{{position:relative;width:{W}px;height:{H}px;overflow:hidden;font-family:T;color:{NAVY}}}
.scene{{position:absolute;inset:0;overflow:hidden}}
.cam{{position:absolute;inset:0;transform-origin:50% 50%}}
h1,h2,h3{{font-family:D;font-weight:800;letter-spacing:-.02em}}
.center{{position:absolute;inset:0;display:flex;flex-direction:column;justify-content:center;align-items:flex-start;padding:0 {PAD}px}}
.center.mid{{align-items:center;text-align:center;color:{WHITE}}}
.ears{{display:flex;gap:26px;height:170px;margin-bottom:40px}} .ears i{{display:block;width:44px;height:170px;border-radius:22px;transform-origin:50% 100%;box-shadow:0 24px 60px rgba(43,71,245,.45)}}
.hero{{font-size:150px;line-height:1.02}} .hero.light,.sub.light{{color:{WHITE}}} .w{{display:inline-block}}
.sub{{font-size:48px;margin-top:44px;color:{SOFT};max-width:1300px;line-height:1.3}} .sub.light{{color:#B9C6F5}}
.grid{{position:absolute;inset:-100px;background-image:linear-gradient({"rgba(120,150,255,.07)"} 1px,transparent 1px),linear-gradient(90deg,{"rgba(120,150,255,.07)"} 1px,transparent 1px);background-size:90px 90px;transform:perspective(900px) rotateX(58deg) translateY(300px) scale(2.2);transform-origin:50% 100%}}
.glow{{position:absolute;right:-260px;top:-260px;width:1100px;height:1100px;border-radius:50%;background:radial-gradient(circle,rgba(43,71,245,.55),rgba(43,71,245,0) 62%)}}
.glow.white{{left:50%;top:50%;right:auto;margin:-550px 0 0 -550px;background:radial-gradient(circle,rgba(255,255,255,.28),rgba(255,255,255,0) 62%)}}
.card{{position:absolute;inset:0;display:flex;align-items:center;padding:0 {PAD}px;color:{WHITE};z-index:5;background:{NAVY}}}
.chapter{{font-size:124px;line-height:1.08}}
.split2{{position:absolute;inset:0;display:flex;align-items:center;gap:70px;padding:0 {PAD}px;color:{WHITE}}}
.left{{width:700px}} .right{{flex:1}}
.kicker{{font:600 34px T;color:#9AAAFF;margin-bottom:24px}}
.head2{{font-size:88px;line-height:1.04;margin-bottom:46px}}
.rules{{display:flex;flex-direction:column;gap:18px}}
.rule{{display:flex;justify-content:space-between;align-items:center;background:#172757;border-radius:22px;padding:26px 34px;font:32px M;box-shadow:0 18px 40px rgba(0,0,0,.35)}}
.law{{font-family:D;font-weight:800;font-size:38px}} #r2{{background:{ORANGE}}}
.stamp{{position:absolute;right:210px;top:150px;font:800 110px D;letter-spacing:.06em;color:#FF8A5C;border:12px solid #FF8A5C;border-radius:22px;padding:6px 40px;opacity:0;z-index:6}}
.term{{background:{NAVY};border-radius:28px;padding:44px 52px;font:30px/1.75 M;color:#C7D3F5;white-space:nowrap;overflow:hidden;box-shadow:0 30px 80px rgba(8,16,48,.35)}}
.split2 .term{{background:#07102e;border:2px solid #22346b;white-space:normal;word-break:break-all;font-size:27px;line-height:1.7}}
.term.wide{{position:absolute;left:{PAD}px;right:{PAD}px;top:320px;font-size:31px;line-height:1.85;white-space:normal;word-break:break-word}}
.term.wide.low{{top:380px}}
.term.strip{{position:absolute;left:{PAD}px;right:{PAD}px;bottom:150px;font-size:30px;padding:26px 40px}}
.ln.ok{{color:#7DE8DA}} .ln.deny{{color:#FFB38F}} .ln.dim{{color:#8C9CCB}} .ln.last{{color:#4FE3D0;font-size:1.18em}}
#s5 .term,#s2 .term{{background:#07102e}}
.top{{position:absolute;left:{PAD}px;right:{PAD}px;top:80px}} .top h2{{font-size:76px}} .top p{{font-size:32px;margin-top:14px;color:{SOFT}}}
.top.light{{color:{WHITE}}} .top.light p{{color:#C7D3F5}}
.note{{position:absolute;left:{PAD}px;right:{PAD}px;bottom:46px;font-size:27px;color:{SOFT};line-height:1.4}} .note.light{{color:#C7D3F5}}
.bars{{position:absolute;left:{PAD}px;right:{PAD}px;top:250px;display:flex;gap:40px}}
.grp{{flex:1;background:{WHITE};border-radius:30px;padding:40px 44px;box-shadow:0 30px 70px rgba(12,26,64,.12)}} .grp h3{{font-size:44px;margin-bottom:16px}}
.bar{{display:grid;grid-template-columns:270px 1fr 150px;align-items:center;gap:20px;margin-top:34px;font-size:31px}}
.track{{position:relative;height:46px;background:{BG};border-radius:99px;overflow:hidden}} .track b{{display:block;height:100%;background:{TEAL};border-radius:99px;transform-origin:left}}
.track u{{position:absolute;left:{(1.0 - 0.9) / (1.6 - 0.9) * 100:.1f}%;top:0;bottom:0;width:4px;background:{NAVY}}}
.bar em{{font:700 31px M;font-style:normal;text-align:right}}
.ring{{position:absolute;left:50%;top:60%;width:420px;height:420px;margin:-210px 0 0 -210px;border-radius:50%;border:10px solid {TEAL};opacity:0;pointer-events:none;z-index:4}}
.rail{{position:absolute;left:{PAD}px;right:{PAD}px;top:290px;height:16px;display:flex;justify-content:space-between;align-items:center;transform-origin:left}}
.rail::before{{content:"";position:absolute;left:0;right:0;top:5px;height:6px;border-radius:3px;background:#CBD5EE}}
.rail b{{position:absolute;left:0;top:5px;height:6px;width:100%;border-radius:3px;background:{TEAL};transform:scaleX(0);transform-origin:left}}
.rail i{{position:relative;z-index:2;display:block;width:30px;height:30px;border-radius:50%;background:#CBD5EE;border:6px solid {BG}}}
.answer{{position:absolute;left:{PAD}px;right:{PAD}px;top:800px;font:700 54px D;color:{WHITE};opacity:0}} .answer .q{{font:30px M;color:#7DE8DA;display:block;margin-bottom:12px}}
.caret{{display:inline-block;width:6px;height:56px;background:#4FE3D0;vertical-align:-8px;margin-left:6px;opacity:0}}
.nots{{position:absolute;left:{PAD}px;right:{PAD}px;top:270px;display:flex;flex-direction:column;gap:26px}}
.not{{display:flex;gap:36px;align-items:center;background:{WHITE};border-radius:28px;padding:36px 46px;border:4px dashed {ORANGE}}}
.not i{{display:block;flex:none;width:54px;height:54px;border:6px solid {ORANGE};border-radius:8px}}
.not h3{{font-size:46px}} .not p{{font-size:28px;margin-top:8px;color:{SOFT}}}
.name{{font-size:300px;line-height:1}} .tag{{font-size:46px;line-height:1.5;margin-top:30px}}
.repo{{margin-top:54px;background:{NAVY};border-radius:99px;padding:28px 56px;font:38px M}}
.kcard{{position:absolute;inset:0;z-index:20;display:flex;flex-direction:column;justify-content:center;padding:0 {PAD}px;color:{WHITE};overflow:hidden}}
.kwords{{position:absolute;left:{PAD}px;right:{PAD}px;top:50%;transform:translateY(-50%)}}
.kl{{font:800 250px/1.0 D;letter-spacing:-.03em;white-space:nowrap;opacity:0}}
.knum{{position:absolute;left:{PAD}px;right:{PAD}px;top:50%;transform:translateY(-50%);opacity:0}}
.knum span{{font:800 430px/0.95 D;letter-spacing:-.04em;display:block}} .knum small{{font:600 56px T;display:block;margin-top:10px;color:rgba(255,255,255,.85)}}
.shut{{position:absolute;left:0;width:{W}px;height:{H // 2}px;z-index:50;transform:translateY(0)}}
.shut.a{{top:0;transform:translateY(-{H // 2}px)}} .shut.b{{top:{H // 2}px;transform:translateY({H // 2}px)}}
.whip{{position:absolute;left:0;top:0;width:{W + 400}px;height:{H}px;z-index:50;transform:translateX(-{W + 900}px) skewX(-14deg);display:flex;flex-direction:column;justify-content:space-around}}
.whip i{{display:block;height:14px;margin-left:-300px;width:700px;background:rgba(255,255,255,.35)}}
.iris{{position:absolute;inset:0;z-index:50;clip-path:circle(0% at 50% 50%)}}
.flash{{position:absolute;inset:0;z-index:50;background:#FFFFFF;opacity:0}}
.dissolve{{position:absolute;inset:0;z-index:50;opacity:0}}
</style></head><body>
<div id="root" data-composition-id="main" data-start="0" data-duration="{TOTAL}" data-width="{W}" data-height="{H}">
{clips}
{overlays}
</div>
<script>
const tl = gsap.timeline({{ paused: true }});
const W = {W}, H = {H};
const at = (sel, from, to, when) => tl.fromTo(sel, from, {{ ...to, immediateRender: from.opacity === 0 || from.scaleX === 0 || from.scaleY === 0 }}, when);
const show = (sel, when, from = {{ y: 60, opacity: 0 }}, ease = 'expo.out', dur = 0.6) =>
  at(sel, from, {{ x: 0, y: 0, scale: 1, rotation: 0, opacity: 1, duration: dur, ease }}, when);
const hop = (id, when) => {{
  at(id + ' i', {{ scaleY: 0 }}, {{ scaleY: 1, duration: 0.55, ease: 'back.out(2.2)', stagger: 0.12 }}, when);
  tl.to(id, {{ y: -36, duration: 0.18, yoyo: true, repeat: 1, ease: 'power2.out' }}, when + 0.8);
  tl.to(id + ' i:first-child', {{ rotation: -9, duration: 0.14, yoyo: true, repeat: 3 }}, when + 1.3);
}};
const count = (sel, target, when, dur) => {{
  const box = {{ v: 0.9 }};
  tl.to(box, {{ v: target, duration: dur, ease: 'expo.out', onUpdate: () => {{ document.querySelector(sel).textContent = box.v.toFixed(3) + 'x'; }} }}, when);
}};
const countFmt = (sel, from, to, when, dur, digits, unit) => {{
  const box = {{ v: from }};
  tl.to(box, {{ v: to, duration: dur, ease: 'power3.out', onUpdate: () => {{ document.querySelector(sel).textContent = box.v.toFixed(digits) + unit; }} }}, when);
}};
const slam = (sel, when) => at(sel, {{ opacity: 0, scale: 1.7, y: 40, filter: 'blur(18px)' }}, {{ opacity: 1, scale: 1, y: 0, filter: 'blur(0px)', duration: 0.38, ease: 'power4.out' }}, when);
const typeText = (sel, text, when, dur) => {{
  const box = {{ n: 0 }};
  tl.to(box, {{ n: text.length, duration: dur, ease: 'none', onUpdate: () => {{ document.querySelector(sel).textContent = text.slice(0, Math.round(box.n)); }} }}, when);
}};
// A lid of two halves closes on the open and opens on the next scene.
const shutter = (b) => {{
  tl.set('#xa0', {{ y: -H / 2 }}, 0); tl.set('#xa1', {{ y: H / 2 }}, 0);
  tl.to('#xa0', {{ y: 0, duration: 0.3, ease: 'power3.in' }}, b - 0.3);
  tl.to('#xa1', {{ y: 0, duration: 0.3, ease: 'power3.in' }}, b - 0.3);
  tl.to('#xa0', {{ y: -H / 2, duration: 0.45, ease: 'power3.out' }}, b);
  tl.to('#xa1', {{ y: H / 2, duration: 0.45, ease: 'power3.out' }}, b);
}};
// Pulled across at speed, with the streaks of the blur.
const whip = (b) => {{
  tl.set('#xb', {{ x: -(W + 900) }}, 0);
  tl.to('#xb', {{ x: 0, duration: 0.22, ease: 'power3.in' }}, b - 0.22);
  tl.to('#xb', {{ x: W + 900, duration: 0.3, ease: 'power3.out' }}, b);
}};
const iris = (id, b) => {{
  tl.set(id, {{ clipPath: 'circle(0% at 50% 50%)' }}, 0);
  tl.to(id, {{ clipPath: 'circle(78% at 50% 50%)', duration: 0.34, ease: 'power3.in' }}, b - 0.34);
  tl.to(id, {{ opacity: 0, duration: 0.5, ease: 'power2.out' }}, b);
  tl.set(id, {{ clipPath: 'circle(0% at 50% 50%)', opacity: 1 }}, b + 0.55);
}};
const flash = (b) => {{
  tl.to('#xd', {{ opacity: 1, duration: 0.12, ease: 'power2.in' }}, b - 0.12);
  tl.to('#xd', {{ opacity: 0, duration: 0.6, ease: 'power2.out' }}, b);
}};
const dissolve = (b) => {{
  tl.to('#xe', {{ opacity: 1, duration: 0.45, ease: 'power1.in' }}, b - 0.45);
  tl.to('#xe', {{ opacity: 0, duration: 0.55, ease: 'power1.out' }}, b);
}};
{timeline}
window.__timelines = window.__timelines || {{}};
window.__timelines['main'] = tl;
</script></body></html>
"""

# Sound for the transitions, which the picture does not name.
for i, sid in enumerate(IDS[1:]):
    pass
sound(starts["s2"] - 0.05, "shut", -10)
sound(starts["s3"] - 0.1, "whip", -12)
sound(starts["s4"] - 0.1, "iris", -14)
sound(starts["s6"] - 0.1, "iris", -18)
sound(starts["s7"] - 0.1, "iris", -14)

out = ROOT / "video5"
out.mkdir(exist_ok=True)
for name in ["hyperframes.json", "package.json", "meta.json"]:
    shutil.copy(ROOT / "video" / name, out / name)
(out / "assets").mkdir(exist_ok=True)
if not (out / "assets/fonts").exists():
    shutil.copytree(ROOT / "video/assets/fonts", out / "assets/fonts")
(out / "index.html").write_text(html)
(ROOT / "v5").mkdir(exist_ok=True)
(ROOT / "v5/events.json").write_text(json.dumps(
    {"total": TOTAL, "starts": starts, "events": sorted(events, key=lambda e: e["t"])}, indent=1))
print("scenes", {k: round(v, 1) for k, v in starts.items()}, "total", TOTAL, "events", len(events))
