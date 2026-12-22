"""The Rabbit film, version 6: no voice, directed after the method of `cinetic`
(github.com/Leonxlnx/cinetic, MIT), read from its source and not installed.

What the method asked, and where it shows here:
  * short: about 40 seconds, not 70; a sentence shortened until an image can finish it;
  * one centred line of one to five words, regular weight (500), never a heavy poster face,
    no kicker above it, no capitals for effect, no stacks of giant words;
  * a phrase reads 1.2 to 1.8 s, a word arrives in under 0.25 s;
  * type, then interaction, then transformation, alternating; a memorable motion on each side
    of the middle (the bars and the typed answer);
  * hard cuts with a gesture, never a cross-fade, never an empty frame, no flash, no shake:
    the transitions are an iris, a push and a zoom-through;
  * one accent (blue) on a tenth of the frame or less; no green, no purple;
  * the sound is few, short, dry and quiet, each hit on the frame of its event, none on the
    ending, and a bed that is felt and not heard.

Writes video6/index.html (1920x1080) and v6/events.json (every sound with its time, from the
same source as the picture). Every terminal line is a real line of the repository or of a boot
of it (a line cut for the screen ends with an ellipsis) and every number is in a dataset.
"""
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).parent
DARK, DARK2, LIGHT, WHITE, INK, SOFT, ACCENT, WARM = (
    "#0A1330", "#101C44", "#F4F5F7", "#FFFFFF", "#0C1A40", "#5B6788", "#2F5BFF", "#FF9A6A")
OKLINE, DENYLINE, DIMLINE = "#D7E0FF", "#FF9A6A", "#8C9CCB"
W, H = 1920, 1080
PAD = 150

IDS = ["s1", "s2", "s3", "s4", "s5", "s6", "s7"]
LENGTH = {"s1": 5.0, "s2": 7.0, "s3": 6.5, "s4": 6.5, "s5": 6.5, "s6": 5.0, "s7": 4.2}
starts, t = {}, 0.0
for sid in IDS:
    starts[sid] = t
    t += LENGTH[sid]
TOTAL = round(t, 2)
BG_OF = {"s1": DARK, "s2": DARK, "s3": LIGHT, "s4": LIGHT, "s5": DARK, "s6": LIGHT, "s7": DARK}

events = []


def sound(at, kind, gain=0.0, **extra):
    events.append({"t": round(at, 3), "kind": kind, "gain": gain, **extra})


def ears(eid, color):
    return (f'<div class="ears" id="{eid}"><i style="background:{color}"></i>'
            f'<i style="background:{color}"></i></div>')


def line(lid, text, cls=""):
    spans = "".join(f'<span class="w" id="{lid}{i}">{w}</span> ' for i, w in enumerate(text.split()))
    return f'<div class="line {cls}" id="{lid}">{spans}</div>', len(text.split())


def term(tid, rows, cls=""):
    body = "".join(f'<div class="ln {c}" id="{tid}{i}">{l}</div>' for i, (l, c) in enumerate(rows))
    return f'<div class="term {cls}" id="{tid}">{body}</div>'


def bar(bid, label, value):
    width = min(100, (value - 0.9) / (1.6 - 0.9) * 100)
    return (f'<div class="bar" id="{bid}"><span class="bl">{label}</span>'
            f'<div class="track"><b id="{bid}f" style="width:{width:.1f}%"></b><u></u></div>'
            f'<em id="{bid}v">{value:.3f}x</em></div>')


sections, counts = {}, {}

# ---- s1: the name of the idea, in two phrases
a1, counts["a1"] = line("a1", "A computer you own, for AI agents.")
b1, counts["b1"] = line("b1", "Its kernel keeps them to their rules.")
sections["s1"] = f"""<div class="stage">{ears("e1", ACCENT)}{a1}{b1}</div>"""

# ---- s2: the rules, and a real refusal
h2, counts["h2"] = line("h2", "A tool may do only what it declared.", "top")
rules = "".join(
    f'<div class="rule" id="r{i}"><span class="tool">{t}</span><span class="law{c}">{law}</span></div>'
    for i, (t, law, c) in enumerate([("read_file", "one folder", ""), ("http_get", "one server", ""),
                                     ("anything else", "refused", " no")]))
sections["s2"] = f"""{h2}<div class="duo"><div class="rules">{rules}</div>
{term("t2", [
    ("POLICY deny bind reason=BindNotListed proto=tcp port=8081", "deny"),
    ("LISTEN other-port refused errno=Some(13)", "deny"),
    ("RAW case=bind_tcp_fixed syscall=bind ret=-13 verdict=denied reached=na", "deny"),
    ("RAW case=bind_tcp_ephemeral syscall=bind ret=0 verdict=allowed reached=na", "ok"),
], "side")}</div>"""

# ---- s3: the speed, as data
h3, counts["h3"] = line("h3", "Same files. One thread.", "top")
sections["s3"] = f"""{h3}<div class="bars"><div class="grp" id="gw"><h3>Writing</h3>
{bar("bw0", "SmolLM2 135M", 1.390)}{bar("bw1", "SmolLM2 360M", 1.524)}{bar("bw2", "Qwen3 0.6B", 1.293)}{bar("bw3", "SmolLM2 1.7B", 1.495)}</div>
<div class="grp" id="gr"><h3>Reading 512 tokens</h3>
{bar("br0", "SmolLM2 135M", 1.091)}{bar("br1", "SmolLM2 360M", 1.075)}{bar("br2", "Qwen3 0.6B", 1.073)}{bar("br3", "SmolLM2 1.7B", 1.051)}</div></div>
{term("m3", [("GOLDEN prompts=8 steps=16 equal=8 near_tie=0 fail=0 max_top_logit_diff=0", "ok")], "strip")}
<p class="cap" id="n3">Against llama.cpp on Linux, 1.0x is a tie. The same logits, bit for bit.</p>"""

# ---- s4: a task, four verbs
h4, counts["h4"] = line("h4", "Fetch. Keep. Read. List.", "top")
sections["s4"] = f"""{h4}<div class="rail" id="rail"><i id="rn0"></i><i id="rn1"></i><i id="rn2"></i><i id="rn3"></i><b id="railfill"></b></div>
{term("m4", [
    ("TASK step=1 tool=http_get result=status=200 reason=OK bytes=14 … content=hello over tls retries=0", "ok"),
    ("TASK step=2 tool=write_file result=bytes=34", "ok"),
    ("TASK step=3 tool=read_file result=bytes=34 read=34 content=fetched over https: hello over tls", "ok"),
    ("TASK step=4 tool=list_dir result=entries=2 answer.txt, hello.txt", "ok"),
    ("TASK done ok=true", "last"),
], "wide")}
<p class="cap" id="n4">Over HTTPS, with the certificate checked. On Rabbit and on Linux.</p>"""

# ---- s5: the boot, and an answer
h5, counts["h5"] = line("h5", "From a disk, in two seconds.", "top")
sections["s5"] = f"""{h5}{term("m5", [
    ("rabbit-uefi: entering PVH entry at 0x100000", "dim"),
    ("[nvme] disk: 3557376 blocks of 512 bytes, 1737 MiB", "ok"),
    ("INFER model=/disk/model.gguf weights=Q8B32 tensors=218", "ok"),
    ("INFER load_ms 2131.202", "ok"),
], "wide")}
<div class="answer" id="ans"><span id="anstxt"></span><span class="caret" id="caret"></span></div>
<p class="cap" id="n5">SmolLM2-1.7B, 1.82 GB, in QEMU with an emulated disk. No physical machine has booted it yet.</p>"""

# ---- s6: what is not done, said once each
h6, counts["h6"] = line("h6", "Not yet.", "top")
nots = "".join(f'<div class="not" id="nt{i}"><i></i><span>{t}</span></div>'
               for i, t in enumerate(["a physical machine", "an accelerator", "fork, and dynamic linking"]))
sections["s6"] = f"""{h6}<div class="nots">{nots}</div>"""

# ---- s7: the name
sections["s7"] = f"""<div class="stage">{ears("e7", ACCENT)}<div class="name" id="nm">Rabbit</div>
<div class="tag" id="tg">Run AI agents on your own machine.</div>
<div class="repo" id="rp">github.com/NicolasBecasAzagra/Rabbit</div></div>"""

fonts = "".join(
    f"@font-face{{font-family:'{fam}';font-weight:100 900;src:url(assets/fonts/{f}.woff2) format('woff2')}}"
    for fam, f in [("D", "bricolage-grotesque-latin"), ("T", "inter-latin"), ("M", "jetbrains-mono-latin")])

clips = "".join(
    f'<section id="{sid}" class="clip scene" data-start="{starts[sid]:.2f}" '
    f'data-duration="{LENGTH[sid]:.2f}" data-track-index="1" style="background:{BG_OF[sid]}">'
    f'<div class="cam" id="cam{sid}">{sections[sid]}</div></section>'
    for sid in IDS)

# Irises are drawn in the colour of the scene that follows, so no frame is ever empty.
overlays = f"""
<div class="iris" id="xi2" style="background:{LIGHT}"></div>
<div class="iris" id="xi4" style="background:{DARK}"></div>
<div class="iris" id="xi5" style="background:{LIGHT}"></div>
<div class="iris" id="xi6" style="background:{DARK}"></div>"""

# ---------------------------------------------------------------- timeline

T = []


def js(text):
    T.append(text)


def words_in(lid, n, when, stagger=0.1, ease="expo.out"):
    for i in range(n):
        js(f"at('#{lid}{i}', {{ opacity: 0, y: 26 }}, {{ opacity: 1, y: 0, duration: 0.32, ease: '{ease}' }}, {when + i * stagger:.2f});")


def words_out(lid, n, when):
    js(f"tl.to('#{lid}', {{ opacity: 0, y: -24, duration: 0.25, ease: 'power2.in' }}, {when:.2f});")


for sid in IDS:   # a camera that never stands still, and never lurches
    js(f"at('#cam{sid}', {{ scale: 1 }}, {{ scale: 1.03, duration: {LENGTH[sid]:.2f}, ease: 'none' }}, {starts[sid]:.2f});")

# s1 -----------------------------------------------------------------
s = starts["s1"]
js(f"hop('#e1', {s + 0.15:.2f});")
sound(s + 0.5, "tap", -14)
words_in("a1", counts["a1"], s + 0.7)
sound(s + 0.7, "tick", -22, f=1800)
words_out("a1", counts["a1"], s + 2.75)
words_in("b1", counts["b1"], s + 3.05)
sound(s + 3.05, "tick", -22, f=2100)

# s2 -----------------------------------------------------------------
s = starts["s2"]
words_in("h2", counts["h2"], s + 0.45)
sound(s + 0.45, "tick", -22, f=1800)
for i in range(3):
    js(f"show('#r{i}', {s + 1.5 + i * 0.22:.2f}, {{ x: -80, opacity: 0 }}, 'expo.out', 0.45);")
    sound(s + 1.5 + i * 0.22, "click", -26)
js(f"show('#t2', {s + 2.6:.2f}, {{ x: 80, opacity: 0 }}, 'expo.out', 0.5);")
sound(s + 2.6, "tick", -24, f=1500)
for i, when in enumerate([3.2, 4.1, 5.0, 5.9]):
    js(f"show('#t2{i}', {s + when:.2f}, {{ x: 24, opacity: 0 }}, 'power2.out', 0.25);")
    if i < 3:
        js(f"at('#t2{i}', {{ backgroundColor: 'rgba(255,154,106,0)' }}, {{ backgroundColor: 'rgba(255,154,106,.22)', duration: 0.18, yoyo: true, repeat: 1 }}, {s + when:.2f});")
        sound(s + when, "thock", -16)
    else:
        sound(s + when, "pair", -20)
js(f"tl.to('#r2', {{ x: 10, duration: 0.07, yoyo: true, repeat: 3 }}, {s + 5.05:.2f});") if False else None

# s3 -----------------------------------------------------------------
s = starts["s3"]
words_in("h3", counts["h3"], s + 0.4)
sound(s + 0.4, "tick", -22, f=1800)
js(f"show('#gw', {s + 1.2:.2f}, {{ y: 40, opacity: 0 }}, 'expo.out', 0.5); show('#gr', {s + 1.3:.2f}, {{ y: 40, opacity: 0 }}, 'expo.out', 0.5);")
sound(s + 1.2, "click", -26)
for group, values, base in (("bw", [1.390, 1.524, 1.293, 1.495], 1.7), ("br", [1.091, 1.075, 1.073, 1.051], 1.8)):
    for i in range(4):
        when = s + base + i * 0.12
        js(f"at('#{group}{i}f', {{ scaleX: 0 }}, {{ scaleX: 1, duration: 1.1, ease: 'expo.out' }}, {when:.2f});")
        js(f"count('#{group}{i}v', {values[i]}, {when:.2f}, 1.1);")
sound(s + 2.0, "tick", -22, f=1200)
sound(s + 2.8, "tap", -14)
js(f"show('#m3', {s + 4.0:.2f}, {{ y: 30, opacity: 0 }}, 'expo.out', 0.4); show('#m30', {s + 4.3:.2f}, {{ x: 24, opacity: 0 }}, 'power2.out', 0.3);")
sound(s + 4.3, "pair", -20)
js(f"show('#n3', {s + 4.9:.2f});")

# s4 -----------------------------------------------------------------
s = starts["s4"]
words_in("h4", counts["h4"], s + 0.4, stagger=0.0)
sound(s + 0.4, "tick", -22, f=1800)
js(f"show('#rail', {s + 0.9:.2f}, {{ opacity: 0, scaleX: .3 }}, 'expo.out', 0.5); show('#m4', {s + 1.0:.2f}, {{ y: 40, opacity: 0 }}, 'expo.out', 0.5);")
rows4 = [1.4, 2.3, 3.2, 4.1]
for i, when in enumerate(rows4):
    js(f"show('#m4{i}', {s + when:.2f}, {{ x: 24, opacity: 0 }}, 'power2.out', 0.25);")
    sound(s + when, "click", -24)
    js(f"tl.set('#rn{i}', {{ background: '{ACCENT}' }}, {s + when:.2f});")
    js(f"tl.to('#rn{i}', {{ scale: 1.5, duration: 0.15, yoyo: true, repeat: 1 }}, {s + when:.2f});")
    js(f"tl.to('#railfill', {{ scaleX: {(i + 1) / 4:.2f}, duration: 0.4, ease: 'power2.out' }}, {s + when:.2f});")
js(f"show('#m44', {s + 4.9:.2f}, {{ x: 24, opacity: 0 }}, 'power2.out', 0.25);")
sound(s + 4.9, "tap", -13)
sound(s + 4.95, "pair", -20)
js(f"show('#n4', {s + 5.4:.2f});")

# s5 -----------------------------------------------------------------
s = starts["s5"]
words_in("h5", counts["h5"], s + 0.4, stagger=0.1)
sound(s + 0.4, "tick", -22, f=1800)
js(f"show('#m5', {s + 0.9:.2f}, {{ y: 40, opacity: 0 }}, 'expo.out', 0.5);")
for i, when in enumerate([1.3, 1.8, 2.3, 2.8]):
    js(f"show('#m5{i}', {s + when:.2f}, {{ x: 24, opacity: 0 }}, 'power2.out', 0.25);")
    sound(s + when, "click", -24)
answer = "The capital of France is Paris."
js(f"show('#ans', {s + 3.5:.2f}, {{ y: 30, opacity: 0 }}, 'expo.out', 0.4);")
js(f"at('#caret', {{ opacity: 0 }}, {{ opacity: 1, duration: 0.01 }}, {s + 3.5:.2f});")
js(f"typeText('#anstxt', {json.dumps(answer)}, {s + 3.8:.2f}, 1.3);")
for i, ch in enumerate(answer):
    if ch != " ":
        sound(s + 3.8 + (i / len(answer)) * 1.3, "click", -28)
sound(s + 5.2, "tap", -13)
js(f"show('#n5', {s + 5.4:.2f});")

# s6 -----------------------------------------------------------------
s = starts["s6"]
words_in("h6", counts["h6"], s + 0.4, stagger=0.0)
sound(s + 0.4, "tick", -24, f=1500)
for i in range(3):
    when = s + 1.2 + i * 0.9
    js(f"show('#nt{i}', {when:.2f}, {{ y: 40, opacity: 0 }}, 'expo.out', 0.5);")
    sound(when, "click", -26)

# s7 -----------------------------------------------------------------
s = starts["s7"]
js(f"hop('#e7', {s + 0.2:.2f});")
sound(s + 0.55, "tap", -12)
js(f"show('#nm', {s + 0.4:.2f}, {{ y: 60, opacity: 0 }}, 'expo.out', 0.7);")
js(f"show('#tg', {s + 1.1:.2f}, {{ y: 30, opacity: 0 }}, 'expo.out', 0.6); show('#rp', {s + 1.7:.2f}, {{ y: 30, opacity: 0 }}, 'expo.out', 0.6);")
sound(s + 1.1, "tick", -24, f=1800)

# transitions: each a gesture with a hard cut inside it -----------------
b = [starts[sid] for sid in IDS[1:]]


def push(frm, to, boundary, dx):
    js(f"tl.to('#cam{frm}', {{ x: {-dx}, filter: 'blur(8px)', duration: 0.28, ease: 'power3.in' }}, {boundary - 0.28:.2f});")
    js(f"at('#cam{to}', {{ x: {dx}, filter: 'blur(8px)' }}, {{ x: 0, filter: 'blur(0px)', duration: 0.4, ease: 'expo.out' }}, {boundary:.2f});")
    sound(boundary, "tap", -22)


def zoom(frm, to, boundary):
    js(f"tl.to('#cam{frm}', {{ scale: 1.22, filter: 'blur(5px)', duration: 0.3, ease: 'power3.in' }}, {boundary - 0.3:.2f});")
    js(f"at('#cam{to}', {{ scale: 0.86, filter: 'blur(10px)' }}, {{ scale: 1, filter: 'blur(0px)', duration: 0.45, ease: 'expo.out' }}, {boundary:.2f});")
    sound(boundary, "tap", -20)


def iris(oid, boundary):
    js(f"tl.set('#{oid}', {{ clipPath: 'circle(0% at 50% 50%)', opacity: 0 }}, 0);")
    js(f"tl.set('#{oid}', {{ opacity: 1 }}, {boundary - 0.34:.2f});")
    js(f"tl.to('#{oid}', {{ clipPath: 'circle(76% at 50% 50%)', duration: 0.34, ease: 'power3.in' }}, {boundary - 0.34:.2f});")
    js(f"tl.set('#{oid}', {{ opacity: 0 }}, {boundary:.2f});")
    sound(boundary, "tap", -20)


push("s1", "s2", b[0], 220)
iris("xi2", b[1])
zoom("s3", "s4", b[2])
iris("xi4", b[3])
iris("xi5", b[4])
iris("xi6", b[5])

# the bed, felt more than heard; it leaves before the end, and the last second is silence
sound(0.0, "bed", -30, dur=TOTAL - 0.8)

timeline = "\n".join(T)

html = f"""<!doctype html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width={W}, height={H}">
<script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>
<style>
{fonts}
*{{margin:0;padding:0;box-sizing:border-box}}
html,body{{width:{W}px;height:{H}px;overflow:hidden;background:{DARK}}}
#root{{position:relative;width:{W}px;height:{H}px;overflow:hidden;font-family:T;color:{INK}}}
.scene{{position:absolute;inset:0;overflow:hidden}}
.cam{{position:absolute;inset:0;transform-origin:50% 50%}}
.stage{{position:absolute;inset:0;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center;color:{WHITE}}}
.ears{{display:flex;gap:16px;height:112px;margin-bottom:44px}} .ears i{{display:block;width:28px;height:112px;border-radius:14px;transform-origin:50% 100%}}
.line{{font:500 76px/1.15 D;letter-spacing:-.01em;max-width:1500px}} .w{{display:inline-block}}
.stage .line{{position:absolute;left:0;right:0;top:50%;margin-top:-10px}}
.stage .ears{{position:absolute;left:50%;top:50%;margin:-210px 0 0 -30px}} #e7{{margin-top:-330px !important}}
.line.top{{position:absolute;left:0;right:0;top:120px;text-align:center;max-width:none}}
#s2 .line,#s5 .line{{color:{WHITE}}}
.duo{{position:absolute;left:{PAD}px;right:{PAD}px;top:310px;display:flex;gap:70px;align-items:flex-start}}
.rules{{width:640px;display:flex;flex-direction:column;gap:14px}}
.rule{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #26366A;padding:22px 6px;font:30px M;color:#C7D3F5}}
.law{{font:500 38px D;color:{WHITE}}} .law.no{{color:{WARM}}}
.term{{background:{DARK2};border-radius:22px;padding:36px 44px;font:400 27px/1.75 M;color:{OKLINE};white-space:normal;word-break:break-word;box-shadow:0 24px 60px rgba(5,11,31,.28)}}
.term.side{{flex:1;border:1px solid #26366A;font-size:26px;line-height:1.7;word-break:break-all}}
.term.wide{{position:absolute;left:{PAD}px;right:{PAD}px;top:360px;font-size:30px;line-height:1.85}}
.term.strip{{position:absolute;left:{PAD}px;right:{PAD}px;bottom:150px;font-size:28px;padding:24px 40px}}
.ln{{border-radius:8px;padding:0 10px}} .ln.ok{{color:{OKLINE}}} .ln.deny{{color:{DENYLINE}}} .ln.dim{{color:{DIMLINE}}} .ln.last{{color:{WHITE};font-weight:600}}
.cap{{position:absolute;left:0;right:0;bottom:58px;text-align:center;font:400 28px T;color:{SOFT}}}
#s5 .cap{{color:#9AA8D4}}
.bars{{position:absolute;left:{PAD}px;right:{PAD}px;top:290px;display:flex;gap:40px}}
.grp{{flex:1;background:{WHITE};border-radius:26px;padding:34px 40px;box-shadow:0 24px 60px rgba(12,26,64,.08)}} .grp h3{{font:500 40px D}}
.bar{{display:grid;grid-template-columns:260px 1fr 140px;align-items:center;gap:18px;margin-top:30px;font-size:29px}}
.track{{position:relative;height:36px;background:{LIGHT};border-radius:99px;overflow:hidden}} .track b{{display:block;height:100%;background:{ACCENT};border-radius:99px;transform-origin:left}}
.track u{{position:absolute;left:{(1.0 - 0.9) / (1.6 - 0.9) * 100:.1f}%;top:0;bottom:0;width:3px;background:{INK}}}
.bar em{{font:500 29px M;font-style:normal;text-align:right}}
.rail{{position:absolute;left:{PAD + 160}px;right:{PAD + 160}px;top:270px;height:16px;display:flex;justify-content:space-between;align-items:center;transform-origin:center}}
.rail::before{{content:"";position:absolute;left:0;right:0;top:5px;height:4px;border-radius:2px;background:#D3D8E6}}
.rail b{{position:absolute;left:0;top:5px;height:4px;width:100%;border-radius:2px;background:{ACCENT};transform:scaleX(0);transform-origin:left}}
.rail i{{position:relative;z-index:2;display:block;width:22px;height:22px;border-radius:50%;background:#D3D8E6;border:5px solid {LIGHT}}}
.answer{{position:absolute;left:0;right:0;top:790px;text-align:center;font:500 62px D;color:{WHITE};opacity:0}}
.caret{{display:inline-block;width:5px;height:60px;background:{ACCENT};vertical-align:-8px;margin-left:6px;opacity:0}}
.nots{{position:absolute;left:0;right:0;top:360px;display:flex;flex-direction:column;align-items:center;gap:34px}}
.not{{display:flex;gap:30px;align-items:center;font:500 64px D;color:{INK}}} .not i{{display:block;width:40px;height:40px;border:5px solid {WARM};border-radius:8px}}
.name{{font:500 190px/1 D;letter-spacing:-.03em;margin-top:56px}}
.tag{{font:400 42px T;margin-top:30px;color:#C7D3F5}} .repo{{margin-top:50px;font:400 32px M;color:#9AA8D4}}
.iris{{position:absolute;inset:0;z-index:50;clip-path:circle(0% at 50% 50%);opacity:0}}
</style></head><body>
<div id="root" data-composition-id="main" data-start="0" data-duration="{TOTAL}" data-width="{W}" data-height="{H}">
{clips}
{overlays}
</div>
<script>
const tl = gsap.timeline({{ paused: true }});
const at = (sel, from, to, when) => tl.fromTo(sel, from, {{ ...to, immediateRender: from.opacity === 0 || from.scaleX === 0 || from.scaleY === 0 || from.x !== undefined }}, when);
const show = (sel, when, from = {{ y: 40, opacity: 0 }}, ease = 'expo.out', dur = 0.5) =>
  at(sel, from, {{ x: 0, y: 0, scale: 1, opacity: 1, duration: dur, ease }}, when);
const hop = (id, when) => {{
  at(id + ' i', {{ scaleY: 0 }}, {{ scaleY: 1, duration: 0.5, ease: 'back.out(1.8)', stagger: 0.1 }}, when);
  tl.to(id, {{ y: -22, duration: 0.16, yoyo: true, repeat: 1, ease: 'power2.out' }}, when + 0.6);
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

out = ROOT / "video6"
out.mkdir(exist_ok=True)
for name in ["hyperframes.json", "package.json", "meta.json"]:
    shutil.copy(ROOT / "video" / name, out / name)
(out / "assets").mkdir(exist_ok=True)
if not (out / "assets/fonts").exists():
    shutil.copytree(ROOT / "video/assets/fonts", out / "assets/fonts")
(out / "index.html").write_text(html)
(ROOT / "v6").mkdir(exist_ok=True)
(ROOT / "v6/events.json").write_text(json.dumps(
    {"total": TOTAL, "starts": starts, "events": sorted(events, key=lambda e: e["t"])}, indent=1))
print("scenes", {k: round(v, 1) for k, v in starts.items()}, "total", TOTAL, "events", len(events),
      "per second", round(len(events) / TOTAL, 2))
