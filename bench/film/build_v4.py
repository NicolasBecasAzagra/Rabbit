"""The Rabbit film, version 4: what the project is on 2026-12-20, with a voice.

Generates video4/index.html (1920x1080) from the durations of the narration in
v4/audio/narration.json, so the picture follows the voice. Every terminal line is
a real line of the repository or of a boot of it; a line cut for the screen
ends with an ellipsis. Every number is in a dataset.
"""
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).parent
BG, WHITE, NAVY, SOFT, BLUE, TEAL, ORANGE = (
    "#EEF3FB", "#FFFFFF", "#0C1A40", "#4A5A82", "#2B47F5", "#007A6E", "#C4400F")
W, H = 1920, 1080
PAD = 120

narration = json.loads((ROOT / "v4/audio/narration.json").read_text())
DUR = narration["durations"]
IDS = ["s1", "s2", "s3", "s4", "s5", "s6", "s7"]
LEAD, TAIL = 0.5, 1.0   # silence before the voice and after it, in each scene

starts, t = {}, 0.0
for sid in IDS:
    starts[sid] = t
    t += LEAD + DUR[sid] + TAIL
TOTAL = round(t, 2)
voice_at = {sid: round(starts[sid] + LEAD, 2) for sid in IDS}
(ROOT / "v4/audio/timing.json").write_text(json.dumps(
    {"starts": starts, "voice_at": voice_at, "total": TOTAL}, indent=1))

BG_OF = {"s1": BG, "s2": NAVY, "s3": BG, "s4": BG, "s5": NAVY, "s6": BG, "s7": BLUE}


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
            f'<em>{value:.3f}{unit}</em></div>')


h1, n1 = words("h1w", ["A computer", "you own, for", "AI agents."])

sections = {}

sections["s1"] = f"""<div class="center">{ears("e1", BLUE)}<h1 class="hero">{h1}</h1>
<p class="sub" id="sub1">Fast. And its kernel keeps them to their rules.</p></div>"""

rules = "".join(
    f'<div class="rule" id="r{i}"><span class="tool">{t}</span><span class="law">{law}</span></div>'
    for i, (t, law) in enumerate([("read_file", "one folder"), ("http_get", "one server"),
                                  ("anything else", "refused")]))
sections["s2"] = f"""<div class="split2"><div class="left"><p class="kicker" id="k2">The kernel enforces the manifest</p>
<h2 class="head2" id="h2">What a tool declares is all it can do.</h2><div class="rules">{rules}</div></div>
{term("t2", [
    ("POLICY deny bind reason=BindNotListed proto=tcp port=8081", "deny"),
    ("LISTEN other-port refused errno=Some(13)", "deny"),
    ("RAW case=bind_tcp_fixed syscall=bind ret=-13 verdict=denied reached=na", "deny"),
    ("RAW case=bind_tcp_ephemeral syscall=bind ret=0 verdict=allowed reached=na", "ok"),
], "right")}</div>"""

sections["s3"] = f"""<header class="top" id="t3"><h2>Faster than llama.cpp, on one thread</h2>
<p>The same files, one host, Q8_0. Rabbit over llama.cpp on Linux: 1.0x is a tie.</p></header>
<div class="bars"><div class="grp"><h3>Writing</h3>
{bar("bw0", "SmolLM2 135M", 1.390)}{bar("bw1", "SmolLM2 360M", 1.524)}{bar("bw2", "Qwen3 0.6B", 1.293)}{bar("bw3", "SmolLM2 1.7B", 1.495)}</div>
<div class="grp"><h3>Reading a prompt of 512 tokens</h3>
{bar("br0", "SmolLM2 135M", 1.091)}{bar("br1", "SmolLM2 360M", 1.075)}{bar("br2", "Qwen3 0.6B", 1.073)}{bar("br3", "SmolLM2 1.7B", 1.051)}</div></div>
{term("t3", [("GOLDEN prompts=8 steps=16 equal=8 near_tie=0 fail=0 max_top_logit_diff=0", "ok")], "strip")}
<p class="note" id="n3">The same logits as llama.cpp, bit for bit. One thread, small models, one host: the gain is the runtime's, not the kernel's.</p>"""

sections["s4"] = f"""<header class="top" id="t4"><h2>A task, start to finish</h2>
<p>Fetch over HTTPS, keep it, read it back, list the folder. The same program on Rabbit and on Linux.</p></header>
{term("t4", [
    ("TASK kernel=rabbit url=https://10.0.2.2:56582/agent root=/agent", "dim"),
    ("TASK step=1 tool=http_get result=status=200 reason=OK bytes=14 … content=hello over tls retries=0", "ok"),
    ("TASK step=2 tool=write_file result=bytes=34", "ok"),
    ("TASK step=3 tool=read_file result=bytes=34 read=34 content=fetched over https: hello over tls", "ok"),
    ("TASK step=4 tool=list_dir result=entries=2 answer.txt, hello.txt", "ok"),
    ("TASK done ok=true", "last"),
], "wide")}
<p class="note" id="n4">TLS 1.3 with the certificate, its dates and its name checked. A wrong name and an expired certificate are refused.</p>"""

sections["s5"] = f"""<header class="top light" id="t5"><h2>It starts and reads like a computer</h2>
<p>UEFI, an initramfs, an NVMe disk with the model on it.</p></header>
{term("t5", [
    ("rabbit-uefi: initramfs 1434776 bytes at 0x3d937000", "dim"),
    ("rabbit-uefi: entering PVH entry at 0x100000", "dim"),
    ("[nvme] disk: 3557376 blocks of 512 bytes, 1737 MiB", "ok"),
    ("INFER root source=disk path=/disk", "ok"),
    ("INFER model=/disk/model.gguf weights=Q8B32 tensors=218", "ok"),
    ("INFER load_ms 2131.202", "ok"),
    ("INFER full_text The capital of France is Paris.", "last"),
], "wide")}
<p class="note light" id="n5">SmolLM2-1.7B, 1.82 GB. In QEMU with KVM and an emulated controller. No physical machine has booted it yet.</p>"""

sections["s6"] = f"""<header class="top" id="t6"><h2>What it has not done</h2><p>Said plainly, with the plan in the repository.</p></header>
<div class="nots"><div class="not" id="nt0"><i></i><div><h3>Boot on a physical machine</h3><p>UEFI and NVMe work in QEMU. The network card and the first boot wait for a machine.</p></div></div>
<div class="not" id="nt1"><i></i><div><h3>Use an accelerator</h3><p>The decision is written: no driver until a machine with a device exists. docs/ACCELERATOR.md</p></div></div>
<div class="not" id="nt2"><i></i><div><h3>Serve a model over HTTP</h3><p>The kernel now lets a program listen under a policy. The server comes next.</p></div></div></div>"""

sections["s7"] = f"""<div class="center mid">{ears("e7", WHITE)}<h1 class="name" id="nm">Rabbit</h1>
<p class="tag" id="tg">Run AI agents on your own machine.<br>The kernel keeps them to their rules.</p>
<p class="repo" id="rp">github.com/NicolasBecasAzagra/Rabbit</p></div>"""

fonts = "".join(
    f"@font-face{{font-family:'{fam}';font-weight:100 900;src:url(assets/fonts/{f}.woff2) format('woff2')}}"
    for fam, f in [("D", "bricolage-grotesque-latin"), ("T", "inter-latin"), ("M", "jetbrains-mono-latin")])

clips = "".join(
    f'<section id="{sid}" class="clip scene" data-start="{starts[sid]:.2f}" '
    f'data-duration="{LEAD + DUR[sid] + TAIL:.2f}" data-track-index="1" style="background:{BG_OF[sid]}">{sections[sid]}</section>'
    for sid in IDS)
wipes = "".join(
    f'<div class="wipe" id="x{i}" style="background:{c}"><i></i><i></i></div>'
    for i, c in enumerate([BLUE, BG, NAVY, BLUE, NAVY, BLUE]))

boundaries = [round(starts[sid], 2) for sid in IDS[1:]]


def tl_for(sid):
    s = starts[sid]
    v = voice_at[sid]
    if sid == "s1":
        return f"""hop('#e1', 0.2);
for (let i = 0; i < {n1}; i += 1) show('#h1w' + i, 0.7 + i * 0.16, {{ y: 90, opacity: 0, rotation: 5 }}, 'back.out(1.6)', 0.5);
show('#sub1', 2.4);"""
    if sid == "s2":
        return f"""show('#k2', {s + 0.4:.2f}); show('#h2', {s + 0.7:.2f}, {{ y: 80, opacity: 0 }}, 'expo.out', 0.8);
[0, 1, 2].forEach((i) => show('#r' + i, {s + 2.6:.2f} + i * 0.55, {{ x: -300, opacity: 0 }}));
show('#t2', {s + 4.2:.2f}, {{ x: 300, opacity: 0 }});
[0, 1, 2, 3].forEach((i) => show('#t2' + i, {s + 5.0:.2f} + i * 1.4, {{ x: 40, opacity: 0 }}, 'power2.out', 0.4));
tl.to('#r2', {{ scale: 1.06, duration: 0.18, yoyo: true, repeat: 1 }}, {s + 9.2:.2f});"""
    if sid == "s3":
        return f"""show('#t3', {s + 0.4:.2f}); show('.grp', {s + 1.2:.2f}, {{ y: 60, opacity: 0 }});
['bw0','bw1','bw2','bw3'].forEach((id, i) => {{
  show('#' + id, {s + 1.6:.2f} + i * 0.25, {{ x: -120, opacity: 0 }});
  at('#' + id + 'f', {{ scaleX: 0 }}, {{ scaleX: 1, duration: 0.9, ease: 'expo.out' }}, {s + 2.0:.2f} + i * 0.25);
}});
['br0','br1','br2','br3'].forEach((id, i) => {{
  show('#' + id, {s + 5.8:.2f} + i * 0.25, {{ x: -120, opacity: 0 }});
  at('#' + id + 'f', {{ scaleX: 0 }}, {{ scaleX: 1, duration: 0.9, ease: 'expo.out' }}, {s + 6.2:.2f} + i * 0.25);
}});
show('#t3', {s + 10.0:.2f}, {{ y: 60, opacity: 0 }}); show('#t30', {s + 10.3:.2f}, {{ x: 40, opacity: 0 }}); show('#n3', {s + 11.0:.2f});"""
    if sid == "s4":
        return f"""show('#t4', {s + 0.4:.2f});
[0, 1, 2, 3, 4, 5].forEach((i) => show('#t4' + i, {s + 1.6:.2f} + i * 1.6, {{ x: 40, opacity: 0 }}, 'power2.out', 0.4));
show('#n4', {s + 11.0:.2f});"""
    if sid == "s5":
        return f"""show('#t5', {s + 0.4:.2f});
[0, 1, 2, 3, 4, 5, 6].forEach((i) => show('#t5' + i, {s + 1.4:.2f} + i * 1.15, {{ x: 40, opacity: 0 }}, 'power2.out', 0.4));
show('#n5', {s + 9.6:.2f});"""
    if sid == "s6":
        return f"""show('#t6', {s + 0.4:.2f});
[0, 1, 2].forEach((i) => show('#nt' + i, {s + 1.6:.2f} + i * 1.5, {{ y: 90, opacity: 0 }}, 'back.out(1.2)', 0.7));"""
    return f"""hop('#e7', {s + 0.3:.2f});
show('#nm', {s + 0.8:.2f}, {{ y: 120, opacity: 0 }}, 'expo.out', 0.9); show('#tg', {s + 1.6:.2f}); show('#rp', {s + 2.4:.2f}, {{ y: 40, opacity: 0 }});"""


timeline = "\n".join(tl_for(sid) for sid in IDS)
wipe_js = "\n".join(f"wipe('#x{i}', {b});" for i, b in enumerate(boundaries))

html = f"""<!doctype html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width={W}, height={H}">
<script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>
<style>
{fonts}
*{{margin:0;padding:0;box-sizing:border-box}}
html,body{{width:{W}px;height:{H}px;overflow:hidden;background:{BG}}}
#root{{position:relative;width:{W}px;height:{H}px;overflow:hidden;font-family:T;color:{NAVY}}}
.scene{{position:absolute;inset:0;overflow:hidden}}
h1,h2,h3{{font-family:D;font-weight:800;letter-spacing:-.02em}}
.center{{position:absolute;inset:0;display:flex;flex-direction:column;justify-content:center;align-items:flex-start;padding:0 {PAD}px}}
.center.mid{{align-items:center;text-align:center;color:{WHITE}}}
.ears{{display:flex;gap:26px;height:170px;margin-bottom:40px}} .ears i{{display:block;width:44px;height:170px;border-radius:22px;transform-origin:50% 100%}}
.hero{{font-size:150px;line-height:1.02}} .w{{display:inline-block}}
.sub{{font-size:48px;margin-top:44px;color:{SOFT};max-width:1300px;line-height:1.3}}
.split2{{position:absolute;inset:0;display:flex;align-items:center;gap:70px;padding:0 {PAD}px;color:{WHITE}}}
.left{{width:700px}} .right{{flex:1}}
.kicker{{font:600 34px T;color:#9AAAFF;margin-bottom:24px}}
.head2{{font-size:88px;line-height:1.04;margin-bottom:46px}}
.rules{{display:flex;flex-direction:column;gap:18px}}
.rule{{display:flex;justify-content:space-between;align-items:center;background:#172757;border-radius:22px;padding:26px 34px;font:32px M}}
.law{{font-family:D;font-weight:800;font-size:38px}} #r2{{background:{ORANGE}}}
.term{{background:{NAVY};border-radius:28px;padding:44px 52px;font:30px/1.75 M;color:#C7D3F5;white-space:nowrap;overflow:hidden}}
.split2 .term{{background:#07102e;border:2px solid #22346b;white-space:normal;word-break:break-all;font-size:27px;line-height:1.7}}
.term.wide{{position:absolute;left:{PAD}px;right:{PAD}px;top:320px;font-size:31px;line-height:1.85;white-space:normal;word-break:break-word}}
.term.strip{{position:absolute;left:{PAD}px;right:{PAD}px;bottom:150px;font-size:30px;padding:26px 40px}}
.ln.ok{{color:#7DE8DA}} .ln.deny{{color:#FFB38F}} .ln.dim{{color:#8C9CCB}} .ln.last{{color:#4FE3D0;font-size:1.18em}}
#s5 .term,#s2 .term{{background:#07102e}}
.top{{position:absolute;left:{PAD}px;right:{PAD}px;top:80px}} .top h2{{font-size:76px}} .top p{{font-size:32px;margin-top:14px;color:{SOFT}}}
.top.light{{color:{WHITE}}} .top.light p{{color:#C7D3F5}}
.note{{position:absolute;left:{PAD}px;right:{PAD}px;bottom:46px;font-size:27px;color:{SOFT};line-height:1.4}} .note.light{{color:#C7D3F5}}
.bars{{position:absolute;left:{PAD}px;right:{PAD}px;top:250px;display:flex;gap:40px}}
.grp{{flex:1;background:{WHITE};border-radius:30px;padding:40px 44px}} .grp h3{{font-size:44px;margin-bottom:16px}}
.bar{{display:grid;grid-template-columns:270px 1fr 150px;align-items:center;gap:20px;margin-top:34px;font-size:31px}}
.track{{position:relative;height:46px;background:{BG};border-radius:99px;overflow:hidden}} .track b{{display:block;height:100%;background:{TEAL};border-radius:99px;transform-origin:left}}
.track u{{position:absolute;left:{(1.0 - 0.9) / (1.6 - 0.9) * 100:.1f}%;top:0;bottom:0;width:4px;background:{NAVY}}}
.bar em{{font:700 31px M;font-style:normal;text-align:right}}
.nots{{position:absolute;left:{PAD}px;right:{PAD}px;top:270px;display:flex;flex-direction:column;gap:26px}}
.not{{display:flex;gap:36px;align-items:center;background:{WHITE};border-radius:28px;padding:36px 46px;border:4px dashed {ORANGE}}}
.not i{{display:block;flex:none;width:54px;height:54px;border:6px solid {ORANGE};border-radius:8px}}
.not h3{{font-size:46px}} .not p{{font-size:28px;margin-top:8px;color:{SOFT}}}
.name{{font-size:300px;line-height:1}} .tag{{font-size:46px;line-height:1.5;margin-top:30px}}
.repo{{margin-top:54px;background:{NAVY};border-radius:99px;padding:28px 56px;font:38px M}}
.wipe{{position:absolute;left:0;top:0;width:{W}px;height:{H}px;transform:translateX(-{W}px);z-index:50;display:flex;justify-content:center;align-items:center;gap:60px}}
.wipe i{{display:block;width:90px;height:{int(H * 0.55)}px;border-radius:45px;background:rgba(255,255,255,.22)}}
</style></head><body>
<div id="root" data-composition-id="main" data-start="0" data-duration="{TOTAL}" data-width="{W}" data-height="{H}">
{clips}
{wipes}
</div>
<script>
const tl = gsap.timeline({{ paused: true }});
const W = {W};
const at = (sel, from, to, when) => tl.fromTo(sel, from, {{ ...to, immediateRender: from.opacity === 0 || from.scaleX === 0 || from.scaleY === 0 }}, when);
const show = (sel, when, from = {{ y: 60, opacity: 0 }}, ease = 'expo.out', dur = 0.6) =>
  at(sel, from, {{ x: 0, y: 0, scale: 1, rotation: 0, opacity: 1, duration: dur, ease }}, when);
const wipe = (id, boundary) => {{
  tl.set(id, {{ x: -W }}, 0);
  tl.to(id, {{ x: 0, duration: 0.3, ease: 'power3.in' }}, boundary - 0.3);
  tl.to(id, {{ x: W, duration: 0.4, ease: 'power3.out' }}, boundary);
}};
const hop = (id, when) => {{
  at(id + ' i', {{ scaleY: 0 }}, {{ scaleY: 1, duration: 0.55, ease: 'back.out(2.2)', stagger: 0.12 }}, when);
  tl.to(id, {{ y: -36, duration: 0.18, yoyo: true, repeat: 1, ease: 'power2.out' }}, when + 0.8);
  tl.to(id + ' i:first-child', {{ rotation: -9, duration: 0.14, yoyo: true, repeat: 3 }}, when + 1.3);
}};
{wipe_js}
{timeline}
window.__timelines = window.__timelines || {{}};
window.__timelines['main'] = tl;
</script></body></html>
"""

out = ROOT / "video4"
out.mkdir(exist_ok=True)
for name in ["hyperframes.json", "package.json", "meta.json"]:
    shutil.copy(ROOT / "video" / name, out / name)
(out / "assets").mkdir(exist_ok=True)
if not (out / "assets/fonts").exists():
    shutil.copytree(ROOT / "video/assets/fonts", out / "assets/fonts")
(out / "index.html").write_text(html)
print("scenes", {k: round(v, 1) for k, v in starts.items()}, "total", TOTAL)
