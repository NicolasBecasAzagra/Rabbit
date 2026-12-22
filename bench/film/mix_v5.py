"""Sound design for the Rabbit film, version 5: no voice, no music.

Reads v5/events.json (written by build_v5.py, so each sound sits on the frame it
belongs to) and makes every sound with ffmpeg from sines, chirps and noise: a sub hit,
risers that end on a hit, ticks and clicks for the lines of a terminal, a buzz for each
refusal, a bell for each success, and a gesture of air for each transition. Nothing is a
sample or a recording of anyone.

Usage: python3 mix_v5.py out.wav
"""
import json
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).parent
data = json.loads((ROOT / "v5/events.json").read_text())
total, events = data["total"], data["events"]
CACHE = pathlib.Path(tempfile.mkdtemp(prefix="rabbit-sfx-"))
RATE = 48000

NOISE = "(random(0)*2-1)"


def expr_for(kind, f=None, dur=None):
    """(expression of t, duration in seconds, filters after it)"""
    if kind == "drone":
        d = dur
        return (f"(0.5*sin(2*PI*55*t)+0.3*sin(2*PI*82.5*t))*(0.8+0.2*sin(2*PI*0.2*t))", d,
                f"lowpass=f=400,afade=t=in:st=0:d=1.5,afade=t=out:st={d - 1.5}:d=1.5")
    if kind == "riser":
        d = dur
        return (f"(0.5*sin(2*PI*(150*t+(2200-150)*t*t/(2*{d})))+0.25*{NOISE})*pow(t/{d},2)", d,
                f"highpass=f=180,lowpass=f=7000,afade=t=out:st={d - 0.03}:d=0.03")
    if kind == "boom":
        return (f"sin(2*PI*(46+90*exp(-14*t))*t)*exp(-2.6*t)*0.95+{NOISE}*exp(-40*t)*0.3", 2.0,
                "lowpass=f=2500")
    if kind == "tick":
        return (f"sin(2*PI*{f}*t)*exp(-70*t)*0.6", 0.12, "")
    if kind == "chime":
        return ("(sin(2*PI*1568*t)+0.5*sin(2*PI*2349*t)+0.25*sin(2*PI*3136*t))*exp(-3.2*t)*0.3",
                1.6, "")
    if kind in ("whoosh", "whip", "iris", "shut"):
        d = dur or {"whip": 0.5, "iris": 0.6, "shut": 0.5}.get(kind, 0.5)
        top = {"whoosh": 2600, "whip": 4200, "iris": 1800, "shut": 900}[kind]
        return (f"(0.5*sin(2*PI*(200*t+({top}-200)*t*t/(2*{d})))+0.5*{NOISE})"
                f"*pow(sin(PI*t/{d}),2)*0.5", d, "lowpass=f=5200,highpass=f=170")
    if kind == "click":
        return (f"{NOISE}*exp(-500*t)*0.7", 0.04, "highpass=f=1500")
    if kind == "thud":
        return ("sin(2*PI*(60+40*exp(-30*t))*t)*exp(-12*t)*0.9", 0.35, "")
    if kind == "deny":
        return ("((gte(sin(2*PI*120*t),0)*2-1)*0.5+(gte(sin(2*PI*177*t),0)*2-1)*0.3)*exp(-8*t)", 0.4,
                "lowpass=f=1200")
    if kind == "ding":
        return ("(sin(2*PI*988*t)+0.55*sin(2*PI*1482*t)+0.3*sin(2*PI*1976*t))*exp(-5*t)*0.35",
                1.4, "")
    if kind == "flashsound":
        return (f"{NOISE}*exp(-9*t)*0.7+sin(2*PI*(3000-2400*t)*t)*exp(-6*t)*0.3", 0.8,
                "lowpass=f=8000")
    if kind == "air":
        d = dur or 0.6
        return (f"{NOISE}*pow(sin(PI*t/{d}),2)*0.25", d, "lowpass=f=1500,highpass=f=200")
    raise SystemExit(f"unknown sound {kind}")


def make(kind, f=None, dur=None):
    key = f"{kind}-{f}-{dur}"
    path = CACHE / (key.replace(".", "_") + ".wav")
    if path.exists():
        return path
    expression, d, filters = expr_for(kind, f, dur)
    chain = (filters + "," if filters else "") + "aformat=channel_layouts=stereo"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
         f"aevalsrc=exprs='{expression}':d={d}:s={RATE}", "-af", chain, str(path)],
        check=True)
    return path


inputs, chains, labels = [], [], []
for index, e in enumerate(events):
    path = make(e["kind"], e.get("f"), e.get("dur"))
    ms = max(0, int(e["t"] * 1000))
    inputs.extend(["-i", str(path)])
    chains.append(f"[{index}:a]adelay={ms}|{ms},volume={e['gain']}dB[a{index}]")
    labels.append(f"[a{index}]")

graph = (";".join(chains) + ";" + "".join(labels)
         + f"amix=inputs={len(labels)}:normalize=0:duration=longest,"
         f"apad=whole_dur={total},loudnorm=I=-18:TP=-2:LRA=9,atrim=0:{total},"
         f"afade=t=out:st={total - 1.5}:d=1.5[out]")
out = sys.argv[1]
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", graph,
                "-map", "[out]", "-ar", str(RATE), "-ac", "2", out], check=True)
print("mixed", out, "events", len(events))
