"""Sound for the Rabbit film, version 6, after the sound rules of `cinetic`: few, short, dry
and quiet effects (clicks, ticks, taps), each on the frame of its event, dying in 60 to 180 ms;
no bell, no riser, no whoosh, nothing on the ending; a bed that is felt and not heard.
Everything is made here with ffmpeg from sines and noise: no music, no recording of anyone.

Reads v6/events.json (written by build_v6.py). Usage: python3 mix_v6.py out.wav
"""
import json
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).parent
data = json.loads((ROOT / "v6/events.json").read_text())
total, events = data["total"], data["events"]
CACHE = pathlib.Path(tempfile.mkdtemp(prefix="rabbit-sfx6-"))
RATE = 48000
NOISE = "(random(0)*2-1)"


def expr_for(kind, f=None, dur=None):
    if kind == "bed":
        d = dur
        return ("(0.5*sin(2*PI*55*t)+0.25*sin(2*PI*82.5*t))*(0.85+0.15*sin(2*PI*0.17*t))", d,
                f"lowpass=f=300,afade=t=in:st=0:d=2,afade=t=out:st={d - 1.5}:d=1.5")
    if kind == "tap":      # a low, dull knock: dead in 150 ms
        return ("sin(2*PI*(70+50*exp(-35*t))*t)*exp(-22*t)*0.9", 0.18, "")
    if kind == "tick":     # a pitched tick, 2 kHz and around
        return (f"sin(2*PI*{f}*t)*exp(-90*t)*0.6", 0.1, "")
    if kind == "click":    # a dry click in the 1 to 4 kHz band
        return (f"{NOISE}*exp(-600*t)*0.7", 0.03, "highpass=f=1200,lowpass=f=4500")
    if kind == "thock":    # a refusal: dull, short, no ring
        return (f"(0.6*sin(2*PI*220*t)+0.4*{NOISE})*exp(-45*t)", 0.12, "lowpass=f=1400")
    if kind == "pair":     # two ticks going up: done, without a bell
        return ("sin(2*PI*1568*t)*exp(-80*t)*0.5+gte(t,0.06)*sin(2*PI*2093*(t-0.06))*exp(-80*(t-0.06))*0.5",
                0.2, "")
    raise SystemExit(f"unknown sound {kind}")


def make(kind, f=None, dur=None):
    key = f"{kind}-{f}-{dur}"
    path = CACHE / (key.replace(".", "_") + ".wav")
    if path.exists():
        return path
    expression, d, filters = expr_for(kind, f, dur)
    chain = (filters + "," if filters else "") + "aformat=channel_layouts=stereo"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    f"aevalsrc=exprs='{expression}':d={d}:s={RATE}", "-af", chain, str(path)], check=True)
    return path


inputs, chains, labels = [], [], []
for index, e in enumerate(events):
    path = make(e["kind"], e.get("f"), e.get("dur"))
    ms = max(0, int(e["t"] * 1000))
    inputs.extend(["-i", str(path)])
    chains.append(f"[{index}:a]adelay={ms}|{ms},volume={e['gain']}dB[a{index}]")
    labels.append(f"[a{index}]")

graph = (";".join(chains) + ";" + "".join(labels)
         + f"amix=inputs={len(labels)}:normalize=0:duration=longest,apad=whole_dur={total},"
         f"loudnorm=I=-17:TP=-1.5:LRA=7,atrim=0:{total}[out]")
out = sys.argv[1]
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", graph,
                "-map", "[out]", "-ar", str(RATE), "-ac", "2", out], check=True)
print("mixed", out, "events", len(labels))
