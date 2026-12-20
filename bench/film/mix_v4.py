"""Mixes the sound of the Rabbit film: the voice, soft effects at the wipes and at
each line of a terminal, and a quiet low pad. Everything is generated here with
ffmpeg or recorded by the voice of the system; no music or sample of anyone else.

Usage: python3 mix_v4.py out.wav
"""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).parent
A = ROOT / "v4/audio"
timing = json.loads((A / "timing.json").read_text())
starts, voice_at, total = timing["starts"], timing["voice_at"], timing["total"]
ids = list(starts)

inputs, chains, labels = [], [], []
count = 0


def add(source_args, filters, delay, gain_db):
    """One input with its filters, a delay in seconds and a gain."""
    global count
    index = count
    count += 1
    inputs.extend(source_args)
    ms = int(delay * 1000)
    chains.append(
        f"[{index}:a]{filters + ',' if filters else ''}adelay={ms}|{ms},volume={gain_db}dB[a{index}]")
    labels.append(f"[a{index}]")


# The voice.
for sid in ids:
    add(["-i", str(A / f"{sid}.wav")], "aformat=sample_rates=48000:channel_layouts=stereo", voice_at[sid], 0)

# A whoosh under each wipe, which reaches the screen 0.3 s before the boundary.
for sid in ids[1:]:
    add(["-f", "lavfi", "-i", "anoisesrc=d=0.8:c=pink:a=0.5:r=48000"],
        "highpass=f=300,lowpass=f=2600,afade=t=in:st=0:d=0.3,afade=t=out:st=0.4:d=0.4,aformat=channel_layouts=stereo",
        starts[sid] - 0.4, -26)

# A soft blip for each line that appears in a terminal.
blips = []
s = starts
blips += [s["s2"] + 5.0 + i * 1.4 for i in range(4)]
blips += [s["s4"] + 1.6 + i * 1.6 for i in range(6)]
blips += [s["s5"] + 1.4 + i * 1.15 for i in range(7)]
for t in blips:
    add(["-f", "lavfi", "-i", "sine=f=1480:d=0.09:r=48000"],
        "afade=t=out:st=0.02:d=0.07,aformat=channel_layouts=stereo", t, -28)

# A low tick for each bar that fills.
for base in (s["s3"] + 2.0, s["s3"] + 6.2):
    for i in range(4):
        add(["-f", "lavfi", "-i", "sine=f=330:d=0.12:r=48000"],
            "afade=t=out:st=0.02:d=0.1,aformat=channel_layouts=stereo", base + i * 0.25, -26)

# The rabbit lands: a round low note at the first and the last scene.
for t in (0.9, s["s7"] + 0.8):
    add(["-f", "lavfi", "-i", "sine=f=196:d=0.9:r=48000"],
        "afade=t=in:st=0:d=0.05,afade=t=out:st=0.1:d=0.8,aformat=channel_layouts=stereo", t, -22)

# The pad: two low notes that breathe, under everything.
for hz, g in ((98, -33), (147, -37)):
    add(["-f", "lavfi", "-i", f"sine=f={hz}:d={total}:r=48000"],
        f"tremolo=f=0.18:d=0.35,afade=t=in:st=0:d=3,afade=t=out:st={total - 4}:d=4,aformat=channel_layouts=stereo",
        0, g)

graph = ";".join(chains) + ";" + "".join(labels) + f"amix=inputs={len(labels)}:normalize=0:duration=longest,alimiter=limit=0.9,atrim=0:{total}[out]"
out = sys.argv[1]
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", graph,
                "-map", "[out]", "-ar", "48000", "-ac", "2", out], check=True)
print("mixed", out, "inputs", len(labels))
