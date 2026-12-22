"""Sound for the Rabbit film, version 7: made, not picked.

What the research and the work said, and what this file does with it:

* A UI sound is short (under a second) and its loudest part sits on the frame where the action
  begins; two or three layers are enough; the same action always has the same sound.
  -> every event of `events.json` is a note, a pop, a key or a swish, each placed on its frame.
* A bright, happy feel comes from the major pentatonic scale and a bright timbre for good news,
  a softer one for routine feedback.
  -> the notes are all of C major pentatonic, so any two of them agree; a word that lands is a
  pluck, a step that is done is a pluck of the scale one step higher, a payoff is a chord of the
  scale with a run above it, and a refusal is a low, soft knock and not a buzz.
* A xylophone or a marimba is a percussive attack on a few partials that die at different rates.
  -> `pluck` is partials at 1, 4 and 10 times the pitch (the ratios of a marimba bar), each with
  its own decay, and a few milliseconds of noise for the stroke.
* Tempo follows the picture: effects on a grid make a rhythm.
  -> picture and sound share 120 BPM; a quiet groove of shakers (and a soft kick from the third
  scene) runs under the evidence, and stops for "Not yet."
* Space makes a sound feel finished.
  -> a send to a short reverb made here (an impulse of decaying noise) for the notes and chords.
* Effects must not fight the bed.
  -> the bed (a major add9 chord, soft, slowly beating) is ducked by every effect.

No recording and no sample of anyone: every sound is a formula, rendered by numpy.
Usage: python3 mix_v7.py out.wav   (reads v7/events.json, then ffmpeg sets the loudness)
"""
import json
import pathlib
import subprocess
import sys
import tempfile
import wave

import numpy as np

ROOT = pathlib.Path(__file__).parent
data = json.loads((ROOT / "v7/events.json").read_text())
total, events = data["total"], data["events"]
SR = 48000
rng = np.random.default_rng(7)
N_TOTAL = int((total + 1.0) * SR)


def tt(d):
    return np.arange(int(d * SR)) / SR


def noise(d):
    return rng.uniform(-1, 1, int(d * SR))


def hp(x, k=0.9):
    """A one pole high pass by differencing: the lower k, the more of the lows it keeps."""
    y = np.empty_like(x)
    y[0] = x[0]
    y[1:] = x[1:] - k * x[:-1]
    return y


def lp(x, n=6):
    """A moving average low pass."""
    return np.convolve(x, np.ones(n) / n, mode="same")


def norm(x, peak=0.9):
    m = np.max(np.abs(x))
    return x * (peak / m) if m > 0 else x


def db(g):
    return 10 ** (g / 20)


# ---------------------------------------------------------------- the voices

def pluck(f, d=0.9):
    t = tt(d)
    body = (np.sin(2 * np.pi * f * t) * np.exp(-7 * t)
            + 0.38 * np.sin(2 * np.pi * 4 * f * t) * np.exp(-24 * t)
            + 0.14 * np.sin(2 * np.pi * 10 * f * t) * np.exp(-55 * t))
    stroke = hp(noise(d)) * np.exp(-t / 0.003) * 0.25
    return norm(body + stroke)


def pop(f, d=0.14):
    t = tt(d)
    phase = 2 * np.pi * (f * t + f * 0.9 * 0.012 * (1 - np.exp(-t / 0.012)))
    return norm(np.sin(phase) * np.exp(-t / 0.035))


def bonk(f, d=0.34):
    """A soft low knock: a bar struck, bent down a little, with no edge."""
    t = tt(d)
    glide = f * (1 + 0.08 * np.exp(-t / 0.03))
    phase = 2 * np.pi * np.cumsum(glide) / SR
    return norm((np.sin(phase) + 0.3 * np.sin(2.76 * phase)) * np.exp(-t * 11))


def thump(d=0.3):
    t = tt(d)
    f = 46 + 70 * np.exp(-t / 0.025)
    return norm(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9))


def hat(d=0.07):
    t = tt(d)
    return norm(hp(noise(d), 0.97) * np.exp(-t * 70))


def key(d=0.04):
    t = tt(d)
    return norm(hp(noise(d), 0.8) * np.exp(-t * 330) + 0.5 * np.sin(2 * np.pi * 2600 * t) * np.exp(-t * 260))


def swish(d=0.3):
    t = tt(d)
    env = np.sin(np.pi * t / d) ** 2
    sweep = np.sin(2 * np.pi * np.cumsum(500 + 2800 * (t / d) ** 2) / SR)
    return norm((0.35 * sweep + 0.65 * lp(hp(noise(d), 0.7), 4)) * env)


def rise(d=0.3):
    t = tt(d)
    f = 330 * (3.2 ** (t / d))
    return norm(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * np.minimum(t / d, 1) * 0.5) * np.exp(-t * 4))


def riser(d=0.5):
    t = tt(d)
    f = 400 * (6 ** (t / d))
    tone = np.sin(2 * np.pi * np.cumsum(f) / SR)
    return norm((0.5 * tone + 0.5 * lp(hp(noise(d), 0.8), 3)) * (t / d) ** 2)


def mix_into(buf, sig, t0, gain, pan=0.0):
    i = int(round(t0 * SR))
    n = min(len(sig), len(buf[0]) - i)
    if n <= 0:
        return
    left, right = np.sqrt((1 - pan) / 2), np.sqrt((1 + pan) / 2)
    buf[0][i:i + n] += sig[:n] * gain * left
    buf[1][i:i + n] += sig[:n] * gain * right


def chord_signal():
    root = 523.25
    parts = [pluck(f, 1.4) for f in (root, root * 1.25, root * 1.5, root * 2.25)]
    out = np.zeros(max(len(p) for p in parts))
    for k, p in enumerate(parts):
        out[:len(p)] += p * (0.8 if k == 0 else 0.55)
    return norm(out)


def arp_signal():
    out = np.zeros(int(1.2 * SR))
    for k, f in enumerate([1046.5, 1174.66, 1318.51, 1567.98, 1760.0]):
        p = pluck(f, 0.7) * (0.9 - 0.1 * k)
        i = int(k * 0.06 * SR)
        out[i:i + len(p)] += p[:len(out) - i]
    return norm(out)


def up2_signal():
    out = np.zeros(int(0.8 * SR))
    for k, f in enumerate([783.99, 1046.5]):
        p = pluck(f, 0.6)
        i = int(k * 0.07 * SR)
        out[i:i + len(p)] += p[:len(out) - i]
    return norm(out)


def sparkle_signal():
    out = np.zeros(int(1.0 * SR))
    for k, f in enumerate([1567.98, 2093.0, 1318.51, 2637.0]):
        p = pluck(f, 0.5) * 0.6
        i = int(k * 0.09 * SR)
        out[i:i + len(p)] += p[:len(out) - i]
    return norm(out)


def bed_signal(d):
    t = tt(d)
    out = np.zeros_like(t)
    for f, a, beat in ((261.63, 1.0, 0.31), (329.63, 0.8, 0.43), (392.0, 0.8, 0.37), (587.33, 0.5, 0.29)):
        out += a * (np.sin(2 * np.pi * f * t) + np.sin(2 * np.pi * (f + beat) * t)) * 0.5
    out *= 0.75 + 0.25 * np.sin(2 * np.pi * 0.11 * t)
    fade = np.minimum(1, np.minimum(t / 2.0, (d - t) / 2.5))
    return norm(out * fade)


# ---------------------------------------------------------------- the render

dry = [np.zeros(N_TOTAL), np.zeros(N_TOTAL)]
wet = [np.zeros(N_TOTAL), np.zeros(N_TOTAL)]
bed = [np.zeros(N_TOTAL), np.zeros(N_TOTAL)]
cache = {}


def voice(e):
    kind, f = e["kind"], e.get("f")
    key_ = (kind, f, e.get("dur"))
    if key_ in cache:
        return cache[key_]
    if kind == "pluck":
        s = pluck(f)
    elif kind == "pop":
        s = pop(f)
    elif kind == "bonk":
        s = bonk(f)
    elif kind == "thump":
        s = thump()
    elif kind == "key":
        s = key()
    elif kind == "swish":
        s = swish(e.get("dur", 0.3))
    elif kind == "rise":
        s = rise()
    elif kind == "riser":
        s = riser(e.get("dur", 0.5))
    elif kind == "chord":
        s = chord_signal()
    elif kind == "arp":
        s = arp_signal()
    elif kind == "up2":
        s = up2_signal()
    elif kind == "sparkle":
        s = sparkle_signal()
    else:
        raise SystemExit(f"unknown sound {kind}")
    cache[key_] = s
    return s


for e in events:
    kind = e["kind"]
    if kind == "bed":
        s = bed_signal(e["dur"])
        mix_into(bed, s, e["t"], db(e["gain"]))
        continue
    if kind == "groove":
        # Shakers on the eighths (the off beats a little louder) and a soft kick on the beats
        # of the later scenes: the picture goes on, and so does a pulse.
        step = 0.25
        k = 0
        t = e["t"]
        while t < e["until"] - 1e-6:
            accent = 0.55 if k % 2 == 0 else 1.0
            mix_into(dry, hat(), t, db(e["gain"]) * accent, pan=0.4 if k % 2 else -0.4)
            if t >= e["thump_from"] - 1e-6 and k % 2 == 0:
                mix_into(dry, thump(), t, db(e["gain"] + 3) * (1.0 if k % 4 == 0 else 0.6))
            t += step
            k += 1
        continue
    s = voice(e)
    gain = db(e["gain"]) * (1 + 0.06 * rng.uniform(-1, 1))
    pan = e.get("pan", 0.0)
    mix_into(dry, s, e["t"], gain, pan)
    if e.get("wet"):
        mix_into(wet, s, e["t"], gain * e["wet"], pan)

# A short reverb: noise that dies away, different on each side, applied by FFT convolution.
ir_len = int(1.1 * SR)
ir_t = np.arange(ir_len) / SR
ir = [hp(rng.uniform(-1, 1, ir_len), 0.6) * np.exp(-ir_t * 4.2) for _ in range(2)]
size = 1 << int(np.ceil(np.log2(N_TOTAL + ir_len)))
reverb = []
for ch in range(2):
    spectrum = np.fft.rfft(wet[ch], size) * np.fft.rfft(ir[ch], size)
    reverb.append(np.fft.irfft(spectrum, size)[:N_TOTAL] * 0.06)

effects = [dry[c] + reverb[c] for c in range(2)]

# Duck the bed under the effects: follow their level, 10 ms windows, and lower the bed by up to 6 dB.
window = int(0.01 * SR)
level = np.sqrt(np.convolve((effects[0] ** 2 + effects[1] ** 2) / 2, np.ones(window) / window, mode="same"))
level = np.convolve(level, np.ones(int(0.12 * SR)) / int(0.12 * SR), mode="same")
duck = 1 - 0.5 * np.clip(level / (np.percentile(level, 99) + 1e-9), 0, 1)
mixed = [effects[c] + bed[c] * duck for c in range(2)]

out = np.stack(mixed, axis=1)[:int(total * SR)]
out = np.tanh(out * 1.1) / np.tanh(1.1)          # a soft ceiling, no clipping
out = out / (np.max(np.abs(out)) + 1e-9) * 0.9
tmp = pathlib.Path(tempfile.mkdtemp(prefix="rabbit-mix7-")) / "raw.wav"
with wave.open(str(tmp), "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((out * 32767).astype("<i2").tobytes())
final = sys.argv[1]
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-af",
                f"loudnorm=I=-16:TP=-1.5:LRA=8,afade=t=out:st={total - 1.2}:d=1.2", "-ar", str(SR), final], check=True)
print("mixed", final, "events", len(events))
