"""Sound for the Rabbit film, version 8: fine tech. Every sound is a formula (numpy), no recording
and no sample of anyone. Reads v10/events.json; usage: python3 mix_v10.py out.wav

What version 8 adds to the palette of version 7 (plucks in C major pentatonic on a 120 BPM grid, a
reverb, a bed ducked by the effects, a groove):

* `swept_noise`: noise shaped in the frequency domain by a band that moves (a log-Gaussian over a
  short-time Fourier transform), which is what a real whoosh, a riser and a scan are: a band of air
  that rises or falls, and not a sine and a filter;
* `servo`: a motor that turns into place (a glide of a few harmonics with a little vibrato), the
  sound of a slab that settles;
* `latch`: two clicks 14 ms apart and a body of 190 Hz: a mechanical catch;
* `blip` and `blips`: short FM blips for data, in the scale, a few of them in a row;
* `bell`: an FM bell (a carrier with a modulator at 3.5 times, whose index dies away);
* `boom`: a sub with a pitch drop, saturated, and a short burst of noise, with the reverb on;
* `glitch`: a click repeated four times, each one a little shorter and lower.
"""
import json
import pathlib
import subprocess
import sys
import tempfile
import wave

import numpy as np

ROOT = pathlib.Path(__file__).parent
data = json.loads((ROOT / "v10/events.json").read_text())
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



def swept_noise(d, f0, f1, q=1.4):
    """Noise through a band that moves from f0 to f1 (log-Gaussian, about 1/q octaves wide)."""
    n = int(d * SR)
    win, hop = 1024, 256
    x = rng.uniform(-1, 1, n + win)
    window = np.hanning(win)
    out = np.zeros(n + win)
    freqs = np.fft.rfftfreq(win, 1 / SR) + 1.0
    frames = max(1, (n - win) // hop + 1)
    for k in range(frames):
        p = k / max(frames - 1, 1)
        fc = f0 * (f1 / f0) ** p
        mask = np.exp(-0.5 * (np.log2(freqs / fc) * q) ** 2)
        seg = np.fft.rfft(x[k * hop:k * hop + win] * window) * mask
        out[k * hop:k * hop + win] += np.fft.irfft(seg, win) * window
    return out[:n]


def whoosh(d=0.5, up=True):
    t = tt(d)
    lo, hi = (260, 4200) if up else (4200, 260)
    band = swept_noise(d, lo, hi, 1.1)
    body = swept_noise(d, lo * 0.5, hi * 0.5, 0.9)
    env = np.sin(np.pi * np.clip(t / d, 0, 1)) ** 1.6
    return norm((band + 0.6 * body) * env)


def riser(d=0.5):
    t = tt(d)
    band = swept_noise(d, 500, 9000, 1.3)
    tone = np.sin(2 * np.pi * np.cumsum(300 * (6 ** (t / d))) / SR)
    env = (t / d) ** 2
    out = (band + 0.35 * tone) * env
    out[-int(0.01 * SR):] *= np.linspace(1, 0, int(0.01 * SR))
    return norm(out)


def scan(d=0.5):
    t = tt(d)
    band = swept_noise(d, 700, 7000, 5.0)
    tone = np.sin(2 * np.pi * np.cumsum(900 * (7 ** (t / d))) / SR)
    env = np.sin(np.pi * np.clip(t / d, 0, 1)) ** 2
    return norm((band + 0.25 * tone) * env)


def servo(d=0.4):
    t = tt(d)
    f = 170 + 360 * (1 - np.exp(-t / (d * 0.35)))
    f = f * (1 + 0.012 * np.sin(2 * np.pi * 31 * t))
    phase = 2 * np.pi * np.cumsum(f) / SR
    tone = sum(np.sin(k * phase) / k for k in range(1, 7))
    env = np.minimum(t / 0.04, 1) * np.exp(-((t / d) ** 2) * 2.2)
    return norm(lp(tone, 3) * env)


def blip(f, d=0.09):
    t = tt(d)
    mod = np.sin(2 * np.pi * 2 * f * t) * 1.6 * np.exp(-t * 55)
    return norm(np.sin(2 * np.pi * f * t + mod) * np.exp(-t * 38))


def blips(n=4):
    out = np.zeros(int(0.7 * SR))
    pool = [1046.5, 1318.51, 1567.98, 1174.66, 1760.0, 2093.0]
    for k in range(n):
        p = blip(float(rng.choice(pool))) * (0.9 - 0.12 * k)
        i = int(k * 0.07 * SR)
        out[i:i + len(p)] += p
    return norm(out)


def bell(f, d=1.3):
    t = tt(d)
    index = 3.2 * np.exp(-t * 4.5)
    carrier = np.sin(2 * np.pi * f * t + index * np.sin(2 * np.pi * 3.5 * f * t))
    shimmer = 0.3 * np.sin(2 * np.pi * 2.0 * f * t) * np.exp(-t * 6)
    return norm((carrier + shimmer) * np.exp(-t * 3.2))


def boom(d=2.0):
    t = tt(d)
    f = 38 + 70 * np.exp(-t / 0.08)
    sub = np.tanh(1.6 * np.sin(2 * np.pi * np.cumsum(f) / SR)) * np.exp(-t * 2.4)
    burst = lp(noise(d), 40) * np.exp(-t * 22) * 0.7
    return norm(sub + burst)


def glitch():
    base = noise(0.03) * np.exp(-tt(0.03) * 120) + 0.6 * np.sin(2 * np.pi * 1800 * tt(0.03)) * np.exp(-tt(0.03) * 90)
    out = np.zeros(int(0.22 * SR))
    for k in range(4):
        step = 1.0 + 0.25 * k
        idx = (np.arange(int(len(base) / step)) * step).astype(int)
        seg = base[idx] * (0.9 - 0.18 * k)
        i = int(k * 0.045 * SR)
        out[i:i + len(seg)] += seg
    return norm(out)


def latch():
    out = np.zeros(int(0.12 * SR))
    c1 = hp(noise(0.012), 0.85) * np.exp(-tt(0.012) * 700)
    c2 = hp(noise(0.012), 0.85) * np.exp(-tt(0.012) * 700) * 0.6
    out[:len(c1)] += c1
    i = int(0.014 * SR)
    out[i:i + len(c2)] += c2
    body = np.sin(2 * np.pi * 190 * tt(0.12)) * np.exp(-tt(0.12) * 60) * 0.7
    return norm(out + body)


def air(d=0.8):
    t = tt(d)
    return norm(lp(hp(noise(d), 0.7), 6) * np.sin(np.pi * np.clip(t / d, 0, 1)) ** 2)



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
    key_ = (kind, f, e.get("dur"), e.get("up"), e.get("n"))
    if key_ in cache:
        return cache[key_]
    table = {
        "pluck": lambda: pluck(f), "pop": lambda: pop(f), "bonk": lambda: bonk(f),
        "thump": thump, "key": key, "latch": latch, "glitch": glitch,
        "blip": lambda: blip(f), "blips": lambda: blips(e.get("n", 4)), "bell": lambda: bell(f),
        "boom": boom, "servo": lambda: servo(e.get("dur", 0.4)), "scan": lambda: scan(e.get("dur", 0.5)),
        "whoosh": lambda: whoosh(e.get("dur", 0.5), e.get("up", True)),
        "riser": lambda: riser(e.get("dur", 0.5)), "air": lambda: air(e.get("dur", 0.8)),
        "chord": chord_signal, "arp": arp_signal, "up2": up2_signal, "sparkle": sparkle_signal,
        "pop2": lambda: pop(f),
    }
    if kind not in table:
        raise SystemExit(f"unknown sound {kind}")
    cache[key_] = table[kind]()
    return cache[key_]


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
ir_len = int(1.6 * SR)
ir_t = np.arange(ir_len) / SR
ir = [np.concatenate([np.zeros(int(0.015 * SR)), lp(hp(rng.uniform(-1, 1, ir_len), 0.5), 3)[:ir_len - int(0.015 * SR)] * np.exp(-ir_t[:ir_len - int(0.015 * SR)] * 3.2)]) for _ in range(2)]
size = 1 << int(np.ceil(np.log2(N_TOTAL + ir_len)))
reverb = []
for ch in range(2):
    spectrum = np.fft.rfft(wet[ch], size) * np.fft.rfft(ir[ch], size)
    reverb.append(np.fft.irfft(spectrum, size)[:N_TOTAL] * 0.05)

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
tmp = pathlib.Path(tempfile.mkdtemp(prefix="rabbit-mix8-")) / "raw.wav"
with wave.open(str(tmp), "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((out * 32767).astype("<i2").tobytes())
final = sys.argv[1]
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-af",
                f"loudnorm=I=-16:TP=-1.5:LRA=8,afade=t=out:st={total - 1.2}:d=1.2", "-ar", str(SR), final], check=True)
print("mixed", final, "events", len(events))
