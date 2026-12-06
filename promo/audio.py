"""Synthesize the promo soundtrack (sound effects + music) from the shared cue sheet.

Everything is generated here, so there are no third-party licences to clear.

    python promo/audio.py            -> promo/build/audio.wav
"""
import json
import re
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

HERE = Path(__file__).resolve().parent
SR = 48000
RNG = np.random.default_rng(7)
C = json.loads(re.search(r"=\s*(\{.*\})", (HERE / "cues.js").read_text(encoding="utf-8"), re.S).group(1))
END = C["end"]
N = int(SR * (END + 0.5))
sfx = np.zeros((N, 2))
mus = np.zeros((N, 2))
send = np.zeros((N, 2))  # reverb send


# ---------------- helpers ----------------
def tvec(dur):
    return np.arange(int(dur * SR)) / SR


def filt(x, f, kind="low", order=2):
    return sosfilt(butter(order, f, btype=kind, fs=SR, output="sos"), x)


def osc(freq, dur, kind="sine"):
    n = int(dur * SR)
    f = np.broadcast_to(np.asarray(freq, dtype=float), (n,)) if np.ndim(freq) == 0 else np.asarray(freq)[:n]
    ph = np.cumsum(f) / SR
    if kind == "sine":
        return np.sin(2 * np.pi * ph)
    if kind == "saw":
        return 2 * (ph % 1.0) - 1
    if kind == "square":
        return np.sign(np.sin(2 * np.pi * ph))
    if kind == "tri":
        return 2 * np.abs(2 * (ph % 1.0) - 1) - 1
    raise ValueError(kind)


def noise(dur):
    return RNG.standard_normal(int(dur * SR))


def expenv(dur, tau, attack=0.002):
    t = tvec(dur)
    return np.minimum(1, t / max(attack, 1e-4)) * np.exp(-t / tau)


def fade(x, a=0.01, r=0.05):
    n = len(x)
    e = np.ones(n)
    na, nr = min(n, int(a * SR)), min(n, int(r * SR))
    if na:
        e[:na] = np.linspace(0, 1, na)
    if nr:
        e[-nr:] *= np.linspace(1, 0, nr)
    return x * e


def put(bus, t, sig, gain=1.0, pan=0.0, rev=0.0):
    if sig.ndim == 1:
        l, r = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
        sig = np.stack([sig * l * 1.414, sig * r * 1.414], axis=1)
    i = int(t * SR)
    if i >= N or i + len(sig) <= 0:
        return
    j = min(N, i + len(sig))
    s0 = max(0, -i)
    bus[max(i, 0):j] += sig[s0:j - i] * gain
    if rev:
        send[max(i, 0):j] += sig[s0:j - i] * gain * rev


# ---------------- sound effects ----------------
def buzz(t0):
    """Phone vibrating on a wooden desk: two pulses."""
    for k, start in enumerate((0, 0.56)):
        d = 0.36
        tt = tvec(d)
        motor = np.tanh(3 * osc(158 + 6 * np.sin(2 * np.pi * 7 * tt), d))
        rattle = filt(noise(d), [700, 3500], "band") * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 158 * tt)))
        body = filt(motor, 900) * 0.7 + rattle * 0.12
        put(sfx, t0 + start, fade(body, 0.01, 0.04), 0.55, -0.1, 0.05)


def ding(t0, notes=(1568.0, 2093.0), gain=0.32):
    for i, f in enumerate(notes):
        d = 1.4
        s = osc(f, d) * expenv(d, 0.45) + 0.25 * osc(f * 2.01, d) * expenv(d, 0.18)
        put(sfx, t0 + i * 0.09, s, gain, 0.15, 0.35)


def boom(t0, gain=0.9, low=34, high=95, tau=0.9):
    d = 2.6
    tt = tvec(d)
    f = low + (high - low) * np.exp(-tt / 0.18)
    s = osc(f, d) * expenv(d, tau, 0.004)
    s += filt(noise(d), 500) * expenv(d, 0.06) * 0.6
    put(sfx, t0, np.tanh(1.6 * s), gain, 0, 0.3)


def whoosh(t0, dur=0.7, gain=0.28, lo=300, hi=4000, rev=0.2):
    n = noise(dur)
    tt = tvec(dur)
    out = np.zeros_like(n)
    seg = 480
    for k in range(0, len(n), seg):  # sweep a band-pass across the burst
        p = k / len(n)
        fc = lo * (hi / lo) ** p
        out[k:k + seg] = filt(n[max(0, k - 2000):k + seg], [fc * 0.6, min(fc * 1.6, SR / 2 - 100)], "band")[-len(out[k:k + seg]):]
    env = np.sin(np.pi * np.clip(tt / dur, 0, 1)) ** 2
    put(sfx, t0, out * env, gain, 0, rev)


def key_click(t0, gain=0.22):
    d = 0.05
    s = filt(noise(d), [1800, 7000], "band") * expenv(d, 0.006) + 0.6 * osc(210, d) * expenv(d, 0.012)
    put(sfx, t0, s, gain * (0.8 + 0.4 * RNG.random()), RNG.uniform(-0.2, 0.2), 0.04)


def ui_click(t0, gain=0.35):
    d = 0.08
    s = osc(2400, d) * expenv(d, 0.008) + filt(noise(d), 3000, "high") * expenv(d, 0.004) * 0.5
    put(sfx, t0, s, gain, 0.1, 0.1)


def blip(t0, f=1200, gain=0.16, d=0.12):
    put(sfx, t0, osc(f, d, "tri") * expenv(d, 0.04), gain, 0.2, 0.2)


def glitch(t0, dur=0.35, gain=0.18):
    n = int(dur * SR)
    out = np.zeros(n)
    k = 0
    while k < n:
        L = int(RNG.uniform(0.008, 0.04) * SR)
        f = RNG.choice([180, 440, 900, 1760, 3100])
        seg = osc(f, L / SR, "square")[:max(0, min(L, n - k))]
        out[k:k + len(seg)] = seg * RNG.uniform(0.2, 1) * (RNG.random() > 0.3)
        k += L
    put(sfx, t0, filt(out, 6000) * fade(np.ones(n), 0.005, 0.05), gain, RNG.uniform(-0.4, 0.4), 0.1)


def impact(t0, gain=1.0, bright=True):
    boom(t0, 0.85 * gain)
    d = 2.5
    if bright:
        sh = sum(osc(f, d) * expenv(d, 0.9) for f in (2637, 3136, 3951, 5274)) / 4
        put(sfx, t0, sh, 0.12 * gain, 0, 0.6)
    put(sfx, t0, filt(noise(0.4), 3000, "high") * expenv(0.4, 0.05), 0.25 * gain, 0, 0.4)


def riser(t0, dur, gain=0.35, f0=120, f1=900):
    tt = tvec(dur)
    f = f0 * (f1 / f0) ** (tt / dur)
    s = osc(f, dur, "saw") * 0.4 + osc(f * 1.5, dur, "saw") * 0.25
    s = filt(s, 2500) + filt(noise(dur), 1500, "high") * (tt / dur) * 0.8
    put(sfx, t0, s * (tt / dur) ** 2.2, gain, 0, 0.25)


def tick(t0, gain=0.12, f=3200):
    d = 0.03
    put(sfx, t0, osc(f, d) * expenv(d, 0.004), gain, 0.25, 0.05)


# ---- cold open ----
room = filt(noise(C["cut_black"]), 300) * 0.05
put(sfx, 0, fade(room, 0.5, 0.01), 1.0)
buzz(C["buzz1"])
ding(C["ding"])
put(sfx, C["buzz1"] - 0.02, filt(noise(0.6), 200) * expenv(0.6, 0.08), 0.3)
impact(C["never"], 0.75, bright=False)

# drone bed, growing until the hard cut to black
d = C["cut_black"]
tt = tvec(d)
drone = (osc(55, d) + 0.6 * osc(55.4, d) + 0.35 * osc(82.4, d) + 0.25 * osc(110.3, d, "saw"))
drone = filt(drone, 500) * (0.25 + 0.75 * (tt / d) ** 1.5)
wind = filt(noise(d), [80, 600], "band") * (0.4 + 0.6 * np.sin(2 * np.pi * 0.11 * tt) ** 2)
bed = (drone * 0.25 + wind * 0.08) * np.minimum(1, tt / 2.0)
bed[int((C["rewind"]) * SR):int((C["chat"]) * SR)] *= 0.25
put(sfx, 0, bed, 0.6)

# rewind: tape spun backwards
dur = C["chat"] - C["rewind"]
tt = tvec(dur)
wf = 260 + 1400 * (tt / dur) ** 1.4 + 80 * np.sin(2 * np.pi * 13 * tt)
tape = osc(wf, dur, "saw") * 0.3 + filt(noise(dur), [800, 5000], "band") * 0.5
put(sfx, C["rewind"], fade(filt(tape, 5000), 0.05, 0.08), 0.32, 0, 0.1)
ui_click(C["chat"] - 0.02, 0.5)

# chat typing
ask = "Find me running shoes under $120."
for i in range(len(ask)):
    key_click(C["type_start"] + (C["type_end"] - C["type_start"]) * i / len(ask) + RNG.uniform(-0.015, 0.015))
whoosh(C["send"] - 0.05, 0.35, 0.18, 800, 5000, 0.1)
blip(C["reply"] + 0.7, 880, 0.12)
blip(C["tool"], 660, 0.1)
whoosh(C["browser"] - 0.1, 0.5, 0.15, 400, 3000)

# heartbeat-like sub pulses through the trap
t = C["browser"]
while t < C["cut_black"] - 0.3:
    p = (t - C["browser"]) / (C["cut_black"] - C["browser"])
    d = 0.5
    tt = tvec(d)
    thump = osc(48 + 40 * np.exp(-tt / 0.05), d) * expenv(d, 0.16)
    put(sfx, t, thump, 0.35 + 0.35 * p)
    put(sfx, t + 0.22, thump * 0.6, 0.35 + 0.35 * p)
    t += 0.95 - 0.35 * p

# x-ray sweep and the reveal
dur = C["xray_end"] - C["xray"] + 0.3
tt = tvec(dur)
hum = osc(120, dur, "saw") * (0.5 + 0.5 * np.sin(2 * np.pi * 9 * tt))
scan = filt(hum, 900) * 0.5 + filt(noise(dur), [2000, 9000], "band") * 0.25
put(sfx, C["xray"] - 0.1, fade(scan, 0.1, 0.2), 0.3, 0, 0.2)
whoosh(C["xray"] - 0.1, dur, 0.22, 300, 6000)
glitch(C["xray"] + 1.7, 0.3, 0.22)
boom(C["xray"] + 1.75, 0.55, 40, 120, 0.5)
whoosh(C["zoom_hidden"], 1.3, 0.2, 200, 2000)

# the agent goes rogue
whoosh(C["agent"] - 0.6, 0.9, 0.16, 300, 2500)
for k, tt0 in enumerate([C["agent"] + 0.3, C["agent"] + 0.75, C["purchase"], C["purchase"] + 1.6]):
    blip(tt0, [1320, 990, 520, 520][k], 0.16)
t = C["purchase"] + 0.1
while t < C["alert_flash"]:
    d = 0.22
    a = osc(880 if int((t - C["purchase"]) * 4) % 2 == 0 else 660, d, "square")
    put(sfx, t, filt(a, 2500) * expenv(d, 0.12), 0.07 + 0.06 * (t - C["purchase"]) / 3.5, 0.3, 0.2)
    t += 0.5
for k in range(5):
    glitch(C["purchase"] + 2.2 + k * 0.29, 0.18, 0.14)
riser(C["purchase"] + 0.6, C["cut_black"] - C["purchase"] - 0.6, 0.3)
impact(C["alert_flash"], 0.7, bright=False)
buzz(C["alert_flash"])
ding(C["alert_flash"] + 0.12, gain=0.28)

# hard silence at the cut; two low card hits
sfx[int(C["cut_black"] * SR):int((C["cut_black"] + 0.02) * SR)] *= np.linspace(1, 0, int(0.02 * SR))[:, None]
sfx[int((C["cut_black"] + 0.02) * SR):int(C["card1"] * SR) - 1] = 0
for t0 in (C["card1"], C["card2"]):
    boom(t0, 0.45, 32, 70, 0.7)

# brand reveal
dur = 1.5
tt = tvec(dur)
swell = filt(noise(dur), 2500, "high") * (tt / dur) ** 3
put(sfx, C["logo"] + 0.85 - dur, swell, 0.3, 0, 0.5)
impact(C["logo"] + 0.85, 1.0)
whoosh(C["logo"] + 1.55, 1.2, 0.12, 1500, 9000, 0.5)

# product section
for k in ("scanner", "pipeline", "decisions", "report", "measure", "cols", "hijack", "fail", "close"):
    whoosh(C[k] - 0.35, 0.7, 0.16, 250, 3500, 0.25)
for i in range(32):
    key_click(C["type2_start"] + (C["type2_end"] - C["type2_start"]) * i / 32 + RNG.uniform(-0.01, 0.01), 0.18)
ui_click(C["click"], 0.45)
blip(C["console"] + 0.1, 1760, 0.08)
for i in range(4):  # the console logs "[ ok ]" lines
    blip(C["console"] + 0.6 + i * 0.55, 1980, 0.06, 0.06)
for k, f in (("dec1", 660), ("dec2", 520), ("dec3", 310)):
    boom(C[k] + 0.05, 0.5, 40, 110, 0.4)
    put(sfx, C[k] + 0.05, osc(f, 0.9, "tri") * expenv(0.9, 0.25), 0.12, 0, 0.4)
glitch(C["blocked_zoom"] + 1.2, 0.12, 0.1)
blip(C["blocked_zoom"] + 1.2, 440, 0.12, 0.2)

# counters tick as the numbers climb
def ticks(t0, length, total, step, ease_tau=0.25):
    seen = -1
    for i in range(int(length * 200)):
        tt0 = i / 200
        p = 1 - 2 ** (-10 * tt0 / length)
        v = int(total * p / step)
        if v != seen:
            seen = v
            tick(t0 + tt0, 0.08, 2600 + 15 * v)
ticks(C["count1"], 1.5, 97.3, 5)
ticks(C["count2"], 1.2, 1.0, 0.1)
for k in range(6):
    tick(C["hijack"] + 0.7 + k * 0.09, 0.05, 1400)
for i, f in enumerate((1046.5, 1318.5, 1568.0, 2093.0)):  # "zero": a small bright arpeggio
    put(sfx, C["zero"] + 0.05 + i * 0.07, osc(f, 1.0) * expenv(1.0, 0.35), 0.09, 0.1, 0.5)

# close and end card
ding(C["notify"], (987.8, 1318.5), 0.22)
impact(C["endcard"] + 0.2, 0.8)

# ---------------- music ----------------
BPM = 120
BEAT = 60 / BPM
G0 = C["logo"] + 0.85            # first downbeat: the logo lands
MEND = C["end"] - 0.2
PROG = [(110.0, [220.0, 261.63, 329.63]),      # Am
        (87.31, [174.61, 220.0, 261.63]),      # F
        (130.81, [196.0, 261.63, 329.63]),     # C
        (98.0, [196.0, 246.94, 293.66])]       # G
DRUMS_ON = [(C["scanner"] + 0.45, C["fail"] + 0.25), (C["close"] + 0.25, C["endcard"] + 0.25)]
CLAP_ON = [(C["pipeline"] + 0.45, C["fail"] + 0.25), (C["close"] + 0.25, C["endcard"] + 0.25)]
ARP_ON = [(C["console"] + 0.2, C["endcard"] + 0.25)]


def on(t, spans):
    return any(a <= t < b for a, b in spans)


KICK = np.tanh(1.5 * (osc(46 + 120 * np.exp(-tvec(0.4) / 0.03), 0.4) * expenv(0.4, 0.22)))
KICK[:240] += filt(noise(0.005), 2500, "high") * 0.3
HAT = filt(noise(0.06), 7500, "high") * expenv(0.06, 0.012)
OHAT = filt(noise(0.3), 7000, "high") * expenv(0.3, 0.09)
CLAP = sum(np.pad(filt(noise(0.25), [900, 5000], "band") * expenv(0.25, 0.07), (int(k * 0.011 * SR), 0))[:int(0.25 * SR)]
           for k in range(3)) + 0.5 * osc(190, 0.25) * expenv(0.25, 0.05)

kick_times = []
beat = 0
while G0 + beat * BEAT < MEND:
    t = G0 + beat * BEAT
    bar = beat // 4
    root, chord = PROG[bar % 4]
    in_fail = C["fail"] + 0.25 <= t < C["close"] + 0.25
    if on(t, DRUMS_ON):
        put(mus, t, KICK, 0.55)
        kick_times.append(t)
        put(mus, t + BEAT / 2, OHAT if on(t, CLAP_ON) else HAT, 0.10, 0.25)
        put(mus, t, HAT, 0.07, -0.2)
        if beat % 2 == 1 and on(t, CLAP_ON):
            put(mus, t, CLAP, 0.22, 0, 0.25)
    # bass: 8ths once the drums run, long notes otherwise
    if on(t, DRUMS_ON):
        for h in range(2):
            d = BEAT / 2
            s = filt(osc(root, d, "saw") + 0.5 * osc(root / 2, d, "sine"), 420) * fade(np.ones(int(d * SR)), 0.004, 0.05)
            put(mus, t + h * d, s, 0.2)
    elif beat % 4 == 0 and t < C["endcard"]:
        d = 4 * BEAT
        s = filt(osc(root, d, "saw") * 0.6 + osc(root / 2, d), 300) * fade(np.ones(int(d * SR)), 0.2, 0.4)
        put(mus, t, s, 0.14 if not in_fail else 0.1)
    # pad: one chord per bar
    if beat % 4 == 0 and t < C["endcard"]:
        d = 4 * BEAT + 0.6
        pad = np.zeros((int(d * SR), 2))
        for f in chord:
            for det, pan in ((-0.004, -0.6), (0.0, 0.0), (0.004, 0.6)):
                v = osc(f * (1 + det), d, "saw")
                pad[:, 0] += v * np.cos((pan + 1) * np.pi / 4)
                pad[:, 1] += v * np.sin((pan + 1) * np.pi / 4)
        cutoff = 900 if in_fail else 1700
        pad = np.stack([filt(pad[:, 0], cutoff), filt(pad[:, 1], cutoff)], 1)
        env = fade(np.ones(len(pad)), 0.35, 0.7)
        put(mus, t, pad * env[:, None] / 9, 0.55, rev=0.35)
    # arpeggio: 16ths over chord tones
    if on(t, ARP_ON) and not in_fail:
        notes = [chord[0] * 2, chord[1] * 2, chord[2] * 2, chord[1] * 2, chord[2] * 2, chord[0] * 4, chord[2] * 2, chord[1] * 2]
        for s16 in range(4):
            f = notes[(beat * 4 + s16) % 8]
            d = 0.22
            pl = (osc(f, d) + 0.3 * osc(f * 3, d)) * expenv(d, 0.09)
            put(mus, t + s16 * BEAT / 4, pl, 0.05, 0.35 * (1 if s16 % 2 else -1), 0.3)
    beat += 1

# final chord on the end card, ringing out
t = C["endcard"] + 0.2
d = C["end"] - t + 0.4
fin = np.zeros((int(d * SR), 2))
for f in (130.81, 196.0, 261.63, 329.63, 392.0, 523.25):
    for det, pan in ((-0.003, -0.5), (0.003, 0.5)):
        v = osc(f * (1 + det), d, "saw")
        fin[:, 0] += v * np.cos((pan + 1) * np.pi / 4)
        fin[:, 1] += v * np.sin((pan + 1) * np.pi / 4)
fin = np.stack([filt(fin[:, 0], 1400), filt(fin[:, 1], 1400)], 1) * fade(np.ones(len(fin)), 0.05, d * 0.7)[:, None] / 10
put(mus, t, fin, 0.6, rev=0.4)
put(mus, t, filt(osc(65.41, d, "saw"), 250) * fade(np.ones(int(d * SR)), 0.02, d * 0.7), 0.25)

# sidechain: duck the music under each kick
duck = np.ones(N)
for kt in kick_times:
    i = int(kt * SR)
    L = int(0.25 * SR)
    seg = 1 - 0.45 * np.exp(-np.arange(L) / (0.07 * SR))
    duck[i:i + L] = np.minimum(duck[i:i + L], seg[:max(0, min(L, N - i))])
mus *= duck[:, None]

# ---------------- mix ----------------
ir_len = int(2.2 * SR)
ir_t = np.arange(ir_len) / SR
ir = np.stack([RNG.standard_normal(ir_len), RNG.standard_normal(ir_len)], 1) * np.exp(-ir_t / 0.55)[:, None]
ir[:, 0] = filt(ir[:, 0], 5000)
ir[:, 1] = filt(ir[:, 1], 5000)
ir /= np.sqrt((ir ** 2).sum(0))
wet = np.stack([fftconvolve(send[:, 0], ir[:, 0])[:N], fftconvolve(send[:, 1], ir[:, 1])[:N]], 1)
# keep the hard cut to black truly silent
wet[int(C["cut_black"] * SR):int((C["card1"] - 0.01) * SR)] *= 0.0

mix = sfx * 1.0 + mus * 0.9 + wet * 0.35
mix = np.stack([filt(mix[:, 0], 28, "high"), filt(mix[:, 1], 28, "high")], 1)
mix = np.tanh(mix * 1.4) / np.tanh(1.4)
mix *= 0.89 / np.max(np.abs(mix))
tail = int(1.0 * SR)
mix[-tail:] *= np.linspace(1, 0, tail)[:, None]

out = HERE / "build" / "audio.wav"
out.parent.mkdir(parents=True, exist_ok=True)
pcm = (np.clip(mix, -1, 1) * 32767).astype("<i2")
with wave.open(str(out), "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print("wrote", out, f"{len(mix) / SR:.1f}s")
