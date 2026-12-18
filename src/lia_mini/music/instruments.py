"""More M-1 instruments, each a small physical or spectral model (no samples).

guitar   steel-string acoustic: Karplus-Strong string, pluck position comb,
         pick noise, wooden body resonances
eguitar  electric: string + pickup tone + tube-style saturation + cabinet
nylon    classical guitar: warmer, softer string
harp     long-ringing plucked string
flute    breath-driven tone: few harmonics, breath noise locked to the
         harmonics, chiff attack, delayed vibrato
violin / cello  bowed string: sawtooth-like Helmholtz motion through a body
         resonance filter, bow noise, vibrato
epiano   tine electric piano (two-operator FM with decaying index, tremolo)
organ    drawbar organ with rotary-speaker motion
marimba / vibes  struck bars with their real partial ratios
brass    trumpet-like: brightness rises with loudness, lip scoop
lead     detuned saw synth through a moving low-pass
choir    "aah" voices: harmonics shaped by vowel formants, ensemble
bells    inharmonic struck bell
clap, tom, shaker, ride, kick808  extra percussion
"""
from __future__ import annotations

import numpy as np

SR = 44100


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def _env(n, a, d, s, r, dur):
    t = np.arange(n) / SR
    e = np.where(t < a, t / max(a, 1e-4), s + (1 - s) * np.exp(-(t - a) / max(d, 1e-3)))
    return e * np.clip((dur + r - t) / max(r, 1e-3), 0, 1)


def _fft_filter(x, gain_fn):
    N = 1 << (len(x) - 1).bit_length()
    X = np.fft.rfft(x, N)
    f = np.fft.rfftfreq(N, 1 / SR)
    return np.fft.irfft(X * gain_fn(f), N)[:len(x)]


def _peaks(f, peaks):
    g = np.zeros_like(f)
    for fc, bw, a in peaks:
        g += a / (1 + ((f - fc) / (bw / 2)) ** 2)
    return g


def _ks(f, n, rng, decay_s=3.0, bright=0.5, pos=0.18):
    """Karplus-Strong string, vectorised one period at a time."""
    P = max(2, int(round(SR / f)))
    buf = rng.uniform(-1, 1, P)
    # pluck position: comb notch, and a softer/brighter excitation
    k = max(1, int(pos * P))
    buf = buf - np.roll(buf, k)
    sm = max(1, int(1 + (1 - bright) * 6))
    buf = np.convolve(buf, np.ones(sm) / sm, "same")
    loss = 10 ** (-3 / (decay_s * f))          # -60 dB after decay_s seconds
    a = 0.5 + 0.45 * bright                    # loop low-pass weight
    out = np.zeros(n)
    cur = buf
    for i in range(0, n, P):
        L = min(P, n - i)
        out[i:i + L] = cur[:L]
        cur = loss * (a * cur + (1 - a) * np.roll(cur, 1))
    return out


_BODY = [(100, 40, 1.0), (205, 60, 0.8), (390, 120, 0.5), (560, 160, 0.35), (1100, 500, 0.2), (2600, 1500, 0.12)]


def guitar(m, dur, vel=0.7, rng=None):
    rng = rng or np.random.default_rng(int(m * 13))
    f = hz(m)
    n = int((dur + 1.2) * SR)
    s = _ks(f, n, rng, decay_s=2.0 + 140 / f, bright=0.45 + 0.4 * vel, pos=0.14)
    t = np.arange(n) / SR
    pick = rng.standard_normal(n) * np.exp(-t * 600) * 0.3 * vel
    s = s + pick
    s = _fft_filter(s, lambda fr: 0.35 + _peaks(fr, _BODY) * 0.9)
    s *= np.clip((dur + 0.25 - t) / 0.25, 0, 1)    # fret hand releases
    return s * 0.32 * (0.3 + 0.7 * vel)


def nylon(m, dur, vel=0.7, rng=None):
    rng = rng or np.random.default_rng(int(m * 17))
    f = hz(m)
    n = int((dur + 1.2) * SR)
    s = _ks(f, n, rng, decay_s=1.6 + 90 / f, bright=0.25 + 0.3 * vel, pos=0.2)
    s = _fft_filter(s, lambda fr: (0.3 + _peaks(fr, _BODY)) / (1 + (fr / 3500) ** 2))
    t = np.arange(n) / SR
    return s * 0.38 * (0.3 + 0.7 * vel) * np.clip((dur + 0.3 - t) / 0.3, 0, 1)


def harp(m, dur, vel=0.7, rng=None):
    rng = rng or np.random.default_rng(int(m * 19))
    f = hz(m)
    n = int((dur + 3.0) * SR)
    s = _ks(f, n, rng, decay_s=4.0 + 200 / f, bright=0.35, pos=0.5)
    s = _fft_filter(s, lambda fr: 1 / (1 + (fr / 4500) ** 2))
    return s * 0.3 * (0.3 + 0.7 * vel)


def eguitar(m, dur, vel=0.7, rng=None, drive=3.0):
    rng = rng or np.random.default_rng(int(m * 23))
    f = hz(m)
    n = int((dur + 0.6) * SR)
    s = _ks(f, n, rng, decay_s=5.0, bright=0.7, pos=0.1)
    s = _fft_filter(s, lambda fr: _peaks(fr, [(2400, 2000, 1.0)]) + 0.4)   # pickup
    s = np.tanh(drive * s / (np.abs(s).max() + 1e-9)) / np.tanh(drive)
    s = _fft_filter(s, lambda fr: (1 / (1 + (fr / 4200) ** 4)) * (1 + 0.6 * _peaks(fr, [(1500, 900, 1)])) * (fr > 80))
    t = np.arange(n) / SR
    return s * 0.2 * (0.4 + 0.6 * vel) * np.clip((dur + 0.08 - t) / 0.08, 0, 1)


def flute(m, dur, vel=0.6, rng=None):
    rng = rng or np.random.default_rng(int(m * 29))
    f = hz(m)
    n = int((dur + 0.25) * SR)
    t = np.arange(n) / SR
    vib = 1 + 0.006 * np.sin(2 * np.pi * 5.0 * t) * np.clip((t - 0.25) / 0.4, 0, 1)
    scoop = 1 - 0.012 * np.exp(-t * 30)
    ph = 2 * np.pi * np.cumsum(f * vib * scoop) / SR
    tone = np.sin(ph) + 0.28 * np.sin(2 * ph + 0.3) + 0.09 * np.sin(3 * ph + 1.1) + 0.03 * np.sin(4 * ph)
    # breath noise, concentrated near the harmonics
    nz = rng.standard_normal(n)
    nz = _fft_filter(nz, lambda fr: 0.02 / (1 + (fr / 5000) ** 2) + 0.9 * sum(
        1 / (1 + ((fr - h * f) / (0.06 * h * f)) ** 2) / h for h in (1, 2, 3)))
    nz /= np.sqrt(np.mean(nz ** 2)) + 1e-9
    amp = _env(n, 0.07, 0.3, 0.85, 0.12, dur) * (1 + 0.04 * np.sin(2 * np.pi * 5.0 * t))
    chiff = rng.standard_normal(n) * np.exp(-t * 60) * 0.35
    return (tone * 0.55 + nz * (0.035 + 0.02 * (1 - vel)) + chiff * 0.4) * amp * 0.28 * (0.4 + 0.6 * vel)


def _bowed(m, dur, vel, rng, body, vib_rate=5.6, vib_depth=0.007, attack=0.12):
    f = hz(m)
    n = int((dur + 0.35) * SR)
    t = np.arange(n) / SR
    vib = 1 + vib_depth * np.sin(2 * np.pi * vib_rate * t + rng.uniform(0, 6)) * np.clip((t - 0.2) / 0.3, 0, 1)
    ph = 2 * np.pi * np.cumsum(f * vib) / SR
    nh = int(min(40, 12000 / f))
    s = np.zeros(n)
    for h in range(1, nh + 1):
        s += np.sin(h * ph + rng.uniform(0, 6)) / h          # Helmholtz (saw-like)
    bow = rng.standard_normal(n) * 0.015
    s = _fft_filter(s + bow, lambda fr: (0.15 + _peaks(fr, body)) / (1 + (fr / 6000) ** 2))
    s /= np.abs(s).max() + 1e-9
    return s * _env(n, attack, 0.4, 0.9, 0.25, dur)


def violin(m, dur, vel=0.6, rng=None):
    rng = rng or np.random.default_rng(int(m * 31))
    body = [(280, 80, 0.8), (460, 120, 1.0), (1000, 300, 0.6), (2600, 900, 0.8), (3500, 1200, 0.4)]
    return _bowed(m, dur, vel, rng, body) * 0.22 * (0.4 + 0.6 * vel)


def cello(m, dur, vel=0.6, rng=None):
    rng = rng or np.random.default_rng(int(m * 37))
    body = [(110, 40, 0.8), (210, 70, 1.0), (500, 200, 0.6), (1200, 600, 0.4), (2400, 1000, 0.2)]
    return _bowed(m, dur, vel, rng, body, vib_rate=5.2, vib_depth=0.006, attack=0.15) * 0.26 * (0.4 + 0.6 * vel)


def epiano(m, dur, vel=0.6, rng=None):
    f = hz(m)
    n = int((dur + 1.5) * SR)
    t = np.arange(n) / SR
    idx = (1.2 + 2.5 * vel) * np.exp(-t * 3.0)
    mod = np.sin(2 * np.pi * f * t)
    car = np.sin(2 * np.pi * f * t + idx * mod)
    tine = 0.25 * vel * np.sin(2 * np.pi * f * 14.0 * t) * np.exp(-t * 40)
    amp = np.exp(-t * (0.9 + f / 900)) * np.clip((dur + 0.3 - t) / 0.3, 0, 1)
    trem = 1 + 0.12 * np.sin(2 * np.pi * 4.5 * t)
    return (car + tine) * amp * trem * np.minimum(1, t * 600) * 0.22 * (0.3 + 0.7 * vel)


def organ(m, dur, vel=0.6, rng=None):
    f = hz(m)
    n = int((dur + 0.15) * SR)
    t = np.arange(n) / SR
    rot = 2 * np.pi * 6.2 * t
    s = 0
    for ratio, a in ((0.5, 0.6), (1, 1.0), (1.5, 0.5), (2, 0.6), (3, 0.3), (4, 0.25)):
        s = s + a * np.sin(2 * np.pi * f * ratio * t + 0.002 * f * ratio * np.sin(rot) / 6.2)
    click = np.random.default_rng(int(m)).standard_normal(n) * np.exp(-t * 400) * 0.2
    am = 1 + 0.18 * np.sin(rot)
    return (s * am + click) * _env(n, 0.008, 0.1, 1.0, 0.06, dur) * 0.09 * (0.5 + 0.5 * vel)


def _modal(m, dur, vel, ratios, decays, amps, tail=1.5):
    f = hz(m)
    n = int((dur + tail) * SR)
    t = np.arange(n) / SR
    s = np.zeros(n)
    for r, d, a in zip(ratios, decays, amps):
        if f * r < SR / 2.2:
            s += a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * d * (1 + f / 1500))
    return s * np.minimum(1, t * 2000)


def marimba(m, dur, vel=0.7, rng=None):
    return _modal(m, dur, vel, (1, 3.93, 9.24), (3.0, 12, 30), (1, 0.35 * vel, 0.12 * vel)) * 0.3 * (0.3 + 0.7 * vel)


def vibes(m, dur, vel=0.6, rng=None):
    s = _modal(m, dur, vel, (1, 4.0, 10.0), (0.7, 5, 20), (1, 0.25, 0.06), tail=3.0)
    t = np.arange(len(s)) / SR
    return s * (1 + 0.35 * np.sin(2 * np.pi * 5.5 * t)) * 0.22 * (0.3 + 0.7 * vel)


def bells(m, dur, vel=0.6, rng=None):
    return _modal(m, dur, vel, (0.5, 1, 1.19, 1.56, 2.0, 2.51, 2.66, 3.01),
                  (0.6, 0.8, 1.2, 1.5, 2.0, 2.6, 3.0, 3.5), (0.4, 1, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15), tail=4.0) * 0.16 * (0.3 + 0.7 * vel)


def brass(m, dur, vel=0.7, rng=None):
    f = hz(m)
    n = int((dur + 0.2) * SR)
    t = np.arange(n) / SR
    env = _env(n, 0.05, 0.25, 0.8, 0.12, dur)
    scoop = 1 - 0.02 * np.exp(-t * 25)
    vib = 1 + 0.004 * np.sin(2 * np.pi * 5.3 * t) * np.clip((t - 0.3) / 0.3, 0, 1)
    ph = 2 * np.pi * np.cumsum(f * scoop * vib) / SR
    nh = int(min(30, 10000 / f))
    s = np.zeros(n)
    bright = (0.25 + 0.75 * vel) * env
    for h in range(1, nh + 1):
        s += np.sin(h * ph) * bright ** (h * 0.45) / h ** 0.6
    s = _fft_filter(s, lambda fr: 0.3 + _peaks(fr, [(1200, 900, 1.0), (2500, 1200, 0.5)]))
    s /= np.abs(s).max() + 1e-9
    return s * env * 0.2 * (0.4 + 0.6 * vel)


def lead(m, dur, vel=0.6, rng=None):
    f = hz(m)
    n = int((dur + 0.25) * SR)
    t = np.arange(n) / SR
    s = 0
    for det in (-12, -4, 5, 11):
        s = s + 2 * ((f * 2 ** (det / 1200) * t + det * 0.1) % 1.0) - 1
    env = _env(n, 0.01, 0.3, 0.7, 0.2, dur)
    # filter sweep: crossfade a bright and a dark copy as the envelope decays
    bright = _fft_filter(s, lambda fr: 1 / (1 + (fr / (900 + 5000 * vel)) ** 4))
    dark = _fft_filter(s, lambda fr: 1 / (1 + (fr / 700) ** 4))
    k = np.exp(-t * 2.5)
    out = bright * k + dark * (1 - k)
    return out * env * 0.12


def choir(m, dur, vel=0.6, rng=None):
    rng = rng or np.random.default_rng(int(m * 41))
    f = hz(m)
    n = int((dur + 0.6) * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    form = [(800, 120, 1.0), (1150, 140, 0.5), (2900, 300, 0.25), (3300, 300, 0.15)]   # "aah"
    for v in range(4):
        det = rng.uniform(-10, 10)
        vib = 1 + 0.005 * np.sin(2 * np.pi * rng.uniform(4.6, 5.6) * t + rng.uniform(0, 6))
        ph = 2 * np.pi * np.cumsum(f * 2 ** (det / 1200) * vib) / SR
        nh = int(min(40, 6000 / f))
        for h in range(1, nh + 1):
            fh = f * h
            g = 0.08 + sum(a / (1 + ((fh - fc) / bw) ** 2) for fc, bw, a in form)
            out += np.sin(h * ph + rng.uniform(0, 6)) * g / h ** 0.7
    return out / 4 * _env(n, 0.25, 0.4, 0.9, 0.5, dur) * 0.3 * (0.4 + 0.6 * vel)


# ------------------------------------------------------------------ percussion
def kick808(vel=1.0):
    n = int(0.9 * SR)
    t = np.arange(n) / SR
    fr = 45 + 70 * np.exp(-t * 35)
    return np.tanh(1.5 * np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t * 3.2)) * vel * 0.8


def clap(vel=0.8):
    n = int(0.3 * SR)
    t = np.arange(n) / SR
    nz = np.random.default_rng(8).standard_normal(n)
    nz = _fft_filter(nz, lambda fr: _peaks(fr, [(1200, 900, 1.0)]))
    env = sum(np.exp(-np.clip(t - d, 0, None) * 120) * (t >= d) for d in (0, 0.009, 0.019)) + 0.6 * np.exp(-t * 18)
    return nz / (np.abs(nz).max() + 1e-9) * env * 0.45 * vel


def tom(vel=0.8, pitch=110):
    n = int(0.6 * SR)
    t = np.arange(n) / SR
    fr = pitch * (1 + 0.5 * np.exp(-t * 20))
    return np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t * 6) * vel * 0.6


def shaker(vel=0.5):
    n = int(0.09 * SR)
    t = np.arange(n) / SR
    nz = np.diff(np.random.default_rng(9).standard_normal(n + 1))
    return nz * np.sin(np.pi * t / t[-1]) ** 2 * vel * 0.08


def ride(vel=0.5):
    s = _modal(84, 0.1, vel, (1, 1.47, 2.09, 2.56, 3.37, 4.11, 5.2), (2, 2.5, 3, 3.5, 4, 5, 6), (1, .8, .7, .6, .5, .4, .3), tail=1.5)
    t = np.arange(len(s)) / SR
    nz = np.diff(np.random.default_rng(10).standard_normal(len(s) + 1)) * np.exp(-t * 8) * 0.3
    return (s + nz) * 0.05 * vel
