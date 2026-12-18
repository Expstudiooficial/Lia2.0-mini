"""V-1: Lia mini's voice.  Text -> speech and lyrics+notes -> singing,
computed sample by sample from a physical model of the voice (no trained
weights, no recorded samples)."""
from __future__ import annotations

import os

import numpy as np

from .g2p import to_phrases
from .prosody import f0_contour, plan_speech
from .synth import SR, build_tracks, noise_parts, voiced
from .voices import VOICES, Voice, get_voice

from .sing import sing  # noqa: E402

__all__ = ["speak", "sing", "render_voice", "SR", "VOICES", "Voice", "get_voice"]


def _room(x, mix, seed=3):
    if mix <= 0:
        return x
    rng = np.random.default_rng(seed)
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-t / 0.07)
    # a few early reflections
    for d, g in ((0.011, 0.5), (0.017, 0.35), (0.023, 0.3), (0.031, 0.2)):
        ir[int(d * SR)] += g * 6
    ir[:int(0.004 * SR)] = 0
    lp = np.exp(-np.arange(40) / 6.0); lp /= lp.sum()
    ir = np.convolve(ir, lp)[:n]
    ir /= np.sqrt(np.sum(ir ** 2))
    m = len(x) + n
    nf = 1 << (m - 1).bit_length()
    wet = np.fft.irfft(np.fft.rfft(x, nf) * np.fft.rfft(ir, nf), nf)[:len(x)]
    return x + mix * wet


def _highpass(x, fc=70.0):
    a = np.exp(-2 * np.pi * fc / SR)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    h = (f / fc) ** 2 / (1 + (f / fc) ** 2)
    return np.fft.irfft(X * h, len(x))


def render_voice(segs, total, voice: Voice, f0_frames, seed=0, sing=False,
                 oq_track=None, tilt_track=None):
    tr = build_tracks(segs, total, voice, sing=sing, f0=f0_frames)
    v, gate = voiced(tr, f0_frames, voice, total, seed, oq_track, tilt_track)
    breath, fric, burst = noise_parts(tr, voice, total, gate, seed)
    av_s = np.interp(np.arange(len(v)) / SR, tr["t"], tr["AV"])
    ref = np.sqrt(np.mean(v[av_s > 0.7] ** 2)) if (av_s > 0.7).any() else 0.1
    x = v + ref * (0.32 * breath + 0.42 * fric + 1.3 * burst)
    x = _highpass(x, 60.0)
    x = _room(x, voice.room, seed)
    peak = np.max(np.abs(x)) + 1e-9
    x = np.tanh(1.2 * x / peak) / np.tanh(1.2) * 0.89
    return x


def speak(text: str, voice: str | Voice = "luna", seed: int = 0, rate: float | None = None,
          engine: str | None = None):
    """Speak English text.  Returns float mono audio at 44.1 kHz.

    engine: "code" = the physical V-1 voice (no neural network);
            "neural" = optional Kokoro neural voice (see voice/neural.py);
            "auto" (default) = neural when kokoro-onnx is installed, else code.
            The environment variable LIA_VOICE_ENGINE sets the default."""
    engine = (engine or os.environ.get("LIA_VOICE_ENGINE", "auto")).lower()
    if engine in ("neural", "auto"):
        from . import neural
        if neural.available():
            name = voice if isinstance(voice, str) else voice.name
            return neural.speak_neural(text, name, rate or 1.0)
        if engine == "neural":
            raise RuntimeError("neural voice not installed: pip install kokoro-onnx && python -m lia_mini voice-setup")
    v = get_voice(voice) if isinstance(voice, str) else voice
    if rate is not None:
        from dataclasses import replace
        v = replace(v, rate=rate)
    phrases = to_phrases(text)
    if not phrases:
        return np.zeros(int(0.3 * SR))
    segs, total = plan_speech(phrases, rate=v.rate, expressive=v.expressive, seed=seed)
    punct = {i: p for i, (_, p) in enumerate(phrases)}
    f0 = f0_contour(segs, total, v.base_f0, v.range_st, punct, seed=seed)
    return render_voice(segs, total, v, f0, seed)
