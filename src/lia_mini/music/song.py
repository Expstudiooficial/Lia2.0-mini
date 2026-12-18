"""Songs with a sung vocal: M-1 accompaniment + V-1 singing voice.

The vocal melody is composed from the lyrics: each lyric line becomes a
two- or four-bar phrase, rhythms come from the syllable count, strong beats
land on chord tones of the accompaniment, weak beats move by step, and the
phrase arcs up then resolves down to a long final note.
"""
from __future__ import annotations

import re

import numpy as np

from .engine import MAJOR, MINOR, NOTE, SR, STYLES, compose, fft_conv, render, reverb_ir

# rhythm cells in beats
_CELLS = {1: [[2.0]], 2: [[1, 1], [1.5, .5]], 3: [[1, .5, .5], [.5, .5, 1], [1, 1, 1]],
          4: [[.5, .5, .5, .5], [1, .5, .5, 1], [.5, .5, 1, 1]]}


def _rhythm(n_syl, beats, rng):
    """Durations for n_syl syllables in a phrase of `beats` beats; the last
    syllable is long and a breath rest closes the phrase."""
    if n_syl <= 0:
        return [], beats
    body_beats = beats - 2.0          # last note + rest
    durs = []
    remaining = n_syl - 1
    while remaining > 0:
        k = min(remaining, int(rng.choice([2, 3, 4]) if remaining > 4 else remaining))
        cell = list(_CELLS[min(k, 4)][int(rng.integers(len(_CELLS[min(k, 4)])))])
        durs += cell[:k]
        remaining -= k
    tot = sum(durs)
    if tot > body_beats and tot > 0:
        f = body_beats / tot
        durs = [max(0.25, round(d * f * 4) / 4) for d in durs]
    last = max(1.0, beats - sum(durs) - 0.5)
    durs.append(last)
    return durs, beats - sum(durs)


def compose_melody(lines, style, key, seed, low=60, high=76, lead_in_bars=2):
    from ..voice.sing import syllabify
    S = STYLES[style]
    rng = np.random.default_rng(seed + 101)
    scale = MINOR if S["minor"] else MAJOR
    root = NOTE[key]
    prog = S["prog"]
    beat = 60 / S["bpm"]
    pcs = [(root + s) % 12 for s in scale]

    def chord_pcs(bar):
        deg = prog[bar % len(prog)]
        return [(root + scale[(deg + k) % 7]) % 12 for k in (0, 2, 4)]

    def nearest(target, allowed):
        cands = [m for m in range(low - 2, high + 3) if m % 12 in allowed]
        return min(cands, key=lambda m: abs(m - target) + 0.01 * (m > target))

    notes = [(None, 4.0 * lead_in_bars)]
    bar = lead_in_bars
    mid = (low + high) // 2
    tonic = min((m for m in range(low, high + 1) if m % 12 == root), key=lambda m: abs(m - mid + 2))
    fifth = nearest(tonic + 7, [pcs[4]])
    prev = tonic
    for li, line in enumerate(lines):
        n = len(syllabify(line))
        beats = 8.0 if n <= 10 else 16.0
        durs, rest = _rhythm(n, beats, rng)
        t = 0.0
        start = nearest(tonic + (0 if li % 2 == 0 else 3), chord_pcs(bar))
        peak = start + int(rng.integers(4, 8)) + (2 if li % 4 == 2 else 0)
        goal = fifth if li % 2 == 0 else tonic          # half / full cadence
        if li == len(lines) - 1:
            goal = tonic
        run = 0
        for i, d in enumerate(durs):
            b = bar + int(t // 4)
            x = i / max(len(durs) - 1, 1)
            arch = start + (peak - start) * np.sin(np.pi * min(x / 0.75, 1.0) * 0.5) ** 1.2
            target = arch if x < 0.75 else peak + (goal - peak) * (x - 0.75) / 0.25
            strong = (t % 2.0) == 0.0 or d >= 1.0
            if i == len(durs) - 1:
                m = goal
            elif i == 0:
                m = start
            elif strong:
                m = nearest(target, chord_pcs(b))
            else:
                step = 1 if target >= prev else -1
                cands = [prev + step * k for k in (1, 2) if (prev + step * k) % 12 in pcs]
                m = cands[0] if cands else nearest(target, pcs)
            if m == prev:
                run += 1
                if run >= 2:
                    step = 1 if target >= prev else -1
                    cands = [prev + step * k for k in (1, 2) if (prev + step * k) % 12 in pcs]
                    m = cands[0] if cands else m
                    run = 0
            else:
                run = 0
            m = int(np.clip(m, low, high))
            notes.append((m, d))
            prev = m
            t += d
        if rest > 0:
            notes.append((None, rest))
        bar += int(beats // 4)
    return notes, bar


def song(lyrics: str, style="piano", key="C", voice="luna", seed=1):
    """Make a full song: instrumental + Luna (or another voice) singing the
    lyrics.  Returns (stereo audio, bpm)."""
    from ..voice import get_voice
    from ..voice.sing import sing
    v = get_voice(voice) if isinstance(voice, str) else voice
    lines = [l.strip() for l in re.split(r"[\n/]+", lyrics) if l.strip()]
    if len(lines) == 1:
        lines = [l.strip() for l in re.split(r"(?<=[,.!?])\s+", lines[0]) if l.strip()]
    low, high = (57, 74) if v.femininity > 0.5 else (45, 62)
    notes, end_bar = compose_melody(lines, style, key, seed, low, high)
    bars = end_bar + 2
    S = STYLES[style]
    ev, bpm, total = compose(style, key, bars, seed, melody=False)
    inst = render(ev, total, seed, lofi=(style == "lofi"))
    vocal = sing(" ".join(lines), notes, v, bpm=bpm, seed=seed, t_start=0.0)
    n = len(inst)
    voc = np.zeros(n)
    voc[:min(n, len(vocal))] = vocal[:n]
    # vocal bus: gentle presence lift, plate-ish reverb, slight stereo slap
    wet = fft_conv(np.stack([voc, voc], 1), reverb_ir(2.0, seed=9, damp=5000))[:n]
    d = int(0.018 * SR)
    vs = np.stack([voc, voc], 1)
    vs[d:, 1] = 0.85 * voc[d:] + 0.15 * voc[:-d]
    vrms = np.sqrt(np.mean(voc ** 2)) + 1e-9
    irms = np.sqrt(np.mean(inst ** 2)) + 1e-9
    g = 1.45 * irms / vrms
    # carve room for the voice in the accompaniment (1-4 kHz dip)
    spec = np.fft.rfft(inst, axis=0)
    fr = np.fft.rfftfreq(n, 1 / SR)
    spec *= (1 - 0.35 * np.exp(-0.5 * (np.log2(np.maximum(fr, 1) / 2200) / 0.8) ** 2))[:, None]
    inst = np.fft.irfft(spec, n, axis=0)
    mix = 0.8 * inst + g * (vs + 0.22 * wet / (np.abs(wet).max() + 1e-9) * np.abs(voc).max())
    mix = np.tanh(mix * 1.1) / np.tanh(1.1)
    mix /= np.abs(mix).max() / 0.89
    return mix, bpm
