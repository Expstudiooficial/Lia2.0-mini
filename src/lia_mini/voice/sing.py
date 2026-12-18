"""Singing: lyrics + notes -> a sung vocal line, same physical voice model.

Each syllable gets a note; its vowel is stretched to fill the note, onset
consonants are placed just *before* the beat (as real singers do), codas at
the end.  Pitch glides between notes (portamento with slight overshoot),
vibrato fades in on long notes, and high notes use formant tuning (F1 is
raised to follow the pitch, as sopranos do).
"""
from __future__ import annotations

import numpy as np

from .g2p import to_phrases
from .phonemes import DUR, P, SYLLABIC
from .prosody import Seg
from .synth import FRAME
from .voices import Voice, get_voice


def syllabify(lyrics: str):
    """-> list of syllables: (onset[phones], vowel, coda[phones], word_end)"""
    sylls = []
    for words, _ in to_phrases(lyrics):
        for _, phones, _ in words:
            ph = [p for p, s in phones]
            st = [s for p, s in phones]
            vix = [i for i, p in enumerate(ph) if p in SYLLABIC]
            if not vix:
                continue
            bounds = []
            for a, b in zip(vix, vix[1:]):
                cons = b - a - 1
                # maximal-onset-ish: one consonant goes right, clusters split
                cut = a + 1 + (cons // 2 if cons >= 2 else 0)
                bounds.append(cut)
            starts = [0] + bounds
            ends = bounds + [len(ph)]
            for k, (s0, s1) in enumerate(zip(starts, ends)):
                v = vix[k]
                sylls.append((ph[s0:v], (ph[v], st[v]), ph[v + 1:s1], k == len(vix) - 1))
    return sylls


def plan_song(lyrics, notes, bpm=90.0, t_start=0.4):
    """notes: list of (midi or None for rest, beats).  Syllables map to
    non-rest notes in order; extra notes continue the previous vowel
    (melisma); extra syllables are dropped."""
    beat = 60.0 / bpm
    sylls = syllabify(lyrics)
    timeline = []
    t = t_start
    for m, b in notes:
        timeline.append((t, b * beat, m))
        t += b * beat
    total = t + 0.8
    segs: list[Seg] = []
    si = 0
    events = []   # (t0, dur, midi, syllable or None)
    for t0, d, m in timeline:
        if m is None:
            continue
        if si < len(sylls):
            events.append([t0, d, m, sylls[si]])
            si += 1
        elif events:
            events.append([t0, d, m, None])
    # merge melisma notes into the previous syllable (pitch track handles them)
    pitch_pts = []
    merged = []
    for e in events:
        pitch_pts.append((e[0], e[1], e[2]))
        if e[3] is None and merged:
            merged[-1][1] = e[0] + e[1] - merged[-1][0]
        else:
            merged.append(list(e))
    for k, (t0, d, m, syl) in enumerate(merged):
        onset, (vow, stress), coda, word_end = syl
        nxt_t = merged[k + 1][0] if k + 1 < len(merged) else t0 + d
        gap = nxt_t - (t0 + d)   # rest after this note
        # onset consonants end at the beat
        od = [0.6 * DUR.get(p, (70, 40))[0] / 1000 for p in onset]
        tt = t0 - sum(od)
        for p, dd in zip(onset, od):
            s = Seg(p, max(tt, 0.0), dd, note=m)
            if P[p].kind in ("stop", "affric"):
                s.closure = 0.6 * dd
                if not P[p].voiced:
                    s.asp = 0.03
                    s.dur += 0.012
            segs.append(s)
            tt += dd
        cd = [0.55 * DUR.get(p, (70, 40))[0] / 1000 for p in coda]
        # the next syllable's onset steals time from this note's end
        nxt_on = 0.0
        if k + 1 < len(merged) and merged[k + 1][3]:
            nxt_on = sum(0.6 * DUR.get(p, (70, 40))[0] / 1000 for p in merged[k + 1][3][0])
        end = t0 + d + min(gap, 0.06) - nxt_on
        vend = max(t0 + 0.06, end - sum(cd))
        vph = "AX" if vow == "AH" and stress == 0 else vow
        sv = Seg(vph, t0, vend - t0, stress=1, note=m)
        sv.final = gap > 0.2 or k == len(merged) - 1
        segs.append(sv)
        tt = vend
        for p, dd in zip(coda, cd):
            s = Seg(p, tt, dd, note=m)
            if P[p].kind in ("stop", "affric"):
                s.closure = 0.6 * dd
            segs.append(s)
            tt += dd
    segs.sort(key=lambda s: s.t0)
    # remove overlaps produced by tight rhythms
    for a, b in zip(segs, segs[1:]):
        if a.t1 > b.t0:
            a.dur = max(0.015, b.t0 - a.t0)
    return segs, total, pitch_pts


def sung_f0(pitch_pts, segs, total, voice: Voice, seed=0):
    rng = np.random.default_rng(seed + 31)
    n = int(total / FRAME) + 2
    tt = np.arange(n) * FRAME
    midi = np.full(n, np.nan)
    for t0, d, m in pitch_pts:
        # consonants before the beat already carry the new pitch
        a = int(max(t0 - 0.08, 0) / FRAME)
        midi[a:int((t0 + d) / FRAME) + 1] = m
    # fill gaps by holding
    idx = np.where(~np.isnan(midi))[0]
    if len(idx) == 0:
        return np.full(n, voice.base_f0), np.zeros(n)
    midi = np.interp(tt, tt[idx], midi[idx])
    # portamento: second-order glide with slight overshoot (damped)
    out = np.empty(n)
    x, v = midi[0], 0.0
    w, z = 2 * np.pi * 7.5, 0.62
    for i in range(n):
        acc = w * w * (midi[i] - x) - 2 * z * w * v
        v += acc * FRAME
        x += v * FRAME
        out[i] = x
    # vibrato that fades in on held notes
    vib = np.zeros(n)
    rate = voice.vib_rate * (1 + 0.04 * np.sin(2 * np.pi * 0.3 * tt + rng.uniform(0, 6)))
    phase = np.cumsum(2 * np.pi * rate * FRAME)
    for t0, d, m in pitch_pts:
        if d < 0.35:
            continue
        a, b = int((t0 + 0.22) / FRAME), int((t0 + d) / FRAME)
        if b <= a:
            continue
        ramp = np.clip((tt[a:b] - t0 - 0.22) / 0.35, 0, 1)
        vib[a:b] = ramp
    out = out + voice.vibrato * vib * np.sin(phase)
    out += 0.08 * np.sin(2 * np.pi * 0.9 * tt + rng.uniform(0, 6))   # tiny drift
    loud = vib
    return 440.0 * 2 ** ((out - 69) / 12), loud


def sing(lyrics: str, notes, voice: str | Voice = "luna", bpm=90.0, seed=0,
         t_start=0.4, engine: str | None = None):
    """Sing `lyrics` on `notes` [(midi|None, beats), ...].  Returns mono audio.
    engine: "auto" (default: neural voice when available), "neural", "code"."""
    import os
    from . import render_voice
    v = get_voice(voice) if isinstance(voice, str) else voice
    engine = (engine or os.environ.get("LIA_VOICE_ENGINE", "auto")).lower()
    if engine in ("auto", "neural"):
        from . import neural
        if neural.available():
            from .neural_sing import sing_neural
            return sing_neural(lyrics, notes, v, bpm, seed, t_start)
        if engine == "neural":
            raise RuntimeError("neural voice not installed: pip install kokoro-onnx")
    segs, total, pp = plan_song(lyrics, notes, bpm, t_start)
    f0, loud = sung_f0(pp, segs, total, v, seed)
    n = len(f0)
    # singing source: firmer closure (less tilt), more open on loud notes
    tilt = np.full(n, max(v.tilt - 1.6, 1.5))
    oq = np.full(n, max(v.oq - 0.06, 0.45))
    return render_voice(segs, total, v, f0, seed, sing=True, oq_track=oq, tilt_track=tilt)
