"""Singing with the neural (Kokoro) voice.

Kokoro can only speak, so Lia makes it sing the way a vocal tuner and a
producer would: every word is spoken by Kokoro, then

  1. its pitch is tracked (YIN),
  2. it is re-timed so its vowels fill the notes while consonants keep their
     natural length, and onsets land just before the beat,
  3. it is re-pitched to the melody with TD-PSOLA (pitch-synchronous
     overlap-add), which moves the pitch but keeps the voice's own formants,
     so it still sounds like the same person,
  4. portamento, vibrato and gentle level riding are added.

The result is a real-sounding voice on the melody (the sound is close to a
tuned pop vocal), not a physical model.
"""
from __future__ import annotations

import numpy as np

from .sing import syllabify, sung_f0
from .voices import get_voice

KSR = 24000          # Kokoro sample rate
HOP = 120            # 5 ms analysis hop
FMIN, FMAX = 70.0, 700.0


def yin(x, sr=KSR, hop=HOP, win=1024, thr=0.2):
    """Frame-wise f0 (Hz, 0 = unvoiced) and frame RMS."""
    n = max(1, (len(x) - win) // hop + 1)
    tmin, tmax = int(sr / FMAX), int(sr / FMIN)
    f0 = np.zeros(n)
    rms = np.zeros(n)
    xp = np.pad(x, (0, win + tmax))
    for i in range(n):
        fr = xp[i * hop:i * hop + win + tmax]
        a = fr[:win]
        rms[i] = np.sqrt(np.mean(a ** 2))
        if rms[i] < 1e-3:
            continue
        # difference function via FFT autocorrelation
        L = win + tmax
        F = np.fft.rfft(fr, 2 * L)
        ac = np.fft.irfft(F * np.conj(np.fft.rfft(a, 2 * L)))[:tmax + 1]
        e = np.cumsum(fr ** 2)
        e0 = e[win - 1]
        et = e[win - 1 + np.arange(tmax + 1)] - np.concatenate([[0], e[:tmax]])
        d = e0 + et - 2 * ac
        d[0] = 1
        cm = d[1:] * np.arange(1, tmax + 1) / (np.cumsum(d[1:]) + 1e-12)
        cm = np.concatenate([[1], cm])
        cand = np.where(cm[tmin:] < thr)[0]
        if len(cand) == 0:
            continue
        t = cand[0] + tmin
        while t + 1 <= tmax and cm[t + 1] < cm[t]:
            t += 1
        if 1 <= t < tmax:   # parabolic refinement
            a_, b_, c_ = cm[t - 1], cm[t], cm[t + 1]
            den = a_ - 2 * b_ + c_
            t = t + (0.5 * (a_ - c_) / den if abs(den) > 1e-12 else 0)
        f0[i] = sr / t
    # clean: drop single-frame blips, median smooth voiced runs
    v = f0 > 0
    for i in range(1, n - 1):
        if v[i] and not v[i - 1] and not v[i + 1]:
            f0[i] = 0
    out = f0.copy()
    for i in range(n):
        if f0[i] > 0:
            w = f0[max(0, i - 2):i + 3]
            w = w[w > 0]
            out[i] = np.median(w)
    # bridge short dropouts inside voiced runs (breathy vowel ends, fast
    # transitions) so they are not treated as noise
    vi = np.where(out > 0)[0]
    for a, b in zip(vi, vi[1:]):
        if 1 < b - a <= 16 and rms[a + 1:b].min() > 0.15 * rms[a]:
            out[a + 1:b] = np.exp(np.linspace(np.log(out[a]), np.log(out[b]), b - a + 1)[1:-1])
    return out, rms


def pitch_marks(x, f0, sr=KSR, hop=HOP):
    """Analysis marks: one per glottal period in voiced parts (snapped to
    the local peak), every 5 ms in unvoiced parts.  -> (marks, period)"""
    marks, per = [], []
    t = 0
    n = len(x)
    while t < n:
        fi = min(int(t / hop), len(f0) - 1)
        if f0[fi] > 0:
            p = sr / f0[fi]
            lo, hi = int(t), int(min(n, t + p * 0.6))
            if hi > lo + 2:
                k = lo + int(np.argmax(x[lo:hi]))
            else:
                k = lo
            marks.append(k)
            per.append(p)
            t = k + p * 0.97
        else:
            marks.append(int(t))
            per.append(hop)
            t += hop
    return np.array(marks), np.array(per)


def psola(x, f0, src_of_out, tgt_f0, out_len, sr=KSR, seed=0):
    """TD-PSOLA.  src_of_out(t_out) -> source time (s);  tgt_f0(t_out) -> Hz
    (0 keeps the source pitch / unvoiced spacing)."""
    marks, per = pitch_marks(x, f0, sr)
    if len(marks) == 0:
        return np.zeros(out_len)
    voiced_mark = per != HOP
    rng = np.random.default_rng(seed)
    y = np.zeros(out_len + 4 * int(sr / FMIN))
    wsum = np.zeros_like(y)
    t = 0.0
    while t < out_len:
        ts = src_of_out(t / sr) * sr
        j = int(np.clip(np.searchsorted(marks, ts), 0, len(marks) - 1))
        if j > 0 and abs(marks[j - 1] - ts) < abs(marks[j] - ts):
            j -= 1
        c, p = marks[j], per[j]
        if voiced_mark[j]:
            ft = tgt_f0(t / sr)
            step = sr / ft if ft > 0 else p
            half = int(min(p, 1.8 * step) * 1.0)
        else:
            step = HOP * rng.uniform(0.6, 1.4)   # random spacing: no buzz
            half = int(2 * HOP)
        half = max(half, 16)
        a, b = c - half, c + half
        seg = np.zeros(2 * half)
        sa, sb = max(a, 0), min(b, len(x))
        if sb > sa:
            seg[sa - a:sb - a] = x[sa:sb]
        w = np.hanning(2 * half)
        o = int(t) - half
        oa = max(o, 0)
        y[oa:o + 2 * half] += (seg * w)[oa - o:]
        wsum[oa:o + 2 * half] += w[oa - o:]
        t += step
    y = y[:out_len]
    wsum = wsum[:out_len]
    return y / np.maximum(wsum, 0.6)


def _trim(x, rms, hop=HOP):
    on = np.where(rms > 0.02 * rms.max())[0]
    if len(on) == 0:
        return x, 0
    a = max(0, on[0] - 2) * hop
    b = min(len(x), (on[-1] + 3) * hop)
    return x[a:b], a


class _WordCache:
    def __init__(self, speaker, speed):
        from .neural import _load
        self.k = _load()
        self.sp = speaker
        self.speed = speed
        self.c = {}

    def get(self, word):
        key = word.lower()
        if key not in self.c:
            s, sr = self.k.create(word, voice=self.sp, speed=self.speed, lang="en-us")
            x = np.asarray(s, np.float64)
            f0, rms = yin(x)
            x, a = _trim(x, rms)
            s0 = a // HOP
            f0, rms = f0[s0:s0 + len(x) // HOP + 1], rms[s0:s0 + len(x) // HOP + 1]
            self.c[key] = (x, f0, rms)
        return self.c[key]


def _words_with_notes(lyrics, notes, bpm, t_start):
    """Map syllables to notes exactly like the physical singer, then group
    them per word.  -> list of (word_text, [(t0, dur, midi), ...])"""
    from .g2p import to_phrases
    beat = 60.0 / bpm
    words = [w for ws, _ in to_phrases(lyrics) for w in ws]
    # syllables per word, in order
    syl_word = []
    for wi, (txt, phones, _) in enumerate(words):
        n = len(syllabify(txt)) or 0
        syl_word += [wi] * n
    t = t_start
    events = []
    si = 0
    for m, b in notes:
        d = b * beat
        if m is not None:
            if si < len(syl_word):
                events.append([syl_word[si], t, d, m])
                si += 1
            elif events:
                events.append([events[-1][0], t, d, m])
        t += d
    out = {}
    for wi, t0, d, m in events:
        out.setdefault(wi, []).append((t0, d, m))
    return [(words[wi][0], out[wi]) for wi in sorted(out)], t + 0.8


def sing_neural(lyrics, notes, voice="luna", bpm=90.0, seed=0, t_start=0.4, sr_out=44100):
    from .neural import SPEAKER
    v = get_voice(voice) if isinstance(voice, str) else voice
    spk = SPEAKER.get(v.name, "af_heart")
    cache = _WordCache(spk, 0.9)
    plan, total = _words_with_notes(lyrics, notes, bpm, t_start)
    # one continuous target pitch curve with portamento + vibrato
    pitch_pts = [p for _, ns in plan for p in ns]
    f0_t, _ = sung_f0(pitch_pts, [], total, v, seed)
    FR = 0.005
    rng = np.random.default_rng(seed + 7)

    def tgt(t):
        return float(f0_t[min(int(t / FR), len(f0_t) - 1)])

    out = np.zeros(int(total * KSR) + KSR)
    for wi, (word, ns) in enumerate(plan):
        x, f0, rms = cache.get(word)
        if len(x) < HOP * 4:
            continue
        nf = len(f0)
        voiced = f0 > 0
        if not voiced.any():
            continue
        fv = np.where(voiced)[0]
        lead = min(fv[0] * HOP / KSR, 0.14)                  # onset consonant(s)
        tail = min((nf - 1 - fv[-1]) * HOP / KSR, 0.16)       # coda consonant(s)
        t0 = ns[0][0] - lead
        end_note = ns[-1][0] + ns[-1][1]
        nxt = plan[wi + 1][1][0][0] if wi + 1 < len(plan) else end_note + 1
        gap = nxt - end_note
        # legato: hold to the next word (minus its onset), short rests breathe
        t1 = end_note + (min(gap, 0.05) if gap < 0.25 else -0.04)
        t1 = max(t1, ns[0][0] + 0.12)
        out_dur = t1 + tail - t0
        src_dur = len(x) / KSR
        # piecewise-linear time map: lead and tail keep natural speed, the
        # voiced middle stretches (or compresses) to fill the notes
        sv0, sv1 = lead, src_dur - tail
        ov0, ov1 = lead, out_dur - tail
        if ov1 <= ov0 + 0.02 or sv1 <= sv0 + 0.01:
            def smap(t, r=src_dur / max(out_dur, 1e-3)):
                return t * r
        else:
            def smap(t, sv0=sv0, sv1=sv1, ov0=ov0, ov1=ov1):
                if t < ov0:
                    return t
                if t > ov1:
                    return sv1 + (t - ov1)
                return sv0 + (t - ov0) * (sv1 - sv0) / (ov1 - ov0)
        n_out = int(out_dur * KSR)
        y = psola(x, f0, smap, lambda t, t0=t0: tgt(t0 + t), n_out, seed=seed + wi)
        # level: even out words, tiny humanised variation, soft edges
        r = np.sqrt(np.mean(y ** 2)) + 1e-9
        y *= (0.12 / r) * (1 + 0.06 * rng.standard_normal())
        f = min(int(0.008 * KSR), len(y) // 4)
        if f > 1:
            y[:f] *= np.linspace(0, 1, f)
            y[-f:] *= np.linspace(1, 0, f)
        a = int(max(t0, 0) * KSR)
        y = y[int(max(-t0, 0) * KSR):]
        b = min(len(out), a + len(y))
        out[a:b] += y[:b - a]
    out = out[:int(total * KSR)]
    # resample to the music rate
    n2 = int(len(out) * sr_out / KSR)
    X = np.fft.rfft(out)
    Y = np.zeros(n2 // 2 + 1, complex)
    m = min(len(X), len(Y))
    Y[:m] = X[:m]
    y = np.fft.irfft(Y, n2) * (n2 / len(out))
    # gentle vocal compression
    y = np.tanh(2.2 * y / (np.abs(y).max() + 1e-9)) / np.tanh(2.2)
    return y * 0.89
