"""Prosody: segment durations (Klatt-style rules) and the pitch contour
(phrase declination + pitch accents + boundary tones, Fujisaki-flavoured).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .phonemes import DUR, OBSTRUENT, P, SYLLABIC, VOICELESS


@dataclass
class Seg:
    ph: str
    t0: float
    dur: float
    stress: int = -1
    word: int = 0
    phrase: int = 0
    accent: float = 0.0          # pitch accent strength on this vowel (semitones)
    asp: float = 0.0             # aspiration (VOT) time at start, seconds
    closure: float = 0.0         # stop closure time at start, seconds
    final: bool = False
    note: float | None = None    # sung MIDI pitch, if singing

    @property
    def t1(self):
        return self.t0 + self.dur


def _syllable_flags(phones):
    """For each phone index, is it in the last syllable of the word?"""
    vidx = [i for i, (p, s) in enumerate(phones) if p in SYLLABIC]
    last_v = vidx[-1] if vidx else len(phones)
    return [i >= last_v - (1 if last_v > 0 and phones[last_v - 1][0] not in SYLLABIC else 0)
            for i in range(len(phones))]


def plan_speech(phrases, rate=1.0, expressive=1.0, seed=0):
    rng = np.random.default_rng(seed)
    segs: list[Seg] = []
    t = 0.12
    wcount = 0
    for pi, (words, punct) in enumerate(phrases):
        n_words = len(words)
        # choose accented words: content words; first and last strongest
        content_ix = [i for i, w in enumerate(words) if w[2]]
        for wi, (wtext, phones, content) in enumerate(words):
            last_word = wi == n_words - 1
            in_last_syl = _syllable_flags(phones)
            # function words: demote stress
            phones = [(p, (s if content or s <= 0 else 0) if s >= 0 else -1) for p, s in phones]
            for k, (p, s) in enumerate(phones):
                ph = p
                if p == "AH" and s == 0:
                    ph = "AX"
                inh, mn = DUR.get(ph, DUR.get(p, (80, 40)))
                pct = 1.0
                if ph in SYLLABIC:
                    if s == 0:
                        pct *= 0.5; mn *= 0.6
                    elif s == 2:
                        pct *= 0.75
                    if not content:
                        pct *= 0.6
                    nxt = phones[k + 1][0] if k + 1 < len(phones) else None
                    if nxt in OBSTRUENT and nxt in VOICELESS:
                        pct *= 0.82
                    elif nxt is not None and P[nxt].voiced and nxt in OBSTRUENT:
                        pct *= 1.15
                    if not last_word:
                        pct *= 0.88
                else:
                    prev = phones[k - 1][0] if k > 0 else None
                    nxt = phones[k + 1][0] if k + 1 < len(phones) else None
                    if (prev and prev not in SYLLABIC) or (nxt and nxt not in SYLLABIC):
                        pct *= 0.72
                    if k == 0 and content:
                        pct *= 1.1      # word-initial consonants are longer
                if last_word and in_last_syl[k]:
                    pct *= 1.45 if punct in ".!?" else 1.2
                d = (mn + (inh - mn) * pct) / 1000.0 / rate
                d *= 1.0 + 0.06 * rng.standard_normal()
                seg = Seg(ph, t, max(d, 0.025), s, wcount, pi)
                pk = P[p].kind
                if pk in ("stop", "affric"):
                    seg.closure = 0.62 * seg.dur
                    nxt = phones[k + 1] if k + 1 < len(phones) else None
                    prev = phones[k - 1][0] if k > 0 else None
                    if p in VOICELESS and prev != "S":
                        nxt_stressed = nxt is not None and nxt[1] >= 1
                        seg.asp = (0.055 if nxt_stressed else 0.03) / rate
                        seg.dur += seg.asp * 0.6
                if ph in SYLLABIC and s == 1 and content:
                    seg.accent = 1.0
                segs.append(seg)
                t += seg.dur
            wcount += 1
        # mark nuclear accent (last accented vowel in phrase) and boundary
        acc = [s for s in segs if s.phrase == pi and s.accent > 0]
        if acc:
            acc[0].accent = 1.15 * expressive
            for s in acc[1:-1]:
                s.accent = (0.55 + 0.35 * rng.random()) * expressive
            acc[-1].accent = 1.0 * expressive if len(acc) > 1 else acc[-1].accent
        vow = [s for s in segs if s.phrase == pi and s.ph in SYLLABIC]
        if vow:
            vow[-1].final = True
        pause = {",": 0.2, ";": 0.3, ":": 0.3, ".": 0.42, "!": 0.42, "?": 0.45}.get(punct, 0.3)
        segs.append(Seg("_" + punct, t, pause / rate, phrase=pi))
        t += pause / rate
    return segs, t + 0.1


def f0_contour(segs, total, base, range_st, punct_of, frame=0.005, seed=0):
    """Log-domain pitch contour on a frame grid.  Returns Hz per frame."""
    rng = np.random.default_rng(seed + 7)
    n = int(total / frame) + 2
    tt = np.arange(n) * frame
    st = np.zeros(n)
    # phrase component: reset at each phrase start, declines through it
    phrases = {}
    for s in segs:
        phrases.setdefault(s.phrase, [s.t0, s.t1])
        phrases[s.phrase][1] = s.t1
    for pi, (a, b) in phrases.items():
        m = (tt >= a - 0.05) & (tt < b + 0.4)
        x = np.clip((tt[m] - a) / max(b - a, 0.2), 0, 1.2)
        start = 1.5 if pi == 0 else 1.0
        st[m] = start * range_st * 0.25 - x * range_st * 0.4
    # accents: raised plateau on accented vowels, onset slightly late
    acc = np.zeros(n)
    for s in segs:
        if s.accent > 0:
            a = s.t0 + 0.25 * s.dur
            b = s.t1 + 0.02
            acc[(tt >= a) & (tt < b)] = max(acc[(tt >= a) & (tt < b)].max(initial=0),
                                             s.accent * range_st * 0.42)
    # boundary tones on the final vowel of each phrase
    bnd = np.zeros(n)
    for s in segs:
        if s.final:
            p = punct_of.get(s.phrase, ".")
            m = (tt >= s.t0) & (tt < s.t1 + 0.12)
            x = np.clip((tt[m] - s.t0) / max(s.dur, 0.05), 0, 1)
            if p == "?":
                bnd[m] = x ** 1.5 * range_st * 0.9
            elif p in ",;:":
                bnd[m] = x * range_st * 0.18
            else:
                bnd[m] = -x * range_st * 0.35
    k = np.exp(-0.5 * (np.arange(-14, 15) / 6.0) ** 2)
    k /= k.sum()
    acc = np.convolve(acc, k, "same")
    st = np.convolve(st, np.exp(-0.5 * (np.arange(-20, 21) / 10.0) ** 2) /
                     np.exp(-0.5 * (np.arange(-20, 21) / 10.0) ** 2).sum(), "same")
    curve = st + acc + np.convolve(bnd, k, "same")
    # microprosody: voiceless obstruents raise the following vowel onset
    for i, s in enumerate(segs[:-1]):
        if s.ph in VOICELESS and segs[i + 1].ph in SYLLABIC:
            a = segs[i + 1].t0
            m = (tt >= a) & (tt < a + 0.06)
            curve[m] += 0.7 * (1 - (tt[m] - a) / 0.06)
    # slow natural drift (not a perfect machine line)
    drift = np.zeros(n)
    for f, amp in ((0.7, 0.25), (1.9, 0.15), (3.7, 0.08)):
        drift += amp * np.sin(2 * np.pi * f * tt + rng.uniform(0, 6.3))
    curve += drift
    return base * 2.0 ** (curve / 12.0)
