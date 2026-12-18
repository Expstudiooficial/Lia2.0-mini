"""M-1 arranger: style rules -> a full arrangement, different for every seed.

A style is a set of *choices* (tempo range, modes, chord progressions,
grooves, accompaniment patterns, lead and pad instruments).  The seed picks
one of each, then a melody is generated from a motif that is repeated,
varied and answered, across intro / verse / chorus / bridge / outro sections
with their own density and dynamics.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

MODES = {
    "major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10], "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "lydian": [0, 2, 4, 6, 7, 9, 11], "harmonic": [0, 2, 3, 5, 7, 8, 11],
}
PROGS = {
    "major": [[0, 4, 5, 3], [5, 3, 0, 4], [0, 3, 4, 3], [0, 5, 1, 4], [3, 0, 4, 5], [0, 2, 3, 4],
              [0, 3, 5, 4], [0, 4, 3, 4, 0, 4, 5, 3]],
    "minor": [[0, 5, 2, 6], [0, 3, 6, 2], [0, 6, 5, 6], [5, 6, 0, 0], [0, 3, 4, 0], [0, 2, 6, 3],
              [0, 5, 3, 4], [0, 6, 5, 4, 0, 6, 3, 4]],
    "dorian": [[0, 3, 0, 3], [0, 6, 3, 0], [0, 1, 0, 3]],
    "mixolydian": [[0, 6, 3, 0], [0, 3, 6, 3]],
    "lydian": [[0, 1, 0, 1], [0, 1, 4, 0]],
    "harmonic": [[0, 3, 4, 0], [0, 5, 4, 4]],
    "jazz": [[1, 4, 0, 0], [0, 5, 1, 4], [2, 5, 1, 4], [1, 4, 0, 5]],
}

# drum grooves on a 16-step grid: (instrument, steps, velocity)
GROOVES = {
    "pop": [("kick", "x.......x.x.....", 1.0), ("snare", "....x.......x...", .85), ("hat", "x.x.x.x.x.x.x.x.", .45)],
    "rock": [("kick", "x.....x.x.......", 1.0), ("snare", "....x.......x...", 1.0), ("hat", "x.x.x.x.x.x.x.x.", .55)],
    "boombap": [("kick", "x......x..x.....", 1.0), ("snare", "....x.......x...", .9), ("hat", "x.x.x.x.x.x.x.x.", .4)],
    "four": [("kick", "x...x...x...x...", 1.0), ("clap", "....x.......x...", .8), ("hat", "..x...x...x...x.", .55),
             ("shaker", "xxxxxxxxxxxxxxxx", .3)],
    "trap": [("kick808", "x.........x..x..", 1.0), ("clap", "........x.......", .9), ("hat", "x.xxx.x.x.xxx.xx", .35)],
    "onedrop": [("kick", "........x.......", 1.0), ("snare", "........x.......", .5), ("hat", "x.x.x.x.x.x.x.x.", .3)],
    "bossa": [("kick", "x..x x..x x..x x..x".replace(" ", "")[:16], .7), ("tom", "x..x..x...x..x..", .25),
              ("shaker", "xxxxxxxxxxxxxxxx", .35)],
    "swing": [("ride", "x...x.x.x...x.x.", .6), ("kick", "x.......x.......", .45), ("snare", "....x.......x...", .3)],
    "folk": [("kick", "x.......x.......", .6), ("shaker", "x.x.x.x.x.x.x.x.", .45), ("tom", "....x.......x...", .3)],
    "half": [("kick", "x.........x.....", 1.0), ("snare", "........x.......", .9), ("hat", "x.x.x.x.x.x.x.x.", .4)],
    "synth": [("kick", "x...x...x...x...", .9), ("snare", "....x.......x...", .9), ("hat", "xxxxxxxxxxxxxxxx", .3)],
}

STYLES = {
    #        bpm range,  modes,                    grooves,              comp (instr, pattern) options,                         leads,                          pads,                bass
    "piano": dict(bpm=(66, 84), modes=["minor", "major"], grooves=[None], comp=[("piano", "broken"), ("piano", "arp8")],
                  leads=["piano"], pads=[None, "strings"], bass=[None], swing=0),
    "lofi": dict(bpm=(70, 88), modes=["dorian", "minor", "major"], grooves=["boombap"], comp=[("epiano", "stabs"), ("piano", "block"), ("nylon", "arp8")],
                 leads=["epiano", "vibes", "flute", "nylon"], pads=["pad", None], bass=["bass"], swing=0.18, lofi=True),
    "cinematic": dict(bpm=(60, 76), modes=["minor", "harmonic", "lydian"], grooves=[None, "half"], comp=[("strings", "pad"), ("piano", "arp8"), ("harp", "arp16")],
                      leads=["violin", "brass", "flute", "choir"], pads=["strings", "choir"], bass=["cello"], swing=0),
    "happy": dict(bpm=(100, 124), modes=["major", "mixolydian"], grooves=["pop", "four"], comp=[("guitar", "strum"), ("piano", "block"), ("marimba", "arp8")],
                  leads=["lead", "piano", "marimba", "flute"], pads=["pad", None], bass=["bass"], swing=0.05),
    "ballad": dict(bpm=(64, 78), modes=["major", "minor"], grooves=[None, "half"], comp=[("piano", "broken"), ("nylon", "fingerpick")],
                   leads=["piano", "violin", "flute"], pads=["strings"], bass=["bass", "cello"], swing=0),
    "folk": dict(bpm=(84, 112), modes=["major", "mixolydian"], grooves=["folk", None], comp=[("guitar", "strum"), ("guitar", "fingerpick"), ("nylon", "fingerpick")],
                 leads=["flute", "violin", "harp", "nylon"], pads=[None], bass=["bass", None], swing=0.04),
    "ambient": dict(bpm=(56, 70), modes=["lydian", "major", "dorian"], grooves=[None], comp=[("pad", "pad"), ("harp", "arp8"), ("bells", "sparse")],
                    leads=["flute", "vibes", "choir", "bells"], pads=["pad", "choir"], bass=[None], swing=0),
    "jazz": dict(bpm=(90, 140), modes=["jazz"], grooves=["swing"], comp=[("epiano", "stabs"), ("piano", "stabs")],
                 leads=["vibes", "brass", "piano", "flute"], pads=[None], bass=["bass"], swing=0.3, seventh=True),
    "rock": dict(bpm=(110, 140), modes=["minor", "major", "mixolydian"], grooves=["rock"], comp=[("eguitar", "power"), ("eguitar", "strum8")],
                 leads=["eguitar", "lead"], pads=["organ", None], bass=["bass"], swing=0),
    "edm": dict(bpm=(120, 128), modes=["minor", "major"], grooves=["four"], comp=[("lead", "arp16"), ("pad", "stabs")],
                leads=["lead", "bells"], pads=["pad"], bass=["bass"], swing=0),
    "hiphop": dict(bpm=(80, 96), modes=["minor", "harmonic"], grooves=["trap", "boombap"], comp=[("bells", "sparse"), ("piano", "stabs"), ("choir", "pad")],
                   leads=["bells", "flute", "lead"], pads=["pad", None], bass=["bass"], swing=0.08),
    "synthwave": dict(bpm=(96, 118), modes=["minor", "dorian"], grooves=["synth"], comp=[("lead", "arp16"), ("pad", "pad")],
                      leads=["lead", "brass"], pads=["pad"], bass=["bass"], swing=0),
    "reggae": dict(bpm=(70, 86), modes=["major", "minor"], grooves=["onedrop"], comp=[("organ", "skank"), ("guitar", "skank")],
                   leads=["brass", "organ", "flute"], pads=[None], bass=["bass"], swing=0.1),
    "bossa": dict(bpm=(120, 140), modes=["major", "jazz"], grooves=["bossa"], comp=[("nylon", "bossa")],
                  leads=["flute", "vibes", "epiano"], pads=[None, "strings"], bass=["bass"], swing=0, seventh=True),
    "classical": dict(bpm=(72, 108), modes=["major", "minor"], grooves=[None], comp=[("strings", "pad"), ("harp", "arp8"), ("piano", "arp16")],
                      leads=["violin", "flute", "piano"], pads=["strings"], bass=["cello"], swing=0),
    "orchestral": dict(bpm=(70, 92), modes=["minor", "harmonic", "major"], grooves=["half", None], comp=[("strings", "pad"), ("brass", "block")],
                       leads=["brass", "violin", "choir"], pads=["strings", "choir"], bass=["cello"], swing=0),
}
ALIASES = {"pop": "happy", "acoustic": "folk", "guitar": "folk", "country": "folk", "chill": "lofi",
           "trap": "hiphop", "rap": "hiphop", "dance": "edm", "house": "edm", "techno": "edm",
           "retro": "synthwave", "80s": "synthwave", "latin": "bossa", "film": "cinematic", "epic": "orchestral",
           "metal": "rock", "blues": "jazz", "romantic": "ballad", "sad": "piano", "calm": "ambient"}

# rough loudness matching between instruments
GAIN = {"piano": 1.0, "pad": 0.9, "strings": 0.9, "bass": 1.0, "pluck": 0.8, "guitar": 2.6, "nylon": 2.6,
        "harp": 2.2, "eguitar": 1.1, "flute": 0.9, "violin": 1.0, "cello": 1.0, "epiano": 1.2, "organ": 0.9,
        "marimba": 1.4, "vibes": 1.3, "bells": 1.2, "brass": 1.1, "lead": 0.8, "choir": 1.0}


@dataclass
class Arrangement:
    style: str
    bpm: int
    mode: str
    scale: list
    prog: list
    groove: str | None
    comp: tuple
    lead: str
    pad: str | None
    bass: str | None
    swing: float
    seventh: bool
    lofi: bool
    motif_seed: int

    @property
    def minor(self):
        return self.scale[2] == 3


def resolve(style):
    style = (style or "piano").lower()
    return ALIASES.get(style, style) if ALIASES.get(style, style) in STYLES else "piano"


def plan(style="piano", seed=1) -> Arrangement:
    style = resolve(style)
    S = STYLES[style]
    rng = np.random.default_rng([seed, zlib.crc32(style.encode())])
    mode = S["modes"][rng.integers(len(S["modes"]))]
    scale = MODES["major" if mode == "jazz" else mode]
    progs = PROGS[mode]
    prog = progs[rng.integers(len(progs))]
    lo, hi = S["bpm"]
    return Arrangement(style, int(rng.integers(lo, hi + 1)), mode, scale, prog,
                       S["grooves"][rng.integers(len(S["grooves"]))],
                       S["comp"][rng.integers(len(S["comp"]))],
                       S["leads"][rng.integers(len(S["leads"]))],
                       S["pads"][rng.integers(len(S["pads"]))],
                       S["bass"][rng.integers(len(S["bass"]))],
                       S["swing"], S.get("seventh", mode == "jazz") or bool(rng.random() < 0.35),
                       S.get("lofi", False), int(rng.integers(1 << 30)))


def chord(A: Arrangement, root, degree):
    sc = A.scale
    ks = (0, 2, 4, 6) if A.seventh else (0, 2, 4)
    return [root + sc[(degree + k) % 7] + 12 * ((degree + k) // 7) for k in ks]


def _sections(bars):
    """Bar -> (section name, energy 0..1)."""
    if bars <= 8:
        plan_ = [("intro", 1), ("verse", bars - 2), ("outro", 1)]
    else:
        intro = 2 if bars < 20 else 4
        outro = 2
        mid = bars - intro - outro
        v = max(2, (mid // 3) // 2 * 2)
        c = max(2, (mid - 2 * v) // 2 // 2 * 2) if mid - 2 * v >= 4 else 2
        rest = mid - 2 * v - c
        plan_ = [("intro", intro), ("verse", v), ("chorus", c), ("verse", v)]
        if rest >= 6:
            plan_ += [("bridge", rest - c if rest - c >= 2 else 2)]
            rest -= plan_[-1][1]
        plan_ += [("chorus", max(rest, 0))] if rest > 0 else []
        plan_ += [("outro", outro)]
    energy = {"intro": 0.35, "verse": 0.6, "chorus": 1.0, "bridge": 0.7, "outro": 0.4}
    out = []
    for name, n in plan_:
        out += [(name, energy[name])] * n
    out = (out + [("outro", 0.4)] * bars)[:bars]
    return out


def _motif(rng, density):
    """A two-bar rhythm (beats) + a contour (scale steps)."""
    cells = [[1, 1], [1.5, .5], [.5, .5, 1], [2], [.5, .5, .5, .5], [1, .5, .5], [.75, .25, 1]]
    if density < 0.5:
        cells = [[2], [1, 1], [1.5, .5], [3, 1]]
    rhythm = []
    while sum(rhythm) < 7:
        c = cells[rng.integers(len(cells))]
        if sum(rhythm) + sum(c) <= 7:
            rhythm += c
        else:
            break
    rhythm.append(8 - sum(rhythm))
    steps = [0]
    for _ in rhythm[1:]:
        steps.append(steps[-1] + int(rng.choice([-2, -1, -1, 1, 1, 2, 0, 3, -3])))
    return rhythm, steps


def compose(style="piano", key="A", bars=16, seed=1, melody=True, A: Arrangement | None = None):
    from .engine import NOTE, _voice_lead
    A = A or plan(style, seed)
    rng = np.random.default_rng(seed)
    root = 48 + NOTE[key]
    beat = 60 / A.bpm
    sw = A.swing
    secs = _sections(bars)
    ev = []

    def at(bar, step16):
        t = bar * 4 * beat + step16 * beat / 4
        if step16 % 2 == 1:
            t += sw * beat / 4 * 2 * 0.5
        return t + rng.uniform(-0.006, 0.006)

    motifs = {}
    prev_v = None
    for bar in range(bars):
        sec, en = secs[bar]
        deg = A.prog[bar % len(A.prog)]
        ch = chord(A, root, deg)
        voicing = _voice_lead(prev_v, ch)
        prev_v = voicing
        t0 = bar * 4 * beat
        last = bar == bars - 1
        inst, pat = A.comp
        g = GAIN.get(inst, 1.0)
        v = (0.45 + 0.35 * en) * g
        # ---------------- accompaniment
        if last:
            for k, nn in enumerate(voicing):
                ev.append((t0, 4 * beat, inst if inst not in ("lead",) else "piano", nn, v * 0.8, (k - 1) * 0.3))
        elif pat == "broken":
            ev.append((t0, 3.6 * beat, inst, ch[0] - 12, v, -0.2))
            for i, k in enumerate([0, 1, 2, 1, 2, 1, 2, 1] if bar % 2 else [0, 2, 1, 2, 0, 2, 1, 2]):
                ev.append((at(bar, i * 2), 1.3 * beat, inst, voicing[k], v * (0.75 + 0.1 * (i % 4 == 0)), -0.1))
        elif pat in ("arp8", "arp16"):
            step = 2 if pat == "arp8" else 1
            seq = voicing + [voicing[1] + 12, voicing[2] + 12] if en > 0.6 else voicing + [voicing[1]]
            order = seq + seq[-2:0:-1]
            for i in range(0, 16, step):
                ev.append((at(bar, i), beat * step / 2 * 1.6, inst, order[(i // step) % len(order)], v * (0.7 + 0.2 * (i % 8 == 0)), 0.25))
        elif pat == "block":
            for st in ((0, 8) if en < 0.8 else (0, 6, 8, 14)):
                for nn in voicing:
                    ev.append((at(bar, st), beat * 1.8, inst, nn, v * 0.8, 0.1))
        elif pat == "stabs":
            hits = [0, 6, 10] if bar % 2 == 0 else [2, 8, 14]
            for st in hits:
                for nn in voicing + ([voicing[0] + 12] if A.seventh else []):
                    ev.append((at(bar, st), beat * 0.9, inst, nn, v * 0.75, 0.15))
        elif pat in ("strum", "strum8"):
            gv = [ch[0] - 12, ch[0] - 5, ch[0], ch[1] if ch[1] - ch[0] < 12 else ch[1] - 12, ch[2], ch[0] + 12]
            pattern = [(0, 1), (4, 1), (6, -1), (10, -1), (12, 1), (14, -1)] if pat == "strum" else [(i, 1 if i % 4 == 0 else -1) for i in range(0, 16, 2)]
            if en < 0.5:
                pattern = [(0, 1), (8, 1)]
            for st, d in pattern:
                strings_ = gv if d > 0 else gv[::-1][:4]
                for k, nn in enumerate(strings_):
                    ev.append((at(bar, st) + k * (0.012 if d > 0 else 0.008), beat * 1.9, inst, nn, v * (0.9 if d > 0 else 0.6), (k - 2.5) * 0.12))
        elif pat == "power":
            for st in (range(0, 16, 2) if en > 0.6 else (0, 8)):
                for nn in (ch[0] - 12, ch[0] - 5, ch[0]):
                    ev.append((at(bar, st), beat * 0.45, inst, nn, v * 0.85, -0.35 if bar % 2 else 0.35))
        elif pat == "fingerpick":
            bassn = [ch[0] - 12, ch[2] - 12, ch[0] - 12, ch[2] - 12]
            for i in range(8):
                nn = bassn[i // 2] if i % 2 == 0 else [ch[1], ch[2], ch[0] + 12, ch[2]][i // 2]
                ev.append((at(bar, i * 2), beat * 1.5, inst, nn, v * (0.85 if i % 2 == 0 else 0.6), (-0.2 if i % 2 == 0 else 0.25)))
        elif pat == "skank":
            for st in (4, 12) if A.groove == "onedrop" else (2, 6, 10, 14):
                for nn in voicing:
                    ev.append((at(bar, st), beat * 0.35, inst, nn + 12, v * 0.7, 0.2))
        elif pat == "bossa":
            for st in (0, 3, 6, 10, 12):
                ev.append((at(bar, st), beat * 0.8, inst, ch[0] - 12 if st in (0, 6) else voicing[0], v * 0.8, -0.1))
                if st not in (0, 6):
                    for nn in voicing[1:]:
                        ev.append((at(bar, st) + 0.01, beat * 0.8, inst, nn, v * 0.6, 0.15))
        elif pat == "sparse":
            for st in (0, 7, 10):
                ev.append((at(bar, st), beat * 2, inst, voicing[(st // 3) % 3] + 12, v * 0.6, 0.3))
        else:  # pad
            for k, nn in enumerate(voicing):
                ev.append((t0, 4.1 * beat, inst, nn, v * 0.75, (k - 1) * 0.5))
        # ---------------- pad layer
        if A.pad and en >= 0.6 and not last:
            for k, nn in enumerate(voicing):
                ev.append((t0, 4.1 * beat, A.pad, nn + (12 if A.pad == "choir" else 0), (0.35 + 0.2 * en) * GAIN.get(A.pad, 1), (k - 1) * 0.6))
        # ---------------- bass
        if A.bass and sec != "intro" and not last:
            bp = A.bass
            gb = GAIN.get(bp, 1)
            if A.groove in ("four", "synth"):
                for i in range(8):
                    ev.append((at(bar, i * 2 + 1 if A.groove == "four" else i * 2), beat * 0.4, bp, ch[0] - 24 + (12 if i % 2 and A.groove == "synth" else 0), 0.75 * gb, 0))
            elif A.groove == "swing":
                walk = [ch[0], ch[1], ch[2], ch[0] + (1 if rng.random() < 0.5 else -1)]
                for i, nn in enumerate(walk):
                    ev.append((at(bar, i * 4), beat * 0.9, bp, nn - 24, 0.7 * gb, 0))
            elif bp == "cello":
                ev.append((t0, 4 * beat, bp, ch[0] - 12, 0.6 * gb, -0.2))
            else:
                ev.append((at(bar, 0), beat * 1.6, bp, ch[0] - 24, 0.8 * gb, 0))
                ev.append((at(bar, 10 if bar % 2 else 8), beat * 1.2, bp, (ch[2] if bar % 2 else ch[0]) - 24, 0.65 * gb, 0))
        # ---------------- drums
        if A.groove and sec not in ("intro",) and not last:
            for name, steps, vel in GROOVES[A.groove]:
                if en < 0.65 and name in ("snare", "clap") and A.groove not in ("onedrop", "swing"):
                    vel *= 0.6
                for i, c in enumerate(steps):
                    if c == "x":
                        ev.append((at(bar, i), 0.2, name, 0, vel * (0.7 + 0.3 * en) * rng.uniform(0.88, 1.05), 0.15 if name in ("hat", "shaker", "ride") else 0))
            if bars > 4 and (bar + 1) < bars and secs[bar + 1][0] != sec:      # fill into the next section
                for i in (12, 13, 14, 15):
                    ev.append((at(bar, i), 0.2, "tom" if A.groove not in ("four", "trap", "synth") else "clap", 0, 0.55, 0))
        # ---------------- lead melody (motif-based)
        if melody and sec in ("verse", "chorus", "bridge") and not last:
            if sec not in motifs:
                motifs[sec] = _motif(np.random.default_rng(A.motif_seed + zlib.crc32(sec.encode()) % 1000), 1.0 if sec == "chorus" else 0.6)
            rhythm, steps = motifs[sec]
            half = (bar % 2)
            base_deg = 2 + (2 if sec == "chorus" else 0) + (1 if sec == "bridge" else 0)
            var = (bar // 2) % 4          # A A' B A''
            tpos = 0.0
            for j, (d, stp) in enumerate(zip(rhythm, steps)):
                if (tpos >= 4) != bool(half):
                    tpos += d
                    continue
                sd = base_deg + stp + (1 if var == 1 and j == len(steps) - 1 else 0) + (2 if var == 2 else 0)
                # strong beats snap to the chord
                if tpos % 2 == 0:
                    tones = [deg, deg + 2, deg + 4]
                    sd = min((tt + 7 * o for tt in tones for o in (-1, 0, 1)), key=lambda x: abs(x - sd))
                sd = int(np.clip(sd, 0, 13))
                mm = root + 12 + A.scale[sd % 7] + 12 * (sd // 7)
                tt = t0 + (tpos - (4 if half else 0)) * beat + rng.uniform(-0.01, 0.01)
                lv = (0.55 + 0.2 * en) * GAIN.get(A.lead, 1)
                ev.append((tt, d * beat * 0.95, A.lead, mm, lv, 0.12))
                tpos += d
    return ev, A.bpm, bars * 4 * beat, A
