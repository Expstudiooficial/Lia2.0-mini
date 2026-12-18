"""M-1: code-only music synthesis and composition (numpy). No samples, no trained weights."""
import numpy as np

SR = 44100
NOTE = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}
MINOR = [0, 2, 3, 5, 7, 8, 10]
MAJOR = [0, 2, 4, 5, 7, 9, 11]


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def env_adsr(n, a, d, s, r, sr=SR):
    t = np.arange(n) / sr
    dur = n / sr
    e = np.where(t < a, t / max(a, 1e-4), s + (1 - s) * np.exp(-(t - a) / max(d, 1e-3)))
    rel = np.clip((dur - t) / max(r, 1e-3), 0, 1)
    return e * rel


# ------------------------------------------------------------------ instruments
def piano(m, dur, vel=0.7, rng=None):
    rng = rng or np.random.default_rng(int(m))
    f = hz(m)
    n = int((dur + 2.2 * (1.2 - m / 127)) * SR)
    t = np.arange(n) / SR
    B = 0.00012 * (f / 261.6) ** 1.6 + 0.00004
    out = np.zeros(n)
    nh = int(min(28, (SR / 2.2) / f))
    for h in range(1, nh + 1):
        fh = f * h * np.sqrt(1 + B * h * h)
        amp = (1.0 / h ** (0.85 - 0.25 * vel)) * abs(np.sin(np.pi * h * 0.115)) * (1 + 0.6 * vel * (h > 3))
        d1 = (0.9 + 0.004 * f) * (1 + 0.55 * h)
        d2 = d1 / 5
        for det, w in ((0.0, 0.5), (0.35, 0.3), (-0.4, 0.3)):  # three strings, slight beating
            ph = rng.uniform(0, 2 * np.pi)
            out += w * amp * np.sin(2 * np.pi * fh * 2 ** (det / 1200) * t + ph) * (0.65 * np.exp(-t * d1) + 0.35 * np.exp(-t * d2))
    # hammer thump + noise
    nz = rng.standard_normal(n) * np.exp(-t * 90) * 0.05 * vel
    nz = np.convolve(nz, np.ones(6) / 6, "same")
    out += nz + 0.12 * np.sin(2 * np.pi * f * 0.5 * t) * np.exp(-t * 14) * vel
    out *= np.minimum(1, t * 400) * np.clip((dur + 1.6 - t) / 1.6, 0, 1) ** 1.3 if dur > 0 else 1
    return out * (0.2 + 0.8 * vel) * 0.4


def pad(m, dur, vel=0.6, bright=0.5):
    f = hz(m)
    n = int((dur + 1.2) * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    nh = int(min(40, 9000 / f))
    for det in (-9, -3, 4, 10):
        fd = f * 2 ** (det / 1200)
        vib = 1 + 0.0012 * np.sin(2 * np.pi * (4.7 + det * 0.03) * t) * np.minimum(1, t)
        ph = 2 * np.pi * np.cumsum(fd * vib) / SR
        for h in range(1, nh + 1):
            out += np.sin(h * ph + h * det) / h * np.exp(-h * f / (2500 + 9000 * bright))
    e = env_adsr(n, 0.6, 0.5, 0.85, 1.0)
    return out * e * 0.07 * (0.4 + vel)


def strings(m, dur, vel=0.6):
    return pad(m, dur, vel, 0.75) * 1.2


def bass(m, dur, vel=0.8):
    f = hz(m)
    n = int((dur + 0.3) * SR)
    t = np.arange(n) / SR
    out = np.sin(2 * np.pi * f * t) + 0.45 * np.sin(4 * np.pi * f * t) * np.exp(-t * 4) + 0.2 * np.sin(6 * np.pi * f * t) * np.exp(-t * 8)
    return out * env_adsr(n, 0.008, 0.25, 0.6, 0.15) * 0.5 * vel


def pluck(m, dur, vel=0.7):
    """Karplus-Strong string with period-wise vectorised recursion."""
    f = hz(m)
    P = int(round(SR / f))
    n = int((dur + 1.5) * SR)
    rng = np.random.default_rng(int(m) * 7)
    buf = rng.uniform(-1, 1, P)
    buf = np.convolve(buf, np.ones(3) / 3, "same")
    out = np.zeros(n)
    cur = buf.copy()
    decay = 0.9965 ** (1 + f / 400)
    for i in range(0, n, P):
        seg = cur[: min(P, n - i)]
        out[i:i + len(seg)] = seg
        cur = decay * 0.5 * (cur + np.roll(cur, 1))
    return out * 0.5 * vel * np.clip((dur + 1.0 - np.arange(n) / SR), 0, 1)


def kick(vel=1.0):
    n = int(0.5 * SR)
    t = np.arange(n) / SR
    fr = 48 + 110 * np.exp(-t * 28)
    ph = 2 * np.pi * np.cumsum(fr) / SR
    return (np.sin(ph) * np.exp(-t * 7.5) + 0.3 * np.random.default_rng(1).standard_normal(n) * np.exp(-t * 120)) * vel * 0.9


def snare(vel=0.8):
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(2)
    nz = rng.standard_normal(n)
    nz = nz - np.convolve(nz, np.ones(8) / 8, "same")  # crude high-pass
    return (nz * np.exp(-t * 20) * 0.6 + np.sin(2 * np.pi * 190 * t) * np.exp(-t * 28) * 0.5) * vel * 0.6


def hat(vel=0.5, open_=False):
    n = int((0.25 if open_ else 0.06) * SR)
    t = np.arange(n) / SR
    nz = np.random.default_rng(3 + open_).standard_normal(n)
    nz = np.diff(nz, prepend=0)
    return nz * np.exp(-t * (14 if open_ else 70)) * vel * 0.18


# ------------------------------------------------------------------ effects
def reverb_ir(seconds=2.6, seed=5, damp=3500):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = np.stack([rng.standard_normal(n), rng.standard_normal(n)], 1) * np.exp(-t * 2.6)[:, None]
    # darken the tail progressively
    spec = np.fft.rfft(ir, axis=0)
    fr = np.fft.rfftfreq(n, 1 / SR)
    spec *= (1 / (1 + (fr / damp) ** 2))[:, None]
    ir = np.fft.irfft(spec, n, axis=0)
    ir[: int(0.012 * SR)] *= np.linspace(0, 1, int(0.012 * SR))[:, None]
    return ir / np.sqrt((ir ** 2).sum())


def fft_conv(x, ir):
    n = len(x) + len(ir) - 1
    N = 1 << (n - 1).bit_length()
    return np.stack([np.fft.irfft(np.fft.rfft(x[:, c], N) * np.fft.rfft(ir[:, c], N), N)[:n] for c in range(2)], 1)


# ------------------------------------------------------------------ composition
STYLES = {
    "piano":     dict(bpm=76, minor=True, prog=[0, 5, 2, 6], drums=False, pad=True, bass=True, swing=0.0),
    "lofi":      dict(bpm=78, minor=True, prog=[1, 4, 0, 5], drums=True, pad=True, bass=True, swing=0.18),
    "cinematic": dict(bpm=68, minor=True, prog=[0, 5, 2, 6], drums=False, pad=True, bass=True, swing=0.0),
    "happy":     dict(bpm=104, minor=False, prog=[0, 4, 5, 3], drums=True, pad=True, bass=True, swing=0.05),
}


def _chord(scale, root_midi, degree, seventh=True):
    notes = []
    for k in (0, 2, 4, 6) if seventh else (0, 2, 4):
        d = degree + k
        notes.append(root_midi + scale[d % 7] + 12 * (d // 7))
    return notes


def _voice_lead(prev, notes):
    """Pick the inversion of `notes` (pitch classes) closest to the previous voicing."""
    base = [n % 12 for n in notes[:3]]
    best, bd = None, 1e9
    for inv in range(3):
        for octv in (48, 60):
            v = sorted(base[(i + inv) % 3] + octv + (12 if (i + inv) >= 3 else 0) for i in range(3))
            v = [x if x >= octv else x + 12 for x in v]
            d = sum(abs(a - b) for a, b in zip(sorted(prev), sorted(v))) if prev else 0
            if d < bd:
                best, bd = sorted(v), d
    return best


def compose(style="piano", key="A", bars=16, seed=1, melody=True):
    """Compose with the arranger (style choices differ per seed)."""
    from .arranger import compose as _c
    ev, bpm, total, _ = _c(style, key, bars, seed, melody)
    return ev, bpm, total


def compose_classic(style="piano", key="A", bars=16, seed=1, melody=True):
    S = STYLES[style]
    rng = np.random.default_rng(seed)
    scale = MINOR if S["minor"] else MAJOR
    root = 48 + NOTE[key]
    beat = 60 / S["bpm"]
    events = []
    prog = S["prog"]
    sw = S["swing"]
    # two-bar phrase templates (offset in beats, length, scale-step); A A' B A'' form
    phrases = [
        [(0, 1.5, 0), (1.5, .5, 1), (2, 1.5, 2), (3.5, .5, 1), (4, 2, 0), (6, 1, -1), (7, 1, 0)],
        [(0, 1, 2), (1, 1, 1), (2, 1, 0), (3, 1, 1), (4, 1.5, 2), (5.5, .5, 3), (6, 2, 2)],
        [(0, .5, 0), (.5, .5, 2), (1, 1, 4), (2, 2, 3), (4, 1, 2), (5, 1, 1), (6, 2, 0)],
    ]
    form = [0, 0, 1, 0, 2, 2, 1, 0]
    anchor = int(rng.integers(2, 5))
    prev_v = None
    for bar in range(bars):
        t0 = bar * 4 * beat
        ch = prog[bar % len(prog)]
        notes = _chord(scale, root, ch)
        voicing = _voice_lead(prev_v, notes)
        prev_v = voicing
        arc = np.sin(np.pi * min(bar / max(bars - 1, 1), 1)) ** 0.7  # dynamic arc across the piece
        # left hand: bass note + broken chord, varied pattern each 4 bars
        pat = ([0, 1, 2, 1, 2, 1, 2, 1], [0, 2, 1, 2, 0, 2, 1, 2], [0, 1, 2, 1, 0, 1, 2, 1])[(bar // 4) % 3]
        events.append((t0, 3.6 * beat, "piano", notes[0] - 24, 0.5 + 0.1 * arc, -0.2))
        for i, k in enumerate(pat):
            tt = t0 + i * 0.5 * beat + (sw * 0.5 * beat if i % 2 else 0) + rng.uniform(-.008, .008)
            events.append((tt, 1.3 * beat, "piano", voicing[k] - 12, (0.34 + 0.1 * (i % 4 == 0) + 0.12 * arc) + rng.uniform(-.03, .03), -0.15))
        # right hand: phrase form, rests, climax octave
        if melody and 2 <= bar < bars - 2:
            ph = phrases[form[((bar - 2) // 2) % len(form)]]
            second = (bar % 2 == 1)
            for off, d, step in ph:
                if (off >= 4) != second:
                    continue
                if rng.random() < 0.08:
                    continue  # breathing room
                deg = anchor + step + (ch % 3 == 0) * 1 + (ch >= 4)
                deg = int(np.clip(deg, 0, 10))
                m_ = root + 12 + scale[deg % 7] + 12 * (deg // 7)
                vel = 0.5 + 0.2 * arc + 0.08 * (off % 2 == 0) + rng.uniform(-.04, .04)
                tt = t0 + (off - (4 if second else 0)) * beat + rng.uniform(-.012, .012)
                events.append((tt, d * beat * 1.15, "piano", m_, vel, 0.12))
                if arc > 0.85 and d >= 1.5:
                    events.append((tt, d * beat * 1.1, "piano", m_ + 12, vel * 0.55, 0.2))
        elif melody and bar >= bars - 2:
            tone = root + 12 + scale[0 if bar == bars - 1 else 2]
            events.append((t0, 4 * beat, "piano", tone, 0.55, 0.1))
            events.append((t0, 4 * beat, "piano", root + scale[0], 0.5, -0.1))
        if S["pad"] and 4 <= bar < bars - 1:
            for k, nn in enumerate(voicing):
                events.append((t0, 4.2 * beat, "pad", nn + (12 if bar >= 8 else 0), 0.42 + 0.15 * arc, (k - 1) * 0.55))
        if S["pad"] and 8 <= bar < bars - 1:
            events.append((t0, 4.2 * beat, "strings", voicing[2] + 12, 0.5 + 0.1 * arc, 0.35))
            events.append((t0, 4.2 * beat, "strings", voicing[0] + 12, 0.45, -0.35))
        if S["bass"] and 4 <= bar < bars - 1:
            events.append((t0, 2 * beat, "bass", notes[0] - 24, 0.8, 0))
            events.append((t0 + 2.5 * beat, 1.2 * beat, "bass", (notes[2] if bar % 2 else notes[0]) - 24, 0.65, 0))
        if style in ("lofi", "happy") and bar >= 6 and bar < bars - 1:
            for i in range(8):
                events.append((t0 + i * 0.5 * beat + (sw * 0.5 * beat if i % 2 else 0), 1.2 * beat, "pluck", voicing[(i * 2) % 3] + 12, 0.3 + 0.1 * (i % 4 == 0), 0.4))
        if S["drums"] and 4 <= bar < bars - 1:
            for i in range(8):
                tt = t0 + i * 0.5 * beat + (sw * 0.5 * beat if i % 2 else 0)
                events.append((tt + rng.uniform(-.006, .006), 0.1, "hat", 0, 0.3 + 0.22 * (i % 2 == 0) + rng.uniform(-.05, .05), 0.2))
            events.append((t0, .3, "kick", 0, 1.0, 0))
            events.append((t0 + (2.5 if bar % 2 else 2.0) * beat + sw * .5 * beat, .3, "kick", 0, 0.8, 0))
            events.append((t0 + 1 * beat, .3, "snare", 0, 0.8, 0))
            events.append((t0 + 3 * beat, .3, "snare", 0, 0.85, 0))
    return events, S["bpm"], bars * 4 * beat


def render(events, total, seed=1, reverb=0.28, lofi=False):
    n = int((total + 5) * SR)
    dry = np.zeros((n, 2))
    wet = np.zeros((n, 2))
    rng = np.random.default_rng(seed)
    from . import instruments as I
    melodic = {"piano": lambda m, d, v: piano(m, d, v, rng), "pad": pad, "strings": strings, "bass": bass,
               "pluck": pluck}
    for nm in ("guitar", "nylon", "harp", "eguitar", "flute", "violin", "cello", "epiano", "organ",
               "marimba", "vibes", "bells", "brass", "lead", "choir"):
        melodic[nm] = getattr(I, nm)
    drums = {"kick": kick, "snare": snare, "hat": hat, "kick808": I.kick808, "clap": I.clap,
             "tom": I.tom, "shaker": I.shaker, "ride": I.ride}
    cache = {}
    for t, dur, inst, m, vel, pan in events:
        if inst in drums:
            k = (inst, round(vel, 2))
            if k not in cache:
                cache[k] = drums[inst](vel)
            s = cache[k]
        else:
            k = (inst, m, round(dur, 2), round(vel, 2))
            if k not in cache:
                cache[k] = melodic.get(inst, melodic["piano"])(m, dur, vel)
            s = cache[k]
        i = max(0, int(t * SR))
        L = min(len(s), n - i)
        if L <= 0:
            continue
        gl, gr = np.sqrt((1 - pan) / 2), np.sqrt((1 + pan) / 2)
        dry[i:i + L, 0] += s[:L] * gl
        dry[i:i + L, 1] += s[:L] * gr
        send = 0.0 if inst in ("kick", "kick808", "bass") else (0.55 if inst in ("pad", "strings", "choir") else 1.0)
        wet[i:i + L, 0] += s[:L] * gl * send
        wet[i:i + L, 1] += s[:L] * gr * send
    # keep low-end mud out of the reverb: subtract a ~200 Hz moving-average low-pass
    k = int(SR / 200)
    for c in range(2):
        lp = np.convolve(wet[:, c], np.ones(k) / k, "same")
        wet[:, c] -= lp
    rv = fft_conv(wet, reverb_ir())[:n]
    mix = dry + reverb * rv * 1.6
    # gentle bus compression / saturation, fade, normalise to -1 dBFS
    if lofi:
        spec = np.fft.rfft(mix, axis=0)
        fr = np.fft.rfftfreq(n, 1 / SR)
        spec *= (1 / (1 + (fr / 5200) ** 4))[:, None]
        mix = np.fft.irfft(spec, n, axis=0)
        crackle = (rng.random(n) > 0.9993) * rng.standard_normal(n) * 0.05
        mix += np.convolve(crackle, [1, -0.6], "same")[:, None] + rng.standard_normal((n, 1)) * 0.0015
    # subtle stereo widening: delay the side signal by ~12 ms
    d = int(0.012 * SR)
    side = (mix[:, 0] - mix[:, 1]) * 0.5
    mix[d:, 0] += 0.18 * side[:-d]
    mix[d:, 1] -= 0.18 * side[:-d]
    mix = np.tanh(mix * 1.15) / np.tanh(1.15)
    mix *= np.clip((total + 3.5 - np.arange(n) / SR) / 3.0, 0, 1)[:, None]
    mix /= max(np.abs(mix).max(), 1e-9) / 0.89
    return mix


def make(style="piano", key="A", bars=16, seed=1):
    from .arranger import compose as _c, resolve
    ev, bpm, total, A = _c(style, key, bars, seed)
    rv = {"ambient": 0.45, "cinematic": 0.38, "orchestral": 0.38, "classical": 0.32, "ballad": 0.32,
          "edm": 0.2, "rock": 0.18, "hiphop": 0.15}.get(A.style, 0.26)
    return render(ev, total, seed, reverb=rv, lofi=A.lofi), bpm
