"""Source-filter voice synthesis, computed sample by sample from physics.

Voiced sound: every glottal cycle is synthesised on its own (pitch-
synchronous).  A glottal-flow-derivative pulse (KLGLOTT88 shape, exact
sub-sample position) is shaped by the source tilt, then by the vocal-tract
transfer function of a cascade of digital formant resonators plus a nasal
pole/zero pair, evaluated for that cycle's articulation.  Cycles are
overlap-added, so formants glide continuously with no frame clicks.

Noise: aspiration (shaped by the same vocal tract, gated by the glottal
opening so breathy voice "rides" on the pulses), frication (per-phoneme
turbulence spectra) and stop bursts.
"""
from __future__ import annotations

import numpy as np

from .phonemes import DIPH, OBSTRUENT, P, SYLLABIC, vowel_formants

SR = 44100
FRAME = 0.005
NFFT = 2048
RETURN_PHASE = True
F0_LOUD = True


def _gauss_smooth(x, sigma_frames):
    if sigma_frames <= 0:
        return x
    r = int(3 * sigma_frames) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_frames) ** 2)
    k /= k.sum()
    pad = np.pad(x, [(r, r)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    if x.ndim == 1:
        return np.convolve(pad, k, "valid")
    return np.stack([np.convolve(pad[:, j], k, "valid") for j in range(x.shape[1])], 1)


def _seg_target(s, voice):
    """Formant target (F1..F3) and bandwidth of a segment."""
    p = P[s.ph]
    if s.ph in SYLLABIC:
        F = np.array(vowel_formants(s.ph, voice.femininity, 0)) * voice.tract
    else:
        F = np.array(p.F) * (1 + 0.16 * voice.femininity) * voice.tract
    B = np.array(p.B, float)
    return F, B


def build_tracks(segs, total, voice, sing=False, f0=None):
    n = int(total / FRAME) + 2
    tt = np.arange(n) * FRAME
    fem = voice.femininity
    kt, kF, kB = [], [], []
    real = [s for s in segs if not s.ph.startswith("_")]

    def neighbour(i, step):
        j = i + step
        while 0 <= j < len(real):
            if real[j].ph not in OBSTRUENT:
                return _seg_target(real[j], voice)[0]
            j += step
        return None

    for i, s in enumerate(real):
        p = P[s.ph]
        F, B = _seg_target(s, voice)
        if s.ph in DIPH:
            F2 = np.array(vowel_formants(s.ph, fem, 1)) * voice.tract
            kt += [s.t0 + 0.28 * s.dur, s.t0 + 0.82 * s.dur]
            kF += [F, F2]; kB += [B, B]
        elif s.ph in SYLLABIC:
            if sing:
                kt += [s.t0 + 0.2 * s.dur, s.t0 + 0.85 * s.dur]
                kF += [F, F]; kB += [B, B]
            else:
                kt.append(s.t0 + 0.5 * s.dur); kF.append(F); kB.append(B)
        elif p.kind in ("glide", "liquid", "nasal"):
            kt.append(s.t0 + 0.5 * s.dur); kF.append(F); kB.append(B)
        else:
            for t_edge, step in ((s.t0 + 0.002, -1), (s.t1 - 0.002, 1)):
                nb = neighbour(i, step)
                Fe = F.copy()
                if nb is not None:
                    Fe[1:] = F[1:] + p.blend * (nb[1:] - F[1:])
                    if p.kind == "aspir":
                        Fe = nb.copy()
                kt.append(t_edge); kF.append(Fe); kB.append(B)
    kt = np.array(kt); kF = np.array(kF); kB = np.array(kB)
    order = np.argsort(kt)
    kt, kF, kB = kt[order], kF[order], kB[order]
    F = np.stack([np.interp(tt, kt, kF[:, j]) for j in range(3)], 1)
    B = np.stack([np.interp(tt, kt, kB[:, j]) for j in range(3)], 1)
    F = _gauss_smooth(F, 2.6)
    if sing and f0 is not None:
        # formant tuning: on high notes F1 follows the pitch (louder, clearer)
        f0n = np.interp(tt, np.arange(len(f0)) * FRAME, f0)
        F[:, 0] = np.maximum(F[:, 0], f0n * 1.08)
        F[:, 1] = np.maximum(F[:, 1], F[:, 0] + 250)
    B = _gauss_smooth(B, 2.0)

    AV = np.zeros(n); AH = np.zeros(n); AF = np.zeros(n); NAS = np.zeros(n)
    CL = np.zeros(n); CR = np.zeros(n)
    FR = np.full(n, -1)
    bursts = []
    tr_final_statement = {s.phrase for s in segs if s.ph in ("_.", "_!")}
    # audible in-breaths before a new sentence (not before the first)
    for s in segs:
        if s.ph in ("_.", "_!", "_?") and s.dur > 0.3 and s.t1 < total - 0.3:
            a, b = int((s.t0 + 0.35 * s.dur) / FRAME), int((s.t1 - 0.04) / FRAME)
            if b > a:
                w = np.sin(np.linspace(0, np.pi, b - a)) ** 1.5
                AH[a:b] = np.maximum(AH[a:b], voice.breaths * 0.16 * w)
    for i, s in enumerate(real):
        p = P[s.ph]
        a, b = int(s.t0 / FRAME), int(s.t1 / FRAME) + 1
        if s.ph in SYLLABIC:
            AV[a:b] = 1.0 if s.stress != 0 else 0.82
            if s.final and not sing:
                # phrase-final vowels relax: quieter, breathier, a touch of
                # vocal fry at the very end of statements
                m = np.linspace(0, 1, b - a)
                AV[a:b] *= 1 - 0.35 * m ** 2
                AH[a:b] = np.maximum(AH[a:b], 0.12 * m ** 2)
                if s.phrase in tr_final_statement:
                    CR[a:b] = voice.creak * np.clip((m - 0.55) / 0.3, 0, 1)
        elif p.kind in ("glide", "liquid", "nasal"):
            AV[a:b] = p.av
            NAS[a:b] = p.nasal
        elif p.kind == "fric":
            AV[a:b] = p.av
            AF[a:b] = p.af
            FR[a:b] = i
        elif p.kind == "aspir":
            AH[a:b] = 0.42
        elif p.kind in ("stop", "affric"):
            c = int((s.t0 + s.closure) / FRAME)
            AV[a:c] = 0.35 if p.voiced else 0.0      # voice bar (low-passed below)
            CL[a:c] = 1.0
            rel = s.t0 + s.closure
            nxt = real[i + 1] if i + 1 < len(real) else None
            f2n = _seg_target(nxt, voice)[0][1] if nxt is not None else 1800
            bursts.append((rel, s.ph, p.af, f2n))
            if p.kind == "affric":
                e = int(s.t1 / FRAME) + 1
                AF[c:e] = p.af * 0.9
                FR[c:e] = i
                AV[c:e] = p.av
            if s.asp > 0:
                e = int((rel + s.asp) / FRAME) + 1
                AH[c:e] = 0.75
                AV[c:e] = 0.0
            else:
                AV[c:b] = max(p.av, 0.5) if p.voiced else 0.0
            if p.voiced and nxt is not None and nxt.ph in SYLLABIC:
                AV[c:b] = 0.7
    AV = _gauss_smooth(AV, 1.6)
    AH = _gauss_smooth(AH, 1.2)
    AF = _gauss_smooth(AF, 1.0)
    NAS = _gauss_smooth(NAS, 4.0)   # nasality spreads into neighbouring vowels
    CL = _gauss_smooth(CL, 0.8)
    CR = _gauss_smooth(CR, 2.0)
    return dict(t=tt, F=F, B=B, AV=AV, AH=AH, AF=AF, FR=FR, NAS=NAS, CL=CL, CR=CR,
                bursts=bursts, real=real)


def _resonator(f, bw, z1, zero=False):
    """Digital resonator response at z^-1 = z1, normalised to unity at DC.
    f, bw: (M,1) arrays; z1: (1,K) complex."""
    r = np.exp(-np.pi * bw / SR)
    c = -2 * r * np.cos(2 * np.pi * f / SR)
    d = r * r
    num = 1 + c + d
    den = 1 + c * z1 + d * z1 * z1
    return den / num if zero else num / den


def tract_response(F, B, F4, F5, nas, z1):
    """Vocal-tract transfer function for M articulations at K frequencies."""
    H = np.ones((F.shape[0], z1.shape[1]), complex)
    for j in range(3):
        H *= _resonator(F[:, j:j + 1], B[:, j:j + 1], z1)
    H *= _resonator(np.full((F.shape[0], 1), F4), np.full((F.shape[0], 1), 250.0), z1)
    H *= _resonator(np.full((F.shape[0], 1), F5), np.full((F.shape[0], 1), 300.0), z1)
    # the vocal tract has many more resonances above F5; without them a
    # 44.1 kHz cascade sounds muffled.  Add the tube's higher poles.
    spacing = max(F5 - F4, 700.0) * 1.15
    fk = F5 + spacing
    while fk < 17000:
        bw = 250 + 0.06 * fk
        H *= _resonator(np.full((F.shape[0], 1), fk), np.full((F.shape[0], 1), bw), z1)
        fk += spacing
    # nasal pole/zero: cancel when oral, separate during nasal sounds
    fnz = 270 + 230 * nas[:, None]
    H *= _resonator(np.full_like(fnz, 270.0), np.full_like(fnz, 100.0), z1)
    H *= _resonator(fnz, np.full_like(fnz, 100.0), z1, zero=True)
    return H


def voiced(tr, f0_frames, voice, total, seed=0, oq_track=None, tilt_track=None):
    rng = np.random.default_rng(seed + 11)
    ns = int(total * SR)
    tf = tr["t"]
    ts = np.arange(ns) / SR
    f0 = np.interp(ts, tf, f0_frames[:len(tf)] if len(f0_frames) >= len(tf) else
                   np.pad(f0_frames, (0, len(tf) - len(f0_frames)), mode="edge"))
    cr_s = np.interp(ts, tf, tr["CR"])
    f0 = f0 * (1 - 0.38 * cr_s)                  # fry: low, irregular pulses
    phase = np.cumsum(f0 / SR)
    marks_i = np.nonzero(np.diff(np.floor(phase)) > 0)[0] + 1
    if len(marks_i) == 0:
        return np.zeros(ns), np.zeros(ns)
    frac = (phase[marks_i] - np.floor(phase[marks_i])) / np.maximum(f0[marks_i] / SR, 1e-9)
    tm = (marks_i - frac) / SR
    crm = np.interp(tm, ts, cr_s)
    tm = tm + (voice.jitter + 0.06 * crm) * rng.standard_normal(len(tm)) / np.interp(tm, ts, f0) * 0.5
    av = np.interp(tm, tf, tr["AV"])
    keep = av > 0.004
    tm, av, crm = tm[keep], av[keep], crm[keep]
    f0m = np.interp(tm, ts, f0)
    Fm = np.stack([np.interp(tm, tf, tr["F"][:, j]) for j in range(3)], 1)
    Bm = np.stack([np.interp(tm, tf, tr["B"][:, j]) for j in range(3)], 1)
    nas = np.interp(tm, tf, tr["NAS"])
    cl = np.interp(tm, tf, tr["CL"])
    # nasal murmur: low F1, damped highs
    Fm[:, 0] = Fm[:, 0] * (1 - 0.3 * nas) + 260 * 0.3 * nas
    Bm = Bm * (1 + 0.8 * nas[:, None])
    # bandwidths widen for low F1 (glottal losses) and with breathiness
    Bm[:, 0] += 30 * voice.breath
    oq = np.clip(voice.oq + 0.12 * (1 - av) if oq_track is None else
                 np.interp(tm, tf, oq_track), 0.35, 0.9)
    tilt = voice.tilt + 5.0 * (1 - np.clip(av, 0, 1)) if tilt_track is None else \
        np.interp(tm, tf, tilt_track)
    amp = av * (1 + voice.shimmer * rng.standard_normal(len(tm)))
    amp *= np.clip(f0m / voice.base_f0, 0.6, 1.8) ** (0.55 * F0_LOUD)          # louder when higher
    amp *= 1 - 0.45 * crm * (np.arange(len(tm)) % 2)               # fry: alternating pulses
    out = np.zeros(ns + NFFT + 8)
    freqs = np.fft.rfftfreq(NFFT, 1 / SR)
    z1 = np.exp(-2j * np.pi * freqs / SR)[None, :]
    n_idx = np.arange(NFFT)[None, :]
    for b0 in range(0, len(tm), 256):
        sl = slice(b0, b0 + 256)
        st = np.floor(tm[sl] * SR).astype(int)
        fr = tm[sl] * SR - st
        T0 = SR / f0m[sl]
        Te = (oq[sl] * T0)[:, None]
        t = n_idx - fr[:, None]
        # glottal flow derivative: KLGLOTT88 open phase + exponential return
        # phase (LF-style) so the closure is fast but not a perfect click
        ta = (0.018 + 0.03 * voice.breath + 0.02 * oq[sl] - 0.0) [:, None] * T0[:, None]
        g = np.where((t >= 0) & (t < Te), 2 * t / Te - 3 * t * t / (Te * Te), 0.0)
        tr_ = t - Te
        if RETURN_PHASE:
            g = g + np.where((tr_ >= 0) & (tr_ < T0[:, None] - Te), -np.exp(-tr_ / ta), 0.0)
        X = np.fft.rfft(g, axis=1)
        X *= (1 + (freqs[None, :] / 1200.0) ** 2) ** (-np.maximum(tilt[sl, None] - 2.0 * RETURN_PHASE, 0) / 12.0)
        # stop closure: sound only leaks through the walls (voice bar)
        X *= (1 + (freqs[None, :] / 350.0) ** 2) ** (-1.5 * cl[sl, None])
        H = tract_response(Fm[sl], Bm[sl], voice.F4 * voice.tract, voice.F5 * voice.tract,
                           nas[sl], z1)
        y = np.fft.irfft(X * H, NFFT, axis=1) * amp[sl, None]
        for k in range(y.shape[0]):
            s0 = st[k]
            if 0 <= s0 < ns:
                out[s0:s0 + NFFT] += y[k]
    # glottal-opening gate, used to modulate breath noise
    ph = phase - np.floor(phase)
    oq_s = np.interp(ts, tm, oq) if len(tm) else np.full(ns, voice.oq)
    gate = np.clip((oq_s - ph) * 8, 0, 1) * 0.75 + 0.25
    return out[:ns], gate


def _stft_shape(noise, mags_per_frame, hop=256, n=1024):
    """Shape white noise by a per-frame magnitude spectrum (K bins)."""
    win = np.hanning(n + 1)[:-1]
    ns = len(noise)
    nf = (ns + n) // hop + 1
    pad = np.pad(noise, (n, n + hop * 2))
    out = np.zeros(len(pad))
    wsum = np.zeros(len(pad))
    for f0 in range(0, nf, 512):
        idx = np.arange(f0, min(nf, f0 + 512))
        if len(idx) == 0:
            break
        pos = idx[:, None] * hop + np.arange(n)[None, :]
        fr = pad[pos] * win
        X = np.fft.rfft(fr, axis=1) * mags_per_frame(idx * hop - n)
        y = np.fft.irfft(X, n, axis=1) * win
        np.add.at(out, pos.ravel(), y.ravel())
        np.add.at(wsum, pos.ravel(), np.tile(win * win, len(idx)))
    out = out / np.maximum(wsum, 1e-3)
    return out[n:n + ns]


def _band_shape(freqs, bands, scale):
    s = np.zeros_like(freqs)
    for fc, bw, g in bands:
        s += 10 ** (g / 20) * np.exp(-0.5 * ((freqs - fc * scale) / (bw * scale / 2)) ** 2)
    return s


def noise_parts(tr, voice, total, gate, seed=0):
    rng = np.random.default_rng(seed + 23)
    ns = int(total * SR)
    tf = tr["t"]
    freqs = np.fft.rfftfreq(1024, 1 / SR)
    z1 = np.exp(-2j * np.pi * freqs / SR)[None, :]
    fscale = (1 + 0.12 * voice.femininity) * voice.tract
    av_s = np.interp(np.arange(ns) / SR, tf, tr["AV"])

    # aspiration / breath through the vocal tract
    def asp_mag(samples):
        t = np.clip(samples / SR, 0, total)
        F = np.stack([np.interp(t, tf, tr["F"][:, j]) for j in range(3)], 1)
        B = np.stack([np.interp(t, tf, tr["B"][:, j]) for j in range(3)], 1) + 80
        H = np.abs(tract_response(F, B, voice.F4 * voice.tract, voice.F5 * voice.tract,
                                  np.interp(t, tf, tr["NAS"]), z1))
        return H * (1 + (freqs / 2500.0) ** 2) ** -0.25 * (freqs > 300)

    asp = _stft_shape(rng.standard_normal(ns), asp_mag)
    asp /= np.sqrt(np.mean(asp ** 2)) + 1e-12
    ah_s = np.interp(np.arange(ns) / SR, tf, tr["AH"])
    breath = asp * (ah_s + voice.breath * 0.55 * av_s * gate)

    # frication: per-phoneme turbulence spectra
    real = tr["real"]
    shapes = {}
    for i, s in enumerate(real):
        p = P[s.ph]
        if p.noise:
            shapes[i] = _band_shape(freqs, p.noise, fscale)
    FR = tr["FR"]

    def fric_mag(samples):
        fi = np.clip((samples / SR / FRAME).astype(int), 0, len(FR) - 1)
        m = np.zeros((len(samples), len(freqs)))
        for k, f in enumerate(fi):
            j = FR[f]
            if j < 0:
                # find the nearest fricative in a small window (smoothed AF tails)
                lo, hi = max(0, f - 6), min(len(FR), f + 7)
                c = FR[lo:hi][FR[lo:hi] >= 0]
                if len(c) == 0:
                    continue
                j = c[0]
            m[k] = shapes.get(j, 0)
        return m

    fric = _stft_shape(rng.standard_normal(ns), fric_mag)
    act = np.repeat(FR >= 0, int(FRAME * SR))[:ns]
    if act.any():
        fric /= np.sqrt(np.mean(fric[:len(act)][act] ** 2)) + 1e-12
    af_s = np.interp(np.arange(ns) / SR, tf, tr["AF"])
    # voiced fricatives: turbulence pulses with the glottis
    fric = fric * af_s * np.where(av_s > 0.2, 0.55 + 0.45 * gate, 1.0)

    # stop bursts
    burst = np.zeros(ns)
    blen = int(0.025 * SR)
    bf = np.fft.rfftfreq(blen * 2, 1 / SR)
    for t0, ph, amp, f2n in tr["bursts"]:
        p = P[ph]
        i0 = int(t0 * SR)
        if i0 >= ns:
            continue
        bands = list(p.burst)
        if ph in ("K", "G"):
            bands = [(max(f2n * 1.05, 1400) / fscale, 900, 0), (3600, 1500, -10)]
        sh = _band_shape(bf, bands, fscale)
        x = rng.standard_normal(blen * 2)
        x = np.fft.irfft(np.fft.rfft(x) * sh, blen * 2)[:blen]
        x /= np.sqrt(np.mean(x ** 2)) + 1e-12
        env = np.exp(-np.arange(blen) / ((0.004 if p.voiced else 0.007) * SR)) * \
            (1 - np.exp(-np.arange(blen) / 20.0))
        seg = x * env * amp * (0.7 if p.voiced else 1.0)
        e = min(ns, i0 + blen)
        burst[i0:e] += seg[:e - i0]
    return breath, fric, burst
