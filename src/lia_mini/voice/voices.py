"""Voice presets.  A voice is a handful of physical numbers: vocal-fold
pitch and pulse shape, vocal-tract length, breathiness, jitter/shimmer."""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Voice:
    name: str
    base_f0: float = 200.0       # speaking pitch, Hz
    range_st: float = 5.0        # intonation range, semitones
    femininity: float = 1.0      # 0 = adult male vowel space, 1 = adult female
    tract: float = 1.0           # >1 shorter tract (brighter), <1 longer (darker)
    F4: float = 4100.0
    F5: float = 4900.0
    oq: float = 0.62             # open quotient of the glottal pulse
    tilt: float = 4.5            # source spectral tilt (dB per octave above ~1.2 kHz)
    breath: float = 0.18         # breathiness (aspiration riding on the voice)
    jitter: float = 0.005        # cycle-to-cycle pitch irregularity
    shimmer: float = 0.035       # cycle-to-cycle amplitude irregularity
    rate: float = 1.0            # speaking rate
    expressive: float = 1.0      # pitch-accent strength
    vibrato: float = 0.45        # singing vibrato depth (semitones)
    vib_rate: float = 5.4        # singing vibrato rate (Hz)
    room: float = 0.06           # small-room ambience mix
    creak: float = 0.0           # vocal fry at the end of statements (0..1)
    breaths: float = 1.0         # audible in-breaths between sentences


VOICES = {
    # Lia's flagship voice: warm, slightly breathy young-adult female
    "luna": Voice("luna", base_f0=208, range_st=6.0, femininity=1.0, tract=1.0,
                  F4=4150, F5=4950, oq=0.64, tilt=4.8, breath=0.2, jitter=0.005,
                  shimmer=0.035, expressive=1.1, creak=0.55),
    "aria": Voice("aria", base_f0=232, range_st=7.0, femininity=1.0, tract=1.04,
                  F4=4300, F5=5100, oq=0.58, tilt=3.8, breath=0.12, expressive=1.25, creak=0.3),
    "nova": Voice("nova", base_f0=118, range_st=4.5, femininity=0.0, tract=1.0,
                  F4=3400, F5=4000, oq=0.55, tilt=3.6, breath=0.1, jitter=0.006,
                  shimmer=0.04, vibrato=0.35, creak=0.5),
    "orion": Voice("orion", base_f0=96, range_st=4.0, femininity=0.0, tract=0.95,
                   F4=3250, F5=3850, oq=0.5, tilt=3.2, breath=0.08, jitter=0.007,
                   shimmer=0.045, rate=0.95, vibrato=0.3),
    "kid": Voice("kid", base_f0=290, range_st=7.5, femininity=1.0, tract=1.16,
                 F4=4700, F5=5600, oq=0.62, tilt=4.0, breath=0.14, expressive=1.3),
}


def get_voice(name="luna", **overrides) -> Voice:
    v = VOICES.get(name.lower())
    if v is None:
        raise ValueError("unknown voice %r (have: %s)" % (name, ", ".join(VOICES)))
    return replace(v, **overrides) if overrides else v
