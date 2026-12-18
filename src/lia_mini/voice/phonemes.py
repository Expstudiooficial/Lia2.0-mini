"""Acoustic knowledge for every English phoneme (ARPAbet).

Numbers come from the speech-science literature (Peterson & Barney 1952,
Hillenbrand et al. 1995 vowel formants; Klatt 1979/1980 durations, consonant
loci and source amplitudes).  This table *is* the voice's knowledge: there
are no trained weights.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Hillenbrand et al. 1995 (men, women): F1 F2 F3 in Hz
VOWEL_F = {
    "IY": ((342, 2322, 3000), (437, 2761, 3372)),
    "IH": ((427, 2034, 2684), (483, 2365, 3053)),
    "EY": ((476, 2089, 2691), (536, 2530, 3047)),
    "EH": ((580, 1799, 2605), (731, 2058, 2979)),
    "AE": ((588, 1952, 2601), (669, 2349, 2972)),
    "AA": ((768, 1333, 2522), (936, 1551, 2815)),
    "AO": ((652, 997, 2538), (781, 1136, 2824)),
    "OW": ((497, 910, 2459), (555, 1035, 2828)),
    "UH": ((469, 1122, 2434), (519, 1225, 2827)),
    "UW": ((378, 997, 2343), (459, 1105, 2735)),
    "AH": ((623, 1200, 2550), (753, 1426, 2933)),
    "AX": ((500, 1400, 2500), (560, 1650, 2850)),   # schwa (reduced vowel)
    "ER": ((474, 1379, 1710), (523, 1588, 1929)),
}
# diphthongs: start / end vowel qualities
DIPH = {"AY": ("AA", "IH"), "AW": ("AA", "UH"), "OY": ("AO", "IY"),
        "EY": ("EH", "IY"), "OW": ("OW", "UW")}

# Klatt 1979 inherent / minimum durations (ms)
DUR = {
    "AA": (240, 100), "AE": (230, 80), "AH": (140, 60), "AO": (240, 100),
    "AW": (260, 100), "AY": (250, 150), "EH": (150, 70), "ER": (180, 80),
    "EY": (190, 100), "IH": (135, 40), "IY": (155, 55), "OW": (220, 80),
    "OY": (280, 150), "UH": (160, 60), "UW": (210, 70), "AX": (120, 55),
    "L": (80, 40), "R": (80, 60), "W": (80, 60), "Y": (80, 40),
    "M": (70, 60), "N": (60, 50), "NG": (95, 60),
    "F": (100, 80), "V": (60, 40), "TH": (90, 60), "DH": (50, 30),
    "S": (105, 60), "Z": (75, 40), "SH": (105, 80), "ZH": (70, 40), "HH": (80, 20),
    "P": (85, 50), "B": (85, 60), "T": (75, 50), "D": (75, 50),
    "K": (80, 60), "G": (80, 60), "CH": (70, 50), "JH": (70, 50),
}


@dataclass
class Phone:
    name: str
    kind: str                    # vowel glide liquid nasal fric stop affric aspir
    voiced: bool
    F: tuple = (500, 1500, 2500)     # male targets / loci
    B: tuple = (60, 90, 150)
    av: float = 1.0              # voicing amplitude (linear, relative)
    af: float = 0.0              # frication amplitude
    noise: list = field(default_factory=list)   # [(fc, bw, gain_db)]
    burst: list = field(default_factory=list)   # stop release spectrum
    nasal: float = 0.0           # nasal murmur amount
    blend: float = 0.0           # how much the neighbours colour its formants


P: dict[str, Phone] = {}


def _add(p: Phone):
    P[p.name] = p


for v in VOWEL_F:
    _add(Phone(v, "vowel", True, VOWEL_F[v][0], (70, 100, 160), blend=0.12))
for d in DIPH:
    _add(Phone(d, "diph", True, VOWEL_F[DIPH[d][0]][0], (70, 100, 160)))

_add(Phone("W", "glide", True, (290, 610, 2150), (55, 80, 140), av=0.75, blend=0.2))
_add(Phone("Y", "glide", True, (260, 2070, 3020), (50, 100, 150), av=0.75, blend=0.2))
_add(Phone("L", "liquid", True, (310, 1050, 2880), (60, 120, 200), av=0.7, blend=0.25))
_add(Phone("R", "liquid", True, (310, 1060, 1380), (70, 100, 120), av=0.75, blend=0.2))
_add(Phone("M", "nasal", True, (300, 1150, 2200), (90, 200, 300), av=0.55, nasal=1.0, blend=0.3))
_add(Phone("N", "nasal", True, (300, 1500, 2550), (90, 220, 300), av=0.55, nasal=1.0, blend=0.25))
_add(Phone("NG", "nasal", True, (300, 1900, 2700), (90, 220, 300), av=0.5, nasal=1.0, blend=0.3))

_add(Phone("F", "fric", False, (340, 1100, 2080), (200, 120, 150), av=0, af=0.22,
           noise=[(2500, 6000, -8), (8000, 5000, -4)], blend=0.5))
_add(Phone("V", "fric", True, (220, 1100, 2080), (100, 120, 150), av=0.55, af=0.12,
           noise=[(2500, 6000, -8), (8000, 5000, -4)], blend=0.5))
_add(Phone("TH", "fric", False, (320, 1290, 2540), (200, 90, 200), av=0, af=0.18,
           noise=[(3500, 6000, -6), (8000, 4000, -4)], blend=0.5))
_add(Phone("DH", "fric", True, (270, 1290, 2540), (100, 90, 200), av=0.6, af=0.08,
           noise=[(3500, 6000, -6), (8000, 4000, -6)], blend=0.5))
_add(Phone("S", "fric", False, (320, 1390, 2530), (200, 80, 200), av=0, af=0.75,
           noise=[(6200, 2600, 0), (8800, 3000, -5)], blend=0.4))
_add(Phone("Z", "fric", True, (240, 1390, 2530), (100, 80, 200), av=0.5, af=0.42,
           noise=[(6200, 2600, 0), (8800, 3000, -5)], blend=0.4))
_add(Phone("SH", "fric", False, (300, 1840, 2750), (200, 100, 300), av=0, af=0.7,
           noise=[(2900, 1300, 0), (4300, 2200, -3), (7000, 3000, -12)], blend=0.4))
_add(Phone("ZH", "fric", True, (300, 1840, 2750), (100, 100, 300), av=0.5, af=0.38,
           noise=[(2900, 1300, 0), (4300, 2200, -3), (7000, 3000, -12)], blend=0.4))
_add(Phone("HH", "aspir", False, (500, 1500, 2500), (200, 180, 250), av=0, af=0.0,
           blend=1.0))

_LAB = [(900, 1800, -2), (3500, 4000, -12)]
_ALV = [(4200, 2600, 0), (6500, 3500, -4)]
_VEL = [(2300, 900, 0), (3600, 1500, -8)]
_add(Phone("P", "stop", False, (200, 1100, 2150), (300, 150, 220), av=0, af=0.5, burst=_LAB, blend=0.55))
_add(Phone("B", "stop", True, (200, 1100, 2150), (200, 150, 220), av=0.3, af=0.35, burst=_LAB, blend=0.55))
_add(Phone("T", "stop", False, (200, 1700, 2600), (300, 150, 250), av=0, af=0.6, burst=_ALV, blend=0.45))
_add(Phone("D", "stop", True, (200, 1700, 2600), (200, 150, 250), av=0.3, af=0.4, burst=_ALV, blend=0.45))
_add(Phone("K", "stop", False, (250, 1990, 2850), (300, 160, 330), av=0, af=0.55, burst=_VEL, blend=0.6))
_add(Phone("G", "stop", True, (250, 1990, 2850), (200, 150, 280), av=0.3, af=0.4, burst=_VEL, blend=0.6))
_add(Phone("CH", "affric", False, (300, 1840, 2750), (200, 100, 300), av=0, af=0.7,
           burst=_ALV, noise=[(2900, 1300, 0), (4300, 2200, -3), (7000, 3000, -12)], blend=0.4))
_add(Phone("JH", "affric", True, (260, 1840, 2750), (100, 100, 300), av=0.3, af=0.45,
           burst=_ALV, noise=[(2900, 1300, 0), (4300, 2200, -3), (7000, 3000, -12)], blend=0.4))

VOICELESS = {n for n, p in P.items() if not p.voiced}
OBSTRUENT = {n for n, p in P.items() if p.kind in ("fric", "stop", "affric", "aspir")}
SYLLABIC = {n for n, p in P.items() if p.kind in ("vowel", "diph")}


def vowel_formants(name: str, femininity: float, which: int = 0):
    """Formants of a vowel (or the start/end of a diphthong) for a speaker
    between male (0) and female (1)."""
    if name in DIPH:
        name = DIPH[name][which]
    m, f = VOWEL_F[name]
    return tuple(a + (b - a) * femininity for a, b in zip(m, f))
