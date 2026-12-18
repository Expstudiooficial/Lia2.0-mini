"""Colour helpers: cosine palettes (Inigo Quilez style), HSV, colour ramps."""
import colorsys

import numpy as np


def cosine_palette(t, a, b, c, d):
    t = np.asarray(t, dtype=np.float32)[..., None]
    return a + b * np.cos(2 * np.pi * (c * t + d))


def hue_palette(hue, kind="rich"):
    """Return (a, b, c, d) coefficient arrays rotated to a hue 0..1."""
    h = hue % 1.0
    a = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    if kind == "rich":
        b = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        c = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        d = np.array([0.0, 0.10, 0.20], dtype=np.float32) + h
    elif kind == "duo":
        b = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        c = np.array([1.0, 1.0, 0.5], dtype=np.float32)
        d = np.array([0.8, 0.9, 0.3], dtype=np.float32) + h
    else:  # mono-ish
        b = np.array([0.5, 0.45, 0.4], dtype=np.float32)
        c = np.array([1.0, 0.8, 0.6], dtype=np.float32)
        d = np.array([0.0, 0.15, 0.3], dtype=np.float32) + h
    return a, b, c, d


def hsv(h, s, v):
    return np.array(colorsys.hsv_to_rgb(h % 1.0, s, v), dtype=np.float32)


def ramp(t, stops):
    """Piecewise-linear colour ramp. stops: list of (pos, (r,g,b))."""
    t = np.clip(np.asarray(t, dtype=np.float32), 0, 1)
    pos = np.array([p for p, _ in stops], dtype=np.float32)
    cols = np.array([c for _, c in stops], dtype=np.float32)
    out = np.empty(t.shape + (3,), dtype=np.float32)
    for k in range(3):
        out[..., k] = np.interp(t, pos, cols[:, k])
    return out
