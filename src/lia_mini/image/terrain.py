"""Procedural heightfields: mountains, hills, dunes, mesas, islands, volcanoes."""
import numpy as np

from .noise import blur, fbm2, hash01, ridged2, smoothstep, warp2

L = 60.0  # world half-extent


def _grid(n):
    c = (np.arange(n, dtype=np.float32) + .5) / n * 2 * L - L
    X, Z = np.meshgrid(c, c)  # X varies along columns, Z along rows
    return X, Z


def thermal_erosion(h, iterations=18, talus=0.045, rate=0.45):
    """Cheap thermal erosion: slumps steep faces so slopes look weathered."""
    cell = 2 * L / h.shape[0]
    t = talus * cell * 12
    for _ in range(iterations):
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            neighbour = np.roll(h, (dy, dx), (0, 1))
            m = np.maximum(h - neighbour - t, 0) * (rate / 4)
            h -= m
            h += np.roll(m, (-dy, -dx), (0, 1))  # deposit on the lower neighbour
    return h


def make_terrain(kind, n, seed, water_level=None, cam=(0.0, -30.0), relief=1.0):
    """Return (height float32 [n,n], meta dict). Camera sits in a calm basin near `cam`."""
    X, Z = _grid(n)
    cx, cz = cam
    r = np.hypot(X - cx, Z - cz)
    ahead = np.clip((Z - cz) / 70.0, 0, 1)
    wx, wz = warp2(X * 0.02, Z * 0.02, 0.22, 1.0, seed, 3)
    if kind == "alpine":
        base = ridged2(wx * 1.9, wz * 1.9, 10, gain=0.56, seed=seed, sharp=1.5)
        base = base + 0.35 * ridged2(wx * 5.5, wz * 5.5, 5, gain=0.6, seed=seed + 4, sharp=1.2) * smoothstep(0.35, 0.8, base)
        mask = smoothstep(16, 78, r) ** 1.1 * (0.75 + 0.5 * ahead)
        h = (base * 30.0 * mask + fbm2(X * .02, Z * .02, 5, seed=seed + 3) * 2.2 * (0.3 + mask)) * relief
        h += smoothstep(0, 0.25, 1 - np.minimum(r / 60, 1)) * 0.0
        h = thermal_erosion(h.astype(np.float32), 6) if n <= 1536 else h
        h -= 0.0
    elif kind == "hills":
        h = fbm2(wx * 1.1, wz * 1.1, 6, seed=seed) * 11 + ridged2(wx * 1.4, wz * 1.4, 6, seed=seed + 8) * 7 * smoothstep(20, 70, r)
        h = (h + 6) * (0.3 + 0.7 * smoothstep(0, 38, r)) * relief
    elif kind == "dunes":
        ang = 0.5
        u = (X * np.cos(ang) + Z * np.sin(ang)) * 0.085
        v = (-X * np.sin(ang) + Z * np.cos(ang)) * 0.03
        w = fbm2(X * .02 + 3, Z * .02, 4, seed=seed) * 2.2
        crest = np.abs(np.sin(u + w + fbm2(v * 5, u * 0.6, 3, seed=seed + 1) * 1.8))
        h = (crest ** 0.65) * 3.6 + fbm2(X * .03, Z * .03, 5, seed=seed + 2) * 5.0 * smoothstep(5, 50, r)
        h = (h + 2.0) * relief
        h += fbm2(X * 1.8, Z * 1.8, 3, seed=seed + 8) * 0.04
    elif kind == "mesa":
        base = fbm2(wx * 0.9, wz * 0.9, 5, seed=seed) * .5 + .5
        steps = np.floor(base * 5) / 5 + smoothstep(0, 1, (base * 5) % 1) / 5 * 0.45
        h = (steps * 20 * smoothstep(8, 44, r) + base * 2) * relief
        h = np.where(fbm2(X * .09, Z * .09, 4, seed=seed + 7) > 0.2, h, h * .5)
        h += fbm2(X * .8, Z * .8, 5, seed=seed + 4) * 0.25
    elif kind == "island":
        rr = np.hypot(X - 10, Z - 30) / 52
        cone = np.clip(1 - rr, 0, 1) ** 1.6
        h = (cone * 13 + ridged2(wx * 2, wz * 2, 6, seed=seed) * cone * 11 + fbm2(X * .05, Z * .05, 5, seed=seed + 2) * 2) * relief
        h -= 4.0
        h = h + (smoothstep(0, 12, r) - 1) * 0.0
    elif kind == "volcano":
        rr = np.hypot(X - 4, Z - 36)
        cone = np.exp(-(rr / 22) ** 1.4) * 22
        crater = np.exp(-(rr / 5.0) ** 2) * 7.0
        rim = np.exp(-((rr - 7.5) / 2.4) ** 2) * 1.8
        h = cone - crater + rim + ridged2(wx * 1.3, wz * 1.3, 6, seed=seed) * 6 * smoothstep(0, 55, rr) * smoothstep(8, 40, r)
        h += fbm2(X * .06, Z * .06, 5, seed=seed + 3) * 1.8
        h = h * relief
    else:  # plains / valley
        h = fbm2(wx * 0.5, wz * 0.5, 5, seed=seed) * 2.0 + 2.0 + ridged2(wx, wz, 5, seed=seed + 2) * 3.0 * smoothstep(20, 60, r)
        h *= relief
    h = h.astype(np.float32)
    h -= h.min()
    return h


def forest_mask(h, kind, density, seed, water_level, snow_line, n):
    """Return (canopy-raised heightfield, forest coverage 0..1). Individual trees are
    synthesised per pixel at render time; the heightfield only carries the canopy mass."""
    cell = 2 * L / n
    gy, gx = np.gradient(h, cell)
    slope = np.hypot(gx, gy)
    X, Z = _grid(n)
    cluster = fbm2(X * 0.035, Z * 0.035, 5, seed=seed + 12) * .5 + .5
    cluster = cluster + (density - 0.5) * 0.9
    cov = smoothstep(0.42, 0.58, cluster)
    cov *= smoothstep(0.95, 0.55, slope)
    cov *= smoothstep(water_level + 0.15, water_level + 0.7, h)
    cov *= smoothstep(snow_line * 0.98, snow_line * 0.62, h)
    cov = blur(cov, 1.2).astype(np.float32)
    bump = fbm2(X * 1.3, Z * 1.3, 3, seed=seed + 19) * .5 + .5
    canopy = cov * (0.34 + 0.22 * bump)
    return (h + canopy).astype(np.float32), cov
