"""Vectorised procedural noise. Every function evaluates arbitrary pixel arrays."""
import numpy as np

_U = np.uint32


def _hash(ix, iy, seed=0, iz=None):
    """Integer lattice hash -> uint32 array."""
    ix = (np.asarray(ix).astype(np.int64) & 0xFFFFFFFF).astype(_U)
    iy = (np.asarray(iy).astype(np.int64) & 0xFFFFFFFF).astype(_U)
    h = ix * _U(374761393) + iy * _U(668265263) + _U((seed * 2246822519 + 1013904223) & 0xFFFFFFFF)
    if iz is not None:
        h = h + (np.asarray(iz).astype(np.int64) & 0xFFFFFFFF).astype(_U) * _U(2147483647)
    h = (h ^ (h >> _U(13))) * _U(1274126177)
    h = (h ^ (h >> _U(16))) * _U(2246822519)
    return h ^ (h >> _U(15))


def hash01(ix, iy, seed=0, iz=None):
    return _hash(ix, iy, seed, iz).astype(np.float32) * np.float32(1 / 4294967295)


def _fade(t):
    return t * t * t * (t * (t * 6 - 15) + 10)


_GRAD2 = None


def perlin2(x, y, seed=0):
    """Gradient noise in roughly [-1, 1]."""
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    xi, yi = np.floor(x), np.floor(y)
    xf, yf = x - xi, y - yi
    u, v = _fade(xf), _fade(yf)

    def corner(dx, dy):
        h = _hash(xi + dx, yi + dy, seed)
        ang = (h & _U(0xFFFF)).astype(np.float32) * np.float32(2 * np.pi / 65536)
        return np.cos(ang) * (xf - dx) + np.sin(ang) * (yf - dy)

    a, b, c, d = corner(0, 0), corner(1, 0), corner(0, 1), corner(1, 1)
    return (a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v) * np.float32(1.41)


def perlin3(x, y, z, seed=0):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    z = np.asarray(z, dtype=np.float32)
    xi, yi, zi = np.floor(x), np.floor(y), np.floor(z)
    xf, yf, zf = x - xi, y - yi, z - zi
    u, v, w = _fade(xf), _fade(yf), _fade(zf)

    def corner(dx, dy, dz):
        h = _hash(xi + dx, yi + dy, seed, zi + dz)
        # Gradient direction from two hash fields (uniform on sphere).
        a = (h & _U(0xFFFF)).astype(np.float32) * np.float32(2 * np.pi / 65536)
        c = ((h >> _U(16)).astype(np.float32) / np.float32(32767.5)) - 1
        s = np.sqrt(np.maximum(0, 1 - c * c))
        return s * np.cos(a) * (xf - dx) + s * np.sin(a) * (yf - dy) + c * (zf - dz)

    def lerp(a, b, t):
        return a + (b - a) * t

    x00 = lerp(corner(0, 0, 0), corner(1, 0, 0), u)
    x10 = lerp(corner(0, 1, 0), corner(1, 1, 0), u)
    x01 = lerp(corner(0, 0, 1), corner(1, 0, 1), u)
    x11 = lerp(corner(0, 1, 1), corner(1, 1, 1), u)
    return lerp(lerp(x00, x10, v), lerp(x01, x11, v), w) * np.float32(1.55)


def fbm2(x, y, octaves=5, lacunarity=2.0, gain=0.5, seed=0):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    total = np.zeros(np.broadcast(x, y).shape, dtype=np.float32)
    amp, norm = 1.0, 0.0
    c, s = 0.8, 0.6  # rotate octaves to break lattice alignment
    for o in range(octaves):
        total += amp * perlin2(x, y, seed + o * 17)
        norm += amp
        x, y = (c * x - s * y) * lacunarity + 7.3, (s * x + c * y) * lacunarity - 3.1
        amp *= gain
    return total / norm


def fbm3(x, y, z, octaves=5, lacunarity=2.0, gain=0.5, seed=0):
    total = 0.0
    amp, norm = 1.0, 0.0
    for o in range(octaves):
        total = total + amp * perlin3(x, y, z, seed + o * 31)
        norm += amp
        x, y, z = x * lacunarity + 3.7, y * lacunarity - 1.9, z * lacunarity + 5.1
        amp *= gain
    return total / norm


def ridged2(x, y, octaves=6, lacunarity=2.0, gain=0.5, seed=0, sharp=1.0):
    """Ridged multifractal: sharp crests, smooth valleys; output in [0, 1]."""
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    total = np.zeros(np.broadcast(x, y).shape, dtype=np.float32)
    amp, norm, weight = 1.0, 0.0, np.ones_like(total)
    c, s = 0.8, 0.6
    for o in range(octaves):
        n = 1 - np.abs(perlin2(x, y, seed + o * 13))
        n = n ** (1.5 * sharp + 0.5)
        n = n * weight
        weight = np.clip(n * 1.6, 0, 1)
        total += amp * n
        norm += amp
        x, y = (c * x - s * y) * lacunarity + 11.1, (s * x + c * y) * lacunarity + 2.7
        amp *= gain
    return total / norm


def warp2(x, y, strength, scale=1.0, seed=0, octaves=3):
    """Domain warp: returns displaced coordinates."""
    wx = fbm2(x * scale + 5.2, y * scale + 1.3, octaves, seed=seed + 101)
    wy = fbm2(x * scale - 3.7, y * scale + 8.1, octaves, seed=seed + 202)
    return x + strength * wx, y + strength * wy


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t


def blur(a, radius):
    """Separable gaussian blur of a 2-D (or HxWxC) float array, edge-clamped."""
    if radius <= 0.01:
        return a
    n = int(np.ceil(radius * 3))
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / radius) ** 2).astype(np.float32)
    k /= k.sum()
    out = np.asarray(a, dtype=np.float32)
    for axis in (0, 1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (n, n)
        p = np.pad(out, pad, mode="edge")
        acc = np.zeros_like(out)
        sl = [slice(None)] * out.ndim
        for i, w in enumerate(k):
            sl[axis] = slice(i, i + out.shape[axis])
            acc += w * p[tuple(sl)]
        out = acc
    return out
