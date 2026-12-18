"""Abstract art: fractals, liquid marble, mandalas, crystalline shards, flow plasma."""
import numpy as np

from .look import Look
from .noise import fbm2, hash01, mix, perlin2, ridged2, smoothstep, warp2
from .palette import cosine_palette, hsv, hue_palette

JULIA_C = [(-0.8, 0.156), (-0.4, 0.6), (0.285, 0.01), (-0.70176, -0.3842), (-0.835, -0.2321), (0.37, 0.1), (-0.123, 0.745)]
MANDEL_TARGETS = [(-0.7453, 0.1127, 0.012), (-0.1015, 0.9563, 0.02), (-0.745, 0.113, 0.05),
                  (-1.25066, 0.02012, 0.02), (-0.16, 1.0405, 0.03), (-0.5577, 0.6099, 0.05),
                  (-1.7497, 0.0, 0.03), (-0.8, 0.156, 0.08), (-0.7436, 0.1318, 0.004)]


def _coords(W, H, supersample=1):
    aspect = W / H
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return ((xx + .5) / W * 2 - 1) * aspect, (1 - (yy + .5) / H * 2)


_BASE_HUE = [None]


def _shade_palette(t, hue, kind, seed):
    """Cosine palette pulled toward the scene's dominant hue, so the colour
    word in the prompt really decides the picture's colours."""
    a, b, c, d = hue_palette(hue, kind)
    cos = cosine_palette(t, a, b, c, d)
    h0 = _BASE_HUE[0] if _BASE_HUE[0] is not None else hue
    tt = np.clip(np.asarray(t, dtype=np.float32) % 1.0, 0, 1)[..., None]
    dark, mid, light = hsv(h0, 0.85, 0.25), hsv(h0, 0.75, 0.85), hsv(h0 + 0.04, 0.25, 1.0)
    ramp = np.where(tt < 0.5, dark + (mid - dark) * (tt / 0.5), mid + (light - mid) * ((tt - 0.5) / 0.5))
    return (0.4 * cos + 0.6 * ramp).astype(np.float32)


def fractal(W, H, rng, hue, julia=False, iters=400, seed=0):
    u, v = _coords(W, H)
    if julia:
        cx, cy = JULIA_C[rng.integers(len(JULIA_C))]
        zx, zy = u * 1.35, v * 1.35
        cr = np.full_like(zx, cx)
        ci = np.full_like(zx, cy)
    else:
        tx, ty, scale = MANDEL_TARGETS[rng.integers(len(MANDEL_TARGETS))]
        ang = rng.uniform(0, 2 * np.pi)
        ca, sa = np.cos(ang), np.sin(ang)
        cr = (tx + (u * ca - v * sa) * scale * 2.0).astype(np.float64)
        ci = (ty + (u * sa + v * ca) * scale * 2.0).astype(np.float64)
        zx = np.zeros_like(cr)
        zy = np.zeros_like(cr)
    zx = zx.astype(np.float64)
    zy = zy.astype(np.float64)
    cr = cr.astype(np.float64)
    ci = ci.astype(np.float64)
    n = zx.size
    alive = np.ones(zx.shape, dtype=bool)
    smooth = np.zeros(zx.shape, dtype=np.float32)
    trap = np.full(zx.shape, 1e9, dtype=np.float32)
    B = 256.0
    zxf, zyf = zx.ravel(), zy.ravel()
    crf, cif = cr.ravel(), ci.ravel()
    idx = np.arange(n)
    smf = smooth.ravel()
    trapf = trap.ravel()
    act = idx
    for it in range(iters):
        if act.size == 0:
            break
        x, y = zxf[act], zyf[act]
        x2, y2 = x * x, y * y
        out = x2 + y2 > B * B
        if out.any():
            done = act[out]
            mod2 = x2[out] + y2[out]
            smf[done] = it + 1 - np.log2(np.maximum(np.log(mod2) / 2, 1e-9))
        keep = ~out
        act = act[keep]
        x, y = x[keep], y[keep]
        nx = x * x - y * y + crf[act]
        ny = 2 * x * y + cif[act]
        zxf[act], zyf[act] = nx, ny
        trapf[act] = np.minimum(trapf[act], np.abs(np.hypot(nx - 0.25, ny)) * 1.0)
    inside = np.zeros(n, dtype=bool)
    inside[act] = True
    sm = smf.reshape(zx.shape)
    inside = inside.reshape(zx.shape)
    t = np.log1p(sm) * 0.55 + sm * 0.004
    col = _shade_palette(t + 0.0, hue, "rich", seed)
    # orbit-trap glow inside and a soft ambient occlusion
    tr = trapf.reshape(zx.shape)
    inner = _shade_palette(np.exp(-tr * 1.5) * 0.6 + 0.1, hue + 0.4, "duo", seed) * np.exp(-tr * 0.8)[..., None]
    col = np.where(inside[..., None], inner * 0.5, col)
    # lighting from derivative-free height field
    hgt = sm
    gy, gx = np.gradient(hgt)
    shade = np.clip(0.8 + 0.12 * (gx - gy) / (1 + np.abs(gx) + np.abs(gy)) * 2, 0.5, 1.4)
    return (col * shade[..., None] * 1.0).astype(np.float32)


def liquid(W, H, rng, hue, seed):
    """Domain-warped marble with iridescent bands and relief lighting."""
    u, v = _coords(W, H)
    x, y = u * 1.6, v * 1.6
    for k in range(3):
        wx = fbm2(x * (1 + k * .4) + k * 3.1, y * (1 + k * .4) - k, 5, seed=seed + 11 + k)
        wy = fbm2(x * (1 + k * .4) - k * 2.3, y * (1 + k * .4) + 4 + k, 5, seed=seed + 21 + k)
        x, y = x + 1.15 * wx, y + 1.15 * wy
    f = fbm2(x * 0.8, y * 0.8, 6, seed=seed) * .5 + .5
    bands = 0.5 + 0.5 * np.sin(f * 11 + fbm2(x, y, 3, seed=seed + 5) * 4)
    col = _shade_palette(f * 1.4 + bands * 0.25, hue, "rich", seed)
    # relief shading
    gy, gx = np.gradient(f * 1.0)
    nz = 1.0
    nx, ny = -gx * 26, -gy * 26
    inv = 1 / np.sqrt(nx * nx + ny * ny + nz * nz)
    diff = np.clip((nx * -0.5 + ny * 0.6 + nz * 0.62) * inv, 0, 1)
    spec = np.clip((nx * -0.3 + ny * 0.4 + nz * 0.86) * inv, 0, 1) ** 28
    return (col * (0.35 + 0.95 * diff[..., None]) + spec[..., None] * 0.85).astype(np.float32)


def mandala(W, H, rng, hue, seed):
    u, v = _coords(W, H)
    r = np.hypot(u, v)
    a = np.arctan2(v, u)
    sym = int(rng.choice([6, 8, 10, 12]))
    ang = np.abs(((a % (2 * np.pi / sym)) - np.pi / sym))
    x, y = r * np.cos(ang), r * np.sin(ang)
    img = np.zeros((H, W, 3), dtype=np.float32)
    img += _shade_palette(r * 0.6 + 0.1, hue + 0.5, "mono", seed) * 0.12
    layers = 11
    for k in range(layers):
        cr = 0.08 + 0.085 * k
        petal_a = rng.uniform(0.1, 0.6)
        # petal: lens shaped SDF in folded polar coordinates
        px, py = x - cr * 1.05, y
        petal = np.abs(np.hypot(px, py * (1.2 + rng.uniform(0, 1.8))) - 0.045 * (1 + k * 0.25))
        d = np.minimum(petal, np.abs(r - cr) * 1.2 + 0.0)
        line = np.exp(-d / (0.0025 + 0.001 * (k % 3)))
        fill = smoothstep(0.015, 0.0, d - 0.018) * 0.18
        t = (k / layers + rng.random() * 0.2 + 0.1 * np.sin(r * 9))
        col = _shade_palette(t, hue + k * 0.03, "duo", seed)
        img += (line[..., None] * 1.5 + fill[..., None]) * col
    dots = np.exp(-np.abs(((r * 38) % 1.0) - 0.5) ** 2 * 400) * smoothstep(0.1, 0.4, r) * smoothstep(1.0, 0.8, r) * (np.cos(a * sym * 3) * 0.5 + 0.5) ** 6
    img += dots[..., None] * _shade_palette(r, hue + 0.3, "rich", seed) * 1.2
    glow = np.exp(-r * 2.0)[..., None] * _shade_palette(np.zeros_like(r), hue, "duo", seed) * 0.6
    return (img + glow).astype(np.float32)


def shards(W, H, rng, hue, seed):
    """Voronoi crystal facets with per-cell lighting and edge glow."""
    u, v = _coords(W, H)
    s = 5.5
    x, y = u * s, v * s
    ix, iy = np.floor(x), np.floor(y)
    best = np.full(x.shape, 9.0, dtype=np.float32)
    second = best.copy()
    cell = np.zeros(x.shape, dtype=np.float32)
    cx = np.zeros_like(best)
    cy = np.zeros_like(best)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            px = ix + di + hash01(ix + di, iy + dj, seed + 1)
            py = iy + dj + hash01(ix + di, iy + dj, seed + 2)
            d = np.hypot(x - px, y - py)
            nb = d < best
            second = np.where(nb, best, np.minimum(second, d))
            cell = np.where(nb, hash01(ix + di, iy + dj, seed + 3), cell)
            cx = np.where(nb, px, cx)
            cy = np.where(nb, py, cy)
            best = np.where(nb, d, best)
    edge = second - best
    # fake facet normal from cell offset
    nx = (x - cx) * 0.9 + (cell - 0.5) * 1.2
    ny = (y - cy) * 0.9 + (hash01(cx, cy, seed + 4) - 0.5) * 1.2
    inv = 1 / np.sqrt(nx * nx + ny * ny + 1)
    light = np.clip((-0.5 * nx + 0.55 * ny + 0.7) * inv, 0, 1)
    col = _shade_palette(cell * 0.7 + 0.2 * light, hue, "rich", seed)
    out = col * (0.25 + 1.1 * light[..., None]) * 0.9
    out += np.exp(-edge * 28)[..., None] * _shade_palette(cell + 0.5, hue + 0.5, "duo", seed) * 1.5
    out += (np.clip((-0.3 * nx + 0.4 * ny + 0.85) * inv, 0, 1) ** 30)[..., None] * 0.6
    return out.astype(np.float32)


def flow(W, H, rng, hue, seed):
    """Contour-line ribbons over a warped field, with palette-cycled glow."""
    u, v = _coords(W, H)
    x, y = warp2(u * 1.1, v * 1.1, 1.3, 0.9, seed, 4)
    f = fbm2(x * 1.3, y * 1.3, 6, seed=seed) * .5 + .5
    k = 16
    phase = f * k
    dist = np.abs((phase % 1.0) - 0.5)
    width = 0.05 + 0.10 * smoothstep(0.3, 0.7, f)
    line = smoothstep(width + 0.04, width - 0.02, 0.5 - dist) if False else smoothstep(0.5 - width * 0.4, 0.5, dist * 1.0 + 0.0)
    ribbon = np.exp(-((0.5 - dist) / 0.045) ** 2)
    glow = np.exp(-((0.5 - dist) / 0.22) ** 2) * 0.22
    base = _shade_palette(f * 0.9 + 0.1, hue, "rich", seed)
    bg = _shade_palette(f * 0.5, hue + 0.55, "mono", seed) * 0.10
    col = bg + base * (ribbon * 1.4 + glow)[..., None]
    col += np.exp(-np.hypot(u, v) * 1.4)[..., None] * _shade_palette(np.zeros_like(u) + 0.3, hue, "duo", seed) * 0.25
    return col.astype(np.float32)


STYLES = ("mandelbrot", "julia", "liquid", "mandala", "shards", "flow")


def render_abstract(look: Look, seed: int, size, quality="standard"):
    W, H = size
    rng = np.random.default_rng(seed)
    hue = look.hue if look.hue else rng.random()
    _BASE_HUE[0] = hue
    style = look.style if look.style in STYLES else STYLES[rng.integers(len(STYLES))]
    iters = {"draft": 220, "standard": 500, "high": 1000}.get(quality, 500)
    if style == "mandelbrot":
        img = fractal(W, H, rng, hue, False, iters, seed)
    elif style == "julia":
        img = fractal(W, H, rng, hue, True, iters, seed)
    elif style == "liquid":
        img = liquid(W, H, rng, hue, seed)
    elif style == "mandala":
        img = mandala(W, H, rng, hue, seed)
    elif style == "shards":
        img = shards(W, H, rng, hue, seed)
    else:
        img = flow(W, H, rng, hue, seed)
    return img
