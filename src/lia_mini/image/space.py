"""Deep-space scenes: nebulae, star fields with diffraction spikes, planets, rings."""
import numpy as np

from .look import Look
from .noise import fbm2, fbm3, hash01, mix, perlin2, ridged2, smoothstep
from .palette import hsv, ramp
from . import sky as skymod


def _n3(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


PLANETS = {
    "earth": dict(ocean=(0.01, 0.06, 0.2), land=((0.05, 0.14, 0.04), (0.35, 0.3, 0.16), (0.9, 0.92, 0.95)), atmo=(0.25, 0.5, 1.0), clouds=0.7),
    "desert": dict(ocean=None, land=((0.45, 0.2, 0.09), (0.75, 0.45, 0.22), (0.9, 0.78, 0.55)), atmo=(1.0, 0.55, 0.3), clouds=0.15),
    "ice": dict(ocean=None, land=((0.6, 0.75, 0.9), (0.85, 0.92, 1.0), (1.0, 1.0, 1.0)), atmo=(0.6, 0.8, 1.0), clouds=0.3),
    "lava": dict(ocean=None, land=((0.03, 0.02, 0.02), (0.14, 0.06, 0.04), (1.0, 0.35, 0.05)), atmo=(1.0, 0.3, 0.1), clouds=0.0),
    "gas": dict(ocean=None, land=((0.7, 0.45, 0.25), (0.92, 0.8, 0.6), (0.5, 0.3, 0.2)), atmo=(0.9, 0.7, 0.5), clouds=0.0),
    "moon": dict(ocean=None, land=((0.28, 0.27, 0.26), (0.55, 0.53, 0.5), (0.75, 0.73, 0.7)), atmo=(0.5, 0.5, 0.5), clouds=0.0),
}


def _planet(d, ro, center, radius, ptype, ldir, seed, hue_shift=0.0, rings=False):
    """Analytic ray/sphere with procedural surface. Returns (rgb, alpha) for rays d (n,3)."""
    spec = PLANETS[ptype]
    n = d.shape[0]
    oc = ro - center
    b = d @ oc
    c = oc @ oc - radius ** 2
    disc = b * b - c
    hit = disc > 0
    t = -b - np.sqrt(np.maximum(disc, 0))
    hit &= t > 0
    p = ro[None, :] + d * t[:, None]
    nrm = _n3(p - center[None, :])
    # rotate lookup so features differ by seed
    ps = nrm * 2.0 + seed * 0.37
    ndl = np.clip(nrm @ ldir, 0, 1)
    col = np.zeros((n, 3), dtype=np.float32)
    idx = np.nonzero(hit)[0]
    if idx.size:
        q = ps[idx]
        N = nrm[idx]
        if ptype == "gas":
            lat = N[:, 1]
            turb = fbm3(q[:, 0] * 1.6, q[:, 1] * 5, q[:, 2] * 1.6, 5, seed=seed) * 0.35
            band = 0.5 + 0.5 * np.sin(lat * 18 + turb * 9 + fbm3(q[:, 0] * 3, q[:, 1] * 10, q[:, 2] * 3, 3, seed=seed + 4) * 2.5)
            eye = np.exp(-(((N[:, 0] - 0.35) / 0.28) ** 2 + ((lat + 0.35) / 0.10) ** 2)) * 1.2
            a_, b_, c_ = (np.array(x, dtype=np.float32) for x in spec["land"])
            alb = mix(a_, b_, band[:, None]) * (0.8 + 0.4 * turb[:, None] + 0.3)
            alb = mix(alb, c_ * 1.2, np.clip(eye, 0, 1)[:, None])
        else:
            h = fbm3(q[:, 0], q[:, 1], q[:, 2], 7, seed=seed) * .5 + .5
            h2 = fbm3(q[:, 0] * 4, q[:, 1] * 4, q[:, 2] * 4, 4, seed=seed + 9) * .5 + .5
            lo, mid, hi = (np.array(x, dtype=np.float32) for x in spec["land"])
            if ptype == "earth":
                sea = 0.5
                land = smoothstep(sea, sea + 0.012, h)
                lat = np.abs(N[:, 1])
                ice = smoothstep(0.83, 0.9, lat + 0.1 * (h2 - .5))
                veg = smoothstep(0.58, 0.78, h2 + (1 - lat) * 0.25)
                ground = mix(mid, lo, veg[:, None])
                ground = mix(ground, np.array([0.5, 0.4, 0.25]), smoothstep(0.3, 0.0, lat - 0.1 + (h2 - .5) * .4)[:, None] * 0.3)
                alb = mix(np.array(spec["ocean"], dtype=np.float32) * (0.8 + 0.5 * h[:, None]), ground, land[:, None])
                alb = mix(alb, hi, ice[:, None])
            elif ptype == "lava":
                cracks = np.abs(perlin2(q[:, 0] * 5 + q[:, 2], q[:, 1] * 5, seed + 3))
                glow = smoothstep(0.08, 0.0, cracks)
                alb = mix(lo, mid, h2[:, None]) + hi[None, :] * glow[:, None] * 2.5
            else:
                ridge = ridged2(q[:, 0] * 2 + q[:, 2], q[:, 1] * 2 - q[:, 2], 6, seed=seed)
                alb = mix(lo, mid, h[:, None]) * (0.8 + 0.4 * ridge[:, None])
                alb = mix(alb, hi, smoothstep(0.75, 0.95, h2)[:, None] * 0.5)
                if ptype == "moon":
                    crater = fbm3(q[:, 0] * 6, q[:, 1] * 6, q[:, 2] * 6, 3, seed=seed + 12)
                    alb = alb * (0.85 + 0.35 * smoothstep(-0.2, 0.25, crater)[:, None])
        # sun light with soft terminator + night-side glow
        nl = ndl[idx]
        lit = smoothstep(-0.06, 0.4, nl) ** 0.9
        shade = alb * lit[:, None] * 2.4
        if ptype == "lava":
            shade += alb * 0.35
        atmo = np.array(spec["atmo"], dtype=np.float32)
        view = -d[idx]
        fres = (1 - np.clip((N * view).sum(-1), 0, 1)) ** 3.0
        if ptype == "earth":
            # clouds
            cl = fbm3(q[:, 0] * 2.6 + 4, q[:, 1] * 3.8, q[:, 2] * 2.6, 6, seed=seed + 31) * .5 + .5
            cl = smoothstep(0.52, 0.72, cl) * spec["clouds"]
            shade = mix(shade, np.ones(3) * 2.5 * lit[:, None] + 0.02, cl[:, None])
            # city lights on the night side
            night = smoothstep(0.1, -0.15, nl)
            cities = smoothstep(0.78, 0.9, fbm3(q[:, 0] * 14, q[:, 1] * 14, q[:, 2] * 14, 2, seed=seed + 2) * .5 + .5) * (1 - cl)
            cities *= smoothstep(0.5, 0.52, fbm3(q[:, 0], q[:, 1], q[:, 2], 7, seed=seed) * .5 + .5)
            shade += cities[:, None] * night[:, None] * np.array([1.0, 0.75, 0.4]) * 1.4
        elif spec["clouds"] > 0:
            cl = smoothstep(0.55, 0.75, fbm3(q[:, 0] * 2.6, q[:, 1] * 3.4, q[:, 2] * 2.6, 5, seed=seed + 31) * .5 + .5) * spec["clouds"]
            shade = mix(shade, np.ones(3) * 2.0 * lit[:, None], cl[:, None])
        shade += atmo[None, :] * fres[:, None] * (0.15 + 1.6 * lit)[:, None] * (0.0 if ptype == "moon" else 1.0)
        col[idx] = shade
    # atmosphere halo outside the disc (closest approach of each ray to the planet)
    dist = np.sqrt(np.maximum(oc @ oc - b * b, 0))
    halo = np.exp(-np.maximum(dist - radius, 0) / (radius * 0.055)) * (b < 0)
    atmo = np.array(spec["atmo"], dtype=np.float32)
    closest = ro[None, :] + d * np.maximum(-b, 0)[:, None] - center[None, :]
    sidelit = smoothstep(-0.3, 0.6, _n3(closest) @ ldir)
    halo_col = atmo[None, :] * (halo * sidelit * (0.0 if ptype == "moon" else 1.1))[:, None]
    col = np.where(hit[:, None], col, halo_col)
    return col, hit.astype(np.float32), np.where(hit, t, 1e9)


def _ring(d, ro, center, inner, outer, tilt, seed, ldir, planet_radius, base=(0.82, 0.7, 0.52)):
    """Flat annulus tilted about X. Returns (rgb, alpha, t)."""
    ct, st = np.cos(tilt), np.sin(tilt)
    nrm = np.array([0.0, ct, st])  # tilt measured from edge-on (small = thin ellipse)
    denom = d @ nrm
    t = ((center - ro) @ nrm) / np.where(np.abs(denom) < 1e-5, 1e-5, denom)
    p = ro[None, :] + d * t[:, None] - center[None, :]
    r = np.linalg.norm(p, axis=-1)
    ok = (t > 0) & (r > inner) & (r < outer)
    u = (r - inner) / (outer - inner)
    bands = 0.5 + 0.5 * np.sin(u * 90 + 4 * perlin2(u * 14, np.zeros_like(u), seed))
    gaps = smoothstep(0.0, 0.05, np.abs(u - 0.62)) * smoothstep(0.0, 0.04, np.abs(u - 0.31))
    dens = (0.35 + 0.65 * bands) * gaps * smoothstep(0, 0.04, u) * smoothstep(1, 0.9, u)
    # planet shadow on ring
    s_ray = p - ldir[None, :] * (p @ ldir)[:, None]
    in_shadow = ((np.linalg.norm(s_ray, axis=-1) < planet_radius) & ((p @ ldir) < 0)).astype(np.float32)
    lit = 1 - 0.88 * in_shadow
    col = np.array(base, dtype=np.float32)[None, :] * (0.65 + 0.5 * bands)[:, None] * lit[:, None] * 2.2
    return col, np.where(ok, dens * 0.92, 0), np.where(ok, t, 1e9)


def nebula(u, v, seed, hue, strength=1.0, scale=1.0):
    """Layered domain-warped nebula in (u,v) plane. Returns linear RGB."""
    x, y = u * 2.2 * scale, v * 2.2 * scale
    wx = fbm2(x + 2, y, 4, seed=seed) * 1.4
    wy = fbm2(x - 6, y + 4, 4, seed=seed + 1) * 1.4
    f1 = fbm2(x + wx, y + wy, 7, gain=0.55, seed=seed + 2) * .5 + .5
    f2 = fbm2(x * 1.7 + wy * 1.5 + 9, y * 1.7 - wx, 6, seed=seed + 3) * .5 + .5
    dust = smoothstep(0.52, 0.72, fbm2(x * 1.2 + wx * 2, y * 1.2 + wy * 2, 6, seed=seed + 4) * .5 + .5)
    c1 = hsv(hue, 0.85, 1.0)
    c2 = hsv(hue + 0.12, 0.7, 1.0)
    c3 = hsv(hue + 0.55, 0.8, 0.9)
    glow = smoothstep(0.35, 0.8, f1)
    col = (c1[None, :] * (glow ** 1.6)[:, None] * 1.1 + c2[None, :] * (smoothstep(0.45, 0.9, f2) ** 2)[:, None] * 0.8
           + c3[None, :] * (smoothstep(0.55, 0.95, f1 * f2 * 1.7) ** 2)[:, None] * 0.7)
    mask = smoothstep(0.30, 0.72, fbm2(x * 0.45 + 17, y * 0.45 - 5, 3, seed=seed + 8) * .5 + .5)
    col *= (1 - 0.85 * dust)[:, None] * (0.08 + 0.92 * mask)[:, None]
    # bright cores
    core = smoothstep(0.78, 0.95, f1) ** 2
    col += core[:, None] * np.array([1.0, 0.92, 0.85]) * 0.5
    return (col * strength).astype(np.float32)


def render_space(look: Look, seed: int, size, quality="standard"):
    W, H = size
    rng = np.random.default_rng(seed)
    aspect = W / H
    yy, xx = np.mgrid[0:H, 0:W]
    u = ((xx + .5) / W * 2 - 1) * aspect
    v = (1 - (yy + .5) / H * 2)
    hue = look.hue if look.hue else rng.random()
    # view direction for stars (wide fov)
    d = _n3(np.stack([u * 0.9, v * 0.9, np.ones_like(u)], -1).reshape(-1, 3).astype(np.float32))
    img = np.zeros((H * W, 3), dtype=np.float32)
    flat_u, flat_v = u.ravel().astype(np.float32), v.ravel().astype(np.float32)
    neb = look.extras.get("nebula", 0.8)
    if neb > 0:
        img += nebula(flat_u + rng.uniform(-3, 3), flat_v + rng.uniform(-3, 3), seed, hue, neb, 0.9)
    # galaxy band + star layers (sphere-hash stars)
    st = skymod.stars(d, seed + 3, density=3.0 * look.stars if look.stars else 3.0, milky=True)
    img += st * 2.0
    # a few bright stars with spikes
    spikes = look.extras.get("spikes", 9)
    sp = np.zeros((H, W, 3), dtype=np.float32)
    for k in range(spikes):
        sx, sy = rng.uniform(0, W), rng.uniform(0, H)
        mag = rng.uniform(0.25, 1.0) ** 3
        col = hsv(rng.choice([0.58, 0.12, 0.05, 0.62]), rng.uniform(0.1, 0.45), 1.0) * mag * 3.5
        r0 = max(W, H) * (0.003 + 0.011 * mag)
        xs = np.arange(W) - sx
        ys = np.arange(H) - sy
        core = np.exp(-(ys[:, None] ** 2 + xs[None, :] ** 2) / (2 * (r0 * 0.12) ** 2 + 1e-3))
        hx = np.exp(-np.abs(xs) / (r0 * 1.8)) / (1 + (ys[:, None] / 1.2) ** 2)
        hy = np.exp(-np.abs(ys)[:, None] / (r0 * 1.8)) / (1 + (xs[None, :] / 1.2) ** 2)
        glow = np.exp(-np.hypot(ys[:, None], xs[None, :]) / (r0 * 0.5)) * 0.25
        sp += (core * 1.5 + hx * 0.22 + hy * 0.22 + glow)[..., None] * col
    img = img.reshape(H, W, 3) + sp
    # planets
    planets = look.extras.get("planets", [])
    cam = np.zeros(3, dtype=np.float32)
    dd = _n3(np.stack([u * 0.5, v * 0.5, np.ones_like(u)], -1).reshape(-1, 3).astype(np.float32))
    out = img.reshape(-1, 3).copy()
    for pl in planets:
        ptype = pl.get("type", "earth")
        zc = 4.0
        center = np.array([pl.get("x", 0.0) * 0.5 * zc, pl.get("y", 0.0) * 0.5 * zc, zc], dtype=np.float32)
        radius = pl.get("r", 0.5) * 0.5 * zc
        light = _n3(np.array([[pl.get("lx", -0.8), pl.get("ly", 0.35), pl.get("lz", -0.5)]]))[0].astype(np.float32)
        prgb, hit, pt = _planet(dd, cam, center, radius, ptype, light, seed + pl.get("seed", 0), look.hue)
        if pl.get("rings"):
            rrgb, ra, rt = _ring(dd, cam, center, radius * 1.35, radius * 2.2, np.radians(pl.get("tilt", 17)), seed, light, radius)
        else:
            rrgb, ra, rt = None, np.zeros_like(hit), np.full_like(pt, 1e9)
        behind = ra * (rt > pt)
        front = ra * (rt <= pt)
        if rrgb is not None:
            out = out * (1 - behind[:, None]) + rrgb * behind[:, None]
        hit_b = hit[:, None] > 0.5
        out = np.where(hit_b, prgb, out + prgb)
        if rrgb is not None:
            out = out * (1 - front[:, None]) + rrgb * front[:, None]
    return out.reshape(H, W, 3).astype(np.float32)
