"""Single-scattering atmosphere (Rayleigh + Mie), stars, moon, clouds and aurora.

The atmosphere integral is evaluated numerically per pixel direction through a
2-D look-up table (view elevation x angle to sun), so every pixel gets its own
physically-motivated colour without a trained model.
"""
import numpy as np

from .noise import fbm2, hash01, mix, perlin2, smoothstep

RE, RA = 6360e3, 6420e3
HR, HM = 7994.0, 1200.0
BETA_R = np.array([5.8e-6, 13.5e-6, 33.1e-6])
BETA_M = 21e-6
BETA_O = np.array([0.65e-6, 1.881e-6, 0.085e-6])


def _ozone(h):
    return np.maximum(0.0, 1 - np.abs(h - 25000.0) / 15000.0)


def _norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def sun_vector(elev_deg, azim_deg):
    e, a = np.radians(elev_deg), np.radians(azim_deg)
    return np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])


def _light_tau(pos, sun, steps=5):
    """Optical depth (R, M, O) from pos to space along sun; None where Earth blocks it."""
    b = pos @ sun
    pp = np.einsum("ij,ij->i", pos, pos)
    c = pp - RA * RA
    tmax = -b + np.sqrt(np.maximum(b * b - c, 0))
    cE = pp - RE * RE
    disc = b * b - cE
    blocked = (disc > 0) & (b < 0) & (-b - np.sqrt(np.maximum(disc, 0)) > 0)
    ds = tmax / steps
    odr = np.zeros(pos.shape[0])
    odm = np.zeros(pos.shape[0])
    odo = np.zeros(pos.shape[0])
    for i in range(steps):
        p = pos + sun[None, :] * ((i + .5) * ds)[:, None]
        h = np.linalg.norm(p, axis=-1) - RE
        odr += np.exp(-h / HR) * ds
        odm += np.exp(-h / HM) * ds
        odo += _ozone(h) * ds
    return odr, odm, odo, blocked


def _scatter(elev, mu, sun_elev, turbidity=1.0, samples=14, observer_h=2.0):
    """Radiance for view elevation sines `elev` and cos(sun angle) `mu` (flat arrays)."""
    n = elev.shape[0]
    se = np.sin(np.radians(sun_elev))
    sun = np.array([0.0, se, np.sqrt(max(0, 1 - se * se))])
    # Build view dir whose angle to sun has cosine mu: solve around azimuth.
    cy = np.clip(elev, 0, 1)
    sy = np.sqrt(np.maximum(0, 1 - cy * cy))
    # d = (sy*cos(p), cy, sy*sin(p)); d.sun = cy*se + sy*cos(p)*sun.z ; solve for cos(p)
    denom = np.maximum(sy * sun[2], 1e-6)
    cosp = np.clip((mu - cy * se) / denom, -1, 1)
    d = np.stack([sy * cosp, cy, sy * np.sqrt(1 - cosp ** 2)], axis=-1)
    o = np.array([0.0, RE + observer_h, 0.0])
    b = d @ o
    c = o @ o - RA * RA
    tmax = -b + np.sqrt(b * b - c)
    ds = tmax / samples
    odr = np.zeros(n)
    odm = np.zeros(n)
    odo = np.zeros(n)
    sr = np.zeros((n, 3))
    sm = np.zeros((n, 3))
    bm = BETA_M * turbidity * 0.6
    for i in range(samples):
        t = (i + .5) * ds
        pos = o[None, :] + d * t[:, None]
        h = np.linalg.norm(pos, axis=-1) - RE
        dr = np.exp(-h / HR) * ds
        dm = np.exp(-h / HM) * ds
        odr += dr
        odm += dm
        odo += _ozone(h) * ds
        lr, lm, lo, blocked = _light_tau(pos, sun)
        tau = (BETA_R[None, :] * (odr + lr)[:, None] + 1.1 * bm * (odm + lm)[:, None]
               + BETA_O[None, :] * (odo + lo)[:, None])
        att = np.exp(-tau) * (~blocked)[:, None]
        sr += att * dr[:, None]
        sm += att * dm[:, None]
    g = 0.76
    phase_r = 3 / (16 * np.pi) * (1 + mu * mu)
    phase_m = 3 / (8 * np.pi) * ((1 - g * g) * (1 + mu * mu)) / ((2 + g * g) * (1 + g * g - 2 * g * mu) ** 1.5)
    out = (sr * BETA_R[None, :] * phase_r[:, None] + sm * bm * phase_m[:, None]) * 22.0
    return out


class Atmosphere:
    """Look-up table of sky radiance, sampled by bilinear interpolation."""

    def __init__(self, sun_elev, sun_azim=0.0, turbidity=1.0, size=(96, 128)):
        self.sun_elev = sun_elev
        self.sun = sun_vector(sun_elev, sun_azim)
        self.turbidity = turbidity
        ne, nm = size
        # elevation sampled densely near horizon (e = u^2), mu dense near 1 (acos)
        u = np.linspace(0, 1, ne)
        v = np.linspace(0, 1, nm)
        elev = u ** 2
        ang = (1 - v) ** 2 * np.pi  # angle to sun, dense near 0
        mu = np.cos(ang)
        E, M = np.meshgrid(elev, mu, indexing="ij")
        lut = _scatter(E.ravel(), M.ravel(), sun_elev, turbidity)
        self.lut = lut.reshape(ne, nm, 3).astype(np.float32)
        # sunlight colour reaching the ground
        pos = np.array([[0.0, RE + 2.0, 0.0]])
        odr, odm, odo, blocked = _light_tau(pos, self.sun, steps=16)
        tau = BETA_R * odr[0] + 1.1 * BETA_M * turbidity * odm[0] + BETA_O * odo[0]
        # elevation correction: low sun passes more air (handled by odr along slant)
        self.sun_color = np.exp(-tau) * (0.0 if blocked[0] else 1.0)
        self.sun_color = self.sun_color.astype(np.float32)

    def sample(self, d, mu=None):
        """d: (n,3) unit view directions -> radiance (n,3). Below horizon uses horizon."""
        elev = np.clip(d[:, 1], 0, 1)
        if mu is None:
            mu = d @ self.sun
        mu = np.clip(mu, -1, 1)
        ne, nm, _ = self.lut.shape
        fu = np.sqrt(elev) * (ne - 1)
        fv = (1 - np.sqrt(np.arccos(mu) / np.pi)) * (nm - 1)
        i0 = np.clip(fu.astype(np.int32), 0, ne - 2)
        j0 = np.clip(fv.astype(np.int32), 0, nm - 2)
        fu -= i0
        fv -= j0
        l = self.lut
        a = l[i0, j0] * (1 - fv)[:, None] + l[i0, j0 + 1] * fv[:, None]
        b = l[i0 + 1, j0] * (1 - fv)[:, None] + l[i0 + 1, j0 + 1] * fv[:, None]
        return a * (1 - fu)[:, None] + b * fu[:, None]

    def ambient(self):
        """(zenith-ish, horizon) ambient colours away from the sun."""
        d = _norm(np.array([[-self.sun[0], 0.9, -self.sun[2] + 0.001], [-self.sun[0], 0.12, -self.sun[2] + 0.001]]))
        zen = self.sample(d[:1])[0]
        hor = self.sample(d[1:])[0]
        return zen, hor


def stars(d, seed, density=1.0, milky=True):
    """Per-direction star field with colour temperature, twinkle size and Milky Way."""
    d = _norm(d)
    lon = np.arctan2(d[:, 2], d[:, 0])
    lat = np.arcsin(np.clip(d[:, 1], -1, 1))
    out = np.zeros((d.shape[0], 3), dtype=np.float32)
    for layer, (scale, thresh, bright) in enumerate(((140, 0.9965, 1.0), (330, 0.9935, 0.45), (760, 0.989, 0.2))):
        u = lon * scale / (2 * np.pi) * 2
        v = lat * scale / np.pi
        iu, iv = np.floor(u), np.floor(v)
        fu, fv = u - iu, v - iv
        h = hash01(iu, iv, seed + layer * 7)
        keep = h > 1 - (1 - thresh) * density
        px = hash01(iu, iv, seed + 91 + layer)
        py = hash01(iu, iv, seed + 53 + layer)
        r2 = (fu - (0.2 + 0.6 * px)) ** 2 + (fv - (0.2 + 0.6 * py)) ** 2
        mag = hash01(iu, iv, seed + 3 + layer) ** 3
        size = 0.0015 + 0.004 * mag
        star = np.exp(-r2 / size) * mag * bright * 3.2 * keep
        temp = hash01(iu, iv, seed + 211)
        col = np.stack([mix(1.0, 0.65, temp), mix(0.85, 0.8, temp), mix(0.65, 1.1, temp)], axis=-1)
        out += star[:, None] * col
    if milky:
        # tilted great-circle band with dust lanes
        n = _norm(np.array([[0.35, 0.8, 0.45]]))[0]
        dist = d @ n
        band = np.exp(-(dist / 0.20) ** 2)
        tex = fbm2(lon * 3.2 + 4, lat * 6.0, 6, seed=seed + 9) * .5 + .5
        dust = smoothstep(0.35, 0.6, fbm2(lon * 5.0, lat * 9.0, 5, seed=seed + 14) * .5 + .5)
        glow = band * (0.35 + 0.9 * tex) * (1 - 0.7 * dust * band)
        warm = np.stack([glow * 1.0, glow * 0.85, glow * 0.75], axis=-1)
        cool = np.stack([glow * 0.55, glow * 0.7, glow * 1.0], axis=-1)
        tint = (0.5 + 0.5 * perlin2(lon * 2, lat * 3, seed + 31))[:, None]
        out += (warm * tint + cool * (1 - tint)) * 0.055
        fine = hash01(np.floor(lon * 900), np.floor(lat * 900), seed + 4)
        out += (band * (fine > 0.86) * 0.12)[:, None] * np.array([1, .95, .9], dtype=np.float32)
    return out


def moon(d, moon_dir, sun_dir, size_deg=2.4, seed=0):
    """Moon disc with maria/craters and phase shading. Returns (rgb, alpha)."""
    m = _norm(moon_dir[None, :])[0]
    mu = d @ m
    ang = np.degrees(np.arccos(np.clip(mu, -1, 1)))
    rad = np.radians(size_deg / 2)
    r = np.where(mu > 0, np.tan(np.radians(np.minimum(ang, 89))) / np.tan(rad), 99.0)
    inside = (r < 1) & (mu > 0)
    # local disc coords
    up = np.array([0, 1.0, 0])
    right = _norm(np.cross(up, m)[None, :])[0]
    upv = np.cross(m, right)
    x = (d @ right) / (np.maximum(mu, 1e-3) * np.tan(rad))
    y = (d @ upv) / (np.maximum(mu, 1e-3) * np.tan(rad))
    z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    normal = np.stack([x, y, z], axis=-1)
    ldir = np.array([sun_dir @ right, sun_dir @ upv, sun_dir @ m])
    ldir = ldir / max(np.linalg.norm(ldir), 1e-6)
    lit = np.clip(normal @ ldir * 1.2 + 0.05, 0, 1)
    tex = fbm2(x * 3.2 + 4, y * 3.2, 6, seed=seed + 5) * .5 + .5
    craters = fbm2(x * 9, y * 9, 4, seed=seed + 6)
    albedo = 0.62 + 0.38 * smoothstep(.35, .62, tex) - 0.18 * smoothstep(0.05, 0.4, np.abs(craters))
    col = np.stack([albedo * 1.0, albedo * 0.97, albedo * 0.9], axis=-1) * lit[:, None] * 3.4
    edge = 1 - smoothstep(0.96, 1.0, r)
    glow = np.exp(-np.maximum(ang - size_deg / 2, 0) ** 2 / 3.0) * 0.07
    return col * (inside * edge)[:, None] + glow[:, None] * np.array([.7, .8, 1.0]), inside * edge


def sun_disc(d, sun, color, size_deg=1.0):
    mu = d @ sun
    ang = np.degrees(np.arccos(np.clip(mu, -1, 1)))
    core = 1 - smoothstep(size_deg * 0.5 * 0.92, size_deg * 0.5, ang)
    halo = np.exp(-(ang / (size_deg * 1.6)) ** 2) * 0.6 + np.exp(-(ang / (size_deg * 7)) ** 1.2) * 0.25
    return (core * 38 + halo * 4)[:, None] * color[None, :]


def clouds(d, sun, sun_color, ambient, cover, seed, wind=(1, 0.3), altitude=1.0, style="cumulus", scale=1.0):
    """Layered 2-D cloud deck with light marching toward the sun.

    Returns (rgb, alpha) for directions d (n,3); only d.y > 0 contributes.
    """
    y = np.maximum(d[:, 1], 0.012)
    px = d[:, 0] / y * altitude * scale
    pz = d[:, 2] / y * altitude * scale
    # stretch for cirrus
    if style == "cirrus":
        px, pz = px * 0.35, pz * 1.4
    base_x, base_z = px * 0.9 + wind[0] * 3, pz * 0.9 + wind[1] * 3
    wx = fbm2(base_x * 0.35 + 9, base_z * 0.35 + 2, 3, seed=seed + 40) * 1.6
    wz = fbm2(base_x * 0.35 - 4, base_z * 0.35 + 7, 3, seed=seed + 41) * 1.6
    ux, uz = base_x + wx, base_z + wz
    dens = fbm2(ux * 0.55, uz * 0.55, 7, gain=0.52, seed=seed + 42) * .5 + .5
    thr = 1 - cover
    if style == "cirrus":
        dens = fbm2(ux * 0.6, uz * 0.2, 6, gain=0.55, seed=seed + 43) * .5 + .5
        alpha = smoothstep(thr - 0.12, thr + 0.35, dens) * 0.55
    else:
        alpha = smoothstep(thr, thr + 0.3, dens)
    # self shadowing: sample density further toward the sun
    sdx, sdz = sun[0] / max(sun[1], 0.12), sun[2] / max(sun[1], 0.12)
    shade = np.zeros_like(alpha)
    for i, k in enumerate((0.15, 0.35, 0.7)):
        dd = fbm2((ux + sdx * k) * 0.55, (uz + sdz * k) * 0.55, 6, gain=0.52, seed=seed + 42) * .5 + .5
        shade += smoothstep(thr - 0.05, thr + 0.35, dd)
    shade /= 3
    trans = np.exp(-shade * 2.4)
    lit = trans[:, None] * sun_color[None, :] * 1.6
    silver = (np.clip(1 - alpha, 0, 1) ** 2 * 0.6 * np.exp(-shade * 1.2))[:, None] * sun_color[None, :]
    base = ambient[None, :] * (0.7 + 0.4 * (1 - shade))[:, None]
    rgb = base + lit + silver
    # horizon fade
    fade = smoothstep(0.0, 0.14, d[:, 1])
    return rgb.astype(np.float32), (alpha * fade).astype(np.float32)


def aurora(d, seed, strength=1.0, hue=0.0):
    """Curtains of auroral light in the north sky."""
    y = np.maximum(d[:, 1], 0.03)
    lon = np.arctan2(d[:, 0], d[:, 2])
    x = d[:, 0] / y
    z = d[:, 2] / y
    # ribbon follows a warped arc
    arc = z * 0.5 - 0.9 + 0.35 * fbm2(x * 0.5, z * 0.15, 4, seed=seed + 1)
    ribbon = np.exp(-(arc / 0.55) ** 2)
    rays = np.abs(perlin2(x * 3.6 + 2 * fbm2(x * 0.4, 0 * x, 3, seed=seed + 3), z * 0.7, seed + 2))
    rays = (0.45 + 0.9 * rays) ** 1.5
    height = np.clip(d[:, 1] * 1.5, 0, 1)
    fade = smoothstep(0.03, 0.2, d[:, 1]) * (1 - 0.5 * smoothstep(0.7, 1.0, d[:, 1]))
    inten = ribbon * rays * fade * strength
    g = np.array([0.15, 1.0, 0.45]) if hue < 0.5 else np.array([0.45, 0.6, 1.0])
    p = np.array([0.8, 0.2, 0.9])
    t = np.clip((1 - height) * 0.8 + 0.2 * perlin2(x * 2, z, seed + 5), 0, 1)
    col = g[None, :] * (1 - t)[:, None] + p[None, :] * t[:, None]
    return (col * inten[:, None] * 0.6).astype(np.float32)
