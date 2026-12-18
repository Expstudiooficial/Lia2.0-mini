"""Layered metropolis skylines with lit windows, neon, haze and wet-street reflections."""
import numpy as np

from .dome import SkyDome
from .look import Look
from .noise import blur, fbm2, hash01, mix, perlin2, smoothstep
from .palette import hsv


def _buildings(rng, span, wmin, wmax, hmin, hmax, tall_p):
    xs, hs, ws = [], [], []
    x = -span
    while x < span:
        w = rng.uniform(wmin, wmax)
        h = min(rng.uniform(hmin, hmax) * (rng.uniform(1.3, 1.9) if rng.random() < tall_p else 1.0), 0.6)
        xs.append(x)
        ws.append(w)
        hs.append(h)
        x += w * rng.uniform(1.0, 1.12)
    return np.array(xs), np.array(ws), np.array(hs)


def _vblur(img, radius_rows):
    """Vertical box blur by cumulative sum; radius may be a per-row array."""
    H = img.shape[0]
    c = np.cumsum(np.pad(img, ((1, 0), (0, 0), (0, 0))), axis=0)
    r = np.maximum(np.asarray(radius_rows).astype(np.int32), 0)
    idx = np.arange(H)
    lo = np.clip(idx - r, 0, H - 1)
    hi = np.clip(idx + r + 1, 1, H)
    return (c[hi] - c[lo]) / (hi - lo)[:, None, None]


def render_city(look: Look, seed: int, size, quality="standard"):
    W, H = size
    rng = np.random.default_rng(seed)
    dome = SkyDome(look, seed)
    th = np.tan(np.radians(look.fov) / 2)
    aspect = W / H
    hy = look.horizon * H  # horizon row
    py, px = np.mgrid[0:H, 0:W].astype(np.float32)
    px += .5
    py += .5
    sx = (px / W * 2 - 1) * aspect * th
    sy = (hy - py) / H * 2 * th
    # ---- sky
    d = np.stack([sx, np.maximum(sy, 0.0) + 0.0, np.ones_like(sx)], -1).reshape(-1, 3)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    img = dome.sky(d.astype(np.float32)).reshape(H, W, 3)
    haze_col = dome.atm.sample(np.array([[0, 0.03, 1.0]], dtype=np.float32) / 1.0005)[0] * 0.9
    haze_col = haze_col + np.array([0.004, 0.008, 0.016]) * dome.night
    night = dome.night
    dusk = float(np.clip(1 - abs(look.sun_elev - 2) / 14, 0, 1))
    style = look.style or "neon"
    eye = 7.0
    n_layers = 8
    depths = np.geomspace(80, 14, n_layers)
    palettes = {
        "neon": [(1.0, 0.25, 0.65), (0.1, 0.85, 1.0), (0.7, 0.3, 1.0), (1.0, 0.7, 0.2)],
        "warm": [(1.0, 0.72, 0.38), (1.0, 0.6, 0.25), (1.0, 0.85, 0.55), (0.9, 0.5, 0.3)],
        "cold": [(0.55, 0.8, 1.0), (0.85, 0.92, 1.0), (0.4, 0.6, 1.0), (1.0, 0.9, 0.7)],
    }
    neon_cols = palettes.get(style if style in palettes else "neon")
    lit_p = (0.05 + 0.5 * night + 0.25 * dusk) * (0.0 if look.sun_elev > 20 else 1.0)
    pix_tan = 2 * th / H
    for k, z in enumerate(depths):
        near = k / (n_layers - 1)
        span = (aspect * th * z) * 1.25 + 20
        xs, ws, hs = _buildings(rng, span, 3.5 + 3 * near ** 2, 8 + 6 * near ** 2,
                                0.015 + 0.16 * (1 - near) ** 1.3, 0.07 + 0.26 * (1 - near) ** 1.0, 0.18 * (1 - near * 0.6))
        hs = eye + hs * z  # heights are specified as elevation angles seen from the eye
        order = np.argsort(xs)
        xs, ws, hs = xs[order], ws[order], hs[order]
        X = sx * z + rng.uniform(-6, 6)
        Y = sy * z + eye
        bi = np.clip(np.searchsorted(xs, X.ravel()) - 1, 0, len(xs) - 1).reshape(H, W)
        local = X - xs[bi]
        inside = (local < ws[bi] * 0.985) & (Y < hs[bi]) & (Y > -2)
        # stepped crowns and antennas for tall towers
        tier = hash01(bi, bi * 3, seed + k) 
        crown = (tier > 0.55) & (local > ws[bi] * 0.22) & (local < ws[bi] * 0.78) & (Y < hs[bi] + 0.14 * hs[bi])
        spire = (tier > 0.82) & (np.abs(local - ws[bi] * 0.5) < 0.1 + 0.002 * (hs[bi] + 20 - Y).clip(0, 30) * 0) & (Y < hs[bi] * 1.32)
        body = inside | crown & (Y < hs[bi] * 1.12) | spire
        fp = z * pix_tan
        hazek = 1 - np.exp(-z * 0.028 * (0.6 + look.fog * 30))
        base = np.array([0.020, 0.024, 0.036]) * (1 + 3.0 * (1 - night))
        # sky-lit vertical gradient and roof rim light
        top_dist = (np.maximum(hs[bi], 1) - Y)
        rim = np.exp(-np.clip(top_dist, 0, 30) / 1.2) * 0.12 * (0.3 + dusk + (1 - night))
        side = 0.5 + 0.5 * np.clip(local / ws[bi], 0, 1)
        wallcol = base[None, None, :] * (0.7 + 0.5 * side[..., None]) + rim[..., None] * haze_col[None, None, :] * 1.4
        wallcol = wallcol + (1 - night) * 0.12 * (1 - 0.6 * hazek) * np.array([0.35, 0.4, 0.5])
        # windows
        cw, ch = 0.8, 1.1
        wu = local / cw
        wv = Y / ch
        iu, iv = np.floor(wu), np.floor(wv)
        fu, fv = wu - iu, wv - iv
        id_ = hash01(iu + bi * 31, iv, seed + 7 * k)
        lit = (id_ < lit_p)
        floor_on = hash01(iv, bi, seed + 100 + k) < 0.75  # whole floors dark in offices
        pane = (fu > 0.18) & (fu < 0.82) & (fv > 0.22) & (fv < 0.78)
        lod = np.clip(2.0 - fp / cw * 1.6, 0, 1)
        wc_i = hash01(iu + bi * 7, iv, seed + 55)
        warm = np.array(neon_cols[0 if style == "warm" else 3] if style != "cold" else neon_cols[1])
        wcol = np.where((wc_i < 0.72)[..., None], np.array([1.0, 0.78, 0.45]), np.array([0.8, 0.9, 1.0]))
        if style == "neon":
            wcol = np.where((wc_i < 0.25)[..., None], np.array([0.1, 0.9, 1.0]), np.where((wc_i < 0.4)[..., None], np.array([1.0, 0.3, 0.7]), wcol))
        emi = (lit & floor_on & pane).astype(np.float32)
        avg = (lit & floor_on).astype(np.float32) * 0.42
        win = (emi * lod + avg * (1 - lod))[..., None] * wcol * (1.6 + 1.2 * night)
        # daytime glass reflection
        glass = (pane.astype(np.float32) * lod)[..., None] * haze_col[None, None, :] * 0.5 * (1 - night) * (hash01(iu, iv, seed + 3) > 0.3)[..., None]
        col = wallcol + win * (1 - hazek * 0.8) + glass
        # neon signage on a few buildings
        if look.extras.get("neon", style == "neon") and k >= 2:
            sign = hash01(bi, bi + 9, seed + 400 + k) > 0.84
            nid = (hash01(bi, bi + 5, seed + 77 + k) * len(neon_cols)).astype(int) % len(neon_cols)
            ncol = np.array(neon_cols, dtype=np.float32)[nid]
            band_y = (hs[bi] * (0.35 + 0.4 * hash01(bi, bi, seed + 12)))
            strip_v = np.abs(local - ws[bi] * 0.1) < 0.22
            strip_h = (np.abs(Y - band_y) < 0.45) & (local > ws[bi] * 0.12) & (local < ws[bi] * 0.88)
            neon = (sign & inside & (strip_v & (Y > hs[bi] * 0.2) | strip_h)).astype(np.float32)
            col = col + neon[..., None] * ncol * 3.2 * (0.6 + 0.4 * lod[..., None])
        # blinking beacon at top of spires
        beacon = body & (np.abs(Y - hs[bi] * 1.31) < 0.5) & spire
        col = col + beacon[..., None] * np.array([1.0, 0.08, 0.05]) * 6.0
        # aerial perspective
        col = col * (1 - hazek) + haze_col[None, None, :] * hazek * (1.0 + 0.25 * (1 - near))
        # anti-aliased silhouette
        edge = np.clip((hs[bi] - Y) / max(fp, 1e-3) * 1.0 + 0.5, 0, 1)
        edge = np.where(Y < hs[bi] * 1.0, edge, 1.0)
        alpha = body.astype(np.float32) * np.clip(edge, 0, 1)
        img = img * (1 - alpha[..., None]) + col * alpha[..., None]
    # ---- street plane with wet reflections
    h0 = int(round(hy))
    if h0 < H - 2:
        rows = np.arange(h0, H)
        depth = (rows + .5 - hy) / H * 2 * th
        zd = eye / np.maximum(depth, 1e-3)
        refl_rows = np.clip((2 * hy - rows - 1).astype(np.int32), 0, H - 1)
        # ripple distortion and vertical smear that grows with distance below the horizon
        wob = fbm2(np.arange(W)[None, :] * 0.03 + rows[:, None] * 0.0, rows[:, None] * 0.18, 3, seed=seed + 8)
        shift = (wob * (2 + 0.02 * (rows - hy))[:, None]).astype(np.int32)
        gather = np.clip(np.arange(W)[None, :] + shift, 0, W - 1)
        refl = img[refl_rows[:, None], gather]
        smear = np.clip((rows - hy) * 0.10, 1, 40)
        refl_b = _vblur(refl, np.minimum(smear, 30))
        refl = 0.55 * refl_b + 0.45 * refl
        wet = look.extras.get("wet", 0.8)
        fres = 0.12 + 0.6 * np.clip(1 - depth / (th * 0.7), 0, 1) ** 1.5
        road = np.array([0.012, 0.013, 0.018])[None, None, :] + haze_col[None, None, :] * 0.05
        # lane lines and headlight streaks
        wx = (px[h0:] / W * 2 - 1) * aspect * th * zd[:, None]
        lane = ((np.abs(((wx + 2.5) % 5.0) - 2.5) < 0.12) & (((zd[:, None] * 0.5) % 2.0) < 1.0)).astype(np.float32)
        ground = road + lane[..., None] * np.array([0.5, 0.45, 0.3]) * 0.25 * (1 - night * 0.7)
        cars = hash01(np.floor(wx / 1.6), np.floor(zd[:, None] * 0.4), seed + 21)
        carm = (cars > 0.985).astype(np.float32)
        carcol = np.where((hash01(np.floor(wx / 1.6), np.floor(zd[:, None] * 0.4), seed + 22) > 0.5)[..., None], np.array([1.0, 0.9, 0.7]), np.array([1.0, 0.1, 0.1]))
        ground = ground + carm[..., None] * carcol * 3.5 * (0.2 + night)
        img[h0:] = ground * (1 - wet * fres[:, None, None]) + refl * (wet * fres)[:, None, None] * 1.0
        # smooth the horizon seam
        img[h0 - 1:h0 + 1] = (img[h0 - 1:h0 + 1] + haze_col * 0.15) / 1.15
    # ---- bokeh lights in the foreground
    if look.extras.get("bokeh", night > 0.3):
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        for _ in range(26):
            cx, cy = rng.uniform(0, W), rng.uniform(hy - H * 0.18, hy + H * 0.2)
            r = rng.uniform(0.012, 0.034) * H
            c = np.array(neon_cols[rng.integers(len(neon_cols))], dtype=np.float32) * rng.uniform(0.25, 0.7)
            dd = np.hypot(xx - cx, yy - cy) / r
            disc = (smoothstep(1.0, 0.82, dd) * (0.55 + 0.45 * smoothstep(0.55, 1.0, dd)))
            img += disc[..., None] * c
    return img.astype(np.float32)
