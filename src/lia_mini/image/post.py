"""Film pipeline: bloom, filmic tone-map, grade, lens effects, weather overlays, dither."""
import numpy as np

from .noise import blur, hash01, smoothstep


def aces(x):
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0, 1)


def _luma(x):
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def bloom(img, amount, radius_frac=0.012):
    if amount <= 0:
        return img
    H, W, _ = img.shape
    bright = np.maximum(img - 2.5, 0)
    out = img.copy()
    # three scales approximate a lens glow
    small = bright[::2, ::2]
    for r, w in ((radius_frac * W / 2, 0.5), (radius_frac * W * 2 / 2, 0.35), (radius_frac * W * 6 / 2, 0.25)):
        g = blur(small, max(r, 1.0))
        g = np.repeat(np.repeat(g, 2, 0), 2, 1)[:H, :W]
        out += g * (amount * w * 1.6)
    return out


def god_rays(img, sun_xy, amount, samples=24):
    """Radial streak of bright sky pixels toward the sun's screen position."""
    if amount <= 0 or sun_xy is None:
        return img
    H, W, _ = img.shape
    bright = np.maximum(img - 1.4, 0)[::2, ::2]
    h, w, _ = bright.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx, sy = sun_xy[0] * w, sun_xy[1] * h
    acc = np.zeros_like(bright)
    dx, dy = (sx - xx) / samples * 0.9, (sy - yy) / samples * 0.9
    for i in range(samples):
        px = np.clip((xx + dx * i).astype(np.int32), 0, w - 1)
        py = np.clip((yy + dy * i).astype(np.int32), 0, h - 1)
        acc += bright[py, px] * (1 - i / samples)
    acc /= samples
    up = np.repeat(np.repeat(acc, 2, 0), 2, 1)[:H, :W]
    return img + up * amount * 0.7


def auto_exposure(img, look):
    """Scene-aware exposure: map the log-average luminance (ignoring the sun disc and
    deep black) to a target that depends on time of day, then protect highlights."""
    lum = np.minimum(_luma(img), 3.0)
    lum = lum[lum > 1e-4]
    if lum.size == 0:
        return 1.0
    ga = float(np.exp(np.mean(np.log(lum[:: max(1, lum.size // 200000)] + 1e-4))))
    e = look.sun_elev
    target = 0.22 if e > 10 else 0.19 if e > 0 else 0.14 if e > -8 else 0.115
    if look.scene in ("space", "abstract"):
        target = 0.17
    gain = np.clip(target / max(ga, 1e-4), 0.4, 5.0)
    # never let more than ~2% of pixels clip hard
    hi = float(np.percentile(_luma(img), 99.0)) * gain
    if hi > 3.2:
        gain *= 3.2 / hi
    return float(gain)


def grade(img, look):
    """Exposure, tint, saturation, contrast in linear light then ACES -> sRGB."""
    x = img * auto_exposure(img, look) * look.exposure
    x = x * np.array(look.tint, dtype=np.float32)
    lum = _luma(x)[..., None]
    x = lum + (x - lum) * look.saturation
    x = np.maximum(x, 0)
    x = aces(x * 0.95)
    x = x + 0.035 * (1 - x) ** 4  # lift crushed shadows slightly
    # shadow tint in display space
    if any(look.shadow_tint):
        sh = np.array(look.shadow_tint, dtype=np.float32)
        x = x + sh * (1 - x) ** 3
    # contrast about mid grey
    if look.contrast != 1.0:
        x = np.clip((x - 0.5) * look.contrast + 0.5, 0, 1)
    return np.clip(x, 0, 1) ** (1 / 2.2)


def vignette(img, amount):
    if amount <= 0:
        return img
    H, W, _ = img.shape
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot((x / W - 0.5) * 1.15, (y / H - 0.5))
    v = 1 - amount * smoothstep(0.25, 0.85, r) * 1.2
    return img * v[..., None]


def chroma_aberration(img, px):
    if px <= 0:
        return img
    out = img.copy()
    H, W, _ = img.shape
    s = int(round(px))
    if s >= 1:
        out[:, s:, 0] = img[:, :-s, 0]
        out[:, :-s, 2] = img[:, s:, 2]
    return out


def grain(img, amount, seed):
    if amount <= 0:
        return img
    H, W, _ = img.shape
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((H, W, 1)).astype(np.float32)
    lum = _luma(img)[..., None]
    return img + g * amount * (0.4 + 0.6 * (1 - np.abs(lum - 0.5) * 2))


def rain_overlay(img, amount, seed, wind=0.18):
    if amount <= 0:
        return img
    H, W, _ = img.shape
    out = img
    for layer, (density, length, bright) in enumerate(((0.0016, 26, 0.16), (0.0009, 44, 0.22))):
        n = int(W * H * density * amount)
        rng = np.random.default_rng(seed + layer)
        x0 = rng.random(n) * (W + 200) - 100
        y0 = rng.random(n) * H
        ln = length * (0.6 + rng.random(n) * 0.8) * (H / 540)
        layer_img = np.zeros((H, W), dtype=np.float32)
        for s in np.linspace(0, 1, 18):
            xs = (x0 + wind * ln * s * 3).astype(np.int32)
            ys = (y0 + ln * s).astype(np.int32)
            ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
            np.add.at(layer_img, (ys[ok], xs[ok]), (1 - s * 0.6))
        layer_img = blur(layer_img, 0.6)
        out = out + layer_img[..., None] * bright * np.array([0.8, 0.9, 1.0], dtype=np.float32)
    return out


def snow_overlay(img, amount, seed):
    if amount <= 0:
        return img
    H, W, _ = img.shape
    out = img
    rng = np.random.default_rng(seed)
    for layer, (n0, rad) in enumerate(((1800, 1.0), (900, 1.8), (260, 3.4))):
        n = int(n0 * amount * (W * H) / (960 * 540))
        x = rng.random(n) * W
        y = rng.random(n) * H
        canvas = np.zeros((H, W), dtype=np.float32)
        np.add.at(canvas, (y.astype(int) % H, x.astype(int) % W), 1.0)
        canvas = blur(canvas, rad * (H / 540) * 0.8) * (rad * 2.8)
        out = out + canvas[..., None] * (0.75 + 0.1 * layer)
    return out


def finish(hdr, look, seed, sun_xy=None, size=None):
    """HDR linear -> uint8 sRGB."""
    x = hdr
    x = god_rays(x, sun_xy, look.extras.get("rays", 0.0))
    x = bloom(x, look.bloom)
    if look.rain > 0:
        x = rain_overlay(x, look.rain, seed)
    if look.snowfall > 0:
        x = snow_overlay(x, look.snowfall, seed + 1)
    x = grade(x, look)
    x = chroma_aberration(x, max(0, x.shape[1] / 960 * 0.6))
    x = vignette(x, look.vignette)
    x = grain(x, look.grain, seed + 3)
    # blue-noise-ish dither prevents banding in smooth skies
    rng = np.random.default_rng(seed + 9)
    d = (rng.random(x.shape[:2] + (1,)) - rng.random(x.shape[:2] + (1,))) / 255.0
    return np.clip(np.round((x + d) * 255), 0, 255).astype(np.uint8)
