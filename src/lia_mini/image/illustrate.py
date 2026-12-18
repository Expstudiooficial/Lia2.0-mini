"""2D illustration styles computed per pixel from the figure's G-buffer.

painted: oil-paint look (flow-aligned anisotropic smoothing, bristle streaks, canvas weave).
cel:     anime / comic look (banded shading with tinted shadows, ink outlines, halftone).
Both return display-referred floats in [0, 1].
"""
import numpy as np

from .noise import blur, fbm2, perlin2, smoothstep


def _lum(x):
    return x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _flow(lum, sigma=3.0):
    g = blur(lum, sigma)
    gy, gx = np.gradient(g)
    tx, ty = -gy, gx  # tangent: perpendicular to the gradient
    n = np.hypot(tx, ty) + 1e-6
    # fall back to a gentle diagonal where the gradient vanishes
    weak = n < 1e-3
    tx = np.where(weak, 0.8, tx / n)
    ty = np.where(weak, 0.6, ty / n)
    return tx.astype(np.float32), ty.astype(np.float32)


def _flow_blur(img, tx, ty, steps, step_len):
    H, W, _ = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    acc = img.copy()
    wsum = 1.0
    for k in range(1, steps + 1):
        for sgn in (-1, 1):
            xi = np.clip((xx + sgn * k * step_len * tx).astype(np.int32), 0, W - 1)
            yi = np.clip((yy + sgn * k * step_len * ty).astype(np.int32), 0, H - 1)
            w = 1.0 - k / (steps + 1)
            acc += img[yi, xi] * w
            wsum += w
    return acc / wsum


def _display(hdr):
    x = np.clip(hdr, 0, None)
    x = x / (1 + x * 0.35)
    return np.clip(x, 0, 1) ** (1 / 2.2)


def painted(B, seed):
    img = _display(B["img"] * 0.62)
    H, W, _ = img.shape
    mask = B["mask"].astype(np.float32)
    lum = _lum(img)
    tx, ty = _flow(lum, 2.2 * H / 540)
    sc = H / 540
    out = img
    for p_ in range(2):
        out = _flow_blur(out, tx, ty, 4, 1.2 * sc)
    out = 0.7 * out + 0.3 * img
    # keep eyes and brows crisp: blend the original back there
    crisp = np.maximum(B["eyes"].astype(np.float32), 0.0)
    crisp = blur(crisp, 1.5 * sc)[..., None]
    out = out * (1 - crisp) + img * crisp
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    s_along = xx * tx + yy * ty
    s_across = -xx * ty + yy * tx
    bristle = perlin2(s_along * 0.035 / sc, s_across * 0.55 / sc, seed) * 0.6 + perlin2(s_along * 0.09 / sc, s_across * 1.4 / sc, seed + 1) * 0.4
    stroke = fbm2(xx * 0.05 / sc, yy * 0.05 / sc, 3, seed=seed + 2)
    out = out * (1 + 0.07 * bristle[..., None]) 
    # per-stroke colour drift: a touch of hue variation like mixed pigments
    out = out + np.stack([stroke * 0.025, -stroke * 0.012, -stroke * 0.03], -1)
    # saturation lift + soft contrast (painters exaggerate colour)
    l2 = _lum(out)[..., None]
    out = l2 + (out - l2) * 1.18
    out = np.clip((out - 0.5) * 1.08 + 0.5, 0, 1)
    # darkened edge line like a thin wet-edge
    d = B["depth"]
    edge = np.clip(np.hypot(*np.gradient(np.where(B["mask"], d, d.max() * 0 + d[B["mask"]].mean() if B["mask"].any() else 0))) * 18, 0, 1)
    out = out * (1 - 0.35 * blur(edge, 0.8 * sc)[..., None])
    # canvas weave + vignette
    weave = 0.5 + 0.5 * np.sin(xx * 1.9 / sc) * np.sin(yy * 1.9 / sc)
    out = out * (0.975 + 0.04 * weave[..., None])
    r = np.hypot((xx / W - 0.5) * 1.1, yy / H - 0.5)
    out = out * (1 - 0.35 * smoothstep(0.35, 0.85, r))[..., None]
    return np.clip(out, 0, 1).astype(np.float32)


def cel(B, seed):
    H, W, _ = B["img"].shape
    sc = H / 540
    alb = B["albedo"]
    mask = B["mask"]
    nrm = B["normal"]
    L = B["light"]
    bg = B["bg"]
    # shade from a smoothed normal so pores/fabric bumps do not break the bands
    sn = np.stack([blur(nrm[..., k] * mask, 2.2 * sc) for k in range(3)], -1)
    sn = sn / (np.linalg.norm(sn, axis=-1, keepdims=True) + 1e-6)
    ndl = np.clip(sn @ L + 0.12 * B["skin"], 0, 1)
    band = np.where(ndl > 0.62, 1.08, np.where(ndl > 0.3, 0.84, 0.58)).astype(np.float32)
    shadow_tint = np.array([0.72, 0.66, 1.0], dtype=np.float32)
    shade = np.where((ndl <= 0.3)[..., None], alb * shadow_tint * 0.95, np.where((ndl <= 0.62)[..., None], alb * 0.9, alb * 1.07))
    skin = B["skin"][..., None]
    # skin: two clean tones only (anime style)
    skin_lit = blur((ndl > 0.24).astype(np.float32), 0.6 * sc)[..., None]
    skin_c = alb * 1.04 * skin_lit + alb * np.array([0.86, 0.64, 0.7]) * (1 - skin_lit)
    shade = np.where(skin, skin_c, shade)
    shade = _display(shade * 1.4)
    # hair gets a stepped highlight band
    hair = B["hair"]
    spec = np.clip(nrm @ (L + np.array([0, 0, 1.0], dtype=np.float32)), 0, None)
    spec = spec / (np.linalg.norm(L + np.array([0, 0, 1.0])) + 1e-6)
    hl = hair & (spec > 0.9)
    shade = np.where(hl[..., None], np.clip(shade * 1.0 + 0.35, 0, 1), shade)
    # eyes keep their rendered colours, posterised
    eye_img = _display(B["img"] * 0.8)
    eye_img = np.round(eye_img * 5) / 5
    shade = np.where(B["eyes"][..., None], eye_img, shade)
    # background: flat gradient with halftone dots
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bgc = _display(bg * 1.2 + 0.25)
    grad = 1 - 0.35 * (yy / H)
    dots = (np.sin(xx * 0.55 / sc) * np.sin(yy * 0.55 / sc) > 0.55) & ((xx + yy) % (14 * sc) < 7 * sc)
    bgimg = bgc[None, None, :] * grad[..., None] * (1 - 0.1 * dots[..., None])
    out = np.where(mask[..., None], shade, bgimg)
    # ink lines: depth + normal discontinuities
    d = np.where(mask, B["depth"], B["depth"][mask].max() * 1.5 if mask.any() else 1.0)
    gd = np.hypot(*np.gradient(d))
    gn = np.hypot(*np.gradient(sn[..., 0])) + np.hypot(*np.gradient(sn[..., 1])) + np.hypot(*np.gradient(sn[..., 2]))
    gn = gn * (1 - 0.6 * B["skin"])                  # fewer lines inside the face
    thr = 0.012
    ink = np.clip((gd / (d + 1e-3)) * 60 - 0.35, 0, 1) + np.clip(gn * 3.0 - 1.7, 0, 1) * mask
    ink = np.clip(ink, 0, 1)
    ink = blur(ink, 0.7 * sc)
    ink = np.clip(ink * 2.2, 0, 1)
    # thicker outline around the silhouette
    sil = blur(mask.astype(np.float32), 1.3 * sc)
    sil = np.clip(1 - np.abs(sil - 0.5) * 2.0, 0, 1) ** 1.5
    line = np.clip(ink + sil, 0, 1)
    ink_col = np.array([0.08, 0.05, 0.07], dtype=np.float32)
    out = out * (1 - line[..., None] * 0.95) + ink_col * line[..., None] * 0.95
    return np.clip(out, 0, 1).astype(np.float32)


def illustrate(B, look, seed):
    style = look.extras.get("style2d", "painted")
    look.extras["display_referred"] = True
    return painted(B, seed) if style == "painted" else cel(B, seed)
