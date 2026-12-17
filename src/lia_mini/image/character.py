"""Stylised-realistic human figures by sphere-tracing a signed-distance body.

Anatomy (tapered limbs, shoulders, jaw, nose, lips, brow, ears, sunken eye sockets with
spherical eyes), skin with subsurface bleed and pores, strand-lit hair (Kajiya-Kay),
clothes with fabric bump, studio key/fill/rim lights, soft shadows and AO.
Honest scope: this is a hand-built model, not a photograph of a person.
"""
import colorsys

import numpy as np

from .look import Look
from .noise import fbm2, mix, perlin2, smoothstep

SKIN = [(0.94, 0.77, 0.66), (0.87, 0.65, 0.5), (0.72, 0.5, 0.36), (0.52, 0.34, 0.24), (0.36, 0.23, 0.16), (0.97, 0.83, 0.74)]
HAIR = {"blonde": (0.80, 0.62, 0.32), "brown": (0.22, 0.12, 0.07), "black": (0.03, 0.028, 0.032), "red": (0.50, 0.14, 0.05),
        "ginger": (0.55, 0.2, 0.07), "white": (0.85, 0.85, 0.88), "gray": (0.5, 0.5, 0.52), "grey": (0.5, 0.5, 0.52),
        "pink": (0.85, 0.35, 0.55), "blue": (0.12, 0.25, 0.75), "silver": (0.7, 0.72, 0.76)}
CLOTH = {"red": (0.55, 0.05, 0.06), "blue": (0.08, 0.16, 0.5), "green": (0.08, 0.35, 0.15), "black": (0.03, 0.03, 0.035),
         "white": (0.78, 0.78, 0.8), "yellow": (0.75, 0.58, 0.08), "purple": (0.3, 0.1, 0.45), "pink": (0.8, 0.3, 0.5),
         "orange": (0.8, 0.35, 0.06), "gold": (0.7, 0.5, 0.12), "silver": (0.55, 0.57, 0.6), "teal": (0.05, 0.4, 0.4), "brown": (0.28, 0.16, 0.09)}
EYES = [(0.30, 0.17, 0.08), (0.18, 0.32, 0.55), (0.22, 0.36, 0.2), (0.35, 0.3, 0.2), (0.15, 0.1, 0.07)]


def _smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def _smax(a, b, k):
    return -_smin(-a, -b, k)


def _ell(p, c, r):
    q = (p - c) / r
    k0 = np.linalg.norm(q, axis=-1)
    k1 = np.linalg.norm(q / r, axis=-1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-6)  # iq's bound-corrected ellipsoid


def _cap(p, a, b, r1, r2=None):
    r2 = r1 if r2 is None else r2
    pa, ba = p - a, b - a
    h = np.clip((pa @ ba) / (ba @ ba), 0, 1)
    return np.linalg.norm(pa - h[:, None] * ba, axis=-1) - (r1 + (r2 - r1) * h)


def V(*a):
    return np.array(a, dtype=np.float32)


class Figure:
    def __init__(self, female, seed, words, view="full"):
        rng = np.random.default_rng(seed)
        seq = list(words)
        self.f = female
        self.view = view
        self.H = 1.66 if female else 1.78
        self.skin = np.array(SKIN[rng.integers(len(SKIN))], dtype=np.float32)
        hk = []
        for i, w in enumerate(seq):
            if w in HAIR and (w in ("blonde", "ginger") or (i + 1 < len(seq) and seq[i + 1].startswith("hair")) or (i > 0 and seq[i - 1].startswith("hair"))):
                hk.append(w)
        self.hair = np.array(HAIR[hk[0]] if hk else list(HAIR.values())[rng.integers(0, 4)], dtype=np.float32)
        ck = [w for w in seq if w in CLOTH and w not in hk]
        pal = list(CLOTH.values())
        self.top = np.array(CLOTH[ck[0]] if ck else pal[rng.integers(len(pal))], dtype=np.float32)
        self.bottom = np.array(tuple(np.array(CLOTH[ck[1]]) if len(ck) > 1 else (0.07, 0.09, 0.17)) if not female else self.top, dtype=np.float32)
        self.eye = np.array(EYES[rng.integers(len(EYES))], dtype=np.float32)
        for w in seq:
            if w in ("blue", "green", "brown") and "eyes" in seq[seq.index(w):seq.index(w) + 2]:
                self.eye = np.array({"blue": EYES[1], "green": EYES[2], "brown": EYES[0]}[w], dtype=np.float32)
        s = set(seq)
        self.style = ("ponytail" if "ponytail" in s else "bun" if "bun" in s else "bald" if "bald" in s else
                      "long" if ("long" in s or (female and "short" not in s)) else "short")
        self.dress = female and not ({"pants", "jeans", "suit"} & s)
        self.armor = bool({"warrior", "knight", "armor", "armour"} & s)
        self.hy = self.H * 0.935          # head centre height
        self.curl = 0.02 if ({"curly", "afro"} & s) else 0.0

    # --------------------------------------------------------------- geometry
    def parts(self, p):
        f, H, hy = self.f, self.H, self.hy
        P = {}
        # ---- head
        cr = _ell(p, V(0, hy, -0.004), V(0.077, 0.096, 0.088))
        jaw = _ell(p, V(0, hy - 0.046, 0.01), V(0.056 if f else 0.064, 0.058, 0.066))
        chin = _ell(p, V(0, hy - 0.082, 0.036), V(0.021 if f else 0.027, 0.02, 0.024))
        head = _smin(_smin(cr, jaw, 0.045), chin, 0.03)
        for s in (-1, 1):
            head = _smin(head, _ell(p, V(s * 0.036, hy - 0.03, 0.062), V(0.025, 0.024, 0.024)), 0.03)   # cheek
            head = _smin(head, _ell(p, V(s * 0.082, hy - 0.012, -0.004), V(0.011, 0.029, 0.019)), 0.012)  # ear
        head = _smin(head, _ell(p, V(0, hy + 0.03, 0.07), V(0.06, 0.009, 0.016)), 0.03)               # brow ridge
        nose = _smin(_cap(p, V(0, hy + 0.004, 0.073), V(0, hy - 0.034, 0.087), 0.0075, 0.0105),
                     _ell(p, V(0, hy - 0.04, 0.09), V(0.0125, 0.009, 0.011)), 0.01)
        nose = _smin(nose, _ell(p, V(-0.0105, hy - 0.044, 0.082), V(0.0065, 0.006, 0.006)), 0.008)
        nose = _smin(nose, _ell(p, V(0.0105, hy - 0.044, 0.082), V(0.0065, 0.006, 0.006)), 0.008)
        head = _smin(head, nose, 0.012)
        lips = _smin(_ell(p, V(0, hy - 0.063, 0.078), V(0.019, 0.005, 0.008)), _ell(p, V(0, hy - 0.071, 0.077), V(0.017, 0.0065, 0.008)), 0.003)
        head = _smin(head, lips, 0.006)
        for s in (-1, 1):  # eye sockets carve the face so the eyes sit inside it
            head = _smax(head, -_ell(p, V(s * 0.033, hy + 0.012, 0.075), V(0.0145, 0.0105, 0.010)), 0.006)
        P["head"] = head
        P["eyes"] = np.minimum(np.linalg.norm(p - V(-0.033, hy + 0.012, 0.0685), axis=-1) - 0.0115,
                               np.linalg.norm(p - V(0.033, hy + 0.012, 0.0685), axis=-1) - 0.0115)
        # ---- hair
        cap = _ell(p, V(0, hy + 0.012, -0.016), V(0.089, 0.11, 0.102))
        yh = p[:, 1] - hy
        boundary = np.clip(3.0 * (yh - 0.036 + 0.7 * np.abs(p[:, 0])), -0.03, 0.16)
        hair = _smax(cap, p[:, 2] - boundary, 0.01)
        if self.style in ("long", "ponytail", "bun"):
            if self.style == "long":
                back = _ell(p, V(0, hy - 0.14, -0.06), V(0.098, 0.22, 0.052))
                hair = _smin(hair, back, 0.05)
                for s in (-1, 1):
                    hair = _smin(hair, _ell(p, V(s * 0.082, hy - 0.08, -0.012), V(0.022, 0.12, 0.045)), 0.03)
            elif self.style == "ponytail":
                hair = _smin(hair, _cap(p, V(0, hy + 0.0, -0.09), V(0, hy - 0.17, -0.14), 0.03, 0.018), 0.03)
            else:
                hair = _smin(hair, np.linalg.norm(p - V(0, hy + 0.105, -0.05), axis=-1) - 0.042, 0.03)
        if self.style == "bald":
            hair = hair * 0 + 9
        P["hair"] = hair - 0.0 + self.curl * (fbm2(p[:, 0] * 90, p[:, 1] * 90 + p[:, 2] * 40, 2, seed=3) if self.curl else 0)
        # ---- neck + torso
        sy = H * 0.82                                  # shoulder height
        P["neck"] = _cap(p, V(0, hy - 0.095, -0.012), V(0, sy + 0.015, 0.0), 0.036 if f else 0.047, 0.046 if f else 0.058)
        sx = 0.185 if f else 0.215                     # shoulder half-width
        chest = _ell(p, V(0, sy - 0.14, -0.004), V(0.155 if f else 0.185, 0.17, 0.105 if f else 0.115))
        belly = _ell(p, V(0, sy - 0.32, 0.0), V(0.13 if f else 0.16, 0.14, 0.092 if f else 0.105))
        hips = _ell(p, V(0, H * 0.52, -0.005), V(0.165 if f else 0.155, 0.12, 0.105))
        torso = _smin(_smin(chest, belly, 0.09), hips, 0.09)
        torso = _smin(torso, _cap(p, V(-sx + 0.03, sy - 0.005, 0), V(sx - 0.03, sy - 0.005, 0), 0.048), 0.07)  # shoulder line
        if f:
            for s in (-1, 1):
                torso = _smin(torso, _ell(p, V(s * 0.05, sy - 0.15, 0.088), V(0.052, 0.05, 0.04)), 0.05)
        P["torso"] = torso
        # ---- arms (relaxed, slightly away from the body)
        arms = np.full(len(p), 9.0, dtype=np.float32)
        hands = arms.copy()
        for s in (-1, 1):
            sh = V(s * sx, sy - 0.01, -0.004)
            el = V(s * (sx + 0.045), sy - 0.28, -0.02)
            wr = V(s * (sx + 0.075), sy - 0.52, 0.02)
            arms = np.minimum(arms, _smin(_cap(p, sh, el, 0.048 if f else 0.056, 0.038 if f else 0.045),
                                          _cap(p, el, wr, 0.038 if f else 0.045, 0.028 if f else 0.034), 0.03))
            hp = wr + V(s * 0.006, -0.075, 0.012)
            palm = _ell(p, wr + V(s * 0.004, -0.045, 0.008), V(0.034, 0.05, 0.017))
            fing = _ell(p, hp + V(0, -0.025, 0.004), V(0.03, 0.045, 0.014))
            thumb = _cap(p, wr + V(-s * 0.026, -0.02, 0.016), wr + V(-s * 0.03, -0.075, 0.026), 0.0095, 0.0075)
            hands = np.minimum(hands, _smin(_smin(palm, fing, 0.02), thumb, 0.012))
        P["arms"], P["hands"] = arms, hands
        # ---- legs
        legs = np.full(len(p), 9.0, dtype=np.float32)
        feet = legs.copy()
        for s in (-1, 1):
            hp_, kn, an = V(s * 0.088, H * 0.5, 0), V(s * 0.092, H * 0.27, 0.012), V(s * 0.09, H * 0.045, -0.005)
            thigh = _cap(p, hp_, kn, 0.085 if not f else 0.083, 0.056)
            calf = _smin(_cap(p, kn, an, 0.054, 0.034), _ell(p, V(s * 0.092, H * 0.2, -0.022), V(0.045, 0.09, 0.05)), 0.05)
            legs = np.minimum(legs, _smin(thigh, calf, 0.03))
            feet = np.minimum(feet, _smin(_ell(p, V(s * 0.09, 0.035, 0.05), V(0.044, 0.036, 0.12)), _ell(p, V(s * 0.09, 0.07, 0.0), V(0.04, 0.04, 0.045)), 0.03))
        P["legs"], P["feet"] = legs, feet
        if self.dress:
            P["skirt"] = _smax(_cap(p, V(0, H * 0.56, 0), V(0, H * 0.36, 0), 0.135, 0.2), H * 0.34 - p[:, 1], 0.01)
        if self.view == "close":   # off-screen parts are not evaluated
            for k in ("legs", "feet", "skirt", "hands"):
                P.pop(k, None)
        return P

    def sdf(self, p):
        D = self.parts(p)
        d = None
        for k, v in D.items():
            d = v if d is None else _smin(d, v, 0.012 if k not in ("eyes",) else 0.0)
        return d

    # --------------------------------------------------------------- materials
    def material(self, p):
        D = self.parts(p)
        names = list(D)
        idx = np.stack([D[k] for k in names], 0).argmin(0)
        n = len(p)
        alb = np.tile(self.skin, (n, 1)).astype(np.float32)
        skin = np.zeros(n, dtype=bool)
        hair = np.zeros(n, dtype=bool)
        cloth = np.zeros(n, dtype=bool)
        eyem = np.zeros(n, dtype=bool)
        sy = self.H * 0.82
        for i, k in enumerate(names):
            m = idx == i
            if k in ("head", "neck", "hands"):
                skin |= m
            elif k == "hair":
                yh_ = p[:, 1] - self.hy
                edge = np.clip((np.clip(3.0 * (yh_ - 0.036 + 0.7 * np.abs(p[:, 0])), -0.03, 0.16) - p[:, 2]) / 0.02, 0, 1)
                hl = np.where((self.style != "bald") & (p[:, 2] > 0.0), edge, 1.0)[:, None]
                alb[m] = (self.skin * 0.78 * (1 - hl) + self.hair * hl)[m]
                hair[m] = True
            elif k == "eyes":
                eyem |= m
            elif k == "torso":
                lower = p[:, 1] < self.H * 0.555
                alb[m] = np.where(lower[m][:, None], self.bottom if not self.dress else self.top, self.top)
                cloth |= m
                # exposed neckline / chest skin
                nk = m & (p[:, 1] > sy - 0.12) & (p[:, 2] > 0.02) & (np.abs(p[:, 0]) < 0.055) & (p[:, 1] > sy - 0.04 - 0.8 * np.abs(p[:, 0])) & (not self.armor)
                if self.f:
                    alb[nk], cloth[nk], skin[nk] = self.skin, False, True
            elif k == "arms":
                sleeve = p[:, 1] > (sy - 0.23 if not self.armor else sy - 0.5)
                a_cloth = m & sleeve
                alb[a_cloth], cloth[a_cloth] = self.top, True
                skin |= m & ~sleeve
            elif k == "legs":
                if self.dress:
                    skin |= m & (p[:, 1] < self.H * 0.33)
                    sk = m & (p[:, 1] >= self.H * 0.33)
                    alb[sk], cloth[sk] = self.top, True
                else:
                    alb[m], cloth[m] = self.bottom, True
            elif k == "skirt":
                alb[m], cloth[m] = self.top, True
            elif k == "feet":
                alb[m] = (0.06, 0.05, 0.05)
                cloth |= m
        hy = self.hy
        face = (p[:, 2] > 0.045) & (np.abs(p[:, 1] - hy) < 0.12) & skin
        for s in (-1, 1):
            # brows
            bx = p[:, 0] - s * 0.036
            brow = (np.abs(bx) < 0.03) & (np.abs(p[:, 1] - (hy + 0.03 + 0.012 * (bx * s) / 0.03 * 0.6)) < (0.0028 if self.f else 0.0045)) & face
            alb[brow] = self.hair * 0.55 + 0.02
            # eyelash / lid shadow ring
            r = np.hypot(p[:, 0] - s * 0.034, (p[:, 1] - (hy + 0.012)) * 1.25)
            ring = face & (r < 0.0175) & (r > 0.0105)
            alb[ring] *= 0.8
            # cheek blush
            bl = np.exp(-(((p[:, 0] - s * 0.05) / 0.028) ** 2 + ((p[:, 1] - (hy - 0.036)) / 0.02) ** 2))
            alb[face] = alb[face] * (1 - 0.18 * bl[face, None]) + np.array([0.75, 0.25, 0.22]) * 0.18 * bl[face, None]
        lw = np.exp(-(((p[:, 0]) / 0.02) ** 4 + ((p[:, 1] - (hy - 0.067)) / 0.0085) ** 2))
        lipc = np.array([0.66, 0.26, 0.28]) if self.f else np.array([0.58, 0.33, 0.3])
        alb = np.where(face[:, None], alb * (1 - lw[:, None]) + lipc * lw[:, None], alb)
        return alb, skin, hair, cloth, eyem, idx


def _camera(fig, W, H, view, yaw):
    aspect = W / H
    hy = fig.hy
    if view == "close":
        target = V(0, hy - 0.035, 0)
        dist, fov = 0.98, 27
    elif view == "bust":
        target = V(0, fig.H * 0.78, 0)
        dist, fov = 1.35, 30
    else:
        target = V(0, fig.H * 0.52, 0)
        dist, fov = 4.0, 28
    cam = target + V(np.sin(yaw) * dist, 0.03 * dist, np.cos(yaw) * dist)
    fwd = (target - cam); fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return cam.astype(np.float32), fwd, right, up, np.tan(np.radians(fov) / 2), dist


def render_buffers(look: Look, seed: int, size, quality="standard"):
    """Return dict(img, albedo, normal, depth, mask, skin, hair) at (H, W)."""
    W, H = size
    words = look.extras.get("words", [])
    view = look.extras.get("view", "full")
    fig = Figure(bool(look.extras.get("female", False)), seed, words, view)
    rng = np.random.default_rng(seed)
    yaw = rng.uniform(-0.38, 0.38)
    cam, fwd, right, up, fov, dist = _camera(fig, W, H, view, yaw)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = (fwd + (((xx + .5) / W * 2 - 1) * (W / H) * fov)[..., None] * right + ((1 - (yy + .5) / H * 2) * fov)[..., None] * up).reshape(-1, 3)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    n = d.shape[0]
    hue = look.hue if look.hue else (seed % 100) / 100
    bg_c = np.array(colorsys.hsv_to_rgb(hue, 0.28, 0.5), dtype=np.float32)
    rr = np.hypot((xx / W - .5) * 1.1 * (W / H) * 0.9, yy / H - 0.5).ravel()
    img = (bg_c[None, :] * (0.4 + 1.2 * np.clip(1 - rr * 1.3, 0, 1) ** 1.4)[:, None] * 1.6).astype(np.float32)
    L = (-0.62 * right + 0.62 * up - 0.48 * fwd).astype(np.float32); L /= np.linalg.norm(L)
    ro = np.broadcast_to(cam, d.shape)
    # bounding cylinder to start rays near the body
    rad = 0.62 if view != "close" else 0.3
    ctr = V(0, 0, 0)
    ro2, d2 = ro[:, [0, 2]], d[:, [0, 2]]
    a = np.einsum("ij,ij->i", d2, d2)
    b = np.einsum("ij,ij->i", ro2, d2)
    c = np.einsum("ij,ij->i", ro2, ro2) - rad ** 2
    disc = b * b - a * c
    cand = np.nonzero(disc > 0)[0]
    t = np.zeros(n, dtype=np.float32)
    t[cand] = np.maximum((-b[cand] - np.sqrt(disc[cand])) / a[cand], 0)
    hit = np.zeros(n, dtype=bool)
    act = cand
    steps = {"draft": 60, "standard": 90, "high": 120}.get(quality, 90)
    for _ in range(steps):
        if act.size == 0:
            break
        p = ro[act] + d[act] * t[act][:, None]
        dd = fig.sdf(p)
        ok = dd < 0.0006
        hit[act[ok]] = True
        t[act] += dd * 0.85
        act = act[(~ok) & (t[act] < dist + 1.0)]
    nrm_b = np.zeros((n, 3), dtype=np.float32)
    alb_b = np.zeros((n, 3), dtype=np.float32)
    skin_b = np.zeros(n, dtype=bool)
    eye_b = np.zeros(n, dtype=bool)
    hair_b = np.zeros(n, dtype=bool)
    depth_b = np.full(n, 1e3, dtype=np.float32)
    # floor (only for full-body views)
    if view == "full":
        tf = -cam[1] / np.where(np.abs(d[:, 1]) < 1e-5, -1e-5, d[:, 1])
        fi = np.nonzero((tf > 0) & ~hit & (tf < 60))[0]
        if fi.size:
            pf = ro[fi] + d[fi] * tf[fi][:, None]
            sh = np.ones(fi.size, dtype=np.float32)
            tt = np.full(fi.size, 0.05, dtype=np.float32)
            for _ in range(22):
                dd = fig.sdf(pf + L * tt[:, None])
                sh = np.minimum(sh, np.clip(8 * dd / tt, 0, 1))
                tt += np.clip(dd, 0.03, 0.5)
            rf = np.hypot(pf[:, 0], pf[:, 2])
            fall = np.exp(-rf / 2.2)[:, None]
            img[fi] = img[fi] * (1 - fall) + (bg_c * 1.1)[None, :] * (0.4 + 0.6 * sh)[:, None] * fall * 1.3
    hi = np.nonzero(hit)[0]
    if hi.size:
        for s0 in range(0, hi.size, 250000):
            sl = hi[s0:s0 + 250000]
            p = ro[sl] + d[sl] * t[sl][:, None]
            e = 0.0012
            g = np.stack([fig.sdf(p + V(e, 0, 0)) - fig.sdf(p - V(e, 0, 0)), fig.sdf(p + V(0, e, 0)) - fig.sdf(p - V(0, e, 0)),
                          fig.sdf(p + V(0, 0, e)) - fig.sdf(p - V(0, 0, e))], -1)
            nrm = g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-9)
            alb, skin, hair, cloth, eyem, idx = fig.material(p)
            m = len(sl)
            # ---- micro detail (pores / weave / hair strands)
            if skin.any():
                pore = np.stack([perlin2(p[:, 0] * 420, p[:, 1] * 420, 5), perlin2(p[:, 2] * 420, p[:, 1] * 420, 6), perlin2(p[:, 0] * 420, p[:, 2] * 420, 7)], -1)
                nrm = np.where(skin[:, None], nrm + pore * 0.045, nrm)
                alb = np.where(skin[:, None], alb * (0.96 + 0.07 * fbm2(p[:, 0] * 60, p[:, 1] * 60 + p[:, 2] * 50, 3, seed=seed))[:, None], alb)
            if cloth.any():
                weave = (0.5 + 0.5 * np.sin(p[:, 0] * 900) * np.sin(p[:, 1] * 900)) * 0.06
                folds = fbm2(p[:, 0] * 9 + p[:, 1] * 3, p[:, 1] * 11 + p[:, 2] * 5, 4, seed=seed + 4)
                nrm = np.where(cloth[:, None], nrm + np.stack([folds * 0.18, perlin2(p[:, 1] * 12, p[:, 0] * 8, 3) * 0.12, folds * 0.1], -1), nrm)
                alb = np.where(cloth[:, None], alb * (0.9 + weave + 0.12 * folds)[:, None], alb)
            streak = 0.5 + 0.5 * perlin2(p[:, 0] * 520 + p[:, 2] * 200, p[:, 1] * 22, 9)
            alb = np.where(hair[:, None], alb * (0.55 + 0.9 * streak)[:, None] + 0.0, alb)
            nrm = nrm / (np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-9)
            # ---- lighting
            ndl = np.clip(nrm @ L, 0, 1)
            sh = np.ones(m, dtype=np.float32)
            tt = np.full(m, 0.015, dtype=np.float32)
            for _ in range(20):
                dd = fig.sdf(p + nrm * 0.006 + L * tt[:, None])
                sh = np.minimum(sh, np.clip(9 * dd / tt, 0, 1))
                tt += np.clip(dd, 0.012, 0.25)
            ao = np.ones(m, dtype=np.float32)
            for k in range(1, 5):
                h = 0.02 * k
                ao -= np.clip(h - fig.sdf(p + nrm * h), 0, None) * (0.55 ** k) * 5.0
            ao = np.clip(ao, 0.2, 1)
            v = -d[sl]
            fres = (1 - np.clip((nrm * v).sum(-1), 0, 1)) ** 3
            wrap = np.clip((nrm @ L + 0.45) / 1.45, 0, 1)
            diff = np.where(skin, wrap, ndl) * (0.3 + 0.7 * sh)
            key = np.array([1.0, 0.93, 0.84], dtype=np.float32) * 1.7
            fill = (np.clip(nrm @ (0.7 * right + 0.1 * up - 0.2 * fwd).astype(np.float32), 0, 1) * 0.35 + 0.18)
            amb = (bg_c * 1.2 + 0.25)
            col = alb * (diff[:, None] * key + (fill * ao)[:, None] * amb) * ao[:, None] ** 0.5
            # subsurface: light bleeding red where the surface turns from the light
            sss = np.clip(0.55 - ndl, 0, 1) * np.clip(1 - sh * 0.5, 0, 1) * 0.5 + np.clip(wrap - ndl, 0, 1)
            col += skin[:, None] * sss[:, None] * np.array([0.55, 0.13, 0.07]) * alb * 1.3 * ao[:, None]
            # specular: broad + sharp lobe (oily T-zone gets more)
            hv = L + v; hv /= np.linalg.norm(hv, axis=-1, keepdims=True)
            nh = np.clip((nrm * hv).sum(-1), 0, 1)
            oil = 0.6 + 0.5 * smoothstep(-0.03, 0.04, p[:, 1] - (fig.hy - 0.04)) * (np.abs(p[:, 0]) < 0.03)
            spec = (0.10 * nh ** 14 + 0.16 * nh ** 70) * oil * sh
            col += (skin * 1.0)[:, None] * spec[:, None] * key * 0.9
            col += (cloth * (0.05 * nh ** 8 + fres * 0.08))[:, None] * key * sh[:, None]
            # hair: anisotropic Kajiya-Kay highlight along strand direction
            tdir = np.tile(V(0, -1, 0), (m, 1))
            tdir = tdir - nrm * (tdir * nrm).sum(-1, keepdims=True)
            tdir /= np.linalg.norm(tdir, axis=-1, keepdims=True) + 1e-9
            th = (tdir * hv).sum(-1)
            kk = np.sqrt(np.clip(1 - th * th, 0, 1))
            hs = (0.32 * kk ** 60 + 0.1 * kk ** 14) * sh * np.clip(ndl * 2, 0, 1)
            col += hair[:, None] * hs[:, None] * key * (0.5 + 0.5 * self_hair_lum(fig.hair))
            # eyes: sclera, iris with radial fibres, pupil, cornea glint
            if eyem.any():
                sgn = np.where(p[:, 0] > 0, 1, -1)
                lc = p - np.stack([sgn * 0.033, np.full(m, fig.hy + 0.012), np.full(m, 0.0685)], -1)
                rho = np.hypot(lc[:, 0], lc[:, 1])
                ang = np.arctan2(lc[:, 1], lc[:, 0])
                front = lc[:, 2] > 0.004
                iris = front & (rho < 0.0072)
                fibre = 0.65 + 0.5 * perlin2(ang * 7, rho * 700, 11) + 0.25 * np.sin(ang * 23)
                iris_c = fig.eye[None, :] * fibre[:, None] * (0.7 + 0.5 * smoothstep(0.0055, 0.0025, rho))[:, None]
                iris_c = np.where((rho > 0.0062)[:, None], iris_c * 0.45, iris_c)
                pupil = front & (rho < 0.003)
                sclera = np.array([0.9, 0.88, 0.86]) * (0.82 + 0.18 * np.clip(lc[:, 2] * 30, 0, 1))[:, None]
                ec = np.where(iris[:, None], iris_c, sclera)
                ec = np.where(pupil[:, None], 0.01, ec)
                lid = (lc[:, 1] > 0.0062 - 0.002 * np.abs(lc[:, 0]) / 0.01) | (lc[:, 1] < -0.0088)
                lid_c = fig.skin[None, :] * (0.78 + 0.1 * (lc[:, 1] > 0)[:, None])
                ec = np.where(lid[:, None], lid_c, ec)
                ec = ec * (0.75 + 0.25 * sh[:, None]) * ao[:, None] ** 0.8
                glint = np.clip((nrm * hv).sum(-1), 0, 1) ** 220 * 6.0 * front
                eye_col = ec * (diff[:, None] * 0.5 + 0.55) + glint[:, None]
                col = np.where(eyem[:, None], eye_col, col)
            # rim light
            col += (fres * (0.25 + 0.55 * np.clip(nrm @ (-0.7 * right + 0.2 * up - 0.7 * fwd).astype(np.float32), 0, 1)))[:, None] * bg_c * 3.0 * ao[:, None]
            img[sl] = col
            nrm_b[sl], alb_b[sl], skin_b[sl], hair_b[sl], depth_b[sl], eye_b[sl] = nrm, alb, skin, hair, t[sl], eyem
    out = img.reshape(H, W, 3)
    return dict(img=out.astype(np.float32), albedo=alb_b.reshape(H, W, 3), normal=nrm_b.reshape(H, W, 3), depth=depth_b.reshape(H, W),
                mask=hit.reshape(H, W), skin=skin_b.reshape(H, W), hair=hair_b.reshape(H, W), eyes=eye_b.reshape(H, W), bg=bg_c, light=L, camdir=(fwd, right, up))


def self_hair_lum(c):
    return float(np.dot(c, [0.3, 0.59, 0.11]))


def render_character(look: Look, seed: int, size, quality="standard"):
    B = render_buffers(look, seed, size, quality)
    if look.extras.get("style2d"):
        from .illustrate import illustrate
        return illustrate(B, look, seed)
    return B["img"]
