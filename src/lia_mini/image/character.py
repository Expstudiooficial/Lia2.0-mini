"""Stylised human figures (male / female) by sphere-tracing a signed-distance body.

Honest scope: smooth mannequin-style characters with hair, simple face, clothes,
studio lighting, soft shadows and AO. Not photoreal people.
"""
import numpy as np

from .look import Look
from .noise import fbm2, mix, smoothstep

SKIN = [(0.93, 0.76, 0.64), (0.84, 0.62, 0.47), (0.64, 0.44, 0.31), (0.45, 0.30, 0.21), (0.97, 0.82, 0.72)]
HAIR = {"blonde": (0.85, 0.68, 0.35), "brown": (0.25, 0.14, 0.08), "black": (0.04, 0.035, 0.04), "red": (0.55, 0.15, 0.06),
        "white": (0.88, 0.88, 0.9), "gray": (0.5, 0.5, 0.52), "pink": (0.9, 0.4, 0.6), "blue": (0.15, 0.3, 0.8)}
CLOTH = {"red": (0.6, 0.07, 0.07), "blue": (0.1, 0.2, 0.6), "green": (0.1, 0.4, 0.18), "black": (0.04, 0.04, 0.05), "white": (0.85, 0.85, 0.85),
         "yellow": (0.8, 0.65, 0.1), "purple": (0.35, 0.12, 0.5), "pink": (0.85, 0.35, 0.55), "orange": (0.85, 0.4, 0.08), "gold": (0.75, 0.55, 0.15), "silver": (0.6, 0.62, 0.66)}


def _smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def _ell(p, c, r):
    q = (p - np.array(c)) / np.array(r)
    return (np.linalg.norm(q, axis=-1) - 1) * min(r)


def _cap(p, a, b, r):
    a, b = np.array(a, dtype=np.float32), np.array(b, dtype=np.float32)
    pa, ba = p - a, b - a
    h = np.clip((pa @ ba) / (ba @ ba), 0, 1)
    return np.linalg.norm(pa - h[:, None] * ba, axis=-1) - r


class Figure:
    def __init__(self, female, seed, words):
        rng = np.random.default_rng(seed)
        self.f = female
        self.skin = np.array(SKIN[rng.integers(len(SKIN))], dtype=np.float32)
        seq = list(words) if isinstance(words, (list, tuple)) else sorted(words)
        hk = []
        for i, w in enumerate(seq):
            if w in HAIR and (w == "blonde" or (i + 1 < len(seq) and seq[i + 1].startswith("hair")) or (i > 0 and seq[i - 1].startswith("hair"))):
                hk.append(w)
        self.hair = np.array(HAIR[hk[0]] if hk else list(HAIR.values())[rng.integers(0, 4)], dtype=np.float32)
        ck = [w for w in seq if w in CLOTH and w not in hk]
        palette = list(CLOTH.values())
        self.top = np.array(CLOTH[ck[0]] if ck else palette[rng.integers(len(palette))], dtype=np.float32)
        self.bottom = np.array((0.08, 0.1, 0.2) if not ck else tuple(np.array(CLOTH[ck[0]]) * 0.55), dtype=np.float32)
        self.armor = "warrior" in words or "knight" in words
        self.pose = rng.uniform(-0.05, 0.05)

    def parts(self, p):
        f = self.f
        sx = 0.17 if f else 0.205
        D = {}
        D["head"] = _ell(p, (0, 1.64, 0.0), (0.092, 0.113, 0.1))
        D["neck"] = _cap(p, (0, 1.50, 0), (0, 1.58, 0), 0.042)
        chest = _ell(p, (0, 1.34, 0), (0.15 if f else 0.18, 0.17, 0.095))
        hips = _ell(p, (0, 1.02, 0), (0.165 if f else 0.15, 0.14, 0.095))
        waist = _cap(p, (0, 1.2, 0), (0, 1.05, 0), 0.11 if f else 0.135)
        D["torso"] = _smin(_smin(chest, hips, 0.12), waist, 0.1)
        arms = np.full(len(p), 9.0, dtype=np.float32)
        hands = arms.copy()
        for s in (-1, 1):
            sh = (s * sx, 1.43, 0)
            el = (s * (sx + 0.075), 1.16, 0.01)
            wr = (s * (sx + 0.1), 0.92, 0.05)
            arms = np.minimum(arms, np.minimum(_cap(p, sh, el, 0.042 if f else 0.05), _cap(p, el, wr, 0.036 if f else 0.043)))
            hands = np.minimum(hands, _ell(p, (wr[0], 0.86, wr[2]), (0.032, 0.055, 0.03)))
        D["arms"], D["hands"] = arms, hands
        legs = np.full(len(p), 9.0, dtype=np.float32)
        feet = legs.copy()
        for s in (-1, 1):
            hp = (s * 0.085, 0.95, 0)
            kn = (s * 0.09, 0.52, 0.015)
            an = (s * 0.09, 0.09, 0)
            legs = np.minimum(legs, np.minimum(_cap(p, hp, kn, 0.07 if not f else 0.064), _cap(p, kn, an, 0.05 if not f else 0.045)))
            feet = np.minimum(feet, _ell(p, (s * 0.09, 0.04, 0.05), (0.045, 0.04, 0.1)))
        D["legs"], D["feet"] = legs, feet
        hair = _ell(p, (0, 1.665, -0.018), (0.1, 0.122, 0.108))
        if f:
            hair = _smin(hair, _ell(p, (0, 1.46, -0.075), (0.105, 0.24, 0.06)), 0.06)
        else:
            hair = np.maximum(hair, -(p[:, 2] - 0.045 + (p[:, 1] - 1.6) * 0.5))  # cut the face area
        D["hair"] = hair
        if f:
            D["dress"] = _smin(_ell(p, (0, 0.76, 0), (0.24, 0.36, 0.17)), _ell(p, (0, 1.1, 0), (0.17, 0.18, 0.11)), 0.1)
        return D

    def sdf(self, p):
        D = self.parts(p)
        d = D["head"]
        for k, v in D.items():
            d = v if k == "head" else _smin(d, v, 0.02)
        return d

    def material(self, p):
        D = self.parts(p)
        names = list(D)
        stack = np.stack([D[k] for k in names], 0)
        idx = stack.argmin(0)
        n = len(p)
        alb = np.tile(self.skin, (n, 1))
        skin_mask = np.zeros(n, dtype=bool)
        for i, k in enumerate(names):
            m = idx == i
            if k == "hair":
                alb[m] = self.hair
            elif k == "torso":
                alb[m] = np.where((p[m, 1] < 1.06)[:, None], self.bottom, self.top)
            elif k == "dress":
                alb[m] = self.top
            elif k == "legs":
                alb[m] = self.bottom if not self.f else self.skin
            elif k == "feet":
                alb[m] = (0.07, 0.06, 0.06)
            elif k == "arms":
                alb[m] = self.skin if (self.f or not self.armor) else self.top
                if not self.f:
                    alb[m] = np.where((p[m, 1] > 1.12)[:, None], self.top, self.skin)
        for i, k in enumerate(names):
            if k in ("head", "neck", "hands") or (k == "arms" and (self.f or not self.armor)) or (k == "legs" and self.f):
                skin_mask |= idx == i
        skin_mask &= True
        # face: eyes, brows, mouth
        face = (p[:, 2] > 0.06) & (p[:, 1] > 1.55) & (p[:, 1] < 1.74)
        for s in (-1, 1):
            e = np.hypot(p[:, 0] - s * 0.037, p[:, 1] - 1.655)
            alb[face & (e < 0.016)] = (0.96, 0.96, 0.97)
            alb[face & (e < 0.0085)] = (0.1, 0.06, 0.04)
            br = (np.abs(p[:, 0] - s * 0.04) < 0.026) & (np.abs(p[:, 1] - 1.69 - 0.004 * s * (p[:, 0] - s * 0.04) * 20) < 0.004)
            alb[face & br] = self.hair * 0.6
        mouth = (np.abs(p[:, 0]) < 0.026) & (np.abs(p[:, 1] - (1.595 + 0.12 * p[:, 0] ** 2 * 6)) < 0.0035)
        alb[face & mouth] = (0.55, 0.18, 0.2)
        return alb, skin_mask


def render_character(look: Look, seed: int, size, quality="standard"):
    W, H = size
    words = look.extras.get("words", [])
    fig = Figure(bool(look.extras.get("female", False)), seed, words)
    portrait = look.extras.get("closeup", False)
    aspect = W / H
    target = np.array([0, 1.52 if portrait else 0.93, 0], dtype=np.float32)
    dist = 1.15 if portrait else 3.3
    cam = np.array([0.0, target[1] + (0.05 if portrait else 0.25), dist], dtype=np.float32)
    fwd = (target - cam) / np.linalg.norm(target - cam)
    right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    fov = np.tan(np.radians(30) / 2) if not portrait else np.tan(np.radians(34) / 2)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = ((xx + .5) / W * 2 - 1) * aspect * fov
    ny = (1 - (yy + .5) / H * 2) * fov
    d = (fwd[None, None] + nx[..., None] * right + ny[..., None] * up).reshape(-1, 3)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    n = d.shape[0]
    hue = look.hue if look.hue else (seed % 100) / 100
    import colorsys
    bg_c = np.array(colorsys.hsv_to_rgb(hue, 0.35, 0.55), dtype=np.float32)
    # background gradient + soft floor
    v = (1 - (yy + .5) / H).ravel()
    bg = (bg_c[None, :] * (0.55 + 0.9 * (1 - np.hypot((xx / W - .5) * 1.1, yy / H - 0.45).ravel()))[:, None]).astype(np.float32) * 1.4
    img = bg.copy()
    L = np.array([-0.55, 0.65, 0.55], dtype=np.float32); L /= np.linalg.norm(L)
    # floor plane y=0
    tf = -cam[1] / np.where(np.abs(d[:, 1]) < 1e-5, -1e-5, d[:, 1])
    floor = tf > 0
    # sphere trace the figure (bounding cylinder keeps work small)
    t = np.zeros(n, dtype=np.float32)
    ro = np.broadcast_to(cam, d.shape)
    b = np.einsum("ij,ij->i", ro[:, [0, 2]], d[:, [0, 2]])
    c = np.einsum("ij,ij->i", ro[:, [0, 2]], ro[:, [0, 2]]) - 0.55 ** 2
    a = np.einsum("ij,ij->i", d[:, [0, 2]], d[:, [0, 2]])
    disc = b * b - a * c
    cand = np.nonzero(disc > 0)[0]
    t[cand] = np.maximum((-b[cand] - np.sqrt(disc[cand])) / a[cand], 0)
    hit = np.zeros(n, dtype=bool)
    act = cand
    for _ in range(110):
        if act.size == 0:
            break
        p = ro[act] + d[act] * t[act][:, None]
        dist_ = fig.sdf(p)
        ok = dist_ < 0.0008
        hit[act[ok]] = True
        t[act] += dist_ * 0.9
        keep = (~ok) & (t[act] < dist + 1.2)
        act = act[keep]
    # floor shading with figure shadow + contact AO
    fi = np.nonzero(floor & ~hit & (tf < 40))[0]
    if fi.size:
        pf = ro[fi] + d[fi] * tf[fi][:, None]
        r = np.hypot(pf[:, 0], pf[:, 2])
        sh = np.ones(fi.size, dtype=np.float32)
        tt = np.full(fi.size, 0.05, dtype=np.float32)
        for _ in range(26):
            q = pf + L * tt[:, None]
            dd = fig.sdf(q)
            sh = np.minimum(sh, np.clip(9 * dd / tt, 0, 1))
            tt += np.clip(dd, 0.02, 0.4)
        fl = bg_c * 0.9 * (0.55 + 0.45 * sh)[:, None] * np.exp(-r / 5)[:, None] + bg[fi] * (1 - np.exp(-r / 5))[:, None] * 0.9
        img[fi] = fl * (0.8 + 0.4 * (1 - np.clip(r / 3, 0, 1)))[:, None]
    hi = np.nonzero(hit)[0]
    if hi.size:
        p = ro[hi] + d[hi] * t[hi][:, None]
        e = 0.002
        nrm = np.stack([fig.sdf(p + [e, 0, 0]) - fig.sdf(p - [e, 0, 0]), fig.sdf(p + [0, e, 0]) - fig.sdf(p - [0, e, 0]),
                        fig.sdf(p + [0, 0, e]) - fig.sdf(p - [0, 0, e])], -1)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-9
        alb, skin_m = fig.material(p)
        # cloth weave / skin pore variation
        alb = alb * (0.96 + 0.08 * fbm2(p[:, 0] * 30 + p[:, 2] * 7, p[:, 1] * 30, 2, seed=seed))[:, None]
        key = np.clip(nrm @ L, 0, 1)
        sh = np.ones(hi.size, dtype=np.float32)
        tt = np.full(hi.size, 0.02, dtype=np.float32)
        for _ in range(24):
            dd = fig.sdf(p + nrm * 0.01 + L * tt[:, None])
            sh = np.minimum(sh, np.clip(8 * dd / tt, 0, 1))
            tt += np.clip(dd, 0.015, 0.3)
        ao = np.ones(hi.size, dtype=np.float32)
        for k in range(1, 5):
            h = 0.03 * k
            ao -= (h - fig.sdf(p + nrm * h)).clip(0, None) * (0.5 ** k) * 3.2
        ao = np.clip(ao, 0.25, 1)
        fill = np.clip(nrm @ np.array([0.7, 0.2, 0.6], dtype=np.float32), 0, 1) * 0.25
        rim = (1 - np.clip(-(nrm * d[hi]).sum(-1), 0, 1)) ** 3 * 0.45
        # soft skin: wrap lighting + warm subsurface bleed
        wrap = np.clip((nrm @ L + 0.35) / 1.35, 0, 1)
        skin = skin_m[:, None]
        skin_m_face = skin_m
        diffuse = np.where(skin[:, 0], wrap, key) * (0.35 + 0.65 * sh)
        col = alb * (diffuse[:, None] * 1.25 * np.array([1.0, 0.95, 0.88]) + (fill + 0.22)[:, None] * ao[:, None] * bg_c * 1.4) * ao[:, None]
        col += skin * (np.clip(0.4 - diffuse, 0, 1)[:, None] * np.array([0.5, 0.12, 0.06]) * 0.5)
        hv = L - d[hi]; hv /= np.linalg.norm(hv, axis=-1, keepdims=True)
        col += (np.clip((nrm * hv).sum(-1), 0, 1) ** 40 * 0.25 * sh)[:, None]
        col += rim[:, None] * bg_c * 2.5
        img[hi] = col
    return img.reshape(H, W, 3).astype(np.float32)
