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
HAIR = {"blonde": (0.80, 0.62, 0.32), "brown": (0.15, 0.08, 0.045), "black": (0.03, 0.028, 0.032), "red": (0.50, 0.14, 0.05),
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
        self.part = rng.choice([-1, 1])
        self.anime = bool({"anime", "manga", "cartoon", "chibi"} & s)
        self.beard = (not female) and bool({"beard", "bearded"} & s)
        self.es = 1.38 if self.anime else 1.0                 # eye scale
        self.age = 1.0 if ({"old", "elderly", "grandma", "grandpa", "grandmother", "grandfather", "aged", "senior"} & s) else \
            (0.35 if ({"middle-aged", "mature"} & s) else 0.0)
        self.curl = 0.02 if ({"curly", "afro"} & s) else 0.0
        g = 0.94 if female else 1.0
        # individual identity: every seed gets its own face proportions
        u = lambda a=0.08: float(1 + rng.uniform(-a, a))
        self.k = dict(face=u(0.04), jaw=u(0.08), nose_w=u(0.14), nose_l=u(0.1), nose_p=u(0.12),
                      lip_w=u(0.1), lip_f=u(0.18), eye_sp=u(0.04), chin=u(0.15), cheek=u(0.25),
                      brow=u(0.15), lid=u(0.25))
        if {"anime", "manga", "cartoon", "chibi"} & set(seq):
            self.k.update(nose_w=0.72, nose_p=0.45, nose_l=0.85, lip_w=0.78, lip_f=0.55, jaw=0.9 * self.k["jaw"], chin=0.8)
        es = 1.38 if {"anime", "manga", "cartoon", "chibi"} & set(seq) else 1.0
        self.ex, self.ey, self.ez = 0.031 * g * self.k["eye_sp"] * (1 + 0.12 * (es - 1)), self.hy + 0.012 - 0.004 * (es - 1), 0.0655 - 0.006 * (es - 1)

    def hairline(self, p):
        """Signed distance-like value: > 0 where the scalp is covered by hair."""
        q = p - V(0, self.hy + 0.01, -0.01)
        az = np.arctan2(q[:, 0], q[:, 2])                    # 0 = front
        el = np.arctan2(q[:, 1], np.hypot(q[:, 0], q[:, 2]))
        a = np.abs(az)
        # front hairline high and rounded, slightly higher at the temples,
        # comes down in front of the ears, low at the nape
        e0 = np.interp(a, [0, 0.3, 0.6, 0.95, 1.3, 1.75, 3.2],
                       [0.74, 0.72, 0.66, 0.42, -0.02, -0.55, -0.75])
        if not self.f:
            e0 = e0 + 0.03 * smoothstep(0.2, 0.6, a) * smoothstep(1.1, 0.7, a)   # gentle temple recession
        return el - e0

    def lips(self, p, parts=False):
        f, hy = self.f, self.hy
        ux = p[:, 0] / 0.021
        bow = 0.0011 * np.exp(-(ux * 4) ** 2)                 # cupid's-bow dip
        K = self.k
        upper = _ell(p, V(0, hy - 0.0553, 0.0778), V((0.02 if f else 0.021) * K["lip_w"], (0.0045 if f else 0.0036) * K["lip_f"], 0.0075)) + bow
        lower = _ell(p, V(0, hy - 0.0628, 0.0758), V((0.017 if f else 0.018) * K["lip_w"], (0.0058 if f else 0.0048) * K["lip_f"], 0.0082))
        if parts:
            return upper, lower
        return _smin(upper, lower, 0.002)

    def head_parts(self, p):
        f, hy = self.f, self.hy
        P = {}
        g = (0.94 if f else 1.0) * self.k["face"]          # overall facial scale
        K = self.k
        cr = _ell(p, V(0, hy + 0.02, -0.014), V(0.079 * g, 0.106, 0.095))
        # jaw: a tapered block rounded into the skull
        jw = (0.058 if f else 0.065) * K["jaw"]
        jaw = _ell(p, V(0, hy - 0.045, 0.008), V(jw, 0.062, 0.07))
        jaw = _smax(jaw, (p[:, 1] - (hy - 0.112)) * -1, 0.02)
        chin = _ell(p, V(0, hy - 0.088, 0.04), V((0.02 if f else 0.026) * K["chin"], 0.018, 0.022))
        head = _smin(_smin(cr, jaw, 0.05), chin, 0.03)
        # flatten the face plane a little so it is not a balloon
        head = _smax(head, p[:, 2] - (0.083 + 0.0 * p[:, 1]) - 0.9 * (p[:, 0] ** 2) * 0, 0.03)
        for s in (-1, 1):
            # cheekbones (zygomatic) high and lateral
            head = _smin(head, _ell(p, V(s * 0.047 * g, hy - 0.006, 0.052), V(0.018, 0.012, 0.018 * K["cheek"])), 0.02)
            # ears
            head = _smin(head, _ell(p, V(s * 0.078 * g, hy - 0.008, -0.008), V(0.01, 0.03, 0.018)), 0.01)
        # brow ridge (stronger on men)
        head = _smin(head, _ell(p, V(0, hy + 0.027, 0.071), V(0.052, 0.008, 0.014 if f else 0.017)), 0.022)
        # nose: bridge, tip, alae (nostril wings)
        tipz = 0.079 + (0.017 if f else 0.021) * K["nose_p"]
        nl = K["nose_l"]; nw = K["nose_w"]
        bridge = _cap(p, V(0, hy + 0.012, 0.079), V(0, hy - 0.024 * nl, tipz - 0.006), 0.0058, 0.008 * nw)
        tip = _ell(p, V(0, hy - 0.029 * nl, tipz - 0.006), V(0.0098 * nw, 0.009, 0.009))
        nose = _smin(bridge, tip, 0.008)
        for s in (-1, 1):
            nose = _smin(nose, _ell(p, V(s * 0.0118 * nw, hy - 0.033 * nl, 0.085), V(0.0064 * nw, 0.0062, 0.0072)), 0.006)
        # nostril holes
        for s in (-1, 1):
            nose = _smax(nose, -_ell(p, V(s * 0.0064 * nw, hy - 0.0335 * nl - 0.006, 0.089), V(0.004 * nw, 0.0021, 0.004)), 0.002)
        head = _smin(head, nose, 0.009)
        # philtrum groove and lips with a cupid's bow
        head = _smax(head, -_ell(p, V(0, hy - 0.047, 0.088), V(0.0035, 0.0055, 0.004)), 0.004)
        head = _smin(head, self.lips(p), 0.011)
        # mouth line: a thin carve between the lips
        head = _smax(head, -_ell(p, V(0, hy - 0.0593, 0.09), V(0.02, 0.0009, 0.008)), 0.0015)
        # eye sockets and eyes, with real eyelids
        ex, ey, ez = self.ex, self.ey, self.ez
        for s in (-1, 1):
            head = _smax(head, -_ell(p, V(s * ex, ey + 0.001, ez + 0.009 * self.es), V(0.0165, 0.012, 0.012) * self.es), 0.005)
        eyes = 9.0 + 0 * p[:, 0]
        lids = eyes.copy()
        for s in (-1, 1):
            c = V(s * ex, ey, ez)
            es = self.es
            q = (p - c) / es
            ball = (np.linalg.norm(q, axis=-1) - 0.012) * es
            eyes = np.minimum(eyes, ball)
            shell = np.linalg.norm(q, axis=-1) - 0.0128
            # upper lid covers the top of the ball, its edge tilts up outward
            up_edge = 0.0042 * self.k["lid"] + 0.0012 * (q[:, 0] * s) / 0.012
            ul = _smax(shell, up_edge - q[:, 1], 0.0008)
            lo_edge = -0.0058 + 0.0006 * (q[:, 0] * s) / 0.012
            ll = _smax(shell, q[:, 1] - lo_edge, 0.0008)
            lid = np.minimum(ul, ll)
            lid = _smax(lid, q[:, 2] - 0.0135, 0.001)        # only the front half
            lids = np.minimum(lids, lid * es)
            # upper-lid crease fold
            lids = np.minimum(lids, es * _smax(np.linalg.norm(q - V(0, 0.0045, -0.001), axis=-1) - 0.0132,
                                               -(q[:, 1] - 0.0075), 0.001))
        head = _smin(head, lids, 0.0025)
        if self.beard:
            bzone = smoothstep(hy - 0.035, hy - 0.06, p[:, 1]) * smoothstep(-0.02, 0.02, p[:, 2]) * (p[:, 1] > hy - 0.14)
            head = head - 0.006 * bzone * (0.8 + 0.2 * perlin2(p[:, 0] * 300, p[:, 1] * 120, 22))
        P["head"] = head
        P["eyes"] = eyes
        # ---- hair: a shell over the skull, cut by the hairline
        # hair lies flat at the hairline and gains volume behind it
        hl = self.hairline(p)
        thick = (0.004 + 0.011 * smoothstep(-0.02, 0.35, hl)) * (1.0 if self.style != "short" else 0.9)
        skull = _ell(p, V(0, hy + 0.02, -0.014), V(0.079 * g, 0.106, 0.095))
        hair = _smax(skull - thick, -hl * 0.09, 0.004)
        # strand clumps: shallow grooves running back from the hairline,
        # and a side part
        q = p - V(0, hy + 0.02, -0.014)
        az = np.arctan2(q[:, 0], q[:, 2])
        el = np.arctan2(q[:, 1], np.hypot(q[:, 0], q[:, 2]))
        clump = perlin2(az * 26 + 3 * el, el * 2.5, 17)
        hair = hair + 0.0016 * np.abs(clump) * smoothstep(0.0, 0.2, hl)
        if self.style in ("long", "ponytail", "bun", "short"):
            part_x = 0.022 if self.part > 0 else -0.022
            groove = np.where((q[:, 1] > 0.05) & (q[:, 2] > -0.04) & (self.style != "short"),
                              0.0012 - np.abs(p[:, 0] - part_x), -9.0)
            hair = _smax(hair, groove, 0.002)
        if self.style in ("long", "ponytail", "bun"):
            if self.style == "long":
                extra = _ell(p, V(0, hy - 0.13, -0.055), V(0.09, 0.21, 0.05))
                for s in (-1, 1):
                    side = _ell(p, V(s * 0.08, hy - 0.075, -0.012), V(0.022, 0.13, 0.05))
                    extra = _smin(extra, side, 0.03)
                # keep the face clear: cut the falls in front of the cheeks
                extra = _smax(extra, p[:, 2] - (0.02 + 0.5 * np.maximum(np.abs(p[:, 0]) - 0.055, 0)), 0.01)
                hair = _smin(hair, extra, 0.03)
            elif self.style == "ponytail":
                hair = _smin(hair, _cap(p, V(0, hy + 0.01, -0.09), V(0, hy - 0.17, -0.14), 0.03, 0.018), 0.03)
            else:
                hair = _smin(hair, np.linalg.norm(p - V(0, hy + 0.105, -0.05), axis=-1) - 0.042, 0.03)
        if self.style == "bald":
            hair = hair * 0 + 9
        if self.curl:
            hair = hair - self.curl * fbm2(p[:, 0] * 90, p[:, 1] * 90 + p[:, 2] * 40, 2, seed=3)
        P["hair"] = hair
        return P

    # --------------------------------------------------------------- geometry
    def parts(self, p):
        f, H, hy = self.f, self.H, self.hy
        P = {}
        # ---- head (proportions from the classical canon: eyes at half
        # height, eye-width spacing, nose base halfway eyes->chin, mouth a
        # third of the way nose->chin)
        P.update(self.head_parts(p))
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
                q_ = p - V(0, self.hy + 0.02, -0.014)
                near = smoothstep(0.03, 0.012, _ell(p, V(0, self.hy + 0.02, -0.014), V(0.079, 0.106, 0.095)))
                near = near * smoothstep(-0.06, -0.01, q_[:, 1])
                edge = 1.0 - near * (1.0 - smoothstep(0.0, 0.07, self.hairline(p)))
                hl = np.where(self.style != "bald", edge, 1.0)[:, None]
                alb[m] = (self.skin * 0.85 * (1 - hl) + self.hair * hl)[m]
                hair[m] = True
            elif k == "eyes":
                eyem |= m
            elif k == "torso":
                lower = p[:, 1] < self.H * 0.555
                alb[m] = np.where(lower[m][:, None], self.bottom if not self.dress else self.top, self.top)
                cloth |= m
                # exposed neckline / chest skin
                # rounded scoop neckline
                scoop = ((p[:, 0] / 0.075) ** 2 + ((p[:, 1] - (sy + 0.05)) / 0.085) ** 2) < 1.0
                nk = m & scoop & (p[:, 2] > 0.0) & (not self.armor)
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
        hy, ex, ey, ez = self.hy, self.ex, self.ey, self.ez
        face = (p[:, 2] > 0.03) & (np.abs(p[:, 1] - hy) < 0.13) & skin
        dark = self.hair * 0.6 + 0.01 if float(self.hair.mean()) > 0.4 else np.minimum(self.hair * 0.5, 0.16) + 0.012
        for s in (-1, 1):
            # brows: arched, thick at the inner end, tapering outward, drawn
            # as short slanted hair strokes
            u = (p[:, 0] * s - ex) / 0.021
            yb = ey + 0.0188 + 0.0042 * (1 - ((u - 0.3) / 1.35) ** 2)
            th = self.k["brow"] * (0.0042 - 0.0018 * np.clip((u + 1) / 2.1, 0, 1)) * (0.9 if self.f else 1.25)
            stroke = 0.55 + 0.45 * np.sin((p[:, 0] * s * 1.0 + (p[:, 1] - yb) * 0.6) * 2600)
            w = smoothstep(th, th * 0.35, np.abs(p[:, 1] - yb)) * smoothstep(-1.15, -0.85, u) * smoothstep(1.2, 0.95, u)
            w = (w * (0.7 + 0.3 * stroke))[:, None] * face[:, None]
            alb = alb * (1 - 0.92 * w) + dark * 0.92 * w
            # eyelids: a little darker and warmer; lash line along the upper lid
            q = (p - V(s * ex, ey, ez)) / self.es
            rr = np.linalg.norm(q, axis=-1)
            onlid = face & (rr < 0.0155) & (q[:, 2] > -0.002)
            up_edge = 0.0042 * self.k["lid"] + 0.0012 * (q[:, 0] * s) / 0.012
            lash = onlid & (q[:, 1] > up_edge - 0.0006) & (q[:, 1] < up_edge + (0.0016 if self.f else 0.001))
            lo_edge = -0.0058 + 0.0006 * (q[:, 0] * s) / 0.012
            lowlash = onlid & (q[:, 1] < lo_edge + 0.0004) & (q[:, 1] > lo_edge - 0.0007)
            alb[onlid] *= np.array([0.9, 0.82, 0.8])
            alb[lash] = 0.025
            alb[lowlash] *= 0.55
            # cheek warmth
            bl = np.exp(-(((p[:, 0] - s * 0.046) / 0.026) ** 2 + ((p[:, 1] - (hy - 0.024)) / 0.02) ** 2))
            k = (0.22 if self.f else 0.1) * bl[face, None]
            alb[face] = alb[face] * (1 - k) + np.array([0.78, 0.3, 0.27]) * k
        # lips from the lip geometry itself
        up, lo = self.lips(p, parts=True)
        lw = smoothstep(0.0022, -0.0004, np.minimum(up, lo)) * face
        lipc = self.skin * np.array([0.88, 0.66, 0.66]) + (np.array([0.1, 0.0, 0.02]) if self.f else 0)
        alb = np.where(face[:, None], alb * (1 - lw[:, None]) + lipc * lw[:, None], alb)
        # stubble shadow on men
        if self.beard:
            ragged = 0.004 * perlin2(p[:, 0] * 200, p[:, 2] * 200, 23)
            top = hy - 0.036 - 0.012 * smoothstep(0.03, 0.0, np.abs(p[:, 0])) * 0 + 0.008 * smoothstep(0.02, 0.06, np.abs(p[:, 0]))
            jaw_zone = smoothstep(top + ragged, top - 0.012 + ragged, p[:, 1])
            # moustache
            jaw_zone = jaw_zone + smoothstep(0.003, -0.001, np.abs(p[:, 1] - (hy - 0.049)) - 0.003) * smoothstep(0.03, 0.022, np.abs(p[:, 0]))
            bz = np.clip(jaw_zone, 0, 1) * smoothstep(-0.02, 0.01, p[:, 2]) * skin * (p[:, 1] > hy - 0.13)
            bz = bz * (1 - smoothstep(0.003, 0.0, np.minimum(*self.lips(p, parts=True))))
            tex = 0.6 + 0.4 * np.abs(perlin2(p[:, 0] * 900, p[:, 1] * 300, 21))
            bc = np.minimum(self.hair, 0.35)[None, :] * tex[:, None]
            alb = alb * (1 - 0.9 * bz[:, None]) + bc * 0.9 * bz[:, None]
            hair = hair | (bz > 0.5)
            skin = skin & ~(bz > 0.5)
        elif not self.f:
            bm = smoothstep(hy - 0.03, hy - 0.05, p[:, 1]) * smoothstep(0.02, 0.05, p[:, 2]) * face
            bm = bm * (1 - lw)
            alb = alb * (1 - 0.13 * bm[:, None])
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
            if fig.age > 0 and skin.any():
                nrm, alb = _wrinkles(fig, p, nrm, alb, skin)
            if cloth.any():
                weave = (0.5 + 0.5 * np.sin(p[:, 0] * 900) * np.sin(p[:, 1] * 900)) * 0.06
                folds = fbm2(p[:, 0] * 9 + p[:, 1] * 3, p[:, 1] * 11 + p[:, 2] * 5, 4, seed=seed + 4)
                nrm = np.where(cloth[:, None], nrm + np.stack([folds * 0.18, perlin2(p[:, 1] * 12, p[:, 0] * 8, 3) * 0.12, folds * 0.1], -1), nrm)
                alb = np.where(cloth[:, None], alb * (0.9 + weave + 0.12 * folds)[:, None], alb)
            streak = 0.5 + 0.5 * perlin2(p[:, 0] * 520 + p[:, 2] * 200, p[:, 1] * 22, 9)
            alb = np.where(hair[:, None], alb * (0.7 + 0.6 * streak)[:, None] + 0.0, alb)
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
            spec = (0.05 * nh ** 12 + 0.09 * nh ** 60) * oil * sh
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
                lc = (p - np.stack([sgn * fig.ex, np.full(m, fig.ey), np.full(m, fig.ez)], -1)) / fig.es
                rho = np.hypot(lc[:, 0], lc[:, 1])
                ang = np.arctan2(lc[:, 1], lc[:, 0])
                front = lc[:, 2] > 0.004
                iris = front & (rho < 0.0059)
                fibre = 0.65 + 0.5 * perlin2(ang * 7, rho * 700, 11) + 0.25 * np.sin(ang * 23)
                iris_c = fig.eye[None, :] * fibre[:, None] * (0.7 + 0.6 * smoothstep(0.0048, 0.0022, rho))[:, None]
                iris_c = iris_c * (1 - 0.6 * smoothstep(0.0046, 0.0059, rho))[:, None]   # limbal ring
                pupil = front & (rho < 0.0022)
                sclera = np.array([0.9, 0.88, 0.86]) * (0.82 + 0.18 * np.clip(lc[:, 2] * 30, 0, 1))[:, None]
                ec = np.where(iris[:, None], iris_c, sclera)
                ec = np.where(pupil[:, None], 0.01, ec)
                # the upper lid shadows the top of the eye; sclera pinker at the corners
                ec = ec * (1 - 0.45 * smoothstep(0.0, 0.0045, lc[:, 1]))[:, None]
                ec = np.where(iris[:, None], ec, ec * (1 - 0.12 * smoothstep(0.004, 0.011, np.abs(lc[:, 0])))[:, None] + np.array([0.05, 0.0, 0.0]) * smoothstep(0.006, 0.011, np.abs(lc[:, 0]))[:, None])
                ec = ec * (0.75 + 0.25 * sh[:, None]) * ao[:, None] ** 0.8
                glint = np.clip((nrm * hv).sum(-1), 0, 1) ** 220 * 6.0 * front
                eye_col = ec * (diff[:, None] * 0.5 + 0.55) + glint[:, None]
                col = np.where(eyem[:, None], eye_col, col)
            # rim light
            col += (fres ** 2 * (0.15 + 0.85 * np.clip(nrm @ (-0.7 * right + 0.2 * up - 0.7 * fwd).astype(np.float32), 0, 1)))[:, None] * bg_c * 1.6 * ao[:, None]
            img[sl] = col
            nrm_b[sl], alb_b[sl], skin_b[sl], hair_b[sl], depth_b[sl], eye_b[sl] = nrm, alb, skin, hair, t[sl], eyem
    out = img.reshape(H, W, 3)
    return dict(img=out.astype(np.float32), albedo=alb_b.reshape(H, W, 3), normal=nrm_b.reshape(H, W, 3), depth=depth_b.reshape(H, W),
                mask=hit.reshape(H, W), skin=skin_b.reshape(H, W), hair=hair_b.reshape(H, W), eyes=eye_b.reshape(H, W), bg=bg_c, light=L, camdir=(fwd, right, up))


def _wrinkles(fig, p, nrm, alb, skin):
    """Age lines: forehead furrows, crow's feet, nasolabial folds, under-eye
    bags, slight blotchiness -- drawn into the normals and albedo."""
    a, hy = fig.age, fig.hy
    x, y = p[:, 0], p[:, 1]
    face = skin & (p[:, 2] > 0.03)
    dn = np.zeros_like(nrm)
    dark = np.zeros(len(p), dtype=np.float32)
    # forehead furrows
    ph = (y - hy) * 1150 + 2.5 * np.sin(x * 70)
    fm = smoothstep(hy + 0.04, hy + 0.05, y) * smoothstep(hy + 0.09, hy + 0.075, y) * smoothstep(0.05, 0.03, np.abs(x))
    dn[:, 1] += 0.35 * np.sin(ph) * fm
    dark += 0.18 * np.cos(ph * 0.5) ** 12 * fm
    for s in (-1, 1):
        # crow's feet fanning from the outer eye corner
        cx, cy = s * (fig.ex + 0.017), fig.ey
        r = np.hypot(x - cx, y - cy)
        th = np.arctan2(y - cy, (x - cx) * s)
        cm = smoothstep(0.003, 0.006, r) * smoothstep(0.018, 0.01, r) * ((x - cx) * s > -0.002)
        dark += 0.22 * np.cos(th * 9) ** 10 * cm
        dn[:, 1] += 0.15 * np.sin(th * 18) * cm
        # nasolabial fold: from beside the nose wing down past the mouth corner
        ax_, ay_, bx_, by_ = s * 0.017, hy - 0.03, s * 0.029, hy - 0.066
        t = np.clip(((x - ax_) * (bx_ - ax_) + (y - ay_) * (by_ - ay_)) / ((bx_ - ax_) ** 2 + (by_ - ay_) ** 2), 0, 1)
        d = np.hypot(x - ax_ - t * (bx_ - ax_), y - ay_ - t * (by_ - ay_))
        nm = smoothstep(0.004, 0.0, d)
        dark += 0.25 * nm
        dn[:, 0] += -s * 0.35 * nm * np.sign(x - ax_ - t * (bx_ - ax_)) * s
        # under-eye bags
        um = smoothstep(0.004, 0.0, np.abs(np.hypot((x - s * fig.ex) * 0.8, y - (fig.ey - 0.011)) - 0.009)) * (y < fig.ey - 0.008)
        dark += 0.15 * um
    blot = fbm2(x * 140, y * 140, 3, seed=31)
    alb = np.where(face[:, None], alb * (1 - a * np.clip(dark, 0, 0.5))[:, None] * (1 + 0.06 * a * blot)[:, None], alb)
    nrm = np.where(face[:, None], nrm + a * dn, nrm)
    return nrm, alb


def self_hair_lum(c):
    return float(np.dot(c, [0.3, 0.59, 0.11]))


def render_character(look: Look, seed: int, size, quality="standard"):
    B = render_buffers(look, seed, size, quality)
    if look.extras.get("style2d"):
        from .illustrate import illustrate
        return illustrate(B, look, seed)
    return B["img"]
