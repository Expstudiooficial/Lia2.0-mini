"""Per-pixel ray-marched landscapes: terrain, water, forests, snow, sky, weather."""
import numpy as np

from .look import Look
from .noise import blur, fbm2, hash01, mix, perlin2, smoothstep
from . import sky as skymod
from .dome import SkyDome
from .terrain import L, make_terrain, forest_mask


def _n3(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Heightfield:
    def __init__(self, h, h_ground, wl, tree_mask):
        self.h = h.astype(np.float32)
        self.g = h_ground.astype(np.float32)
        self.n = h.shape[0]
        self.wl = float(wl)
        self.cell = 2 * L / self.n
        gy, gx = np.gradient(self.g, self.cell)
        self.gx, self.gz = gx.astype(np.float32), gy.astype(np.float32)
        ty, tx = np.gradient(self.h, self.cell)
        self.tx, self.tz = tx.astype(np.float32), ty.astype(np.float32)
        self.tree = tree_mask.astype(np.float32)
        self.cav = np.clip((blur(self.g, 5) - self.g) * 0.9, -1, 1).astype(np.float32)
        self.wet = np.clip(blur(np.clip(self.wl + 1.2 - self.g, 0, 1), 2), 0, 1).astype(np.float32)

    def _idx(self, x, z):
        u = (x + L) / (2 * L) * self.n - 0.5
        v = (z + L) / (2 * L) * self.n - 0.5
        u = np.clip(u, 0, self.n - 1.001)
        v = np.clip(v, 0, self.n - 1.001)
        i, j = v.astype(np.int32), u.astype(np.int32)
        return i, j, (u - j).astype(np.float32), (v - i).astype(np.float32)

    def sample(self, arr, x, z):
        i, j, fu, fv = self._idx(x, z)
        a = arr[i, j] * (1 - fu) + arr[i, j + 1] * fu
        b = arr[i + 1, j] * (1 - fu) + arr[i + 1, j + 1] * fu
        return a * (1 - fv) + b * fv


def march(hf, ro, rd, tmax=160.0, steps=220, tmin=0.05, use_trees=True):
    """Sphere-trace the heightfield. Returns (t, hit, exited_world)."""
    n = ro.shape[0]
    arr = hf.h if use_trees else hf.g
    t = np.full(n, tmin, dtype=np.float32)
    hit = np.zeros(n, dtype=bool)
    done = np.zeros(n, dtype=bool)
    tprev = t.copy()
    act = np.arange(n)
    wl = hf.wl
    for it in range(steps):
        if act.size == 0:
            break
        ta = t[act]
        p = ro[act] + rd[act] * ta[:, None]
        out = (np.abs(p[:, 0]) > L - 1.0) | (np.abs(p[:, 2]) > L - 1.0) | (ta > tmax)
        hh = np.maximum(hf.sample(arr, p[:, 0], p[:, 2]), wl)
        dy = p[:, 1] - hh
        h_now = dy < (0.004 + 0.0011 * ta)
        # rays pointing up above the highest terrain can stop early
        sky_exit = (p[:, 1] > arr.max() + 0.5) & (rd[act, 1] > 0)
        finished = h_now | out | sky_exit
        hit[act[h_now]] = True
        done[act[finished]] = True
        tprev[act] = ta
        step = np.maximum(dy * 0.5, 0.012 + 0.0016 * ta)
        t[act] = ta + step
        act = act[~finished]
    # bisection refinement of the hits
    idx = np.nonzero(hit)[0]
    if idx.size:
        hi = t[idx].copy()
        lo = tprev[idx].copy()
        for _ in range(6):
            mid = (lo + hi) * .5
            p = ro[idx] + rd[idx] * mid[:, None]
            hh = np.maximum(hf.sample(arr, p[:, 0], p[:, 2]), wl)
            below = p[:, 1] < hh
            hi = np.where(below, mid, hi)
            lo = np.where(below, lo, mid)
        t[idx] = (lo + hi) * .5
    return t, hit


def shadow(hf, p, ldir, steps=36, k=9.0):
    """Soft heightfield shadow toward light direction. Returns 0..1 light visibility."""
    n = p.shape[0]
    vis = np.ones(n, dtype=np.float32)
    t = np.full(n, 0.15, dtype=np.float32)
    for _ in range(steps):
        q = p + ldir[None, :] * t[:, None]
        hh = np.maximum(hf.sample(hf.h, q[:, 0], q[:, 2]), hf.wl)
        dy = q[:, 1] - hh
        vis = np.minimum(vis, np.clip(k * dy / t, 0, 1))
        t = t + np.clip(dy * 0.6, 0.08, 4.0) + 0.04 * t * 0.3
        if (t > 90).all():
            break
    return smoothstep(0, 1, vis)


class LandscapeRenderer(SkyDome):
    def __init__(self, look: Look, seed: int, size, quality="standard"):
        self.look = look
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.W, self.H = size
        self.quality = quality
        n = {"draft": 512, "standard": 1280, "high": 1792}.get(quality, 1024)
        lk = look
        h = make_terrain(lk.terrain, n, seed, relief=lk.relief, cam=(0.0, -L + 10))
        # Water level from the desired fraction of the map that is underwater.
        if lk.water > 0:
            wl = float(np.quantile(h, np.clip(0.10 + (0.34 if lk.terrain != 'island' else 0.55) * lk.water, 0.05, 0.8)))
        else:
            wl = -50.0
        snow_line = float(np.quantile(h, np.clip(0.97 - 0.55 * lk.snow, 0.3, 0.99))) if lk.snow > 0 else 1e9
        self.snow_line = snow_line
        ground = h
        tree_mask = np.zeros_like(h)
        if lk.trees != "none" and lk.tree_density > 0:
            h, tree_mask = forest_mask(ground.copy(), lk.trees, lk.tree_density, seed, wl, snow_line if lk.snow else float(h.max()) * 0.8, n)
        self.hf = Heightfield(h, ground, wl, tree_mask)
        self.init_dome()
        self._setup_camera()
        self.pix_angle = 2 * np.tan(np.radians(look.fov) / 2) / self.H

    def _setup_camera(self):
        lk, hf = self.look, self.hf
        rng = np.random.default_rng(self.seed + 3)
        has_water = hf.wl > -40
        best, bx, bz = -1e9, 0.0, -L + 10
        for _ in range(80):
            cx, cz = rng.uniform(-24, 24), rng.uniform(-L + 6, -L + 26)
            g0 = float(hf.sample(hf.g, np.array([cx]), np.array([cz]))[0])
            ahead = np.array([hf.sample(hf.g, np.array([cx + a * k]), np.array([cz + k]))[0]
                              for k in (12, 25, 40, 60) for a in (-.5, 0, .5)])
            eye = g0 + lk.cam_height
            occl = max(float((hf.sample(hf.g, np.array([cx + a * k]), np.array([cz + k]))[0] - eye) / k)
                       for k in (4, 8, 14, 22) for a in (-.6, 0, .6))
            if has_water:
                score = -abs(g0 - (hf.wl + 1.4)) * 1.2
                if g0 < hf.wl + 0.25:
                    score -= 10
            else:
                score = -abs(g0 - np.quantile(hf.g, 0.55)) * 0.5
            score += 0.12 * min(ahead.max() - g0, 14) - 14 * max(occl - 0.04, 0) + rng.uniform(0, 0.5)
            if score > best:
                best, bx, bz = score, cx, cz
        g = float(hf.sample(hf.h, np.array([bx]), np.array([bz]))[0])
        self.cam = np.array([bx, max(g, hf.wl) + lk.cam_height, bz], dtype=np.float32)
        # keep a clearing around the vantage so crowns are never seen at huge scale
        X, Z = np.meshgrid(*(2 * [(np.arange(hf.n) + .5) / hf.n * 2 * L - L]))
        clear = smoothstep(5.0, 22.0, np.hypot(X - bx, Z - bz)).astype(np.float32)
        hf.h = hf.h - hf.tree * (1 - clear) * 0.0
        hf.tree = hf.tree * clear
        self.vfov = np.radians(lk.fov)

    def _dirs(self, px, py):
        W, H = self.W, self.H
        aspect = W / H
        th = np.tan(np.radians(self.look.fov) / 2)
        nx = (2 * px / W - 1) * aspect * th
        ny = (1 - 2 * py / H) * th
        pitch = -np.arctan((1 - 2 * self.look.horizon) * th)
        fwd = np.array([0, np.sin(pitch), np.cos(pitch)])
        right = np.array([1.0, 0, 0])
        up = np.cross(fwd, right) * -1
        up = np.array([0, np.cos(pitch), -np.sin(pitch)])
        d = fwd[None, :] + nx[:, None] * right[None, :] + ny[:, None] * up[None, :]
        return _n3(d.astype(np.float32))

    # ---------------- materials -----------------
    def _palette(self):
        lk = self.look
        s = lk.season
        pal = {
            "summer": dict(grass=(0.13, 0.27, 0.07), dry=(0.30, 0.30, 0.11), leaf=(0.07, 0.21, 0.06), leaf2=(0.12, 0.28, 0.07)),
            "spring": dict(grass=(0.18, 0.34, 0.10), dry=(0.34, 0.36, 0.14), leaf=(0.12, 0.30, 0.08), leaf2=(0.22, 0.40, 0.12)),
            "autumn": dict(grass=(0.30, 0.24, 0.08), dry=(0.42, 0.25, 0.07), leaf=(0.55, 0.20, 0.04), leaf2=(0.62, 0.34, 0.06)),
            "winter": dict(grass=(0.22, 0.24, 0.22), dry=(0.30, 0.29, 0.25), leaf=(0.05, 0.12, 0.08), leaf2=(0.08, 0.16, 0.10)),
            "desert": dict(grass=(0.52, 0.34, 0.16), dry=(0.62, 0.42, 0.20), leaf=(0.25, 0.28, 0.10), leaf2=(0.30, 0.30, 0.12)),
        }[s if s in ("summer", "spring", "autumn", "winter", "desert") else "summer"]
        return {k: np.array(v, dtype=np.float32) for k, v in pal.items()}

    def _trees(self, x, z, fp, kind):
        """Analytic per-pixel forest: nearest jittered crown -> (d, nx, nz, id)."""
        cs = 0.085
        u, v = x / cs, z / cs
        iu, iv = np.floor(u), np.floor(v)
        best = np.full(x.shape, 9.0, dtype=np.float32)
        bnx = np.zeros_like(best)
        bnz = np.zeros_like(best)
        bid = np.zeros_like(best)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ci, cj = iu + di, iv + dj
                cu = ci + 0.5 + (hash01(ci, cj, self.seed + 31) - 0.5) * 0.7
                cv = cj + 0.5 + (hash01(ci, cj, self.seed + 32) - 0.5) * 0.7
                rad = 0.52 + 0.3 * hash01(ci, cj, self.seed + 33)
                dx, dz = (u - cu) / rad, (v - cv) / rad
                d = np.hypot(dx, dz)
                better = d < best
                best = np.where(better, d, best)
                bnx = np.where(better, dx / np.maximum(d, 1e-4), bnx)
                bnz = np.where(better, dz / np.maximum(d, 1e-4), bnz)
                bid = np.where(better, hash01(ci, cj, self.seed + 34), bid)
        lod = np.clip(1.6 - fp / cs * 1.1, 0, 1)
        return best, bnx, bnz, bid, lod

    def shade_terrain(self, p, rd, t, shadow_steps=36):
        lk, hf = self.look, self.hf
        n = p.shape[0]
        pal = self._palette()
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        fp = t * self.pix_angle  # world-space size of a pixel here
        gx = hf.sample(hf.tx, x, z)
        gz = hf.sample(hf.tz, x, z)
        nrm = _n3(np.stack([-gx, np.ones(n, dtype=np.float32), -gz], axis=-1))
        base_g = hf.sample(hf.g, x, z)
        cover = hf.sample(hf.tree, x, z)
        lod = lambda size: np.clip(1.5 - fp / size, 0, 1).astype(np.float32)
        n1 = fbm2(x * 0.9, z * 0.9, 4, seed=self.seed + 1)
        n2 = fbm2(x * 5.5, z * 5.5, 3, seed=self.seed + 2) * lod(0.18)
        n3 = fbm2(x * 0.2, z * 0.2, 3, seed=self.seed + 6)
        bump = np.stack([perlin2(x * 7, z * 7, 5), np.zeros(n), perlin2(z * 7, x * 7, 6)], -1).astype(np.float32)
        bump2 = np.stack([perlin2(x * 31, z * 31, 15), np.zeros(n), perlin2(z * 31, x * 31, 16)], -1).astype(np.float32)
        nrm = _n3(nrm + bump * (0.10 * lod(0.14))[:, None] + bump2 * (0.22 * lod(0.034))[:, None])
        micro = 1 + 0.30 * perlin2(x * 26, z * 26, 21) * lod(0.04) + 0.22 * perlin2(x * 95, z * 95, 22) * lod(0.011) + 0.12 * perlin2(x * 260, z * 260, 23) * lod(0.004)
        slope = 1 - nrm[:, 1]
        # eroded gullies: ridged noise stretched along the downhill direction
        gul = (1 - np.abs(perlin2(x * 2.2 + z * 0.6, z * 2.2 - x * 0.4, 31))) ** 3 * lod(0.5)
        gul2 = (1 - np.abs(perlin2(x * 8.0 - z * 1.5, z * 8.0 + x * 1.1, 32))) ** 3 * lod(0.12)
        steep = smoothstep(0.08, 0.35, slope)
        nrm = _n3(nrm + np.stack([perlin2(x * 2.2, z * 2.2, 33), np.zeros(n), perlin2(z * 2.2, x * 2.2, 34)], -1).astype(np.float32) * (0.5 * steep * lod(0.5))[:, None])
        slope = 1 - nrm[:, 1]
        strata = 0.5 + 0.5 * np.sin(y * 1.3 + n1 * 5.0 + perlin2(x * .15, z * .15, 9) * 4) * 0.7 + 0.3 * n3
        crack = (0.75 + 0.3 * n2) * (0.7 + 0.5 * gul + 0.3 * gul2)
        if lk.terrain in ("mesa",):
            rock = mix(np.array([0.46, 0.21, 0.11]), np.array([0.74, 0.43, 0.24]), strata[:, None]) * crack[:, None]
        elif lk.terrain == "volcano":
            rock = mix(np.array([0.045, 0.04, 0.04]), np.array([0.16, 0.115, 0.095]), strata[:, None]) * crack[:, None]
        else:
            rock = mix(np.array([0.17, 0.165, 0.16]), np.array([0.34, 0.30, 0.26]), strata[:, None]) * crack[:, None]
        grass = mix(pal["grass"], pal["dry"], smoothstep(-0.15, 0.4, n1 + 0.5 * n3 + 0.1)[:, None]) * (0.8 + 0.45 * n2[:, None]) * micro[:, None]
        if lk.terrain == "dunes":
            alb = mix(np.array([0.60, 0.40, 0.21]), np.array([0.80, 0.58, 0.33]), (0.5 + 0.5 * n1)[:, None]) * (0.92 + 0.16 * n2[:, None]) * (0.9 + 0.1 * micro[:, None])
            ripple = 0.5 + 0.5 * np.sin((x * 0.8 + z * 0.35 + n1 * 2) * 38)
            alb = alb * (0.94 + 0.08 * ripple[:, None] * lod(0.05)[:, None])
        else:
            rockiness = smoothstep(0.16, 0.40, slope + 0.06 * n1 + 0.04 * n3)
            if lk.snow > 0:
                rockiness = np.maximum(rockiness, smoothstep(self.snow_line * 0.62, self.snow_line, y + n1) * 0.7)
            if lk.terrain in ("mesa", "volcano"):
                rockiness = np.maximum(rockiness, 0.88)
            alb = mix(grass, rock * micro[:, None], rockiness[:, None])
            if lk.water > 0:
                shore = smoothstep(hf.wl + 0.55, hf.wl + 0.02, base_g)[:, None]
                alb = mix(alb, np.array([0.50, 0.43, 0.30]) * (0.9 + 0.2 * n2[:, None]), shore * 0.85)
        # ---- forests: individual crowns evaluated per pixel
        ao_tree = np.ones(n, dtype=np.float32)
        if lk.trees != "none":
            fi = np.nonzero(cover > 0.12)[0]
            if fi.size:
                d, tnx, tnz, tid, lw = self._trees(x[fi], z[fi], fp[fi], lk.trees)
                inside = np.clip(1.25 - d, 0, 1)
                crown = smoothstep(1.05, 0.55, d)
                if lk.trees == "conifer":
                    tilt = 1.7 * np.minimum(d, 1)
                    tier = 0.5 + 0.5 * np.sin(d * 11 + tid * 6)
                    nn = _n3(np.stack([tnx * tilt, np.ones_like(d) * 0.9, tnz * tilt], -1))
                    shade_pat = 0.35 + 0.65 * (1 - np.minimum(d, 1)) ** 0.7
                    shade_pat *= 0.85 + 0.25 * tier
                else:
                    dz_ = np.minimum(d, .98)
                    nn = _n3(np.stack([tnx * dz_, np.sqrt(np.maximum(1 - dz_ ** 2, 0.05)), tnz * dz_], -1))
                    shade_pat = 0.4 + 0.7 * np.sqrt(np.maximum(1 - dz_ ** 2, 0)) + 0.1 * np.sin(d * 14 + tid * 9)
                tone = 0.75 + 0.5 * tid
                crown_col = mix(pal["leaf"], pal["leaf2"], tid[:, None])
                if lk.season == "autumn":
                    crown_col = mix(crown_col, np.array([0.62, 0.20, 0.05]), (tid > .55)[:, None] * 0.7)
                crown_col = crown_col * (0.55 + 0.9 * (shade_pat * lw + 0.55 * (1 - lw))[:, None]) * tone[:, None]
                gap = np.array([0.035, 0.05, 0.03])
                tcol = mix(gap[None, :], crown_col, (crown * lw + (1 - lw) * 0.78)[:, None])
                w = np.clip(cover[fi] * 1.5, 0, 1)
                alb[fi] = mix(alb[fi], tcol * (0.7 + 0.6 * smoothstep(-0.4, 0.5, n3[fi] + 0.5 * n1[fi]))[:, None], w[:, None])
                # tilt the shading normal with crown shape and add canopy AO
                nrm[fi] = _n3(mix(nrm[fi], nn, (w * lw * crown * 0.85)[:, None]))
                ao_tree[fi] = 1 - w * (0.6 * (1 - lw * crown)) * 0.6
        snow = np.zeros(n, dtype=np.float32)
        if lk.snow > 0:
            line = self.snow_line + n1 * 1.2
            snow = smoothstep(line - 1.3, line + 0.9, y) * smoothstep(0.62, 0.14, slope)
            if lk.season == "winter":
                snow = np.maximum(snow, smoothstep(0.6, 0.15, slope) * 0.95)
            snow *= 1 - 0.55 * np.clip(cover, 0, 1) * (lk.season != "winter")
            alb = mix(alb, np.array([0.90, 0.94, 1.0]), snow[:, None])
        # ---- lighting
        col = np.zeros((n, 3), dtype=np.float32)
        if self.light_dir is not None and self.light_col.max() > 0:
            ld = self.light_dir.astype(np.float32)
            ndl = np.clip(nrm @ ld, 0, 1)
            sh = shadow(hf, p + nrm * 0.03, ld, shadow_steps) if shadow_steps else np.ones(n, dtype=np.float32)
            wrap = np.clip((nrm @ ld + 0.4) / 1.4, 0, 1)
            diffuse = mix(ndl, wrap, np.clip(cover, 0, 1) * 0.55)
            col += alb * (diffuse * sh)[:, None] * self.light_col[None, :]
            hv = _n3(ld[None, :] - rd)
            col += (np.clip((nrm * hv).sum(-1), 0, 1) ** 36 * snow * sh)[:, None] * self.light_col[None, :] * 0.5
        if self.moon_on and self.moon_col.max() > 0:
            md = self.moon_dir.astype(np.float32)
            shm = shadow(hf, p + nrm * 0.03, md, 18)
            col += alb * (np.clip(nrm @ md, 0, 1) * shm)[:, None] * self.moon_col[None, :] * 1.8
        up = nrm[:, 1]
        sky_amb = mix(self.amb_hor, self.amb_zen, 0.6)
        amb = mix(self.ground_bounce[None, :], sky_amb[None, :], (0.5 + 0.5 * up)[:, None])
        cav = hf.sample(hf.cav, x, z)
        ao = np.clip(1 - 0.6 * np.clip(cav, 0, 1), 0.3, 1) * ao_tree
        col += alb * amb * ao[:, None] * 1.15
        # snow gets a soft blue subsurface in shade; wet shore is darker
        col += (snow * 0.05)[:, None] * np.array([0.5, 0.7, 1.0])[None, :] * (self.amb_zen.mean() * 2)
        col *= (1 - 0.35 * hf.sample(hf.wet, x, z))[:, None]
        return col

    def water_normal(self, p, t):
        x, z = p[:, 0], p[:, 2]
        e = 0.2
        amp = 0.05 / (1 + 0.04 * t)
        def hgt(xx, zz):
            return (fbm2(xx * 0.22, zz * 0.4, 4, seed=self.seed + 71) * 1.0 + fbm2(xx * 1.4 + 40, zz * 1.1, 3, seed=self.seed + 72) * 0.22)
        h0 = hgt(x, z)
        dx = (hgt(x + e, z) - h0) / e
        dz = (hgt(x, z + e) - h0) / e
        wind = 0.0
        return _n3(np.stack([-dx * amp * 3, np.ones_like(x), -dz * amp * 3], -1).astype(np.float32))

    def trace(self, ro, rd, depth=0, steps=220, shadow_steps=36):
        """Radiance along rays."""
        n = ro.shape[0]
        out = np.zeros((n, 3), dtype=np.float32)
        t, hit = march(self.hf, ro, rd, steps=steps)
        miss = ~hit
        # sky
        if miss.any():
            out[miss] = self.sky(rd[miss])
        hi = np.nonzero(hit)[0]
        t_eff = t.copy()
        if hi.size:
            p = ro[hi] + rd[hi] * t[hi][:, None]
            g = self.hf.sample(self.hf.h, p[:, 0], p[:, 2])
            is_water = g <= self.hf.wl + 0.003
            col = np.zeros((hi.size, 3), dtype=np.float32)
            land = ~is_water
            if land.any():
                col[land] = self.shade_terrain(p[land], rd[hi][land], t[hi][land], shadow_steps)
            if is_water.any():
                col[is_water] = self.shade_water(p[is_water], rd[hi][is_water], t[hi][is_water], depth)
            out[hi] = col
        # aerial perspective
        far = np.where(hit, t, 400.0).astype(np.float32)
        out = self.apply_fog(out, ro, rd, far, hit)
        # weather particles drawn in post
        return out

    def apply_fog(self, col, ro, rd, t, hit):
        lk = self.look
        n = col.shape[0]
        y_mid = ro[:, 1] + rd[:, 1] * np.minimum(t, 160) * 0.5
        dens = lk.fog * np.exp(-np.maximum(y_mid, 0) * 0.11)
        ext = 1 - np.exp(-dens * np.minimum(t, 200) * 1.0)
        dd = rd.copy()
        dd[:, 1] = np.clip(dd[:, 1], 0.015, 1)
        dd = _n3(dd)
        fogc = np.minimum(self.atm.sample(dd) * 0.8, 2.2) + (np.array([0.004, 0.008, 0.016]) * self.night)[None, :]
        if lk.sun_elev < 0:
            fogc = fogc * 0.9
        m = ext * hit  # sky already fogged by its own atmosphere
        return (col * (1 - m[:, None]) + fogc * m[:, None]).astype(np.float32)

    def shade_water(self, p, rd, t, depth):
        lk, hf = self.look, self.hf
        n = p.shape[0]
        nrm = self.water_normal(p, t)
        cos_i = np.clip(-(rd * nrm).sum(-1), 0.02, 1)
        fres = 0.02 + 0.98 * (1 - cos_i) ** 5
        refl = rd + 2 * cos_i[:, None] * nrm
        refl[:, 1] = np.abs(refl[:, 1])
        refl = _n3(refl)
        if depth == 0:
            rcol = self.trace(p + nrm * 0.02, refl, 1, steps=110, shadow_steps=0)
        else:
            rcol = self.sky(refl)
        # body colour from depth below the surface
        bed = hf.sample(hf.g, p[:, 0], p[:, 2])
        dpt = np.clip(hf.wl - bed, 0, 12)
        absorb = np.array([0.55, 0.12, 0.08])
        light = (self.light_col.mean() * 0.35 + 0.15 + self.amb_zen.mean() * 0.8)
        shallow = np.array([0.09, 0.32, 0.30]) * light
        deepc = np.array([0.012, 0.075, 0.13]) * light
        if lk.terrain in ("volcano",):
            deepc = np.array([0.01, 0.05, 0.07]) * light
        k = 1 - np.exp(-dpt / 3.2)
        body = mix(shallow[None, :], deepc[None, :], k[:, None]) * 0.8
        bedcol = np.array([0.30, 0.26, 0.18]) * np.exp(-dpt[:, None] * absorb[None, :] * 1.4) * light
        body = body + bedcol * (1 - k)[:, None] * 0.7
        col = body * (1 - fres[:, None]) + rcol * fres[:, None]
        # sun glitter
        for ld, lc, ex in ((self.light_dir, self.light_col, 700), (self.moon_dir if self.moon_on else None, self.moon_col * 1.2, 900)):
            if ld is None or np.max(lc) <= 0:
                continue
            hv = _n3(ld[None, :].astype(np.float32) - rd)
            sp = np.clip((nrm * hv).sum(-1), 0, 1) ** ex * (ex + 8) / 25
            col += sp[:, None] * lc[None, :] * 0.7
        # shoreline foam
        foam = smoothstep(0.45, 0.0, hf.wl - bed) * (0.5 + 0.5 * fbm2(p[:, 0] * 2.2, p[:, 2] * 2.2, 4, seed=self.seed + 5))
        foam = np.clip(foam * 1.3, 0, 1) * 0.55 * (lk.water > 0)
        col = col * (1 - foam[:, None]) + (np.array([0.8, 0.85, 0.9]) * light)[None, :] * foam[:, None]
        return col.astype(np.float32)

    # ---------------- frame -----------------
    def render(self, ss=1, progress=None):
        W, H = self.W, self.H
        acc = np.zeros((H, W, 3), dtype=np.float32)
        offsets = [(0.5, 0.5)] if ss == 1 else [((i + 0.5) / ss, (j + 0.5) / ss) for j in range(ss) for i in range(ss)]
        yy, xx = np.mgrid[0:H, 0:W]
        for k, (ox, oy) in enumerate(offsets):
            px = (xx + ox + (self.rng.random() - .5) * 0.0).ravel().astype(np.float32)
            py = (yy + oy).ravel().astype(np.float32)
            d = self._dirs(px, py)
            ro = np.broadcast_to(self.cam, d.shape).copy()
            # tile to bound memory
            out = np.empty_like(d)
            tile = 600_000
            for s in range(0, d.shape[0], tile):
                out[s:s + tile] = self.trace(ro[s:s + tile], d[s:s + tile])
            acc += np.minimum(out, 24.0).reshape(H, W, 3)
            if progress:
                progress((k + 1) / len(offsets))
        return acc / len(offsets)
