"""Shared sky dome: atmosphere + sun/moon lighting + stars/clouds/aurora."""
import numpy as np

from .look import Look
from . import sky as skymod


def _n3(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class SkyDome:
    """Mixin/base: needs self.look and self.seed."""

    def __init__(self, look: Look, seed: int):
        self.look = look
        self.seed = seed
        self.init_dome()

    def init_dome(self):
        lk = self.look
        self.atm = skymod.Atmosphere(lk.sun_elev, lk.sun_azim, lk.turbidity)
        self._setup_light()

    def _setup_light(self):
        lk = self.look
        a = self.atm
        night = float(np.clip((-lk.sun_elev - 1.5) / 8.0, 0, 1))
        self.night = night
        if lk.sun_elev > -3:
            self.light_dir = a.sun / np.linalg.norm(a.sun)
            self.light_col = a.sun_color * 3.3
            if lk.sun_elev < 0:
                self.light_col *= max(0, 1 + lk.sun_elev / 3.0)
        else:
            self.light_dir = None
            self.light_col = np.zeros(3, dtype=np.float32)
        # moon as secondary key
        moon_elev = 27.0 if lk.moon or night > 0.5 else -10.0
        moon_az = lk.extras.get("moon_az", (-24.0 if (self.seed % 2) else 24.0))
        self.moon_dir = skymod.sun_vector(moon_elev, moon_az)
        self.moon_col = np.array([0.55, 0.68, 1.0], dtype=np.float32) * 1.5 * night
        if self.light_dir is None or night > 0.3:
            self.moon_on = moon_elev > 0
        else:
            self.moon_on = False
        zen, hor = a.ambient()
        self.amb_zen = zen * 1.0 + np.array([0.006, 0.012, 0.03]) * night
        self.amb_hor = hor * 1.0 + np.array([0.008, 0.014, 0.03]) * night
        self.ground_bounce = np.array([0.20, 0.17, 0.12]) * (self.light_col.mean() * 0.1 + 0.05 * self.amb_zen.mean())

    def sky(self, d, with_disc=True):
        lk, a = self.look, self.atm
        rgb = a.sample(d)
        night = self.night
        if with_disc and lk.sun_elev > -2:
            rgb = rgb + skymod.sun_disc(d, a.sun, a.sun_color, size_deg=1.2) * (1 if lk.cloud_cover < .85 else .4)
        rgb = rgb + (np.array([0.004, 0.008, 0.02]) * night)[None, :]
        extra = np.zeros_like(rgb)
        if lk.stars > 0 and night > 0.01:
            extra += skymod.stars(d, self.seed + 5, density=lk.stars) * night * 1.5
        if self.moon_on and (lk.moon or night > .3):
            m_rgb, m_a = skymod.moon(d, self.moon_dir, -self.moon_dir * 0 + _n3(np.array([[0.4, 0.5, -0.6]]))[0], 2.6 if night > .3 else 3.2, self.seed)
            extra = extra * (1 - m_a[:, None]) + m_rgb * (0.25 + .75 * night)
        if lk.aurora > 0 and night > 0.01:
            extra += skymod.aurora(d, self.seed, lk.aurora, self.look.hue) * night * 2.0
        cover = lk.cloud_cover
        if cover > 0.02:
            amb = self.amb_zen * 1.2
            sun_c = (self.light_col if self.light_dir is not None else self.moon_col * 2.2) * 0.55
            sdir = self.light_dir if self.light_dir is not None else self.moon_dir
            c_rgb, c_a = skymod.clouds(d, sdir, sun_c, amb + 0.02, cover, self.seed, style=lk.cloud_style)
            keep = 1 - c_a
            rgb = (rgb + extra * 1.0) * keep[:, None] + c_rgb * c_a[:, None]
            if lk.cloud_style != "cirrus" and cover > 0.3:
                c2, a2 = skymod.clouds(d, sdir, sun_c, amb + 0.02, cover * 0.55, self.seed + 9, style="cirrus", altitude=2.4, scale=0.8)
                rgb = rgb * (1 - a2[:, None]) + c2 * a2[:, None] * 0.9
        else:
            rgb = rgb + extra
        return rgb.astype(np.float32)

