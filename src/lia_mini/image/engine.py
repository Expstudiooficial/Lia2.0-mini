"""Public image API: text -> pixels."""
import time
from dataclasses import dataclass, field

import numpy as np

from . import post
from .planner import plan, explain, prompt_seed
from .look import Look
from ..common.pngio import write_png


@dataclass
class ImageResult:
    rgb: np.ndarray
    prompt: str
    seed: int
    look: Look
    explanation: str
    seconds: float
    meta: dict = field(default_factory=dict)

    def save(self, path):
        return write_png(path, self.rgb)


def _fxaa(img):
    """Cheap luma-edge anti-aliasing for the single-sample render path."""
    f = img.astype(np.float32)
    lum = f @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    p = np.pad(lum, 1, mode="edge")
    gx = np.abs(p[1:-1, 2:] - p[1:-1, :-2])
    gy = np.abs(p[2:, 1:-1] - p[:-2, 1:-1])
    edge = np.clip((np.maximum(gx, gy) - 8) / 40, 0, 1)[..., None] * 0.75
    pad = np.pad(f, ((1, 1), (1, 1), (0, 0)), mode="edge")
    blur = (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:] + 4 * pad[1:-1, 1:-1]) / 8
    return np.clip(f * (1 - edge) + blur * edge, 0, 255).astype(np.uint8)


def _downsample(img, k):
    H, W, _ = img.shape
    return np.minimum(img[:H // k * k, :W // k * k], 24.0).reshape(H // k, k, W // k, k, 3).mean((1, 3))


def generate(prompt, seed=None, size=(1280, 720), quality="standard", progress=None):
    """Render `prompt`. quality: draft | standard | high. Returns ImageResult."""
    t0 = time.time()
    seed = prompt_seed(prompt) if seed is None else int(seed)
    P = plan(prompt, seed)
    lk = P.look
    W, H = (P.size if (P.size and size == (1280, 720)) else size)
    W, H = int(W), int(H)
    if quality == "draft":
        s = min(1.0, 640 / W)
        W, H = max(64, int(W * s)), max(64, int(H * s))
    ss = {"draft": 1, "standard": 1, "high": 2}.get(quality, 1)
    if quality != "draft" and ("city" in P.look.scene or P.look.scene in ("space", "abstract")):
        ss = 2 if quality == "standard" else 3  # cheap 2-D scenes: supersample to remove jaggies
    sun_xy = None
    if lk.scene == "landscape":
        from .landscape import LandscapeRenderer
        R = LandscapeRenderer(lk, seed, (W, H), quality)
        hdr = R.render(ss, progress)
        # screen position of the sun for god rays
        sv = R.atm.sun
        pitch = -np.arctan((1 - 2 * lk.horizon) * np.tan(np.radians(lk.fov) / 2))
        fwd = np.array([0, np.sin(pitch), np.cos(pitch)])
        up = np.array([0, np.cos(pitch), -np.sin(pitch)])
        th = np.tan(np.radians(lk.fov) / 2)
        z = sv @ fwd
        if z > 0.05 and lk.sun_elev > -1:
            sx = (sv[0] / z) / (th * W / H)
            sy = (sv @ up) / z / th
            sun_xy = ((sx + 1) / 2, (1 - sy) / 2)
        lk.extras["rays"] = 0.4 if lk.cloud_cover > 0.25 else 0.25
        lk.extras["sun_visible"] = sun_xy is not None and 0 <= sun_xy[0] <= 1 and 0 <= sun_xy[1] <= 1
        if not lk.extras["sun_visible"]:
            sun_xy = None
    else:
        if lk.scene == "character":
            from .character import render_character as fn
        elif lk.scene == "city":
            from .city import render_city as fn
        elif lk.scene == "space":
            from .space import render_space as fn
        else:
            from .abstract import render_abstract as fn
        if ss > 1:
            hdr = _downsample(fn(lk, seed, (W * ss, H * ss), quality), ss)
        else:
            hdr = fn(lk, seed, (W, H), quality)
    if lk.extras.get("display_referred"):
        rng = np.random.default_rng(seed + 9)
        rgb = np.clip(np.round((hdr + (rng.random(hdr.shape[:2] + (1,)) - rng.random(hdr.shape[:2] + (1,))) / 255) * 255), 0, 255).astype(np.uint8)
        return ImageResult(rgb, prompt, seed, lk, explain(P, seed), time.time() - t0,
                           {"size": (W, H), "quality": quality, "understood": P.understood, "unknown_words": sorted(set(P.unknown))})
    rgb = post.finish(hdr, lk, seed, sun_xy)
    if ss == 1:
        rgb = _fxaa(rgb)
    P.look.extras.pop("planets", None) if False else None
    return ImageResult(rgb, prompt, seed, lk, explain(P, seed), time.time() - t0,
                       {"size": (W, H), "quality": quality, "understood": P.understood, "unknown_words": sorted(set(P.unknown))})
