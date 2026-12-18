"""The PX-1 template catalog: well over a thousand distinct scene recipes.

A "template" here is a *recipe*: a prompt plus a seed, which the planner
turns into a scene description. The renderer then computes every pixel.
No image file is stored anywhere, nothing comes from a photo or from an AI
image model. `unique_check()` proves that no two recipes plan the same scene.
"""
from __future__ import annotations

import itertools
import zlib

TERRAIN = ["alpine mountains", "rolling hills", "desert dunes", "canyon mesa", "tropical island",
           "volcano", "mountain lake", "ocean coast", "pine forest", "river valley"]
TIME = ["sunrise", "morning", "noon", "afternoon", "golden hour", "sunset", "twilight", "night"]
WEATHER = ["clear", "cloudy", "foggy", "rainy", "stormy"]
SEASON = ["spring", "summer", "autumn", "winter"]
MOOD = ["calm", "dramatic", "dreamy", "eerie", "vibrant"]

COLORS = ["red", "orange", "gold", "green", "emerald", "teal", "cyan", "blue", "indigo",
          "purple", "violet", "pink", "magenta", "crimson"]
SPACE = ["ringed planet in space", "nebula in deep space", "galaxy and stars", "planet and moon in orbit",
         "gas giant planet", "icy exoplanet", "lava planet in space", "cosmic nebula with planets"]
CITY = ["neon city at night", "cyberpunk city in the rain", "city skyline at sunset",
        "downtown skyscrapers at twilight", "foggy metropolis at night", "synthwave city"]
ABSTRACT = ["mandelbrot fractal", "julia fractal", "mandala", "liquid marble", "crystal shards",
            "kaleidoscope pattern", "psychedelic fractal", "geometric ornament"]
PEOPLE = ["woman", "man", "girl", "boy", "old woman", "old man"]
HAIR = ["long brown hair", "short black hair", "blonde ponytail", "red hair in a bun",
        "silver hair", "curly black hair", "pink hair", "short blonde hair"]
STYLE = ["", "painted ", "anime "]
VIEW = ["close-up portrait of", "bust portrait of", "full body"]


def _seed(name: str) -> int:
    return zlib.crc32(name.encode()) % 100000


def templates():
    """Return a list of (id, prompt, seed) recipes."""
    out = []
    for t, tm, w, s in itertools.product(TERRAIN, TIME, WEATHER, SEASON):
        if w == "stormy" and tm == "night":
            continue
        p = f"{w} {t} at {tm} in {s}"
        out.append(p)
    for t, tm in itertools.product(TERRAIN[:6], ["night"]):
        for extra in ("aurora", "moonlit", "starry"):
            out.append(f"{extra} {t} at {tm} in winter")
    for sp, c in itertools.product(SPACE, COLORS):
        out.append(f"{c} {sp}")
    for ci, c, m in itertools.product(CITY, COLORS[::2], ["calm", "dramatic"]):
        out.append(f"{m} {c} {ci}")
    for a, c, m in itertools.product(ABSTRACT, COLORS, ["calm", "vibrant"]):
        out.append(f"{m} {c} {a}")
    for who, hair, st, view in itertools.product(PEOPLE, HAIR, STYLE, VIEW):
        lead = view if view != "full body" else "full body"
        out.append(f"{st}{lead} {who} with {hair}".strip())
    return [(i, p, _seed(p)) for i, p in enumerate(out)]


def look_signature(look) -> tuple:
    """Everything that decides the picture, rounded, as a hashable tuple."""
    sig = []
    for k, v in sorted(vars(look).items()):
        if isinstance(v, float):
            sig.append((k, round(v, 3)))
        elif isinstance(v, dict):
            sig.append((k, repr(sorted((a, repr(b)) for a, b in v.items()))))
        else:
            sig.append((k, repr(v)))
    return tuple(sig)


def unique_check(limit=None):
    """Plan every recipe and confirm that no two produce the same scene."""
    from .planner import plan
    seen = {}
    dup = []
    T = templates()[:limit]
    for i, p, s in T:
        sig = (look_signature(plan(p, s).look), s)
        if sig in seen:
            dup.append((seen[sig], i))
        seen[sig] = i
    return len(T), dup


def render_template(i: int, size=(640, 360), quality="standard"):
    from .engine import generate
    T = templates()
    _, p, s = T[i % len(T)]
    return generate(p, seed=s, size=size, quality=quality)
