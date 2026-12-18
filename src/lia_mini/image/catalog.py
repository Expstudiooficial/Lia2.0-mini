"""The PX-1 template catalog: 10,560 scene recipes in 22 balanced categories
(480 each).

A "template" is a *recipe*: a prompt plus a seed.  The planner turns it into
a scene description and the renderer computes every pixel.  No image file
is stored anywhere; nothing comes from a photo or from an AI image model.
`unique_check()` proves that no two recipes plan the same scene.
"""
from __future__ import annotations

import itertools
import random
import zlib

PER_CATEGORY = 480

TIME = ["sunrise", "morning", "noon", "afternoon", "golden hour", "sunset", "twilight", "night"]
DAY = ["sunrise", "morning", "noon", "afternoon", "golden hour", "sunset"]
WEATHER = ["clear", "cloudy", "foggy", "rainy", "stormy", "misty"]
SEASON = ["spring", "summer", "autumn", "winter"]
MOOD = ["calm", "dramatic", "dreamy", "eerie", "vibrant", "minimal", "retro", "epic"]
COLORS = ["red", "orange", "gold", "yellow", "green", "emerald", "teal", "cyan", "blue", "indigo",
          "purple", "violet", "pink", "magenta", "crimson", "silver"]
FRAME = ["", "panoramic ", "wide ", "vertical "]

PEOPLE = ["woman", "man", "girl", "boy", "old woman", "old man", "young woman", "young man"]
HAIRC = ["brown", "black", "blonde", "red", "silver", "pink", "blue", "white", "ginger", "grey"]
HAIRS = ["long", "short", "curly", "ponytail", "bun"]
EYES = ["blue eyes", "green eyes", "brown eyes"]
CLOTH = ["red", "blue", "green", "black", "white", "yellow", "purple", "pink", "orange", "teal", "gold", "brown"]


def _hair(c, s):
    return {"ponytail": f"{c} hair in a ponytail", "bun": f"{c} hair in a bun"}.get(s, f"{s} {c} hair")


def _land(subject, times=TIME, seasons=SEASON, weathers=WEATHER):
    for tm, w, s, m in itertools.product(times, weathers, seasons, MOOD):
        if w == "stormy" and tm == "night":
            continue
        yield f"{m} {w} {subject} at {tm} in {s}"


CATEGORIES = {
    "mountains": lambda: _land("alpine mountains"),
    "hills_meadows": lambda: _land("rolling green hills and meadows"),
    "deserts": lambda: _land("desert dunes", seasons=["summer", "autumn", "spring"], weathers=["clear", "cloudy", "foggy", "stormy", "misty"]),
    "canyons": lambda: _land("canyon mesa cliffs"),
    "tropical_islands": lambda: _land("tropical island lagoon", seasons=["summer", "spring"], weathers=WEATHER),
    "volcanoes": lambda: _land("volcano with lava"),
    "lakes": lambda: _land("mountain lake"),
    "oceans_coasts": lambda: _land("ocean coast with waves"),
    "forests": lambda: _land("pine forest"),
    "winter_snow": lambda: (f"{m} {w} snowy {t} at {tm} in winter"
                            for t, tm, w, m in itertools.product(["mountains", "hills", "forest", "lake", "valley", "plains"], TIME,
                                                                 ["clear", "cloudy", "foggy", "snowing", "misty"], MOOD)),
    "night_skies": lambda: (f"{m} {x} over {t} at night in {s}"
                            for x, t, s, m in itertools.product(["aurora", "starry sky", "full moon", "bright stars"],
                                                                ["mountains", "lake", "desert", "forest", "ocean", "hills"], SEASON, MOOD)),
    "storms_weather": lambda: (f"{m} {w} {t} at {tm} in {s}"
                               for w, t, tm, s, m in itertools.product(["stormy", "rainy", "foggy", "thunderstorm", "misty"],
                                                                       ["mountains", "hills", "ocean", "lake", "forest", "canyon"], DAY, SEASON, ["dramatic", "eerie", "calm", "epic"])),
    "planets": lambda: (f"{f}{m} {c} {p}" for p, c, m, f in itertools.product(
        ["ringed planet in space", "gas giant planet", "icy exoplanet", "lava planet in space", "earth-like planet from orbit",
         "planet and moon in orbit", "desert planet in space"], COLORS, MOOD, FRAME)),
    "nebulae_galaxies": lambda: (f"{f}{m} {c} {p}" for p, c, m, f in itertools.product(
        ["nebula in deep space", "spiral galaxy and stars", "cosmic nebula with planets", "star cluster in the cosmos",
         "interstellar dust clouds", "milky way in space"], COLORS, MOOD, FRAME)),
    "cities": lambda: (f"{f}{m} {c} {p}" for p, c, m, f in itertools.product(
        ["neon city at night", "cyberpunk city in the rain", "city skyline at sunset", "downtown skyscrapers at twilight",
         "foggy metropolis at night", "synthwave city", "rainy downtown streets at night"], COLORS, MOOD, FRAME)),
    "fractals": lambda: (f"{f}{m} {c} {p}" for p, c, m, f in itertools.product(
        ["mandelbrot fractal", "julia fractal", "psychedelic fractal", "spiral fractal", "deep zoom mandelbrot"], COLORS, MOOD, FRAME)),
    "mandalas_patterns": lambda: (f"{f}{m} {c} {p}" for p, c, m, f in itertools.product(
        ["mandala", "kaleidoscope pattern", "geometric ornament", "sacred geometry mandala", "floral mandala"], COLORS, MOOD, FRAME)),
    "fluid_marble": lambda: (f"{f}{m} {c} {p}" for p, c, m, f in itertools.product(
        ["liquid marble", "flowing liquid abstract", "marble swirls", "ink swirls abstract", "molten liquid"], COLORS, MOOD, FRAME)),
    "crystals_mosaic": lambda: (f"{f}{m} {c} {p}" for p, c, m, f in itertools.product(
        ["crystal shards", "stained glass mosaic", "crystal geometric abstract", "broken glass shards", "gem crystals"], COLORS, MOOD, FRAME)),
    "portraits_3d": lambda: (f"close-up portrait of a {w} with {_hair(hc, hs)}, {e}, {cc} shirt"
                             for w, hc, hs, e, cc in itertools.product(PEOPLE, HAIRC, HAIRS, EYES, CLOTH)),
    "painted_portraits": lambda: (f"painted {v} portrait of a {w} with {_hair(hc, hs)}, {cc} clothes"
                                  for v, w, hc, hs, cc in itertools.product(["close-up", "bust"], PEOPLE, HAIRC, HAIRS, CLOTH)),
    "anime_characters": lambda: (f"anime {v} of a {w} with {_hair(hc, hs)}, {e}, {cc} outfit"
                                 for v, w, hc, hs, e, cc in itertools.product(["portrait", "bust portrait", "full body"], PEOPLE, HAIRC, HAIRS, EYES, CLOTH)),
}


def _seed(name: str) -> int:
    return zlib.crc32(name.encode()) % 1_000_000


_CACHE = None


def templates():
    """Return [(id, category, prompt, seed)]: PER_CATEGORY recipes per category."""
    global _CACHE
    if _CACHE is None:
        out = []
        for cat, gen in CATEGORIES.items():
            pool = list(dict.fromkeys(gen()))
            if len(pool) < PER_CATEGORY:
                raise ValueError(f"category {cat} has only {len(pool)} recipes")
            pick = random.Random(cat).sample(pool, PER_CATEGORY)
            out += [(cat, p, _seed(cat + p)) for p in pick]
        _CACHE = [(i, c, p, s) for i, (c, p, s) in enumerate(out)]
    return _CACHE


def categories():
    return list(CATEGORIES)


def look_signature(look) -> tuple:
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
    """Plan every recipe; return (count, duplicates).  Duplicates are pairs
    of recipes whose planned scene would be identical."""
    from .planner import plan
    seen, dup = {}, []
    T = templates()[:limit]
    for i, _, p, s in T:
        sig = (look_signature(plan(p, s).look), s)
        if sig in seen:
            dup.append((seen[sig], i))
        seen[sig] = i
    return len(T), dup


def render_template(i: int, size=(640, 360), quality="standard"):
    from .engine import generate
    T = templates()
    _, _, p, s = T[i % len(T)]
    return generate(p, seed=s, size=size, quality=quality)
