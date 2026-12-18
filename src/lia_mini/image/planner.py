"""PI planner: free text -> Look. No learned weights: a lexicon, fuzzy matching and rules.

Every decision is recorded so `explain()` can say what was understood, what was
inferred, which words were not understood, and which random choices came from the seed.
"""
import difflib
import re
import zlib

from .look import Look

# concept -> trigger words (stems are matched by prefix after typo repair)
LEX = {
    # scene families
    "space": "space galaxy nebula cosmos cosmic universe planet planets astronaut stellar interstellar orbit exoplanet milkyway cluster dust milky earth-like",
    "city": "city cityscape skyline metropolis downtown cyberpunk urban skyscraper skyscrapers streets blade",
    "abstract": "abstract fractal mandelbrot julia mandala pattern psychedelic geometric kaleidoscope marble liquid crystal crystals shards ornament generative glass mosaic stained swirls swirl ink molten flowing gem gems floral sacred geometry spiral zoom",
    # terrains
    "volcano": "volcano volcanic lava eruption crater",
    "island": "island islands beach coast coastal tropical lagoon atoll shore seaside archipelago",
    "ocean": "ocean sea seascape waves bay",
    "lake": "lake pond reservoir river fjord loch lagoon",
    "desert": "desert dune dunes sahara arid sand sandy dry wasteland",
    "mesa": "canyon mesa mesas badlands plateau gorge cliffs",
    "mountain": "mountain mountains alps alpine peak peaks himalaya summit ridge range highlands rocky",
    "hills": "hills hill meadow meadows valley countryside pasture prairie farmland rolling field fields plains grassland green",
    "forest": "forest forests woods woodland trees pine pines fir jungle taiga grove rainforest",
    # time
    "sunrise": "sunrise dawn daybreak sunup",
    "sunset": "sunset dusk sundown evening",
    "golden": "golden magic",
    "noon": "noon midday daytime day bright",
    "morning": "morning",
    "afternoon": "afternoon",
    "night": "night nighttime midnight dark starry",
    "twilight": "twilight bluehour dim",
    # weather
    "overcast": "overcast cloudy clouds gloomy grey gray",
    "storm": "storm stormy thunderstorm tempest",
    "rain": "rain rainy raining drizzle wet downpour",
    "fog": "fog foggy mist misty haze hazy smog",
    "snowfall": "snowing snowfall blizzard flurries",
    "clear": "clear sunny cloudless",
    # seasons
    "spring": "spring blossom bloom",
    "summer": "summer",
    "autumn": "autumn fall autumnal",
    "winter": "winter snowy snow frozen icy glacier arctic ice polar cold",
    # moods
    "calm": "calm serene peaceful tranquil quiet relaxing soft gentle cozy",
    "dramatic": "dramatic epic cinematic intense powerful moody majestic grand",
    "eerie": "eerie spooky mysterious haunted ominous creepy horror dystopian gloomy",
    "dreamy": "dreamy fantasy magical ethereal surreal whimsical enchanted fairytale",
    "vibrant": "vibrant colorful colourful vivid saturated bold rich psychedelic",
    "retro": "retro vintage nostalgic analog film",
    "minimal": "minimal minimalist clean simple",
    # extras
    "aurora": "aurora borealis northern",
    "moon": "moon moonlit moonlight lunar",
    "stars": "stars starry starlit constellations",
    "neon": "neon synthwave vaporwave cyberpunk retrowave",
    "ring": "ring rings saturn ringed",
    "wide": "panorama panoramic wide ultrawide cinematic",
    "square": "square",
    "portrait": "portrait vertical tall",
    "character": "character person man woman male female boy girl guy lady human warrior knight hero heroine portrait model headshot selfie face",
}
COLORS = {  # word -> hue 0..1 plus an rgb grade tint
    "red": (0.0, (1.12, 0.95, 0.92)), "crimson": (0.97, (1.12, 0.93, 0.93)), "orange": (0.07, (1.1, 1.0, 0.9)),
    "gold": (0.12, (1.08, 1.02, 0.9)), "yellow": (0.15, (1.06, 1.04, 0.9)), "green": (0.33, (0.95, 1.06, 0.95)),
    "emerald": (0.4, (0.93, 1.05, 0.98)), "teal": (0.48, (0.92, 1.03, 1.06)), "cyan": (0.5, (0.9, 1.03, 1.08)),
    "blue": (0.6, (0.92, 0.98, 1.1)), "indigo": (0.68, (0.95, 0.94, 1.1)), "purple": (0.75, (1.03, 0.92, 1.08)),
    "violet": (0.77, (1.03, 0.92, 1.08)), "pink": (0.9, (1.08, 0.94, 1.02)), "magenta": (0.85, (1.06, 0.92, 1.06)),
    "white": (0.6, (1.02, 1.02, 1.02)), "black": (0.62, (0.95, 0.95, 0.97)), "silver": (0.6, (0.98, 1.0, 1.03)),
}
SIZES = {"square": (1024, 1024), "portrait": (768, 1152), "wide": (1536, 640)}
NEG = {"no", "without", "not", "never", "minus", "remove"}

_WORD2CONCEPT = {}
for _c, _ws in LEX.items():
    for _w in _ws.split():
        _WORD2CONCEPT.setdefault(_w, []).append(_c)
_ALL = sorted(set(_WORD2CONCEPT) | set(COLORS) | {"cloud", "clouds", "tree", "trees", "water", "seed"})
STOP = set("shirt pants jeans dress skirt jacket coat hat suit sweater hoodie shoes boots top blouse tshirt gown cape robe armor armour scarf glasses beard old young elderly smiling happy sad angry standing sitting walking a an the of in on at with and or to for from by is are be it its this that some very over under into near above below scene image picture photo render painting art illustration view beautiful amazing stunning hyperrealistic realistic detailed ultra hd 4k 8k masterpiece high quality make generate create draw show me please about like style hair long short curly wavy straight blonde brunette brown ponytail bun bald anime manga cartoon chibi comic painted drawing sketch close closeup up bust full body headshot eyes eye beard bearded freckles deep gas giant hour middle aged mature senior grandma grandpa clothes outfit ginger way sky broken earth".split())


def _repair(word):
    if word in _WORD2CONCEPT or word in COLORS or word in STOP or len(word) < 4:
        return word, False
    m = [c for c in difflib.get_close_matches(word, _ALL, 3, 0.86) if c[0] == word[0]]
    return (m[0], True) if m else (word, False)


def prompt_seed(prompt):
    return zlib.crc32(prompt.lower().strip().encode()) & 0x7FFFFFFF


class Plan:
    def __init__(self):
        self.look = Look()
        self.notes = []       # (kind, text)
        self.unknown = []
        self.concepts = {}
        self.size = None
        self.understood = True

    def note(self, kind, text):
        self.notes.append((kind, text))


def plan(prompt, seed=0):
    import random
    rng = random.Random(seed * 7919 + 13)
    P = Plan()
    lk = P.look
    text = re.sub(r"[^a-z0-9 \-]", " ", prompt.lower().replace("'", ""))
    toks = [t for t in text.replace("-", " ").split() if t]
    # typo repair + negation scoping
    neg_next = 0
    concepts, negated, repaired = {}, set(), []
    colors = []
    for i, tok in enumerate(toks):
        if tok in NEG:
            neg_next = 3
            continue
        w, fixed = _repair(tok)
        if fixed:
            repaired.append((tok, w))
        if w in ("cloud", "clouds", "cloudy"):
            (negated if neg_next else concepts.setdefault("overcast", [])) if False else None
        if neg_next and w in ("cloud", "clouds", "cloudy", "tree", "trees", "water", "snow", "fog", "rain", "stars", "moon", "people", "mist"):
            negated.add(w)
        elif w in COLORS:
            colors.append(w)
        elif w in _WORD2CONCEPT:
            for c in _WORD2CONCEPT[w]:
                concepts.setdefault(c, []).append(w)
        elif w in ("cloud", "clouds", "tree", "trees", "water"):
            concepts.setdefault({"cloud": "overcast", "clouds": "overcast", "tree": "forest", "trees": "forest", "water": "lake"}[w], []).append(w)
        elif w not in STOP and not w.isdigit() and len(w) > 2:
            P.unknown.append(w)
        neg_next = max(0, neg_next - 1)
    for a, b in repaired:
        P.note("typo", f"read '{a}' as '{b}'")
    P.concepts = concepts
    has = lambda *cs: any(c in concepts for c in cs)

    # ---------- scene family
    low = prompt.lower()
    if "character" in concepts and not has("space", "city"):
        lk.scene = "character"
        female = bool(re.search(r"\b(female|woman|girl|lady|heroine|she|her)\b", low))
        lk.extras["female"] = female
        lk.extras["words"] = list(toks)
        lk.extras["view"] = ("close" if ({"portrait", "face", "closeup", "headshot", "selfie"} & set(toks)) else
                             "bust" if ({"bust", "upper", "halfbody"} & set(toks)) else "full")
        st = ({"illustration", "painting", "painted", "drawing", "drawn", "anime", "cartoon", "comic", "manga", "sketch", "2d"} & set(toks))
        if st:
            lk.extras["style2d"] = ("cel" if ({"anime", "cartoon", "comic", "manga"} & st) else "painted")
    elif has("space"):
        lk.scene = "space"
    elif has("city") or ("neon" in concepts and not has("mountain", "forest", "ocean", "lake", "desert", "island")):
        lk.scene = "city"
    elif has("abstract") and not has("mountain", "ocean", "lake", "forest", "desert", "island", "volcano", "mesa"):
        lk.scene = "abstract"
    else:
        lk.scene = "landscape"
    P.note("scene", f"scene family: {lk.scene}")
    understood = any(c in concepts for c in ("space", "city", "abstract", "character", "mountain", "hills", "forest", "lake", "ocean", "island",
                                             "desert", "mesa", "volcano", "winter", "autumn", "spring", "summer", "sunset", "sunrise", "night", "aurora"))
    P.understood = understood
    if not understood:
        P.note("warning", "I can only draw landscapes, cityscapes, space, abstract art and stylised human figures. "
               "Nothing in this prompt matched, so the result below is NOT what you asked for: " + ", ".join(sorted(set(P.unknown))[:8]))

    # ---------- time of day
    sun_front = rng.choice([-1, 1]) * rng.uniform(8, 38)
    if has("night"):
        lk.sun_elev, lk.sun_azim, lk.stars, lk.moon = -26.0, rng.uniform(100, 260), 1.0, True
        lk.cloud_cover = 0.12
    elif has("twilight"):
        lk.sun_elev, lk.sun_azim = -5.0, sun_front
        lk.stars = 0.25
    elif has("sunrise"):
        lk.sun_elev, lk.sun_azim = rng.uniform(2.5, 6), sun_front
        lk.cloud_cover = 0.5
    elif has("sunset"):
        lk.sun_elev, lk.sun_azim = rng.uniform(1.5, 5), sun_front
        lk.cloud_cover = 0.5
    elif has("golden"):
        lk.sun_elev, lk.sun_azim = rng.uniform(7, 12), rng.choice([-1, 1]) * rng.uniform(25, 65) % 360
    elif has("noon"):
        lk.sun_elev, lk.sun_azim = rng.uniform(52, 66), rng.uniform(90, 270)
    elif has("morning"):
        lk.sun_elev, lk.sun_azim = rng.uniform(14, 24), rng.uniform(60, 120)
    elif has("afternoon"):
        lk.sun_elev, lk.sun_azim = rng.uniform(28, 40), rng.uniform(230, 300)
    else:
        lk.sun_elev = rng.uniform(16, 38)
        lk.sun_azim = rng.choice([rng.uniform(55, 120), rng.uniform(240, 305)])
        if lk.scene == "city":
            lk.sun_elev = rng.uniform(-14, -8)
            lk.stars, lk.moon = 0.7, True
        P.note("default", f"no time of day given, chose sun elevation {lk.sun_elev:.0f}° from the seed")
    lk.sun_azim %= 360
    P.note("time", f"sun elevation {lk.sun_elev:.0f}°, azimuth {lk.sun_azim:.0f}°")

    # ---------- weather
    if has("storm"):
        lk.cloud_cover, lk.rain, lk.fog, lk.exposure, lk.contrast = 1.0, max(lk.rain, 0.85), 0.03, 0.85, 1.12
        lk.cloud_style = "cumulus"
        lk.turbidity = 2.0
    if has("rain"):
        lk.rain = max(lk.rain, 0.7)
        lk.cloud_cover = max(lk.cloud_cover, 0.95)
        lk.fog = max(lk.fog, 0.025)
        lk.saturation *= 0.85
    if has("overcast"):
        lk.cloud_cover = max(lk.cloud_cover, 0.92)
    if has("fog"):
        lk.fog = 0.06
        lk.cloud_cover = max(lk.cloud_cover, 0.5)
    if has("snowfall"):
        lk.snowfall = 0.9
        lk.cloud_cover = max(lk.cloud_cover, 0.9)
        lk.fog = max(lk.fog, 0.03)
    if has("clear") or "clouds" in negated or "cloud" in negated:
        lk.cloud_cover = 0.04
    if "fog" in negated or "mist" in negated:
        lk.fog = 0.006
    if "rain" in negated:
        lk.rain = 0.0

    # ---------- season / terrain
    if has("autumn"):
        lk.season = "autumn"
    elif has("winter"):
        lk.season = "winter"
    elif has("spring"):
        lk.season = "spring"
    if has("desert", "mesa") and lk.season == "summer":
        lk.season = "desert"
    snowy = has("winter") or has("snowfall")
    if has("volcano"):
        lk.terrain = "volcano"
    elif has("island", "ocean"):
        lk.terrain = "island"
    elif has("desert"):
        lk.terrain = "dunes"
    elif has("mesa"):
        lk.terrain = "mesa"
    elif has("mountain"):
        lk.terrain = "alpine"
    elif has("hills"):
        lk.terrain = "hills"
    else:
        lk.terrain = rng.choice(["alpine", "alpine", "hills"])
        if lk.scene == "landscape":
            P.note("default", f"no terrain named, picked '{lk.terrain}'")
    if has("ocean", "island"):
        lk.water = 1.0 if has("ocean") else 0.9
    elif has("lake"):
        lk.water = 0.6
    elif has("volcano") and has("lake", "ocean"):
        lk.water = 0.5
    if "water" in negated:
        lk.water = 0.0
    if has("forest") and "tree" not in negated and "trees" not in negated:
        lk.trees = "conifer" if (lk.terrain in ("alpine", "volcano") or snowy or "pine" in " ".join(concepts.get("forest", [])) or "fir" in " ".join(concepts.get("forest", []))) else "broadleaf"
        lk.tree_density = 1.0
    elif lk.terrain in ("hills", "island") and "trees" not in negated and lk.scene == "landscape":
        lk.trees, lk.tree_density = "broadleaf", 0.75
    elif lk.terrain == "alpine" and not has("desert") and lk.scene == "landscape" and rng.random() < 0.6:
        lk.trees, lk.tree_density = "conifer", 0.7
    if lk.season == "desert" or has("desert", "mesa"):
        lk.trees, lk.tree_density = "none", 0.0
    if snowy or has("mountain") and lk.season == "winter":
        lk.snow = 0.9 if lk.season == "winter" else 0.7
    elif lk.terrain == "alpine":
        lk.snow = rng.uniform(0.25, 0.6)
    if has("volcano"):
        lk.relief = 1.1
    lk.relief *= 1.0 + (0.3 if has("dramatic") else 0)

    # ---------- extras
    if has("aurora"):
        lk.aurora = 1.0
        if lk.sun_elev > -10:
            lk.sun_elev, lk.sun_azim, lk.stars, lk.moon = -24.0, 180.0, 1.0, False
            lk.cloud_cover = min(lk.cloud_cover, 0.12)
            P.note("infer", "aurora needs a dark sky, moved the sun below the horizon")
    if has("moon") and "moon" not in negated:
        lk.moon = True
        if lk.sun_elev > -2 and not has("noon", "morning", "afternoon", "sunrise", "sunset"):
            lk.sun_elev = -22.0
            lk.stars = max(lk.stars, 0.9)
            P.note("infer", "moonlight scene, set to night")
    if has("stars") and "stars" not in negated:
        lk.stars = max(lk.stars, 1.0)
        if lk.sun_elev > -2 and lk.scene != "space":
            lk.sun_elev, lk.stars = -20.0, 1.0
    if has("neon"):
        lk.style = "neon"

    if lk.terrain == "dunes" and lk.scene == "landscape" and lk.sun_elev > 28:
        lk.sun_elev, lk.sun_azim = 24.0, 60.0  # raking light shows the dune ridges
    if lk.sun_elev < -8 and lk.scene == "landscape":
        lk.cloud_cover = min(lk.cloud_cover, 0.35)
    # ---------- mood / grade
    if has("calm"):
        lk.contrast, lk.saturation, lk.bloom, lk.vignette = 0.96, 0.95, 0.3, 0.18
        lk.tint = (1.03, 1.0, 0.97)
    if has("dramatic"):
        lk.contrast, lk.saturation, lk.vignette, lk.bloom = 1.14, 1.06, 0.38, 0.3
        lk.cloud_cover = max(lk.cloud_cover, 0.55)
    if has("eerie"):
        lk.saturation, lk.contrast, lk.fog, lk.tint, lk.exposure = 0.7, 1.12, max(lk.fog, 0.035), (0.92, 1.02, 1.05), 0.9
        lk.shadow_tint = (0.0, 0.02, 0.03)
    if has("dreamy"):
        lk.bloom, lk.saturation, lk.tint, lk.fog = 0.7, 1.12, (1.04, 0.97, 1.07), max(lk.fog, 0.02)
        lk.shadow_tint = (0.02, 0.0, 0.03)
    if has("vibrant"):
        lk.saturation = 1.3
    if has("retro"):
        lk.saturation, lk.grain, lk.tint, lk.contrast = 0.8, 0.035, (1.07, 1.0, 0.9), 0.95
        lk.shadow_tint = (0.025, 0.012, 0.0)
    if has("minimal"):
        lk.bloom, lk.grain, lk.vignette = 0.1, 0.0, 0.1
    for c in colors:
        hue, tint = COLORS[c]
        lk.hue = hue
        lk.tint = tuple(a * b for a, b in zip(lk.tint, tint))
        lk.extras["color"] = c
    if colors:
        P.note("color", "colour grade toward " + ", ".join(colors))

    # ---------- composition
    lk.mood = next((m for m in ("calm", "dramatic", "eerie", "dreamy", "vibrant", "retro", "minimal") if m in concepts), "neutral")
    if lk.scene == "landscape":
        lk.cam_height = 1.0 + 1.0 * rng.random()
        lk.horizon = rng.uniform(0.40, 0.50)
        if lk.trees != "none":
            lk.cam_height += 1.6
            lk.horizon = rng.uniform(0.5, 0.58)
        lk.fov = rng.uniform(56, 68)
        lk.fog = max(lk.fog, 0.012) if lk.fog <= 0.012 else lk.fog
    elif lk.scene == "city":
        lk.horizon = rng.uniform(0.57, 0.64)
        lk.fov = 58
        lk.style = lk.style or rng.choice(["neon", "warm", "cold"])
        if lk.sun_elev > 0:
            lk.sun_azim = rng.uniform(-15, 15) % 360  # face the sunset glow
        lk.bloom = max(lk.bloom, 0.45)
        lk.fog = max(lk.fog, 0.02)
    elif lk.scene == "space":
        planets = []
        palette = ["earth", "gas", "ice", "desert", "lava", "moon"]
        want = [t for t in ("earth", "gas", "ice", "desert", "lava", "moon") if t in prompt.lower()]
        if has("ring"):
            want = want or ["gas"]
        if "planet" in prompt.lower() or "planets" in prompt.lower() or has("ring") or want:
            ptype = want[0] if want else rng.choice(palette[:5])
            r = rng.uniform(0.5, 0.95)
            planets.append(dict(type=ptype, x=rng.uniform(-0.4, 0.45), y=rng.uniform(-0.25, 0.25), r=r,
                                rings=bool(has("ring")) or (ptype == "gas" and rng.random() < 0.6), tilt=rng.uniform(12, 22),
                                lx=-0.8 if rng.random() < .5 else 0.8, ly=rng.uniform(0.15, 0.5), lz=-0.45))
            if rng.random() < 0.5:
                planets.append(dict(type="moon", x=planets[0]["x"] + rng.choice([-1, 1]) * rng.uniform(0.8, 1.2), y=rng.uniform(-0.3, 0.3),
                                    r=rng.uniform(0.07, 0.13), lx=planets[0]["lx"], ly=planets[0]["ly"], lz=-0.45, seed=3))
        lk.extras["planets"] = planets
        lk.hue = lk.hue or rng.random()
        lk.stars = 1.0
        lk.bloom = max(lk.bloom, 0.35)
        lk.extras["nebula"] = 0.0 if has("minimal") else rng.uniform(0.55, 1.0)
    elif lk.scene == "abstract":
        pick = None
        for k, w in (("mandelbrot", "mandelbrot"), ("julia", "julia"), ("mandala", "mandala"), ("mandala", "kaleidoscope"),
                     ("shards", "crystal"), ("shards", "crystals"), ("shards", "shards"), ("shards", "mosaic"), ("shards", "glass"), ("shards", "gem"),
                     ("liquid", "marble"), ("liquid", "liquid"), ("liquid", "ink"), ("liquid", "molten"), ("liquid", "swirl"),
                     ("mandala", "floral"), ("mandala", "sacred"), ("mandala", "ornament"), ("flow", "pattern"), ("flow", "flowing")):
            if re.search(r"\b" + w, prompt.lower()):
                pick = k
                break
        if "fractal" in prompt.lower() and pick is None:
            pick = rng.choice(["mandelbrot", "julia"])
        lk.style = pick or rng.choice(["mandelbrot", "julia", "liquid", "mandala", "shards", "flow"])
        lk.hue = lk.hue or rng.random()
        lk.bloom = 0.3
        lk.vignette = 0.3
    # sizes
    for key in ("square", "portrait", "wide"):
        if key in concepts:
            P.size = SIZES[key]
    P.note("mood", f"mood: {lk.mood}")
    return P


def explain(P, seed):
    lines = [f"seed {seed}"]
    lines += [f"- {kind}: {text}" for kind, text in P.notes]
    if P.unknown:
        lines.append("- not understood (ignored): " + ", ".join(sorted(set(P.unknown))[:12]))
    lk = P.look
    if lk.scene == "landscape":
        lines.append(f"- terrain {lk.terrain}, water {lk.water:.1f}, trees {lk.trees}, snow {lk.snow:.1f}, season {lk.season}")
    return "\n".join(lines)
