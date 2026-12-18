"""Lia 2.0 mini as ONE model: a single `create(prompt)` that understands
what is asked and produces any mix of picture, music, speech, sung song and
music video.  Everything underneath is computed by code (PX-1 image, M-1
music, V-1 voice).

Examples
    create("a sad song about rain with luna singing and a music video")
    create("chill lofi beat with a picture of a neon city")
    create('say "Hello, I am Lia" in the aria voice')
    create("epic orchestral music")
    create("draw a snowy forest at night")
"""
from __future__ import annotations

import os
import re
import zlib
from dataclasses import dataclass, field

import numpy as np

WANT_WORDS = {
    "video": "video mp4 clip musicvideo visualizer visualiser",
    "song": "sing singing sung song songs vocals vocal lyrics singer chorus ballad",
    "music": "music beat beats instrumental track melody tune soundtrack loop jingle piano guitar flute",
    "speech": "say speak read narrate tell voiceover voice-over announce pronounce talk",
    "image": "image picture draw paint photo art wallpaper portrait illustration poster cover render",
}
MOODS = {
    "sad": "sad melancholy lonely heartbreak rain rainy tears cry blue grief goodbye",
    "happy": "happy joy joyful fun summer sunny bright upbeat party cheerful pop",
    "love": "love romantic romance heart kiss tender",
    "chill": "chill lofi lo-fi relax relaxing study calm night cozy jazz smooth",
    "epic": "epic cinematic orchestral heroic battle space adventure dramatic trailer",
    "folk": "folk acoustic country campfire guitar road",
    "party": "dance edm club rave house techno",
    "urban": "hiphop hip-hop rap trap street",
    "dreamy": "dreamy ambient ethereal floating dream magical",
}
STYLE_OF_MOOD = {"sad": "piano", "happy": "happy", "love": "ballad", "chill": "lofi",
                 "epic": "cinematic", "folk": "folk", "dreamy": "ambient",
                 "party": "edm", "urban": "hiphop"}
SCENE_OF_MOOD = {
    "sad": "foggy mountain lake at twilight, calm",
    "happy": "sunny rolling hills in summer, vibrant",
    "love": "golden island sunset, dreamy",
    "chill": "calm neon city at night",
    "epic": "dramatic alpine mountains at sunset",
    "folk": "pine forest at golden hour in autumn",
    "dreamy": "dreamy aurora over a frozen lake at night",
    "party": "vibrant neon city at night",
    "urban": "rainy downtown streets at night",
}
VOICE_NAMES = ("luna", "aria", "nova", "orion", "kid")
STOP = set("a an the of with and or in on at to for by about me my please make create generate give "
           "some that this it is be song music video image picture voice singing sing".split())


@dataclass
class Request:
    prompt: str
    wants: set = field(default_factory=set)
    mood: str = "happy"
    style: str | None = None
    voice: str = "luna"
    quoted: str | None = None
    theme: list = field(default_factory=list)
    scene: str | None = None


def understand(prompt: str) -> Request:
    r = Request(prompt)
    low = prompt.lower()
    m = re.search(r'"([^"]+)"|“([^”]+)”', prompt)
    if m:
        r.quoted = m.group(1) or m.group(2)
        low = low.replace(m.group(0).lower(), " ")
    words = re.findall(r"[a-z\-]+", low)
    ws = set(words)
    for k, v in WANT_WORDS.items():
        if ws & set(v.split()):
            r.wants.add(k)
    if "instrumental" in ws or "no vocals" in low or "without vocals" in low:
        r.wants.discard("song")
        r.wants.add("music")
    if "song" in r.wants:
        r.wants.discard("music")
    if "video" in r.wants and not (r.wants & {"song", "music", "speech"}):
        r.wants.add("music")
    if not r.wants:
        r.wants.add("speech" if r.quoted else "image")
    score = {k: len(ws & set(v.split())) for k, v in MOODS.items()}
    if max(score.values()) > 0:
        r.mood = max(score, key=score.get)
    from .music.arranger import ALIASES, STYLES
    # a genre word ("lofi", "rock", "guitar") beats a mood word ("happy", "sad")
    moodish = {"happy", "sad", "calm", "chill", "epic", "romantic", "ballad", "pop"}
    found = [w for w in words if w in STYLES or w in ALIASES]
    if found:
        found.sort(key=lambda w: (w in moodish, w in ALIASES))
        r.style = ALIASES.get(found[0], found[0])
    for v in VOICE_NAMES:
        if v in ws:
            r.voice = v
    if {"male", "man", "deep"} & ws and r.voice == "luna":
        r.voice = "nova"
    r.theme = [w for w in words if w not in STOP and len(w) > 2 and not any(w in v.split() for v in WANT_WORDS.values())
               and w not in MOODS and w not in STYLES and w not in ALIASES
               and w not in {"sad", "happy", "chill", "calm", "dreamy", "romantic", "cheerful", "melancholy"}]
    # a picture described in the prompt ("picture of a neon city") wins over the mood scene
    pm = re.search(r"(?:picture|image|video|background|scene|photo|wallpaper|art)\s+(?:of|with|showing)\s+(.+)", low)
    r.scene = pm.group(1).strip(" .") if pm else None
    return r


def create(prompt: str, out_dir: str = "lia_out", seed: int | None = None,
           size=(1280, 720), quality: str = "standard", name: str | None = None,
           wants: set | None = None, voice: str | None = None):
    """Make whatever the prompt asks for.  Returns dict(kind -> file path)
    plus 'explanation'.  `wants` forces the outputs (e.g. {"music"});
    `voice` forces the singer/speaker."""
    from .common.wavio import write_wav
    os.makedirs(out_dir, exist_ok=True)
    r = understand(prompt)
    if wants:
        r.wants = set(wants)
        if "video" in r.wants and not (r.wants & {"song", "music", "speech"}):
            r.wants.add("music")
    if voice:
        r.voice = voice
    seed = seed if seed is not None else (zlib.crc32(prompt.encode()) % 100000)
    base = name or re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_")[:40] or "lia"
    out, notes = {}, []
    audio = None
    style = r.style or STYLE_OF_MOOD.get(r.mood, "piano")
    key = "CDEFGAB"[seed % 7] + ("" if seed % 3 else "")
    if "song" in r.wants:
        from .lyrics import write
        from .music.song import song
        lyrics = r.quoted or " / ".join(write(r.theme, {"folk": "happy", "dreamy": "chill"}.get(r.mood, r.mood), 12, seed))
        audio, bpm = song(lyrics, style, key, r.voice, seed)
        out["song"] = write_wav(os.path.join(out_dir, base + "_song.wav"), audio)
        out["lyrics"] = os.path.join(out_dir, base + "_lyrics.txt")
        with open(out["lyrics"], "w") as f:
            f.write(lyrics.replace(" / ", "\n") + "\n")
        notes.append(f"song: {style} style in {key}, {bpm} bpm, sung by {r.voice}")
    elif "music" in r.wants:
        from .music import make
        audio, bpm = make(style, key, 20, seed)
        out["music"] = write_wav(os.path.join(out_dir, base + "_music.wav"), audio)
        notes.append(f"music: {style} style in {key}, {bpm} bpm")
    if "speech" in r.wants:
        from .voice import speak
        text = r.quoted or prompt
        sp = speak(text, r.voice, seed)
        out["speech"] = write_wav(os.path.join(out_dir, base + "_speech.wav"), sp)
        notes.append(f"speech by {r.voice}")
        if audio is None:
            audio = np.stack([sp, sp], 1)
    if "image" in r.wants or "video" in r.wants:
        from .image import generate
        scene = r.scene or (" ".join(r.theme) if r.theme and "image" in r.wants and not (r.wants & {"song", "music"}) else None)
        scene = scene or SCENE_OF_MOOD.get(r.mood)
        isize = size if "video" not in r.wants else (int(size[0] * 1.2), int(size[1] * 1.2))
        img = generate(scene, seed, isize, quality)
        if "image" in r.wants:
            out["image"] = os.path.join(out_dir, base + ".png")
            img.save(out["image"])
        notes.append(f"picture: '{scene}'")
        if "video" in r.wants and audio is not None:
            from .video import make_video
            out["video"] = make_video(img.rgb, audio, os.path.join(out_dir, base + ".mp4"),
                                      size=size, seed=seed)
            notes.append("video: picture animated in time with the audio")
    out["explanation"] = "Lia understood: " + ", ".join(sorted(r.wants)) + f" (mood {r.mood}). " + "; ".join(notes)
    return out
