"""Code-only lyric writer: theme + mood -> a song with verses and a repeated
chorus.  Lines come from a hand-written bank grouped by rhyme family, so
each couplet both rhymes and makes sense; the chorus is built around the
theme word.  Different seeds pick different families, lines and order.
"""
from __future__ import annotations

import random

BANK = {
    "sad": {
        "ain": ["I hear your voice inside the rain", "the empty streets still call your name again",
                "I walk alone down memory lane", "and every window shows the same old pain"],
        "one": ["the coffee's cold, the night is gone", "I keep the lights on all alone",
                "your picture fading on my phone", "this heart was never made of stone"],
        "ay": ["I wanted you to stay", "the colours turned to grey",
               "you took the summer far away", "I miss you every single day"],
        "ight": ["I'm counting stars that lose their light", "I lie awake again tonight",
                 "I tried to hold the feeling tight", "and nothing here feels right"],
        "ears": ["I'm drowning slowly in the tears", "I hold the echoes of the years",
                 "the silence louder than my fears", "the past is all that still appears"],
        "art": ["the pieces of a broken heart", "I don't know where the endings start",
                "we drifted slowly worlds apart", "you were my favourite work of art"],
    },
    "happy": {
        "un": ["we're running underneath the sun", "the summer days have just begun",
               "we're dancing like we're number one", "come on and join the fun"],
        "ight": ["the city's glowing gold and bright", "we're gonna dance all night",
                 "the stars are shining just for us tonight", "everything is feeling right"],
        "ee": ["the open road is calling me", "the wind is blowing wild and free",
               "you're all I ever want to see", "it's where I'm meant to be"],
        "ay": ["we'll chase the blue sky every day", "let the music light the way",
               "there's nothing more we need to say", "come on, come out and play"],
        "eart": ["you got the rhythm in my heart", "this is only the start",
                 "we'll never ever be apart", "we're shining like a work of art"],
        "igh": ["we're flying higher in the sky", "we never need to wonder why",
                "we're living like we'll never die", "we let the good times roll on by"],
    },
    "love": {
        "eart": ["you are the beating of my heart", "I loved you right from the start",
                 "I'll never let us fall apart", "you're my favourite work of art"],
        "ight": ["you hold me close tonight", "your smile is all the light",
                 "under the silver moon so bright", "everything with you feels right"],
        "ou": ["every word I say is true", "the sky is turning blue",
               "I give my everything to you", "there's nothing I won't do"],
        "ine": ["your hand is holding mine", "the stars align",
                "your love is like a sweet red wine", "forever you'll be mine"],
        "ome": ["with you I'm finally home", "I'll never walk alone",
                "you're the only love I've known", "a love we've always grown"],
        "ever": ["I'm gonna stay forever", "I'll leave you never",
                 "we're stronger when we're together", "through any kind of weather"],
    },
    "chill": {
        "ow": ["the city lights are moving slow", "the evening has a gentle glow",
               "there's nowhere else we need to go", "the radio is playing low"],
        "ain": ["the window's painted with the rain", "I'm drifting on a midnight train",
                "the thoughts are fading from my brain", "the night goes on again"],
        "ight": ["the neon hums into the night", "the coffee's warm, the moon is bright",
                 "we're floating in the softest light", "everything is feeling light"],
        "eam": ["I'm drifting slowly in a dream", "the streets are softer than they seem",
                "the moon is flowing like a stream", "we glow beneath the silver beam"],
        "ound": ["I love the quiet in the sound", "my feet are barely on the ground",
                 "the city spinning slow around", "the peace I finally found"],
    },
    "epic": {
        "ire": ["we rise like fire", "the flames are reaching higher",
                "our hearts will never tire", "we are the burning choir"],
        "ight": ["we stand and fight", "we hold the line tonight",
                 "we're shining through the endless night", "we'll carry on the light"],
        "ars": ["we reach beyond the stars", "we carry all our scars",
                "the heavens will be ours", "the universe is ours"],
        "ise": ["watch the heroes rise", "the fire in our eyes",
                "we're breaking through the skies", "no more goodbyes"],
        "ory": ["this is our story", "we fight for all the glory",
                "the legends of the ancient story", "we rise in all our glory"],
    },
}
CHORUS = {
    "sad": [("oh {T}, why did you go", "you were the only home I know"),
            ("{T}, {T}, falling down on me", "I'm lost and I can't break free")],
    "happy": [("oh {T}, we're feeling alive", "turn it up and let's drive"),
              ("{T}, {T}, come and take my hand", "we'll dance across the land")],
    "love": [("oh {T}, you're all I need", "my heart is yours to lead"),
             ("{T}, {T}, stay with me tonight", "hold me till the morning light")],
    "chill": [("oh {T}, take it slow", "let the gentle feeling flow"),
              ("{T}, {T}, drifting through the night", "everything will be alright")],
    "epic": [("oh {T}, we will never fall", "we will stand against it all"),
             ("{T}, {T}, rising through the sky", "we were born to fly")],
}
DEFAULT_THEME = {"sad": "rain", "happy": "summer", "love": "my love", "chill": "midnight", "epic": "glory"}


def write(theme_words, mood="happy", lines=12, seed=0, structured=True):
    """Return lyric lines: verse, chorus, verse, chorus (chorus repeated)."""
    rng = random.Random(seed)
    mood = mood if mood in BANK else "happy"
    fam = list(BANK[mood])
    rng.shuffle(fam)
    themes = [w for w in theme_words if len(w) > 2]
    # prefer families whose lines mention the theme
    fam.sort(key=lambda f: -sum(any(t in l for t in themes) for l in BANK[mood][f]))

    def couplet(f):
        return rng.sample(BANK[mood][f], 2)

    t = themes[0] if themes else DEFAULT_THEME[mood]
    c1, c2 = rng.choice(CHORUS[mood])
    chorus = [c1.format(T=t), c2.format(T=t)] + couplet(fam[2 % len(fam)])
    verse1 = couplet(fam[0]) + couplet(fam[1])
    verse2 = couplet(fam[3 % len(fam)]) + couplet(fam[4 % len(fam)])
    song = verse1 + chorus + verse2 + chorus if structured else verse1 + verse2
    return song[:max(lines, 4)]
