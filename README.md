# Lia2.0-mini

**One model, Lia 2.0 mini**, for [Lia 2.0](https://github.com/Expstudiooficial/Lia2.0). Images and music are **NTOC (No Training, Only Code)**: no weights, no templates, every pixel and sample computed with numpy. The voice uses a small bundled open-source neural model so Luna sounds like a real person. No GPU needed.

- **PX-1 (image)**: every pixel is computed. Ray-marched terrain, water and forests, a physical atmosphere (Rayleigh/Mie/ozone), planets, city skylines and fractals. A lexicon planner (typo-tolerant, understands negation) turns a prompt into a scene and explains what it understood.
- **M-1 (music)**: 20 instruments, each a physical or spectral model:
  - piano, steel and nylon guitar, electric guitar, harp;
  - flute, violin, cello, brass;
  - electric piano, organ, marimba, vibraphone, bells;
  - synth lead, choir, pads and bass.

  There are 16 styles: piano, lofi, cinematic, pop/happy, ballad, folk, ambient, jazz, rock, edm, hiphop, synthwave, reggae, bossa, classical and orchestral. Each style has several modes, chord progressions, drum grooves, playing patterns (strums, fingerpicking, arpeggios, stabs, skanks, walking bass) and lead instruments, and the seed picks one combination. The melody grows from a generated motif through intro, verse, chorus, bridge and outro sections. Across 16 styles × 20 seeds there are 308 distinct arrangements, so songs no longer all sound the same.
- **Voice**: Luna speaks and sings with a **built-in neural voice** (Kokoro-82M, open source, Apache-2.0, bundled in the repo, runs on any CPU). The code-only **V-1** physical voice is still there as a fallback (`--engine code`). Voices: `luna` (Lia's voice), `aria`, `nova`, `orion`, `kid`.

## Quick start: one command

```bash
git clone https://github.com/Expstudiooficial/Lia2.0-mini
cd Lia2.0-mini
python lia.py
```

That's it. The first run sets everything up by itself:
1. creates a private Python environment in `.venv` (nothing is installed system-wide);
2. installs Lia and the neural voice runtime (`numpy`, `kokoro-onnx`), about 1–2 minutes;
3. checks the voice model. **It is already inside the repo** (`src/lia_mini/voice/data/kokoro/`, 120 MB), so nothing is downloaded. Only if those files are missing does it fetch them;
4. opens the chat.

Later runs start straight away. Needs Python 3.10+. `/video` also needs [ffmpeg](https://ffmpeg.org).

### The chat

```text
   _      _          ___   ___          _       _
  | |    (_) __ _   |_  ) / _ \   _ __ (_) _ _ (_)
  | |__  | |/ _` |   / / | (_) | | '  \| || ' \| |
  |____| |_|\__,_|  /___| \___/  |_|_|_|_||_||_|_|

  images · music · voice · songs · music videos   |   neural voice ready
  type /help for commands, /quit to leave

lia › hi! I'm Lia. what do you want to make?
you › /voice Hi, I'm Luna. It's really nice to meet you!
lia › luna is speaking...
    speech  lia_out/voice_160306.wav
    took 4s
you › /image a red fox in a snowy forest
lia › painting a red fox in a snowy forest pixel by pixel...
    image   lia_out/lia_160312.png
    took 13s
you › /music happy lofi
lia › composing happy lofi...
    music   lia_out/lia_160325_music.wav
    took 6s
you › /song a sad song about rain
lia › writing lyrics, composing and singing (luna)... this takes a minute or two
    song    lia_out/lia_160346_song.wav
    lyrics  lia_out/lia_160346_lyrics.txt

      I hear your voice inside the rain
      I walk alone down memory lane
      ...
you › /video a happy song about summer
lia › making a song, painting its scene and rendering the MP4... a few minutes
    video   lia_out/lia_161002.mp4
you › /quit
lia › bye! everything you made is in /home/you/Lia2.0-mini/lia_out
```

| Command | What you get |
|---|---|
| `/image <what to draw>` | a picture, computed pixel by pixel |
| `/music <mood or style>` | an instrumental track (piano, lofi, rock, edm, jazz, reggae, synthwave...) |
| `/voice <text>` | the voice says it, no music |
| `/song <what about>` | lyrics written for you, a melody, music, and Luna singing it |
| `/video <what about>` | a song plus a matching picture, animated into an MP4 music video |
| just type anything | Lia works out what you want ("draw a castle", "epic music", ...) |
| `/as luna\|aria\|nova\|orion\|kid` | switch voice (`/voices` lists them) |
| `/quality draft\|standard\|high` | image quality vs speed |
| `/seed N` | repeatable results (otherwise every run is new) |
| `/play`, `/stop`, `/open`, `/autoplay on\|off` | play the last sound, open the last file |
| `/out <folder>`, `/help`, `/quit` | |

Sounds play automatically when your system has a player (macOS `afplay`, Windows built-in, Linux `paplay`/`aplay`/`ffplay`). You can also start the chat with `python -m lia_mini chat` or, after `pip install -e .`, just `lia`.

## One model: `create`
```
python -m lia_mini create "a sad song about rain with luna singing and a music video"
python -m lia_mini create "chill lofi beat with a picture of a neon city"
python -m lia_mini create 'say "Hello, I am Lia" in the aria voice'
python -m lia_mini create "epic orchestral music video"
python -m lia_mini create "draw a snowy forest at night"
```
`create` reads the prompt, decides what to make and writes the files to `lia_out/`. It can make any mix of these:
- a picture;
- instrumental music;
- speech;
- a full song with sung vocals and lyrics it writes itself;
- an **MP4 music video**: a picture that matches the music's mood, animated in time with the audio (slow camera move, glow that follows the loudness, beat flashes, drifting light).

From Python: `from lia_mini.studio import create`.

## Individual engines
```
pip install -e .
python -m lia_mini image "calm lake at sunset, snowy mountains" -o lake.png
python -m lia_mini music --style piano --key A --bars 16 -o song.wav
python -m lia_mini speak "Hi, I'm Luna." --voice luna -o hi.wav
python -m lia_mini song "first line / second line / third line" --style happy -o sung.wav
```

`example_piano.wav` is a 55 s piece made by `python -m lia_mini music --seed 7`.

## Voice

### Neural voice (default): Kokoro-82M, bundled
`src/lia_mini/voice/data/kokoro/` holds the 8-bit Kokoro v1.0 model (92 MB) and its voice pack (28 MB), so speech works offline straight after cloning. Luna is Kokoro's `af_heart` voice; aria = `af_bella`, nova = `am_michael`, orion = `am_onyx`, kid = `af_sky`. About 1 s of CPU time per second of speech.

**Singing with the neural voice** (`voice/neural_sing.py`). Kokoro can only speak, so Lia makes it sing the way a vocal producer would:
1. each word of the lyrics is spoken by Kokoro and its pitch is tracked (YIN);
2. the word is re-timed: its consonants keep their natural length and land just before the beat, and its vowels stretch to fill the notes;
3. it is re-pitched onto the melody with TD-PSOLA (pitch-synchronous overlap-add). This moves the pitch but keeps the voice's own formants, so it still sounds like the same person;
4. portamento and vibrato are added, and levels are evened out.

The result sounds like a tuned pop vocal, with a slight "autotune" character on fast melodies. Checks:
- a speech recogniser understood a sung line word for word;
- on a full song mixed under the music, almost every lyric line was recognised;
- the pitch tracker puts the sung notes within ~10 cents (a tenth of a semitone) of the melody.

Choose the engine with `--engine code|neural|auto` or `LIA_VOICE_ENGINE`. `auto` (default) uses the neural voice when `kokoro-onnx` is installed.

### V-1: the code-only voice (fallback)
How it works, all in `src/lia_mini/voice/`:
- **Text → phonemes**: number/abbreviation normalisation, the CMU Pronouncing Dictionary (126k words, BSD licence, `data/CMUDICT-LICENSE`) for lookup, suffix and letter-to-sound rules for unknown words.
- **Prosody**: Klatt-style duration rules (stress, phrase-final lengthening, clusters, voicing context) and a pitch contour built from phrase declination, pitch accents on stressed content words, boundary tones (a fall for statements, a rise for questions), microprosody and slow natural drift.
- **Sound**: each glottal cycle is synthesised separately. A glottal pulse, placed with sub-sample accuracy, passes through a vocal tract made of formant resonators (including the tube's higher resonances and a nasal pole/zero), with jitter and shimmer. Breath noise is gated by the glottis, fricatives use turbulence spectra, and stops have a closure, burst and aspiration. A small room is added.
- **Singing**: lyrics are split into syllables and placed on notes. Consonants land just before the beat. Pitch glides between notes with a slight overshoot, vibrato fades in on held notes, and on high notes F1 follows the pitch. `music.song` composes a vocal melody from the lyrics over M-1's accompaniment and mixes them.

Checks run so far:
- An off-the-shelf speech recogniser (faster-whisper small.en, used only as a test tool) got 89% of words right on 8 standard Harvard test sentences (word error rate 11%).
- The speech example `example_luna_speech.wav` was transcribed almost word for word.
- `example_luna_song.wav` is Luna singing original lyrics over piano.

V-1 is the best code-only design I know: a formant/source-filter model, the same family as classic research synthesizers, made much smoother. It is clear and expressive, but it does **not** sound like ElevenLabs or Gemini Live.

### Why Gemini Live sounds real, and why code alone can't get there

- **It learned from people.** Gemini Live and ElevenLabs are neural networks trained on many thousands of hours of real recorded speech. They don't model the throat with equations; they learned what real voices sound like, including breathing, tiny timing changes, mouth noises and emotion.
- **Neural audio codecs.** They don't build sound from formulas. They predict compressed "audio tokens" and a neural decoder turns them back into a waveform, so every detail of a real voice is reproduced.
- **They understand meaning.** Gemini Live is one model that hears, thinks and speaks. It knows *what* it is saying, so it puts stress, pauses and emotion in the right places. A rule-based voice has to guess them from punctuation.
- **Why it's hard in code:** a real voice has hundreds of things happening at once (vocal-fold irregularities, the shape of the tongue moving every few milliseconds, the cheeks and nose resonating). Nobody has written equations that capture all of that; that knowledge exists only in trained networks.

That is why Lia now ships the open-source neural voice above: it is a small network trained on real speech, so it gets most of that naturalness, and it runs on a normal CPU. It is not Gemini Live (that is a much bigger model that also understands the conversation), but it is a real-sounding voice instead of a synthesizer.

## Humans
`python -m lia_mini image "portrait of a woman with long brown hair, green eyes, red top"` renders a **3D** figure (signed-distance anatomy: jaw, nose, lips, brow, ears, eyes with iris and glint, strand-lit hair, subsurface skin, clothes). Add `painted`, `anime`, `comic` or `illustration` for a **2D** painted or cel/ink version computed from the same per-pixel buffers. Words like `full body`, `bust`, `portrait`, `ponytail`, `bun`, `long/short hair`, colour words next to `hair`/`eyes`, and clothing colours steer it.

Faces follow the classical proportions: eyes at half the head height, one eye-width apart, the nose base halfway between brows and chin. They have real eyelids with a lash line, a cupid's-bow mouth, nostrils and a philtrum, a natural hairline with a part and strand clumps, and arched, tapered brows. Every seed gets its own face shape (jaw, nose, lips, eye spacing, chin). Prompt words change the face too:
- `old`/`elderly` adds forehead lines, crow's feet, smile lines and under-eye bags;
- `beard` adds a beard and moustache;
- `anime` uses anime proportions: bigger eyes, a small nose and mouth.

Examples: `example_portrait_3d.png` and `example_portrait_anime.png`.

These are stylised, game/illustration-grade people, **not photorealistic**. Photoreal faces need a trained model.

## Template catalog (10,560 scene recipes, 22 balanced categories)
`src/lia_mini/image/catalog.py` holds exactly 480 recipes in each of 22 categories:
- landscapes: mountains, hills & meadows, deserts, canyons, tropical islands, volcanoes, lakes, oceans & coasts, forests, winter & snow, night skies, storms & weather;
- space: planets, nebulae & galaxies;
- cities;
- abstract: fractals, mandalas & patterns, fluid & marble, crystals & mosaic;
- people: 3D portraits, painted portraits, anime characters.

A recipe is a prompt plus a seed; the renderer still computes every pixel. No image file, photo or AI-made picture is stored or used. A test plans all of them and checks that no two give the same scene. Render one with `python -m lia_mini image --template 1234`.

## Honest limits
Code-only synthesis does not reach diffusion-model realism for images, and the instruments will not sound like a studio recording. The neural voice sings by re-pitching spoken words, so fast melodies have a slight autotune character, and it can't belt, whisper or riff like a real singer.
