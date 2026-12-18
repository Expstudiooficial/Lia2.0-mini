# Lia2.0-mini

**One model, Lia 2.0 mini**, built from three dedicated **NTOC (No Training, Only Code)** models for [Lia 2.0](https://github.com/Expstudiooficial/Lia2.0). No weights, no templates, no GPU, numpy only.

- **PX-1 (image)**: every pixel is computed. Ray-marched terrain, water and forests, a physical atmosphere (Rayleigh/Mie/ozone), planets, city skylines and fractals. A lexicon planner (typo-tolerant, understands negation) turns a prompt into a scene and explains what it understood.
- **M-1 (music)**: 20 instruments, each a physical or spectral model:
  - piano, steel and nylon guitar, electric guitar, harp;
  - flute, violin, cello, brass;
  - electric piano, organ, marimba, vibraphone, bells;
  - synth lead, choir, pads and bass.

  There are 16 styles: piano, lofi, cinematic, pop/happy, ballad, folk, ambient, jazz, rock, edm, hiphop, synthwave, reggae, bossa, classical and orchestral. Each style has several modes, chord progressions, drum grooves, playing patterns (strums, fingerpicking, arpeggios, stabs, skanks, walking bass) and lead instruments, and the seed picks one combination. The melody grows from a generated motif through intro, verse, chorus, bridge and outro sections. Across 16 styles × 20 seeds there are 308 distinct arrangements, so songs no longer all sound the same.
- **V-1 (voice)**: text-to-speech and singing from a physical model of the human voice. Voices: `luna` (Lia's voice), `aria`, `nova`, `orion`, `kid`.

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

## Voice (V-1)
How it works, all in `src/lia_mini/voice/`:
- **Text → phonemes**: number/abbreviation normalisation, the CMU Pronouncing Dictionary (126k words, BSD licence, `data/CMUDICT-LICENSE`) for lookup, suffix and letter-to-sound rules for unknown words.
- **Prosody**: Klatt-style duration rules (stress, phrase-final lengthening, clusters, voicing context) and a pitch contour built from phrase declination, pitch accents on stressed content words, boundary tones (a fall for statements, a rise for questions), microprosody and slow natural drift.
- **Sound**: each glottal cycle is synthesised separately. A glottal pulse, placed with sub-sample accuracy, passes through a vocal tract made of formant resonators (including the tube's higher resonances and a nasal pole/zero), with jitter and shimmer. Breath noise is gated by the glottis, fricatives use turbulence spectra, and stops have a closure, burst and aspiration. A small room is added.
- **Singing**: lyrics are split into syllables and placed on notes. Consonants land just before the beat. Pitch glides between notes with a slight overshoot, vibrato fades in on held notes, and on high notes F1 follows the pitch. `music.song` composes a vocal melody from the lyrics over M-1's accompaniment and mixes them.

Checks run so far:
- An off-the-shelf speech recogniser (faster-whisper small.en, used only as a test tool) got 89% of words right on 8 standard Harvard test sentences (word error rate 11%).
- The speech example `example_luna_speech.wav` was transcribed almost word for word.
- `example_luna_song.wav` is Luna singing original lyrics over piano.

Honest note: this is the best code-only design I know: a formant/source-filter model, the same family as classic research synthesizers, made much smoother. It is clear and expressive, but it does **not** sound like ElevenLabs or Gemini Live.

### Why Gemini Live sounds real, and why code alone can't get there

- **It learned from people.** Gemini Live and ElevenLabs are neural networks trained on many thousands of hours of real recorded speech. They don't model the throat with equations; they learned what real voices sound like, including breathing, tiny timing changes, mouth noises and emotion.
- **Neural audio codecs.** They don't build sound from formulas. They predict compressed "audio tokens" and a neural decoder turns them back into a waveform, so every detail of a real voice is reproduced.
- **They understand meaning.** Gemini Live is one model that hears, thinks and speaks. It knows *what* it is saying, so it puts stress, pauses and emotion in the right places. A rule-based voice has to guess them from punctuation.
- **Why it's hard in code:** a real voice has hundreds of things happening at once (vocal-fold irregularities, the shape of the tongue moving every few milliseconds, the cheeks and nose resonating). Nobody has written equations that capture all of that; that knowledge exists only in trained networks.

### Optional neural voice (opt-in, not code-only)

For Gemini-like realism Lia can use **Kokoro-82M**, a small open-source neural TTS model (Apache-2.0), when you ask for it. The default stays the code-only V-1 voice.

```bash
pip install kokoro-onnx
python -m lia_mini voice-setup          # downloads ~340 MB of model files
python -m lia_mini speak "Hi, I'm Luna." --engine neural -o luna.wav
```

Or set `LIA_VOICE_ENGINE=neural` (or `auto`). Singing always uses V-1.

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
Code-only synthesis does not reach diffusion-model realism for images, and it will not sound like a studio recording.
