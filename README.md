# Lia2.0-mini

Three dedicated **NTOC (No Training, Only Code)** models for [Lia 2.0](https://github.com/Expstudiooficial/Lia2.0). No weights, no templates, no GPU, numpy only.

- **PX-1 (image)**: every pixel is computed. Ray-marched terrain, water and forests, a physical atmosphere (Rayleigh/Mie/ozone), planets, city skylines and fractals. A lexicon planner (typo-tolerant, understands negation) turns a prompt into a scene and explains what it understood.
- **M-1 (music)**: piano (inharmonic string model), pads, strings, bass, plucks and drums, composed by rule (progressions, motif development, voice-led chords) and mixed with a synthesized reverb.
- **V-1 (voice)**: text-to-speech and singing from a physical model of the human voice. Voices: `luna` (Lia's voice), `aria`, `nova`, `orion`, `kid`.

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

Honest note: this is the best code-only design I know: a formant/source-filter model, the same family as classic research synthesizers, made much smoother. It is clear and expressive, but it does **not** sound like ElevenLabs or Gemini Live. Those are neural networks trained on thousands of hours of real voices, and that last step of realism comes from the training.

## Humans
`python -m lia_mini image "portrait of a woman with long brown hair, green eyes, red top"` renders a **3D** figure (signed-distance anatomy: jaw, nose, lips, brow, ears, eyes with iris and glint, strand-lit hair, subsurface skin, clothes). Add `painted`, `anime`, `comic` or `illustration` for a **2D** painted or cel/ink version computed from the same per-pixel buffers. Words like `full body`, `bust`, `portrait`, `ponytail`, `bun`, `long/short hair`, colour words next to `hair`/`eyes`, and clothing colours steer it.

Faces follow the classical proportions: eyes at half the head height, one eye-width apart, the nose base halfway between brows and chin. They have real eyelids with a lash line, a cupid's-bow mouth, nostrils and a philtrum, a natural hairline with a part and strand clumps, and arched, tapered brows. Every seed gets its own face shape (jaw, nose, lips, eye spacing, chin). Prompt words change the face too:
- `old`/`elderly` adds forehead lines, crow's feet, smile lines and under-eye bags;
- `beard` adds a beard and moustache;
- `anime` uses anime proportions: bigger eyes, a small nose and mouth.

Examples: `example_portrait_3d.png` and `example_portrait_anime.png`.

These are stylised, game/illustration-grade people, **not photorealistic**. Photoreal faces need a trained model.

## Template catalog (2,430 scene recipes)
`src/lia_mini/image/catalog.py` holds 2,430 scene recipes:
- 1,578 landscapes;
- 432 people;
- 224 abstract;
- 112 space;
- 84 city.

A recipe is a prompt plus a seed; the renderer still computes every pixel. No image file, photo or AI-made picture is stored or used. A test plans all of them and checks that no two give the same scene. Render one with `python -m lia_mini image --template 1234`. `docs/catalog_sample.png` shows 30 random ones.

## Honest limits
Code-only synthesis does not reach diffusion-model realism for images, and it will not sound like a studio recording.
ad its a small model so thats why too ok no this is just why 💀🤯
