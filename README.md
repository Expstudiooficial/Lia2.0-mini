# Lia2.0-mini

Two dedicated **NTOC (No Training, Only Code)** models for [Lia 2.0](https://github.com/Expstudiooficial/Lia2.0). No weights, no templates, no GPU, numpy only.

- **PX-1 (image)**: every pixel is computed. Ray-marched terrain, water and forests, a physical atmosphere (Rayleigh/Mie/ozone), planets, city skylines and fractals. A lexicon planner (typo-tolerant, understands negation) turns a prompt into a scene and explains what it understood.
- **M-1 (music)**: piano (inharmonic string model), pads, strings, bass, plucks and drums, composed by rule (progressions, motif development, voice-led chords) and mixed with a synthesized reverb.

```
pip install -e .
python -m lia_mini image "calm lake at sunset, snowy mountains" -o lake.png
python -m lia_mini music --style piano --key A --bars 16 -o song.wav
```

`example_piano.wav` is a 55 s piece made by `python -m lia_mini music --seed 7`.

## Humans
`python -m lia_mini image "portrait of a woman with long brown hair, green eyes, red top"` renders a **3D** figure (signed-distance anatomy: jaw, nose, lips, brow, ears, eyes with iris and glint, strand-lit hair, subsurface skin, clothes). Add `painted`, `anime`, `comic` or `illustration` for a **2D** painted or cel/ink version computed from the same per-pixel buffers. Words like `full body`, `bust`, `portrait`, `ponytail`, `bun`, `long/short hair`, colour words next to `hair`/`eyes`, and clothing colours steer it.

These are stylised, game/illustration-grade people, **not photorealistic**. Photoreal faces need a trained model.

## Honest limits
Code-only synthesis does not reach diffusion-model realism for images, and it will not sound like a studio recording. Not yet built: the neural-quality voice/singing engine.
