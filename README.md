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

## Honest limits
Code-only synthesis does not reach diffusion-model realism for images, and it will not sound like a studio recording. Not yet built: the neural-quality voice/singing engine.
