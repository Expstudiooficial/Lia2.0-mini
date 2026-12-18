"""Music video: a PX-1 picture brought to life and synced to the audio.

Every frame is computed: a slow camera move over the rendered scene
(zoom + drift), a glow that breathes with the music's loudness, a beat
flash, and drifting light motes.  Frames go straight to ffmpeg
(H.264 + AAC, MP4).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np

from .common.wavio import write_wav


def _bilinear(img, xs, ys):
    H, W, _ = img.shape
    x0 = np.clip(np.floor(xs).astype(int), 0, W - 2)
    y0 = np.clip(np.floor(ys).astype(int), 0, H - 2)
    fx = np.clip(xs - x0, 0, 1)[None, :, None]
    fy = np.clip(ys - y0, 0, 1)[:, None, None]
    a = img[y0][:, x0]
    b = img[y0][:, x0 + 1]
    c = img[y0 + 1][:, x0]
    d = img[y0 + 1][:, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def _envelope(audio, sr, fps, n):
    mono = audio.mean(1) if audio.ndim == 2 else audio
    hop = sr / fps
    env = np.array([np.sqrt(np.mean(mono[int(i * hop):int((i + 1) * hop)] ** 2) + 1e-12) for i in range(n)])
    env = env / (env.max() + 1e-9)
    # onsets: rises in a fast envelope above its slow average
    slow = np.convolve(env, np.ones(int(fps)) / int(fps), "same")
    onset = np.clip(env - slow * 1.15, 0, None)
    onset = onset / (onset.max() + 1e-9)
    return env, onset


def make_video(image_rgb, audio, out_path, sr=44100, fps=24, size=(1280, 720), seed=0):
    """image_rgb: uint8 (H, W, 3), rendered somewhat larger than `size`.
    audio: float (n,) or (n, 2).  Writes an MP4 and returns its path."""
    ff = shutil.which("ffmpeg")
    if ff is None:
        raise RuntimeError("ffmpeg is needed to write MP4 files")
    W, H = size
    img = image_rgb.astype(np.float32) / 255.0
    lin = img ** 2.2
    Hs, Ws, _ = img.shape
    dur = len(audio) / sr
    n = int(dur * fps)
    env, onset = _envelope(audio, sr, fps, n)
    rng = np.random.default_rng(seed)
    # light motes: positions drift upward, twinkle with the music
    m = 70
    mx, my = rng.random(m), rng.random(m)
    vx, vy = rng.normal(0, 0.004, m), -rng.uniform(0.006, 0.02, m)
    ms = rng.uniform(1.0, 3.0, m)
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    yy = np.linspace(-1, 1, H)[:, None]
    xx = np.linspace(-1, 1, W)[None, :]
    vign = (1 - 0.35 * (xx ** 2 + yy ** 2) ** 1.2)[..., None].astype(np.float32)
    pan_dir = rng.uniform(-1, 1, 2)
    tmp = tempfile.mkdtemp(prefix="lia_vid_")
    wav = os.path.join(tmp, "a.wav")
    write_wav(wav, audio, sr)
    cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-", "-i", wav, "-c:v", "libx264", "-preset", "medium", "-crf", "19",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i in range(n):
            t = i / max(n - 1, 1)
            ease = 0.5 - 0.5 * np.cos(np.pi * t)
            zoom = 1.0 + 0.12 * ease + 0.006 * env[i]
            cw, ch = Ws / zoom, Hs / zoom
            cx = Ws / 2 + pan_dir[0] * (Ws - cw) * 0.45 * (ease - 0.5)
            cy = Hs / 2 + pan_dir[1] * (Hs - ch) * 0.45 * (ease - 0.5)
            xs = cx - cw / 2 + (np.arange(W) + 0.5) / W * cw
            ys = cy - ch / 2 + (np.arange(H) + 0.5) / H * ch
            f = _bilinear(lin, xs, ys)
            # breathe with loudness, flash a little on beats
            f = f * (0.92 + 0.16 * env[i] + 0.18 * onset[i])
            # motes
            px = ((mx + vx * i / fps) % 1.0) * W
            py = ((my + vy * i / fps) % 1.0) * H
            tw = 0.5 + 0.5 * np.sin(i * 0.21 + np.arange(m) * 1.7)
            for k in range(m):
                r = ms[k] * (1 + env[i])
                x0, x1 = int(max(px[k] - 4 * r, 0)), int(min(px[k] + 4 * r + 1, W))
                y0, y1 = int(max(py[k] - 4 * r, 0)), int(min(py[k] + 4 * r + 1, H))
                if x1 <= x0 or y1 <= y0:
                    continue
                d2 = (gx[y0:y1, x0:x1] - px[k]) ** 2 + (gy[y0:y1, x0:x1] - py[k]) ** 2
                f[y0:y1, x0:x1] += (np.exp(-d2 / (r * r)) * 0.25 * tw[k] * (0.4 + env[i]))[..., None] * np.array([1.0, 0.92, 0.8], np.float32)
            f = f * vign
            fade = min(1.0, i / (fps * 1.2), (n - 1 - i) / (fps * 1.5))
            f = np.clip(f * fade, 0, 1) ** (1 / 2.2)
            proc.stdin.write((f * 255 + 0.5).astype(np.uint8).tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
        shutil.rmtree(tmp, ignore_errors=True)
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed to write the video")
    return out_path
