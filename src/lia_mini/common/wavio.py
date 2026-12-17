"""WAV writer/reader using only the standard library and numpy."""
import wave

import numpy as np


def write_wav(path, audio, sr=44100, bits=16):
    """Write float audio in [-1, 1]. Shape (n,) mono or (n, 2) stereo."""
    a = np.asarray(audio, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    a = np.clip(a, -1.0, 1.0)
    # TPDF dither before quantising keeps quiet reverb tails smooth.
    rng = np.random.default_rng(1)
    if bits == 16:
        lsb = 1 / 32768
        a = a + (rng.random(a.shape) - rng.random(a.shape)) * lsb
        data = np.clip(np.round(a * 32767), -32768, 32767).astype("<i2")
    elif bits == 24:
        q = np.clip(np.round(a * 8388607), -8388608, 8388607).astype("<i4")
        data = np.frombuffer(q.tobytes(), dtype=np.uint8).reshape(-1, 4)[:, :3]
    else:
        raise ValueError("bits must be 16 or 24")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(a.shape[1])
        w.setsampwidth(bits // 8)
        w.setframerate(int(sr))
        w.writeframes(data.tobytes())
    return path


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        n, ch, sw, sr = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError("only 16-bit reading supported")
    a = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768
    return (a.reshape(-1, ch) if ch > 1 else a), sr
