"""Optional neural voice backend (NOT code-only).

The physical V-1 voice is clear, but no code-only voice can match Gemini
Live or ElevenLabs: those are neural networks trained on huge amounts of
recorded speech, and the realism comes from that training.  For people who
want that level of realism, Lia can use **Kokoro-82M**, a small open-source
neural text-to-speech model (Apache-2.0), through the `kokoro-onnx` package.

This backend is optional and clearly separate:
  * nothing here is used unless `kokoro-onnx` is installed and the model
    files are present (see `setup()`), or engine="neural" is asked for;
  * the default code-only engine stays untouched.

Set-up (about 340 MB of model files):
    pip install kokoro-onnx
    python -m lia_mini voice-setup
"""
from __future__ import annotations

import os
import urllib.request

import numpy as np

MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"

# Lia's voice names -> Kokoro speakers
SPEAKER = {"luna": "af_heart", "aria": "af_bella", "nova": "am_michael", "orion": "am_onyx", "kid": "af_sky"}

_MODEL = None


def model_dir() -> str:
    return os.environ.get("LIA_KOKORO_DIR", os.path.join(os.path.expanduser("~"), ".cache", "lia_mini", "kokoro"))


def _paths():
    d = model_dir()
    return os.path.join(d, "kokoro-v1.0.onnx"), os.path.join(d, "voices-v1.0.bin")


def available() -> bool:
    try:
        import kokoro_onnx  # noqa: F401
    except Exception:
        return False
    return all(os.path.exists(p) for p in _paths())


def setup(verbose=True):
    """Download the Kokoro model files into model_dir()."""
    os.makedirs(model_dir(), exist_ok=True)
    for url, path in zip((MODEL_URL, VOICES_URL), _paths()):
        if not os.path.exists(path):
            if verbose:
                print("downloading", url)
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)
    return model_dir()


def _load():
    global _MODEL
    if _MODEL is None:
        from kokoro_onnx import Kokoro
        _MODEL = Kokoro(*_paths())
    return _MODEL


def speak_neural(text: str, voice: str = "luna", speed: float = 1.0, sr_out: int = 44100):
    """Neural speech, resampled to `sr_out`, peak-normalised like V-1."""
    k = _load()
    spk = SPEAKER.get(voice, voice)
    samples, sr = k.create(text, voice=spk, speed=speed, lang="en-us")
    x = np.asarray(samples, dtype=np.float64)
    if sr != sr_out:
        n = int(len(x) * sr_out / sr)
        X = np.fft.rfft(x)
        Y = np.zeros(n // 2 + 1, complex)
        m = min(len(X), len(Y))
        Y[:m] = X[:m]
        x = np.fft.irfft(Y, n) * (n / len(samples))
    peak = np.abs(x).max() + 1e-9
    return x / peak * 0.89
