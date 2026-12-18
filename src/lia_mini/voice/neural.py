"""Optional neural voice backend (NOT code-only).

The physical V-1 voice is clear, but no code-only voice can match Gemini
Live or ElevenLabs: those are neural networks trained on huge amounts of
recorded speech, and the realism comes from that training.  For people who
want that level of realism, Lia can use **Kokoro-82M**, a small open-source
neural text-to-speech model (Apache-2.0), through the `kokoro-onnx` package.

The model comes bundled with Lia mini (voice/data/kokoro: the 8-bit
quantised Kokoro v1.0, 92 MB, plus the 28 MB voice pack), so nothing has to
be downloaded.  Only the runtime is needed:
    pip install kokoro-onnx
If the bundled files are missing (for example a partial clone), `setup()` /
`python -m lia_mini voice-setup` downloads them.

The code-only V-1 voice is still there: engine="code" or LIA_VOICE_ENGINE=code.
"""
from __future__ import annotations

import os
import urllib.request

import numpy as np

MODEL_FILE = "kokoro-v1.0.int8.onnx"
MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/" + MODEL_FILE
VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"

# Lia's voice names -> Kokoro speakers
SPEAKER = {"luna": "af_heart", "aria": "af_bella", "nova": "am_michael", "orion": "am_onyx", "kid": "af_sky"}

_MODEL = None


BUNDLED = os.path.join(os.path.dirname(__file__), "data", "kokoro")
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "lia_mini", "kokoro")


def _complete(d):
    return all(os.path.exists(os.path.join(d, f)) and os.path.getsize(os.path.join(d, f)) > 1_000_000
               for f in (MODEL_FILE, "voices-v1.0.bin"))


def model_dir() -> str:
    """LIA_KOKORO_DIR, else the bundled copy, else the user cache."""
    if os.environ.get("LIA_KOKORO_DIR"):
        return os.environ["LIA_KOKORO_DIR"]
    if _complete(BUNDLED):
        return BUNDLED
    return CACHE


def _paths():
    d = model_dir()
    return os.path.join(d, MODEL_FILE), os.path.join(d, "voices-v1.0.bin")


def available() -> bool:
    try:
        import kokoro_onnx  # noqa: F401
    except Exception:
        return False
    return _complete(model_dir())


def setup(verbose=True):
    """Make sure the Kokoro model files exist (downloads only if missing)."""
    if _complete(model_dir()):
        return model_dir()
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
