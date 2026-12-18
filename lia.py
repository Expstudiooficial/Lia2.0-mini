#!/usr/bin/env python3
"""Lia 2.0 mini: one command to set everything up and start chatting.

    python lia.py

First run: makes a private virtual environment (.venv) next to this file,
installs what Lia needs (numpy + the neural voice runtime), checks the voice
model (bundled in the repo; downloaded only if it is missing) and opens the
chat.  Later runs start straight away.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(ROOT, ".venv")
PY = os.path.join(VENV, "Scripts" if os.name == "nt" else "bin", "python.exe" if os.name == "nt" else "python")


def say(msg):
    print(f"\033[38;5;213m[lia setup]\033[0m {msg}" if sys.stdout.isatty() else f"[lia setup] {msg}", flush=True)


def deps_ok():
    try:
        import numpy  # noqa: F401
        import kokoro_onnx  # noqa: F401
        import lia_mini  # noqa: F401
        return True
    except Exception:
        return False


def main():
    if sys.version_info < (3, 10):
        sys.exit("Lia needs Python 3.10 or newer (you have %s)" % sys.version.split()[0])
    sys.path.insert(0, os.path.join(ROOT, "src"))
    if not deps_ok():
        in_our_venv = os.path.abspath(sys.prefix) == os.path.abspath(VENV)
        if not in_our_venv:
            if not os.path.exists(PY):
                say("first run: creating a private Python environment in .venv ...")
                subprocess.check_call([sys.executable, "-m", "venv", VENV])
            if subprocess.call([PY, "-c", "import numpy, kokoro_onnx, lia_mini"], stderr=subprocess.DEVNULL) != 0:
                say("installing Lia and its voice runtime (one time, ~1-2 min) ...")
                subprocess.check_call([PY, "-m", "pip", "install", "-q", "--upgrade", "pip"])
                subprocess.check_call([PY, "-m", "pip", "install", "-q", "-e", ROOT])
            # restart inside the environment
            sys.exit(subprocess.call([PY, os.path.abspath(__file__)] + sys.argv[1:]))
        say("installing Lia and its voice runtime ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", ROOT])
    from lia_mini.voice import neural
    if not neural.available():
        say("getting the neural voice model ...")
        try:
            neural.setup()
        except Exception as e:
            say(f"could not get the neural voice ({e}); using the code-only voice")
    from lia_mini.chat import main as chat
    chat()


if __name__ == "__main__":
    main()
