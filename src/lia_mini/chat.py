"""Lia 2.0 mini terminal chat.

    python lia.py            (sets everything up the first time)
    python -m lia_mini chat

Type a slash command, or just say what you want and Lia works it out.
"""
from __future__ import annotations

import os
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback

VOICES = ["luna", "aria", "nova", "orion", "kid"]
QUALITIES = ["draft", "standard", "high"]

if os.name == "nt":
    os.system("")          # turn on ANSI colours in the Windows console
_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(code, s):
    return f"\033[{code}m{s}\033[0m" if _COLOR else s


def pink(s): return _c("38;5;213", s)
def cyan(s): return _c("38;5;117", s)
def dim(s): return _c("2", s)
def bold(s): return _c("1", s)
def red(s): return _c("38;5;203", s)
def green(s): return _c("38;5;120", s)


BANNER = r"""
   _      _          ___   ___          _       _
  | |    (_) __ _   |_  ) / _ \   _ __ (_) _ _ (_)
  | |__  | |/ _` |   / / | (_) | | '  \| || ' \| |
  |____| |_|\__,_|  /___| \___/  |_|_|_|_||_||_|_|
"""

HELP = f"""
  {bold('/image')} <what to draw>      a picture, computed pixel by pixel
  {bold('/music')} <mood or style>     an instrumental track (piano, lofi, rock, edm, jazz...)
  {bold('/voice')} <text>              Luna (or another voice) says it, no music
  {bold('/song')}  <what about>         a full song: lyrics written + sung + music
  {bold('/video')} <what about>         a song + matching picture -> MP4 music video
  {dim('or just type anything')}          Lia works out what you want

  {bold('/as')} luna|aria|nova|orion|kid   pick the voice        {bold('/voices')}  list them
  {bold('/quality')} draft|standard|high   image quality         {bold('/seed')} N   repeatable results
  {bold('/play')}   play the last sound          {bold('/open')}  open the last file
  {bold('/autoplay')} on|off                     {bold('/out')} <folder>  where files go
  {bold('/help')}   this list                    {bold('/quit')}  bye
"""


class Player:
    def __init__(self):
        sysname = platform.system()
        self.cmd = None
        if sysname == "Darwin" and shutil.which("afplay"):
            self.cmd = ["afplay"]
        elif sysname == "Windows":
            self.cmd = "winsound"
        else:
            for c in (["paplay"], ["aplay", "-q"], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]):
                if shutil.which(c[0]):
                    self.cmd = c
                    break
        self.proc = None

    def play(self, path):
        if not self.cmd or not path:
            return False
        self.stop()
        if self.cmd == "winsound":
            import winsound
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            self.proc = subprocess.Popen(self.cmd + [path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        self.proc = None


def open_file(path):
    try:
        if platform.system() == "Darwin":
            subprocess.Popen(["open", path])
        elif platform.system() == "Windows":
            os.startfile(path)  # noqa: S606
        elif shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            return False
        return True
    except Exception:
        return False


class Chat:
    def __init__(self):
        self.voice = "luna"
        self.quality = "standard"
        self.seed = None
        self.out = "lia_out"
        self.player = Player()
        self.autoplay = self.player.cmd is not None
        self.last_audio = None
        self.last_file = None

    # -- helpers ------------------------------------------------------------
    def say(self, msg):
        print(pink("lia ›"), msg)

    def _seed(self):
        return self.seed if self.seed is not None else random.randint(0, 99999)

    def _done(self, files, t0):
        for k, v in files.items():
            print("   ", cyan(f"{k:7s}"), v)
            if v.endswith(".wav"):
                self.last_audio = v
            if not v.endswith(".txt"):
                self.last_file = v
        print("   ", dim(f"took {time.time() - t0:.0f}s"))
        if "lyrics" in files:
            print()
            with open(files["lyrics"]) as f:
                for line in f:
                    print("     ", _c("3", line.rstrip()))
            print()
        if self.autoplay and self.last_audio and any(v.endswith(".wav") for v in files.values()):
            self.player.play(self.last_audio)

    def _create(self, prompt, wants, note):
        from .studio import create
        self.say(note)
        t0 = time.time()
        res = create(prompt, self.out, self._seed(), quality=self.quality, wants=wants, voice=self.voice,
                     name=f"lia_{time.strftime('%H%M%S')}")
        expl = res.pop("explanation")
        print("   ", dim(expl))
        self._done(res, t0)

    # -- commands -----------------------------------------------------------
    def image(self, arg):
        if not arg:
            return self.say("what should I draw?  e.g. /image a red fox in a snowy forest")
        self._create(arg, {"image"}, f"painting {bold(arg)} pixel by pixel...")

    def music(self, arg):
        self._create(arg or "chill music", {"music"}, f"composing {bold(arg or 'something chill')}...")

    def song(self, arg):
        self._create(arg or "a happy song", {"song"},
                     f"writing lyrics, composing and singing ({self.voice})... this takes a minute or two")

    def video(self, arg):
        if not shutil.which("ffmpeg"):
            return self.say(red("/video needs ffmpeg installed (https://ffmpeg.org) - everything else works without it"))
        self._create(arg or "a happy song", {"song", "video"},
                     "making a song, painting its scene and rendering the MP4... a few minutes")

    def speak(self, arg):
        if not arg:
            return self.say("what should I say?  e.g. /voice Hi, I'm Luna!")
        from .common.wavio import write_wav
        from .voice import speak
        t0 = time.time()
        self.say(f"{self.voice} is speaking...")
        os.makedirs(self.out, exist_ok=True)
        path = os.path.join(self.out, f"voice_{time.strftime('%H%M%S')}.wav")
        write_wav(path, speak(arg, self.voice, self._seed() % 1000))
        self._done({"speech": path}, t0)

    def handle(self, line):
        line = line.strip()
        if not line:
            return True
        if not line.startswith("/"):
            from .studio import understand
            r = understand(line)
            self._create(line, None, f"on it: {', '.join(sorted(r.wants))}...")
            return True
        cmd, _, arg = line.partition(" ")
        cmd, arg = cmd.lower(), arg.strip()
        table = {"/image": self.image, "/img": self.image, "/music": self.music, "/voice": self.speak,
                 "/say": self.speak, "/speak": self.speak, "/song": self.song, "/sing": self.song,
                 "/video": self.video, "/create": lambda a: self.handle(a or "a happy song")}
        if cmd in table:
            table[cmd](arg)
        elif cmd in ("/quit", "/exit", "/bye", "/q"):
            self.player.stop()
            self.say("bye! everything you made is in " + os.path.abspath(self.out))
            return False
        elif cmd in ("/help", "/?", "/h"):
            print(HELP)
        elif cmd == "/voices":
            from .voice import neural
            eng = "neural (Kokoro)" if neural.available() else "code-only V-1"
            self.say(f"voices: {', '.join(VOICES)}  (now: {bold(self.voice)}, engine: {eng})")
        elif cmd == "/as":
            if arg.lower() in VOICES:
                self.voice = arg.lower()
                self.say(f"ok, I'm {bold(self.voice)} now")
            else:
                self.say("pick one of: " + ", ".join(VOICES))
        elif cmd == "/quality":
            if arg in QUALITIES:
                self.quality = arg
                self.say(f"image quality: {arg}")
            else:
                self.say("draft (fast), standard, or high (slow, best)")
        elif cmd == "/seed":
            self.seed = int(arg) if arg.isdigit() else None
            self.say(f"seed {self.seed}" if self.seed is not None else "random seeds again")
        elif cmd == "/out":
            self.out = arg or "lia_out"
            self.say(f"saving to {os.path.abspath(self.out)}")
        elif cmd == "/play":
            if not self.player.play(self.last_audio):
                self.say("nothing to play yet" if not self.last_audio else "no audio player found; open " + self.last_audio)
        elif cmd == "/stop":
            self.player.stop()
        elif cmd == "/open":
            if not self.last_file or not open_file(self.last_file):
                self.say("nothing to open yet" if not self.last_file else "open it yourself: " + self.last_file)
        elif cmd == "/autoplay":
            self.autoplay = arg.lower() not in ("off", "0", "no")
            self.say(f"autoplay {'on' if self.autoplay else 'off'}")
        else:
            self.say(f"I don't know {cmd}. type {bold('/help')}")
        return True


def main():
    from .voice import neural
    print(pink(BANNER))
    eng = green("neural voice ready") if neural.available() else dim("code-only voice (pip install kokoro-onnx for the neural one)")
    print(f"  images · music · voice · songs · music videos   |   {eng}")
    print(dim("  type /help for commands, /quit to leave\n"))
    chat = Chat()
    chat.say("hi! I'm Lia. what do you want to make?")
    while True:
        try:
            line = input(cyan("you › "))
        except (EOFError, KeyboardInterrupt):
            print()
            break
        try:
            if not chat.handle(line):
                break
        except KeyboardInterrupt:
            chat.say("stopped.")
        except Exception as e:      # keep the chat alive
            chat.say(red(f"something went wrong: {e}"))
            if os.environ.get("LIA_DEBUG"):
                traceback.print_exc()
    chat.player.stop()


if __name__ == "__main__":
    main()
