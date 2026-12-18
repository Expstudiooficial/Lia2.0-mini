import argparse


def main():
    ap = argparse.ArgumentParser(prog="lia_mini")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("image", help="text -> PNG (PX-1)")
    i.add_argument("prompt", nargs="?", default="")
    i.add_argument("--template", type=int, help="render recipe N from the 1000+ template catalog")
    i.add_argument("-o", "--out", default="out.png")
    i.add_argument("--seed", type=int)
    i.add_argument("--size", default="1280x720")
    i.add_argument("--quality", choices=["draft", "standard", "high"], default="standard")
    m = sub.add_parser("music", help="compose + synthesize WAV (M-1)")
    m.add_argument("-o", "--out", default="out.wav")
    m.add_argument("--style", default="piano", help="piano lofi cinematic happy ballad folk ambient jazz rock edm hiphop synthwave reggae bossa classical orchestral")
    m.add_argument("--key", default="A")
    m.add_argument("--bars", type=int, default=16)
    m.add_argument("--seed", type=int, default=1)
    v = sub.add_parser("speak", help="text -> speech WAV (V-1)")
    v.add_argument("text")
    v.add_argument("-o", "--out", default="speech.wav")
    v.add_argument("--voice", default="luna")
    v.add_argument("--rate", type=float)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--engine", choices=["auto", "code", "neural"], default=None,
                   help="auto (default) = neural Kokoro voice when installed; code = physical voice")
    sub.add_parser("voice-setup", help="check the neural voice model (bundled; downloads only if missing)")
    s = sub.add_parser("song", help="lyrics -> full song with sung vocal (M-1 + V-1)")
    s.add_argument("lyrics", help="lines separated by '/' or newlines")
    s.add_argument("-o", "--out", default="song.wav")
    s.add_argument("--voice", default="luna")
    s.add_argument("--style", default="piano")
    s.add_argument("--key", default="C")
    s.add_argument("--seed", type=int, default=1)
    sub.add_parser("chat", help="interactive chat: /image /music /voice /song /video")
    c = sub.add_parser("create", help="ONE model: any mix of image, music, speech, sung song and MP4 video from a prompt")
    c.add_argument("prompt")
    c.add_argument("-o", "--out-dir", default="lia_out")
    c.add_argument("--seed", type=int)
    c.add_argument("--quality", choices=["draft", "standard", "high"], default="standard")
    a = ap.parse_args()
    if a.cmd == "chat":
        from .chat import main as chat_main
        chat_main()
    elif a.cmd == "image":
        from .image import generate
        w, h = (int(x) for x in a.size.lower().split("x"))
        if a.template is not None:
            from .image.catalog import templates
            T = templates()
            _, _, a.prompt, s0 = T[a.template % len(T)]
            a.seed = s0 if a.seed is None else a.seed
            print(f"template {a.template % len(T)} of {len(T)}: {a.prompt}")
        r = generate(a.prompt, a.seed, (w, h), a.quality)
        r.save(a.out)
        print(r.explanation, f"\nsaved {a.out} in {r.seconds:.1f}s")
    elif a.cmd == "create":
        from .studio import create
        res = create(a.prompt, a.out_dir, a.seed, quality=a.quality)
        print(res.pop("explanation"))
        for k, v in res.items():
            print(f"  {k}: {v}")
    elif a.cmd == "voice-setup":
        from .voice import neural
        print("installed to", neural.setup())
        print("neural voice ready" if neural.available() else "also run: pip install kokoro-onnx")
    elif a.cmd == "speak":
        from .voice import speak
        from .common.wavio import write_wav
        audio = speak(a.text, a.voice, a.seed, a.rate, a.engine)
        write_wav(a.out, audio)
        print(f"saved {a.out} ({len(audio) / 44100:.1f}s, voice {a.voice})")
    elif a.cmd == "song":
        from .music.song import song
        from .common.wavio import write_wav
        audio, bpm = song(a.lyrics, a.style, a.key, a.voice, a.seed)
        write_wav(a.out, audio)
        print(f"saved {a.out} ({len(audio) / 44100:.0f}s, {bpm} bpm, voice {a.voice})")
    else:
        from .music import make
        from .common.wavio import write_wav
        audio, bpm = make(a.style, a.key, a.bars, a.seed)
        write_wav(a.out, audio)
        print(f"saved {a.out} ({len(audio) / 44100:.0f}s, {bpm} bpm)")


main()
