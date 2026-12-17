import argparse


def main():
    ap = argparse.ArgumentParser(prog="lia_mini")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("image", help="text -> PNG (PX-1)")
    i.add_argument("prompt")
    i.add_argument("-o", "--out", default="out.png")
    i.add_argument("--seed", type=int)
    i.add_argument("--size", default="1280x720")
    i.add_argument("--quality", choices=["draft", "standard", "high"], default="standard")
    m = sub.add_parser("music", help="compose + synthesize WAV (M-1)")
    m.add_argument("-o", "--out", default="out.wav")
    m.add_argument("--style", choices=["piano", "lofi", "cinematic", "happy"], default="piano")
    m.add_argument("--key", default="A")
    m.add_argument("--bars", type=int, default=16)
    m.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "image":
        from .image import generate
        w, h = (int(x) for x in a.size.lower().split("x"))
        r = generate(a.prompt, a.seed, (w, h), a.quality)
        r.save(a.out)
        print(r.explanation, f"\nsaved {a.out} in {r.seconds:.1f}s")
    else:
        from .music import make
        from .common.wavio import write_wav
        audio, bpm = make(a.style, a.key, a.bars, a.seed)
        write_wav(a.out, audio)
        print(f"saved {a.out} ({len(audio) / 44100:.0f}s, {bpm} bpm)")


main()
