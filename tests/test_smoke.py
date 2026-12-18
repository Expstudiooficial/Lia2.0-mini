import unittest

import numpy as np

from lia_mini.image import generate
from lia_mini.music.engine import compose, render


class Smoke(unittest.TestCase):
    def test_image_is_deterministic_and_nonflat(self):
        a = generate("calm lake at sunset", seed=3, size=(160, 90), quality="draft")
        b = generate("calm lake at sunset", seed=3, size=(160, 90), quality="draft")
        self.assertTrue((a.rgb == b.rgb).all())
        self.assertGreater(a.rgb.std(), 10)

    def test_scene_families(self):
        for p in ("neon city at night", "ringed planet in space", "mandala"):
            self.assertEqual(generate(p, seed=1, size=(96, 54), quality="draft").rgb.shape[2], 3)

    def test_characters_and_styles(self):
        for p in ("portrait of a woman with long brown hair", "anime man in a blue shirt", "painted portrait of a man"):
            r = generate(p, seed=2, size=(96, 120), quality="draft")
            self.assertEqual(r.look.scene, "character")
            self.assertGreater(r.rgb.std(), 8)

    def test_clothing_not_mistaken_for_space(self):
        self.assertEqual(generate("a man in black pants", seed=1, size=(64, 80), quality="draft").look.scene, "character")

    def test_unknown_prompt_warns(self):
        r = generate("a cat on a sofa", seed=1, size=(64, 36), quality="draft")
        self.assertFalse(r.meta["understood"])
        self.assertIn("NOT what you asked for", r.explanation)

    def test_music(self):
        ev, bpm, total = compose("piano", "A", 2, 1)
        a = render(ev, total, 1)
        self.assertEqual(a.shape[1], 2)
        self.assertLessEqual(np.abs(a).max(), 0.9)


    def test_template_catalog_is_large_and_unique(self):
        from lia_mini.image.catalog import templates, unique_check
        import collections
        n, dup = unique_check()
        self.assertGreaterEqual(n, 10000)
        self.assertEqual(dup, [])
        T = templates()
        self.assertEqual(len({p for _, _, p, _ in T}), n)
        per = collections.Counter(c for _, c, _, _ in T)
        self.assertGreaterEqual(len(per), 20)
        self.assertEqual(len(set(per.values())), 1)      # perfectly balanced

    def test_arranger_variety_and_instruments(self):
        from lia_mini.music.arranger import STYLES, plan
        from lia_mini.music import instruments as I
        sigs = {(A.mode, tuple(A.prog), A.groove, A.comp, A.lead, A.bpm) for st in STYLES for A in [plan(st, s) for s in range(6)]}
        self.assertGreater(len(sigs), 80)
        for nm in ("guitar", "flute", "violin", "epiano", "marimba", "brass", "choir"):
            x = getattr(I, nm)(62, 0.4, 0.7)
            self.assertTrue(np.isfinite(x).all() and np.abs(x).max() > 0.01)
        from lia_mini.music.engine import make
        a, _ = make("folk", "G", 4, 2)
        self.assertLessEqual(np.abs(a).max(), 0.9)

    def test_unified_model_understands_requests(self):
        from lia_mini.studio import understand
        r = understand("a sad song about rain with luna singing and a music video")
        self.assertEqual(r.wants, {"song", "video"})
        self.assertEqual(r.mood, "sad")
        self.assertEqual(understand("chill lofi beat with a picture of a neon city").wants, {"music", "image"})
        self.assertEqual(understand('say "hello there" in the aria voice').voice, "aria")
        self.assertIn("speech", understand('say "hello there"').wants)
        self.assertEqual(understand("draw a snowy forest").wants, {"image"})
        from lia_mini.lyrics import write
        self.assertGreaterEqual(len(write(["rain"], "sad", 12, 1)), 12)

    def test_voice_speak_and_g2p(self):
        from lia_mini.voice import speak
        from lia_mini.voice.g2p import word_phones
        self.assertEqual(word_phones("cat"), ["K", "AE1", "T"])
        self.assertTrue(word_phones("blorptastic"))   # rule fallback, no crash
        x = speak("Hello there, 42 times?", "luna")
        self.assertGreater(len(x), 44100)
        self.assertLessEqual(np.abs(x).max(), 0.9)
        self.assertGreater(np.sqrt(np.mean(x ** 2)), 0.02)

    def test_voice_sing(self):
        from lia_mini.voice import sing
        x = sing("la la love", [(60, 1), (64, 1), (67, 2)], "nova", bpm=120)
        self.assertGreater(len(x), 44100)
        self.assertTrue(np.isfinite(x).all())



    def test_chat_commands(self):
        import io
        from contextlib import redirect_stdout
        from lia_mini.chat import Chat
        c = Chat()
        c.autoplay = False
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertTrue(c.handle("/as nova"))
            self.assertTrue(c.handle("/nonsense"))
            self.assertTrue(c.handle("/help"))
            self.assertFalse(c.handle("/quit"))
        self.assertEqual(c.voice, "nova")
        self.assertIn("/music", buf.getvalue())

    def test_neural_singing(self):
        from lia_mini.voice import neural
        if not neural.available():
            self.skipTest("kokoro-onnx not installed")
        from lia_mini.voice.sing import sing
        y = sing("hello world", [(64, 1), (67, 2)], "luna", bpm=100, t_start=0.2)
        self.assertTrue(np.isfinite(y).all())
        self.assertGreater(np.abs(y).max(), 0.1)

if __name__ == "__main__":
    unittest.main()
