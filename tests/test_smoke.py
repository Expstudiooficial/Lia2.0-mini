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
        n, dup = unique_check()
        self.assertGreaterEqual(n, 1000)
        self.assertEqual(dup, [])
        self.assertEqual(len({p for _, p, _ in templates()}), n)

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


if __name__ == "__main__":
    unittest.main()
