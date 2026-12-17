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


if __name__ == "__main__":
    unittest.main()
