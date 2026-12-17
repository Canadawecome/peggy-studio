"""Offline regression checks for the local Peggy renderer."""
import unittest

import numpy as np

from peggy_titles import PeggyTitles


def cue(text="TEST WORD", **kwargs):
    return dict(dict(text=text, start=30., end=32., color="#FF3046"), **kwargs)


class PeggyTitlesTests(unittest.TestCase):
    def test_word_timing_is_absolute_and_seekable(self):
        words = [dict(text="YES", start=30.12, end=30.52),
                 dict(text="YES", start=31.40, end=31.85)]
        paint = PeggyTitles(360, 640, [cue("YES YES", words=words)])
        frame = np.zeros((640, 360, 3), np.uint8)
        first = paint.draw(frame, 30.88)
        last = paint.draw(frame, 31.67)
        self.assertGreater(first[:, :180, 2].max(), 180)
        self.assertLess(first[:, 200:].max(), 70)
        self.assertGreater(last[:, 200:, 2].max(), 180)
        np.testing.assert_array_equal(first, paint.draw(frame, 30.88))
        self.assertIs(paint.draw(frame, 32.), frame)
        self.assertIs(paint.draw(frame, 29.9), frame)
        self.assertFalse(frame.any())

    def test_two_lines_retain_separate_colors_and_accents(self):
        frame = np.zeros((360, 640, 3), np.uint8)
        two = PeggyTitles(640, 360, [
            cue("ĐỪNG QUÊN", slot="upper", y=.5),
            cue("ƯỚC MƠ", slot="lower", y=.5, color="#43EDFF"),
        ])
        stamped = two.draw(frame, 31.6).astype(int)
        contrast = stamped[:, :, 2] - stamped[:, :, 0]
        red = np.where(contrast > 110)[0]
        blue = np.where(contrast < -110)[0]
        self.assertTrue(red.size and blue.size)
        self.assertLess(red.max(), blue.min())

    def test_effects_render_inside_portrait_and_landscape(self):
        for w, h in ((640, 360), (360, 640)):
            frame = np.zeros((h, w, 3), np.uint8)
            results = set()
            for effect in ("glide", "flash", "impact", "beam"):
                paint = PeggyTitles(w, h, [cue("WHAT A SURPRISE!", effect=effect)])
                image = paint.draw(frame, 31.46)
                self.assertGreater(image.max(), 150)
                self.assertFalse(image[:, [0, -1]].max() > 140)
                results.add(image.tobytes())
            self.assertEqual(len(results), 4)
            self.assertFalse(frame.any())

    def test_blank_or_invalid_cue(self):
        frame = np.zeros((192, 108, 3), np.uint8)
        self.assertIs(PeggyTitles(108, 192, [cue(" ")]).draw(frame, 31), frame)
        for invalid in (cue(end=29), cue(color="blue"), cue(slot="left"), cue(effect="invalid")):
            with self.assertRaises(ValueError):
                PeggyTitles(108, 192, [invalid])


if __name__ == "__main__":
    unittest.main()
