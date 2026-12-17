"""Image-only regression tests for the Peggy finishing pass."""
import unittest

import cv2 as cv
import numpy as np

from peggy_look import finish_frame


def gray(frame):
    return cv.cvtColor(frame, cv.COLOR_BGR2GRAY)


class PeggyLookTests(unittest.TestCase):
    def test_native_and_span_frames_are_repeatable_and_inputs_unchanged(self):
        rng = np.random.default_rng(12)
        for h, w in ((1, 1), (53, 95), (115, 49)):
            # Cropping an aperture out of a larger frame leaves a strided view.
            source = rng.integers(0, 256, (h, w + 6, 3), dtype=np.uint8)[:, 3:-3]
            original = source.copy()
            for scale in (1, 2):
                with self.subTest(shape=(h, w), scale=scale):
                    sr = cv.resize(gray(source), (w * scale, h * scale))
                    saved = sr.copy()
                    frame = finish_frame(source, sr)
                    self.assertEqual(frame.shape, (*sr.shape, 3))
                    self.assertEqual(frame.dtype, np.uint8)
                    np.testing.assert_array_equal(frame, finish_frame(source, sr))
                    np.testing.assert_array_equal(source, original)
                    np.testing.assert_array_equal(sr, saved)

    def test_curve_cools_shadows_and_retains_bright_tones(self):
        def center(level, pulse=0):
            bgr = np.full((100, 100, 3), level, np.uint8)
            return finish_frame(bgr, gray(bgr), pulse=pulse)[38, 50]

        blue, green, red = center(32)
        self.assertGreater(blue, green)
        self.assertGreater(green, red)
        self.assertLess(green, 32)
        lift = center(140, 1).astype(int) - center(140)
        self.assertTrue(np.all((3 <= lift) & (lift <= 5)))
        self.assertGreater(center(255).mean(), center(240).mean())
        self.assertLess(center(255).mean(), 255)

    def test_skin_smoothing_spares_both_eyes(self):
        source = np.full((180, 360, 3), (85, 126, 159), np.uint8)
        sr = cv.resize(gray(source), (720, 360))
        # Simulate low-contrast fine texture present only in the restored plane.
        sr[:, ::2] += 3
        sr[:, 1::2] -= 3
        plain = gray(finish_frame(source, sr))
        eyes = np.array([.35, .40, .65, .40, .63, .84])
        tracked = gray(finish_frame(source, sr, eyes))
        for x in (252, 468):
            area = np.s_[138:150, x - 12:x + 12]
            self.assertLess(plain[area].std(), sr[area].std())
            self.assertGreater(tracked[area].std(), plain[area].std() + 1)
            self.assertGreater(tracked[area].mean(), plain[area].mean() + 1)
        np.testing.assert_array_equal(tracked[240:], plain[240:])

    def test_strong_edges_have_bounded_overshoot(self):
        source = np.full((180, 360, 3), 44, np.uint8)
        source[:, 180:] = 181
        for scale in (1, 2):
            sr = cv.resize(gray(source), (360 * scale, 180 * scale),
                           interpolation=cv.INTER_NEAREST)
            row = gray(finish_frame(source, sr))[72 * scale].astype(int)
            dark = row[162 * scale:180 * scale]
            bright = row[180 * scale:198 * scale]
            self.assertLessEqual(dark[0] - dark.min(), 6)
            self.assertLessEqual(bright.max() - bright[-1], 6)
            self.assertGreater(bright.min() - dark.max(), 140)

    def test_invalid_inputs(self):
        bgr = np.zeros((8, 10, 3), np.uint8)
        y = gray(bgr)
        for source, luma in ((bgr[:0], y[:0]), (y, y), (bgr, y[:, :-1]),
                             (bgr, bgr), (bgr.astype(float), y), (bgr, y.astype(float))):
            with self.assertRaises(ValueError):
                finish_frame(source, luma)
        for eyes in ((.2, .5), (.2, .5, .5, .5, 0, .1), (.2, np.nan, .5, .5, .1, .1)):
            with self.assertRaises(ValueError):
                finish_frame(bgr, y, eyes)
        with self.assertRaises(ValueError):
            finish_frame(bgr, y, pulse=np.inf)


if __name__ == "__main__":
    unittest.main()
