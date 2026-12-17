"""Offline checks for source-time camera motion and optional face tracking."""
import unittest
from unittest.mock import patch

import numpy as np

from peggy_camera import Camera


def beat(at=2., effect="impact"):
    return {"start": at, "effect": effect}


def face(cx=.4, cy=.3, width=.4, height=.3):
    # Pixel coordinates in a 160 x 320 detector input.
    values = [cx - width/2, cy - height/2, width, height, cx - .05, cy, cx + .05, cy]
    return np.array([*np.multiply(values, (160, 320) * 4), *([0.] * 6), .98], np.float32)


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((320, 160, 3), 32, np.uint8)

    def tracked(self, *detections):
        with patch("peggy_camera.cv.FaceDetectorYN") as model:
            detector = model.create.return_value
            detector.detect.side_effect = [(1, np.stack(rows) if rows else None) for rows in detections]
            return Camera([beat()], face_model="mock.onnx")

    def test_caption_only_absolute_timing_and_easing(self):
        for effect in ("impact", "beam", "flash"):
            with self.subTest(effect=effect):
                cam = Camera([beat(20., effect)], max_zoom=1.06)
                times = (19., 19.75, 20., 20.22, 21., 22.)
                results = [cam.step(self.frame, t) for t in times]
                self.assertTrue(all(e is None and 0 <= p <= 1 and 1 <= z <= 1.06
                                    and 0 <= x <= 1 and 0 <= y <= 1 for e, p, z, x, y in results))
                _, pulses, zooms, _, _ = zip(*results)
                self.assertGreater(pulses[2], pulses[3])
                self.assertEqual(pulses[4], 0.)
                self.assertEqual(zooms[0], 1.)
                self.assertTrue(zooms[0] < zooms[1] < zooms[2] < zooms[3] > zooms[4] > zooms[5])
                self.assertEqual(zooms[-1], 1.)
                self.assertEqual(results[2], cam.step(self.frame, 20.))
        self.assertTrue((self.frame == 32).all())

    def test_glide_and_overlapping_effects(self):
        self.assertEqual(Camera([beat(effect="glide")]).step(self.frame, 2.)[1:3], (0., 1.))
        cam = Camera([beat(3.), beat(), beat(), beat(effect="flash")])
        self.assertEqual(cam.step(self.frame, 2.)[1], 1.)
        self.assertEqual(cam.step(self.frame, 2.22)[2], 1.09)
        self.assertEqual(Camera([beat()], max_zoom=1.).step(self.frame, 2.)[2], 1.)
        for invalid in (.9, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Camera([], max_zoom=invalid)

    def test_split_screen_without_model(self):
        for axis in (0, 1):
            frame = self.frame.copy()
            frame.swapaxes(0, axis)[frame.shape[axis] // 2:] = 160
            self.assertEqual(Camera([beat()]).step(frame, 2.)[2], 1.)

    def test_eyes_are_normalized_and_anchor_is_steadier(self):
        cam = self.tracked([face()], [face(.43)], [], [])
        eyes, _, _, x0, y0 = cam.step(self.frame, 2.)
        np.testing.assert_allclose(eyes, [.35, .3, .45, .3, .4, .3])
        np.testing.assert_allclose([x0, y0], [.4, .3])
        moved, _, _, x1, _ = cam.step(self.frame, 2.04)
        self.assertTrue(0 < x1 - x0 < moved[0] - eyes[0] < .03)
        self.assertEqual(moved, cam.step(self.frame, 2.08)[0])
        self.assertIsNone(cam.step(self.frame, 2.24)[0])

    def test_no_push_on_groups_or_extreme_closeups(self):
        cam = self.tracked([face(.25), face(.75)], [face(.75)])
        self.assertEqual(cam.step(self.frame, 2.)[:3], (None, 1., 1.))
        self.assertEqual(cam.step(self.frame, 2.04)[2], 1.)
        tight = self.tracked([face(width=.9)])
        self.assertEqual(tight.step(self.frame, 2.)[2], 1.)

    def test_brief_dropout_keeps_anchor_then_reacquires(self):
        cam = self.tracked([face()], [], [face(.42)], [], [face(.58)])
        initial = cam.step(self.frame, 2.)
        missed = cam.step(self.frame, 2.04)
        self.assertEqual(initial[0], missed[0])
        self.assertEqual(initial[3:], missed[3:])
        self.assertGreater(cam.step(self.frame, 2.08)[0][0], initial[0][0])
        self.assertIsNone(cam.step(self.frame, 2.32)[0])
        self.assertAlmostEqual(cam.step(self.frame, 2.36)[0][0], .53)

    def test_invalid_input_does_not_advance_camera(self):
        cam = Camera([beat()])
        with self.assertRaises(ValueError):
            cam.step(self.frame, float("nan"))
        with self.assertRaises(ValueError):
            cam.step(self.frame[:, :, 0], 2.)
        with self.assertRaises(ValueError):
            Camera([beat(float("inf"))])
        self.assertEqual(cam.step(self.frame, 2.)[1], 1.)

    def test_cut_discards_old_eyes_and_motion(self):
        cam = self.tracked([face()], [face(.72)])
        self.assertGreater(cam.step(self.frame, 2.)[2], 1.)
        eyes, pulse, zoom, x, _ = cam.step(255 - self.frame, 2.04)
        self.assertEqual((pulse, zoom), (0., 1.))
        self.assertAlmostEqual(x, .72)
        self.assertAlmostEqual(eyes[0], .67)


if __name__ == "__main__":
    unittest.main()
