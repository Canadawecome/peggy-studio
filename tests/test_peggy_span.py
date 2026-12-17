"""Offline checks for SPAN tiling and runtime selection, using a fake model."""
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import peggy_span


def neighborhood_model(outputs, inputs):
    """Sample distant neighbors so an unpadded tile would have a visible seam."""
    x = inputs["input"]
    padded = np.pad(x, ((0, 0), (0, 0), (20, 20), (20, 20)))
    y = (padded[:, :, :-40, :-40] + padded[:, :, :-40, 40:] +
         padded[:, :, 40:, :-40] + padded[:, :, 40:, 40:]) / 4
    return [y.repeat(2, axis=2).repeat(2, axis=3)]


class SpanTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.model = Path(folder.name) / "model.onnx"
        self.model.write_bytes(b"test model")
        self.ort = Mock()
        self.ort.get_available_providers.return_value = ["CPUExecutionProvider"]
        self.session = self.ort.InferenceSession.return_value
        self.session.get_providers.return_value = ["CPUExecutionProvider"]
        self.session.run.side_effect = neighborhood_model
        for p in (patch.dict(sys.modules, {"onnxruntime": self.ort}),
                  patch.object(peggy_span, "MODEL_SHA256", sha256(b"test model").hexdigest())):
            p.start()
            self.addCleanup(p.stop)

    def test_tiled_matches_full_frame_at_seams_and_edges(self):
        tiled = peggy_span.Span2x(self.model, tile=80)
        full = peggy_span.Span2x(self.model)
        rng = np.random.default_rng(7)
        for h, w in [(1, 1), (1, 95), (80, 80), (81, 79), (95, 131), (157, 93)]:
            with self.subTest(height=h, width=w):
                frame = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
                expected = full(frame)
                self.session.run.reset_mock()
                actual = tiled(frame)
                self.assertEqual(actual.shape, (2 * h, 2 * w))
                self.assertEqual(actual.dtype, np.uint8)
                np.testing.assert_array_equal(actual, expected)
                for call in self.session.run.call_args_list:
                    self.assertLessEqual(max(call.args[1]["input"].shape), 80)

    def test_bgr_to_luma(self):
        engine = peggy_span.Span2x(self.model)
        frame = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
        result = engine(frame.repeat(41, axis=0).repeat(41, axis=1))
        np.testing.assert_array_equal(result[40, 40::82], [29, 150, 76])

    def test_wrong_model_never_reaches_runtime(self):
        self.model.write_bytes(b"broken download")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            peggy_span.Span2x(self.model)
        self.ort.InferenceSession.assert_not_called()

    def test_provider_selection(self):
        self.assertEqual(peggy_span.Span2x(self.model).provider, "CPUExecutionProvider")
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            peggy_span.Span2x(self.model, provider="cuda")
        self.ort.get_available_providers.return_value = ["CPUExecutionProvider", "DmlExecutionProvider"]
        with self.assertRaisesRegex(RuntimeError, "CPUExecutionProvider"):
            peggy_span.Span2x(self.model, provider="dml")
        self.session.get_providers.return_value = ["DmlExecutionProvider", "CPUExecutionProvider"]
        self.assertEqual(peggy_span.Span2x(self.model).provider, "DmlExecutionProvider")
        self.assertEqual(self.ort.InferenceSession.call_args.kwargs["providers"][0],
                         "DmlExecutionProvider")

    def test_invalid_tile_and_input(self):
        with self.assertRaises(ValueError):
            peggy_span.Span2x(self.model, tile=0)
        engine = peggy_span.Span2x(self.model)
        for frame in (np.empty((0, 1, 3), np.uint8), np.empty((2, 2), np.uint8),
                      np.empty((2, 2, 3), np.float32)):
            with self.assertRaises(ValueError):
                engine(frame)
        self.session.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
