"""Tiled 2x luminance enhancement with jcj83429's LiveActionV1 SPAN."""
from hashlib import sha256
from math import ceil
from pathlib import Path

import cv2 as cv
import numpy as np

MODEL_SHA256 = "bfa72f3c6347076aed140d0836cee30c27ea434c047beeaf9466469483836ecc"
_PROVIDERS = {
    "cuda": "CUDAExecutionProvider",
    "dml": "DmlExecutionProvider",
    "cpu": "CPUExecutionProvider",
}
# Covers the receptive field of the pinned model's 22 convolutions.
_CONTEXT = 24


def _tiles(size, tile):
    """Yield input, retained prediction and destination slices on one axis."""
    if size <= tile:
        yield slice(None), slice(None), slice(None)
        return

    # Equal input shapes let the runtime reuse allocations. The first and last
    # tiles keep the real frame edges where the network applies its own padding.
    interior = size - 2 * _CONTEXT
    count = ceil(interior / (tile - 2 * _CONTEXT))
    extent = ceil(interior / count) + 2 * _CONTEXT
    for i in range(count):
        start = i * interior // count
        left = start + _CONTEXT if i else 0
        right = (i + 1) * interior // count + _CONTEXT if i + 1 < count else size
        yield (slice(start, start + extent),
               slice(2 * (left - start), 2 * (right - start)),
               slice(2 * left, 2 * right))


class Span2x:
    """Return a 2x uint8 luma plane. tile caps the input side including overlap."""

    def __init__(self, model_path, provider="auto", tile=384):
        if not isinstance(tile, int) or tile < 64:
            raise ValueError("SPAN tile must be an integer of at least 64 pixels")
        if provider != "auto" and provider not in _PROVIDERS:
            raise ValueError("SPAN provider must be auto, cuda, dml or cpu")
        self.tile = tile
        model = Path(model_path).read_bytes()
        if sha256(model).hexdigest() != MODEL_SHA256:
            raise ValueError("SHA-256 mismatch for 2xLiveActionV1_SPAN_490000.onnx")

        import onnxruntime as ort

        available = ort.get_available_providers()
        candidates = _PROVIDERS.values() if provider == "auto" else [_PROVIDERS[provider]]
        providers = [name for name in candidates if name in available]
        if not providers:
            raise RuntimeError(f"SPAN provider {provider!r} unavailable. Installed: {available}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        if "DmlExecutionProvider" in providers:
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._session = ort.InferenceSession(model, opts, providers=providers)
        self.provider = self._session.get_providers()[0]
        if self.provider not in providers:
            raise RuntimeError(f"Requested SPAN {provider}, ONNX Runtime selected {self.provider}")

    def _predict(self, bgr):
        rgb = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
        rgb *= 1 / 255
        r, g, b = self._session.run(None, {"input": rgb[None]})[0][0]
        rg = cv.addWeighted(r, .299, g, .587, 0)
        return cv.addWeighted(rg, 255, b, .114 * 255, 0, dtype=cv.CV_8U)

    def __call__(self, bgr):
        """Upscale one H x W x 3 uint8 OpenCV frame, discarding inferred chroma."""
        if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8 or not bgr.size:
            raise ValueError("SPAN expects a nonempty H x W x 3 uint8 BGR frame")
        height, width = bgr.shape[:2]
        luma = np.empty((2 * height, 2 * width), dtype=np.uint8)
        columns = list(_tiles(width, self.tile))
        for y, keep_y, dst_y in _tiles(height, self.tile):
            for x, keep_x, dst_x in columns:
                patch = self._predict(bgr[y, x])
                luma[dst_y, dst_x] = patch[keep_y, keep_x]
        return luma
