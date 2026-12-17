"""Streaming camera moves and eye positions for the Peggy finishing pass."""
from bisect import bisect_left
import math

import cv2 as cv
import numpy as np


_WEIGHT = {"impact": 1., "beam": .9, "flash": .54}
_LEAD, _PEAK, _TAIL = .54, .22, 1.94


def _ease(x):
    x = min(1., max(0., x))
    return x * x * (3. - 2. * x)


def _split(image):
    """Look for a hard horizontal or vertical seam near the frame center."""
    for view in (image, image.swapaxes(0, 1)):
        middle = len(view) // 2
        strip = view[middle-6:middle+6]
        change = cv.absdiff(strip[1:], strip[:-1]).max(axis=2)
        # Require a discontinuity along most of one line, above local texture.
        jumps = (change > 24).mean(axis=1)
        if jumps[2:-2].max() > max(.78, jumps.mean() + .42):
            return True
    return False


class Camera:
    """Use one instance per stream. Cues and frame timestamps are source seconds.

    face_model is an optional local YuNet ONNX path. Without it the camera still
    uses the cue timeline and checks for cuts and split screens.
    """

    def __init__(self, cues, face_model=None, max_zoom=1.09):
        self.max_zoom = float(max_zoom)
        if not math.isfinite(self.max_zoom) or self.max_zoom < 1.:
            raise ValueError("max_zoom must be finite and at least 1")
        self._beats = sorted((float(c["start"]), _WEIGHT[c["effect"]])
                             for c in cues if c.get("effect") in _WEIGHT)
        if any(not math.isfinite(t) for t, _ in self._beats):
            raise ValueError("Cue start times must be finite")
        self._detector = None
        if face_model is not None:
            self._detector = cv.FaceDetectorYN.create(str(face_model), "", (432, 768), .72, .3, 100)
        self._time = None
        self._shape = None
        self._shot_start = -math.inf

    def _motion(self, t):
        # Keep exposure accents brief and hold the crop through the delivery.
        # Nearby accents share one move rather than adding their magnifications.
        pulse = push = 0.
        i = bisect_left(self._beats, (max(t - _TAIL, self._shot_start),))
        while i < len(self._beats):
            start, weight = self._beats[i]
            dt = t - start
            if dt < -_LEAD:
                break
            pulse = max(pulse, weight * _ease(1. - abs(dt) / .30))
            ramp = (dt + _LEAD) / (_PEAK + _LEAD) if dt < _PEAK else (_TAIL - dt) / (_TAIL - _PEAK)
            push = max(push, weight * _ease(ramp))
            i += 1
        return pulse, push

    def _faces(self, bgr):
        if self._detector is None:
            return None, False
        h, w = bgr.shape[:2]
        if self._shape != (h, w):
            scale = min(1., 768 / max(w, h))
            self._size = (max(32, round(w * scale)), max(32, round(h * scale)))
            self._detector.setInputSize(self._size)
        image = bgr if self._size == (w, h) else cv.resize(bgr, self._size)
        _, faces = self._detector.detect(image)
        if faces is None or not len(faces):
            return None, False
        if len(faces) > 1:
            return None, True
        # YuNet gives the two eye centers in columns 4..7 and box size in 2..3.
        eyes = faces[0, [4, 5, 6, 7, 2, 3]] / (self._size * 3)
        if not np.isfinite(eyes).all() or min(eyes[4:]) <= 0:
            return None, False
        return np.clip(eyes, 0., 1.), False

    def step(self, bgr, t_seconds):
        """Read an unmodified uint8 BGR frame and return (eyes, pulse, zoom, ax, ay).

        Eye coordinates [x1, y1, x2, y2, box_width, box_height] and the zoom
        anchor are fractions of the original frame. Missing eyes return None.
        """
        t = float(t_seconds)
        if not math.isfinite(t):
            raise ValueError("Frame timestamp must be finite")
        if (not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or
                bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size):
            raise ValueError("Expected a nonempty uint8 BGR frame")
        shape = bgr.shape[:2]
        dt = t - self._time if self._time is not None else math.inf
        seek = dt < 0. or dt > .5 or shape != self._shape
        thumb = cv.resize(bgr, (64, 64))
        small = cv.blur(thumb, (3, 3))
        cut = not seek and cv.absdiff(small, self._previous).mean() > 32.
        reset = seek or cut
        if reset:
            self._shot_start = t if cut else -math.inf
            self._eyes = None
            self._blocked_until = self._last_seen = -math.inf

        observed, group = self._faces(bgr)
        self._previous, self._time, self._shape = small, t, shape
        if group or _split(thumb):
            self._blocked_until = t + .25
        blocked = t < self._blocked_until
        if blocked:
            self._eyes = None
        elif observed is not None:
            if self._eyes is None or t - self._last_seen > .16:
                self._eyes = observed
            else:
                # Follow expression quickly but damp changes in detector box size.
                self._eyes[:4] += (observed[:4] - self._eyes[:4]) * (1 - math.exp(-dt / .035))
                self._eyes[4:] += (observed[4:] - self._eyes[4:]) * (1 - math.exp(-dt / .12))
            self._last_seen = t
        elif t - self._last_seen > .16:
            self._eyes = None

        target = np.array([.5, .30 if shape[0] > shape[1] else .5])
        room = 0. if blocked else 1.
        if self._eyes is not None:
            target = (self._eyes[:2] + self._eyes[2:4]) / 2
            # Already tightly framed faces need little extra magnification.
            room = _ease((.86 - max(self._eyes[4:])) / .26)
        if reset:
            self._anchor, self._room = target, room
        else:
            self._anchor += (target - self._anchor) * (1 - math.exp(-dt / .25))
            tau = .10 if room < self._room else .36
            self._room += (room - self._room) * (1 - math.exp(-dt / tau))

        pulse, push = self._motion(t)
        zoom = 1. + (self.max_zoom - 1.) * self._room * push
        eyes = self._eyes.tolist() if self._eyes is not None else None
        return eyes, pulse, float(zoom), *self._anchor.tolist()
