"""Peggy's K20 film grade and texture-aware luminance finishing."""
from functools import lru_cache

import cv2 as cv
import numpy as np


def _curve(knots, values):
    return np.interp(np.arange(256), knots, values).astype(np.float32)


_TONE = _curve([0, 12, 32, 50, 75, 100, 140, 165, 204, 228, 255],
               [4, 7, 21, 35, 61, 92, 143, 173, 216, 235, 249])
_BLUE = _curve([0, 32, 64, 90, 144, 196, 255], [2.5, 5, 4, 1, -3, -5, -2])
_RED = _curve([0, 32, 64, 90, 144, 196, 255], [-1, -3, -3, -1, 0, 1, 1])


@lru_cache(maxsize=2)
def _falloff(h, w):
    """Keep the light centered a little above the midpoint in any aspect ratio."""
    x = (np.arange(w, dtype=np.float32) / w - .5) / .5592
    y = (np.arange(h, dtype=np.float32) / h - .3843) / .6296
    radius_sq = x**2 + y[:, None]**2
    return .175 * np.minimum(1., radius_sq**1.35)


def _eye_mask(h, w, eyes):
    if eyes is None:
        return 0.
    points = np.asarray(eyes, dtype=np.float32)
    if points.shape != (6,) or not np.isfinite(points).all() or min(points[4:]) <= 0:
        raise ValueError("Expected two eye centers and positive face dimensions")
    x1, y1, x2, y2, fw, fh = points
    short = min(h, w)
    rx = max(.0345 * short, .177 * fw * w)
    ry = max(.0247 * short, .089 * fh * h)
    x, y = np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)

    def oval(cx, cy):
        return 1.65 - ((x - cx * w) / rx)**2 - ((y[:, None] - cy * h) / ry)**2

    mask = np.maximum(oval(x1, y1), oval(x2, y2))
    sigma = max(.5, .00773 * short)
    radius = round(2 * sigma)
    return cv.GaussianBlur(np.clip(mask, 0, 1), (2 * radius + 1,) * 2, sigma)


def _texture(y, skin, eye):
    low = cv.GaussianBlur(y, (5, 5), 1.04)
    texture = cv.blur(cv.absdiff(y, low), (7, 7)).astype(np.float32)
    visible = np.clip((texture - .45) * .62, 0, 1)
    soft = skin * (1 - visible) * (1 - eye)
    detail = .16 + .72 * visible + (.22 + .67 * visible) * eye - .69 * soft
    smooth = .46 * np.clip((1.75 - texture) * .60, 0, 1)
    return detail, smooth


def _grade(y, eye, pulse):
    h, w = y.shape
    small = cv.resize(y, (max(1, w // 4), max(1, h // 4)), interpolation=cv.INTER_AREA)
    bright = cv.GaussianBlur(np.maximum(small, 169) - 169, (17, 17), 4.2)
    glow = cv.resize(bright, (w, h), interpolation=cv.INTER_CUBIC).astype(np.float32)
    target = cv.LUT(y, _TONE)
    lift = .19 * glow + 2.6 * eye + .03 * pulse * target
    # Fade the added light through the shoulder to retain highlight separation.
    target += lift * np.clip((255 - target) / 25, 0, 1)
    target -= target * _falloff(h, w)
    return target - y


def _luma(sr, detail, smooth, grade):
    """Keep the 2x pass to four expanded float planes at a time."""
    size = sr.shape[::-1]
    native = detail.shape[::-1]
    scale = size[0] / native[0]

    def expand(plane, interpolation=cv.INTER_LINEAR):
        return plane if size == native else cv.resize(plane, size, interpolation=interpolation)

    result = sr.astype(np.float32)
    base = result if size == native else cv.resize(result, native, interpolation=cv.INTER_AREA)
    broad = cv.GaussianBlur(base, (17, 17), 3.6)
    fine = cv.GaussianBlur(result, (7, 7), .525 * scale)
    mid = cv.GaussianBlur(result, (13, 13), 1.07 * scale)
    # Expanded form of .96*(result-fine) + .69*(fine-mid) + .22*(mid-broad).
    bands = cv.addWeighted(result, .96, fine, -.27, 0)
    cv.addWeighted(bands, 1, mid, -.47, 0, dst=bands)
    del mid
    cv.addWeighted(bands, 1, expand(broad), -.22, 0, dst=bands)
    bands *= expand(detail)
    np.clip(bands, -12, 12, out=bands)
    fine -= result
    fine *= expand(smooth)
    result += fine
    result += bands
    del fine, bands
    # Limit new halos at abrupt transitions before shifting the film exposure.
    np.minimum(result, np.minimum(cv.dilate(sr, None), 252) + 3, out=result)
    np.maximum(result, np.maximum(cv.erode(sr, None), 3) - 3, out=result)
    result += expand(grade, cv.INTER_CUBIC)
    return cv.addWeighted(result, 1, result, 0, 0, dtype=cv.CV_8U)


def finish_frame(bgr, sr_luma, eyes=None, pulse=0.0):
    """Return an 8-bit BGR frame at the supplied luma resolution.

    Pass native BGR pixels and either their grayscale plane or 2x SPAN luma.
    Eye tracking is optional. Supply normalized (x1, y1, x2, y2, face_w, face_h).
    A pulse from 0 to 1 adds up to 3% light for a beat. Inputs are left untouched.
    """
    if (not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or
            bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size):
        raise ValueError("Expected a nonempty uint8 BGR frame")
    h, w = bgr.shape[:2]
    if (not isinstance(sr_luma, np.ndarray) or sr_luma.dtype != np.uint8 or
            sr_luma.shape not in ((h, w), (2 * h, 2 * w))):
        raise ValueError("Expected a uint8 luma plane at native or double resolution")
    pulse = float(pulse)
    if not np.isfinite(pulse):
        raise ValueError("Pulse must be finite")

    y, cr, cb = cv.split(cv.cvtColor(bgr, cv.COLOR_BGR2YCrCb))
    skin = cv.inRange(cv.merge((cr, cb)), (133, 85), (175, 130))
    skin = cv.GaussianBlur(skin, (13, 13), 3).astype(np.float32) / 255
    eye = _eye_mask(h, w, eyes)
    detail, smooth = _texture(y, skin, eye)
    grade = _grade(y, eye, min(1., max(0., pulse)))
    sy = _luma(sr_luma, detail, smooth, grade)

    def chroma(channel, bias, saturation):
        blurred = cv.GaussianBlur(channel, (5, 5), .93).astype(np.float32)
        color = (blurred - 128) * saturation + 128 + cv.LUT(y, bias)
        color = np.clip(color + .5, 0, 255).astype(np.uint8)
        if color.shape == sy.shape:
            return color
        return cv.resize(color, sy.shape[::-1], interpolation=cv.INTER_CUBIC)

    cr = chroma(cr, _RED, 1.04 - .094 * skin)
    cb = chroma(cb, _BLUE, 1.035 - .076 * skin)
    return cv.cvtColor(cv.merge((sy, cr, cb)), cv.COLOR_YCrCb2BGR)
