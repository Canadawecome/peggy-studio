"""Seekable, word-timed Peggy captions. All cue times are source seconds."""
import bisect
import math
import re
import unicodedata
from functools import lru_cache

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from zyphx_titles import _beam, _blur, _coverage, _font_path, _shift, _smooth


@lru_cache(maxsize=8)
def _font(path):
    return ImageFont.truetype(path, 240)


@lru_cache(maxsize=1024)
def _glyph(path, char, cap, beam):
    """Keep baseline and bearing, including marks above or below a capital."""
    font = _font(path)
    left, top, right, bottom = font.getbbox(char, anchor="ls")
    img = Image.new("L", (right - left + 4, bottom - top + 4))
    ImageDraw.Draw(img).text((2-left, 2-top), char, fill=255, anchor="ls", font=font)
    rise = -font.getbbox("H", anchor="ls")[1]
    sy = cap / rise
    # Condense wide system fonts toward the width of a display face.
    sx = sy * min(1., .69 * rise / max(1., font.getlength("H")))
    tilt = 0 if beam else .18
    h = max(1, round(img.height * sy))
    w = max(1, round(img.width * sx))
    scaled = cv.resize(np.asarray(img), (w, h), interpolation=cv.INTER_AREA)
    tile = cv.warpAffine(scaled, np.float32([[1, -tilt, h*tilt+1], [0, 1, 1]]),
                         (w+math.ceil(h*tilt)+2, h+2), flags=cv.INTER_CUBIC)
    x = (left-2)*sx - ((top-2)*sy + cap/2 + h)*tilt - 1
    y = (top-2)*sy + cap/2 - 1
    return tile, x, y


def _stamp(mask, tile, x, y, opacity, scale):
    """Composite a subpixel glyph, clipping at every frame edge."""
    if opacity < .002:
        return
    h, w = tile.shape
    x -= w * (scale-1)/2
    y -= h * (scale-1)/2
    x0, y0 = max(0, math.floor(x)-1), max(0, math.floor(y)-1)
    x1 = min(mask.shape[1], math.ceil(x+w*scale)+1)
    y1 = min(mask.shape[0], math.ceil(y+h*scale)+1)
    if x1 <= x0 or y1 <= y0:
        return
    patch = mask[y0:y1, x0:x1]
    transform = np.float32([[scale, 0, x-x0], [0, scale, y-y0]])
    ink = cv.warpAffine(tile, transform, (x1-x0, y1-y0))
    if opacity < 1:
        ink = cv.convertScaleAbs(ink, alpha=opacity)
    cv.max(patch, ink, dst=patch)


def _composite(roi, mask, sweep, bgr, unit, beam, pulse):
    """Offset drop shadow, broad dark separation, bevel and tinted spill."""
    if not cv.countNonZero(mask):
        return
    if beam:
        r = max(1, round(1.65*unit))
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*r+1, 2*r+1))
        mask = cv.morphologyEx(mask, cv.MORPH_GRADIENT, kernel)
    base = _blur(mask, .87*unit)
    tight = _blur(_shift(base, 6*unit), 2.6*unit)
    soft, wide = _blur(base, 11*unit), _blur(base, 37*unit)
    shadow = cv.addWeighted(tight, .28 if beam else .86, soft, .8, 0)
    shadow = cv.addWeighted(shadow, 1, wide, 1.65, 0)
    halo = cv.addWeighted(wide, 1.26, soft, .26, 0)
    bevel = cv.subtract(base, _shift(base, 1.7*unit))
    if beam:
        rays = _beam(base.astype(np.float32), 90*unit)
        h, w = base.shape
        y, x = np.ogrid[:h, :w]
        rays += 255*pulse*np.exp(-abs(x-w/2)/(77*unit) - abs(y-h/2)/(9*unit))
        halo = cv.addWeighted(halo, 1., rays, 2.25, 0, dtype=cv.CV_8U)
    clear = cv.bitwise_not(shadow)
    holes = cv.bitwise_not(base)
    planes = []
    for channel, color in zip(cv.split(roi), bgr):
        shaded = cv.multiply(channel, clear, scale=1/255.)
        light = cv.addWeighted(shaded, 1., halo, color/255., 0.)
        pigment = 247 if beam else color
        ink = cv.addWeighted(base, pigment/255., bevel, .04 if beam else .62, 0.)
        if sweep is not None:
            ink = cv.addWeighted(ink, 1, sweep, (244-pigment)/255., 0.)
        planes.append(cv.add(cv.multiply(light, holes, scale=1/255.), ink))
    cv.merge(planes, dst=roi)


class _Line:
    """Lay out the entire phrase before revealing the first letter."""

    def __init__(self, w, h, cue, path):
        self.start, self.end = cue["start"], cue["end"]
        self.effect = cue.get("effect", "glide")
        beam = self.effect == "beam"
        self.bgr = bytes.fromhex(cue["color"][1:])[::-1]
        text = unicodedata.normalize("NFC", cue["text"].upper())
        if any(ord(c) > 127 for c in text):
            cmap = _coverage(path)
            if cmap and any(ord(c) not in cmap for c in text if c.isalpha()):
                path = _font_path(None, False)
        font = _font(path)
        rise = -font.getbbox("H", anchor="ls")[1]
        squeeze = min(1., .69*rise/max(1., font.getlength("H")))
        tokens = text.split()
        words = cue.get("words") or []
        span = 0.
        run = []
        duration = self.end-self.start
        for k, token in enumerate(tokens):
            if len(words) == len(tokens):
                a = float(words[k]["start"])
                b = float(words[k]["end"])
            else:
                a = self.start + duration*k/len(tokens)
                b = self.start + duration*(k+1)/len(tokens)
            # A late final syllable still gets a readable hold before fading.
            onset = max(self.start, min(a, self.end-min(.16, duration*.28)))
            attack = min(.128, max(.05, (b-a)*.48), duration*.26)
            for j, char in enumerate(token):
                progress = j / max(1, len(token)-1)
                run.append((char, span, onset, attack, progress))
                span += font.getlength(char)*squeeze/rise + (.22 if beam else .111)
            span += .40
        span -= .40 + (.22 if beam else .111)
        slot = cue.get("slot", "single")
        # The reference is 1080 x 1920. Fit horizontal videos by height too.
        unit = min(w/1080, h/1080)
        cap = {"glide": 62, "flash": 72 if len(text) <= 13 else 66,
               "impact": 83, "beam": 62}[self.effect]
        if slot != "single":
            cap = min(cap, 64)
        # Reserve extra space for diacritics in paired captions.
        extent = max(max(-y, bottom+rise) for _, y, _, bottom in
                     (font.getbbox(ch, anchor="ls") for ch, *_ in run))
        cap = min(cap*unit, .841*w/(span+.28), 78*unit*rise/max(extent, 1))
        cap = max(1, int(cap))
        self.unit = min(unit, cap/56.)
        middle = max(.12, min(.88, float(cue.get("y", .58))))*h
        middle += {"upper": -54, "lower": 54, "single": 0}[slot]*unit
        x0 = max(0, math.floor(w/2-(span*cap/2+142*self.unit)))
        pad = math.ceil(165*self.unit)
        y0, y1 = max(0, round(middle)-pad), min(h, round(middle)+pad)
        self.roi = np.s_[y0:y1, x0:w-x0]
        self.letters = []
        for k, (c, pos, onset, attack, rank) in enumerate(run):
            tile, dx, dy = _glyph(path, c, cap, beam)
            x = w/2 - x0 + (pos-span/2)*cap + dx
            y = middle - y0 + dy + .022*cap*math.sin(1.68*k)
            self.letters.append((tile, x, y, onset, attack, rank))
        self.cap = cap

    def draw(self, canvas, t):
        roi = canvas[self.roi]
        mask = np.zeros(roi.shape[:2], np.uint8)
        sweep = np.zeros_like(mask) if self.effect == "flash" else None
        beam = self.effect == "beam"
        duration = self.end-self.start
        travel = (t-self.start)/duration
        visible = _smooth((self.end-t)/min(.112, duration*.17))
        for i, (tile, x, y, onset, attack, rank) in enumerate(self.letters):
            # Each word has its own clock. Letter onsets follow its syllable.
            age = t-onset
            enter = _smooth((age/attack+.68-.44*rank)/.65)
            if not enter:
                continue
            phase = i/max(1, len(self.letters)-1)
            pulse = math.exp(-((age-.043)/.076)**2)
            scale = 1. + .035*(1.-enter) + .04*pulse
            x += (phase-.5)*self.cap*.42*(travel-.5)
            y += self.cap*(.11*(1.-enter) - .06*(1.-visible) - .04*pulse)
            if self.effect == "impact":
                x += (x-mask.shape[1]/2)*.11*(1.-enter)
                scale *= .80+.20*enter
            if beam:
                y += self.cap*.35*(1.-enter)
                scale *= .5+.5*enter
            _stamp(mask, tile, x, y, enter*visible, scale)
            if sweep is not None:
                shine = .62 * math.exp(-((travel-(.19+.55*phase))/.11)**2)
                _stamp(sweep, tile, x, y, enter*visible*shine, scale)
        _composite(roi, mask, sweep, self.bgr, self.unit, beam,
                   visible*math.exp(-((travel-.55)/.18)**2))


class PeggyTitles:
    """Composite active lines without mutating input or assuming a fixed fps."""

    def __init__(self, width, height, cues, font=None):
        self.width, self.height = int(width), int(height)
        self.font = _font_path(font, False)
        self.cues = []
        for c in cues:
            if not c["text"].strip():
                continue
            a, b = float(c["start"]), float(c["end"])
            if not (math.isfinite(a) and math.isfinite(b) and b > a):
                raise ValueError("Invalid Peggy cue timing")
            if c.get("effect", "glide") not in ("glide", "flash", "impact", "beam"):
                raise ValueError("Unknown Peggy effect")
            if c.get("slot", "single") not in ("single", "upper", "lower"):
                raise ValueError("Unknown Peggy line slot")
            if not re.fullmatch(r"#[\da-fA-F]{6}", c["color"]):
                raise ValueError("Expected #RRGGBB")
            self.cues.append(dict(c, start=a, end=b))
        self.cues.sort(key=lambda c: c["start"])
        self.starts = [c["start"] for c in self.cues]
        self.ends = np.maximum.accumulate([c["end"] for c in self.cues]).tolist()
        # Keep glyph storage bounded for multi-hour podcasts.
        self._line = lru_cache(maxsize=6)(
            lambda i: _Line(width, height, self.cues[i], self.font))

    def draw(self, frame, t):
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            raise ValueError("Expected BGR uint8 frame with matching dimensions")
        result = frame
        for i in range(bisect.bisect_right(self.ends, t), bisect.bisect_right(self.starts, t)):
            if t < self.cues[i]["end"]:
                if result is frame:
                    result = frame.copy()
                self._line(i).draw(result, t)
        return result
