"""Local, time-addressable captions for BGR8 movie frames.

D01 and lesson 49 inform the two shadow scales. Lesson 24 informs the white
to amber reveal. Radii, timing and blend functions here are original optical
approximations, expressed in units of the rendered type size.

Times are output seconds, including optional words[].start and words[].end.
The text lays out once, so a later word never moves earlier words. No state
from the preceding frame is needed when seeking or rendering in parallel.
"""
import bisect
import html
import math
import os
import re
import unicodedata
import warnings
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


_STAMP = r"(\d{1,4}):([0-5]\d):([0-5]\d)[,.](\d{1,3})"
_TIMES = re.compile(r"^\s*" + _STAMP + r"\s*-->\s*" + _STAMP + r"(?:\s+.*)?$")


def parse_srt(path):
    """Read UTF-8 or BOM-prefixed UTF-16 SubRip. Report invalid cue timings."""
    data = Path(path).read_bytes()
    raw = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    def sec(h, m, s, ds):
        return int(h) * 3600 + int(m) * 60 + int(s) + float("0." + ds)
    out = []
    for n, block in enumerate(re.split(r"\n[ \t]*\n+", raw.replace("\r\n", "\n").strip()), 1):
        rows = block.strip().splitlines()
        if not rows:
            continue
        if rows[0].strip().isdigit():
            rows.pop(0)
        match = _TIMES.fullmatch(rows.pop(0)) if rows else None
        if not match:
            raise ValueError(f"SRT {n} — invalid timestamp")
        start, end = sec(*match.groups()[:4]), sec(*match.groups()[4:])
        if end <= start:
            raise ValueError(f"SRT {n} — end must follow start")
        body = re.sub(r"<br\s*/?>", "\n", "\n".join(rows), flags=re.I)
        body = re.sub(r"</?(?:i|b|u|s|font)\b[^>]*>|\{\\[^}]*\}", "", body, flags=re.I)
        body = unicodedata.normalize("NFC", html.unescape(body)).strip()
        if body:
            out.append(dict(start=start, end=end, text=body))
    return sorted(out, key=lambda c: c["start"])


def _font_path(path, italic):
    if path:
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Font file missing: {p}")
        return str(p)
    root = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    names = ["arialbi.ttf", "segoeuiz.ttf"] if italic else ["arialbd.ttf", "segoeuib.ttf"]
    mac = Path("/System/Library/Fonts/Supplemental")
    linux = Path("/usr/share/fonts/truetype/dejavu")
    candidates = [root / n for n in names]
    if italic:
        candidates.extend([mac / "Arial Bold Italic.ttf", linux / "DejaVuSans-BoldOblique.ttf"])
    for p in candidates + [mac / "Arial Bold.ttf", linux / "DejaVuSans-Bold.ttf"]:
        if p.is_file():
            return str(p)
    raise FileNotFoundError("Provide font=path to a Vietnamese-capable bold TTF or OTF.")


@lru_cache(maxsize=12)
def _coverage(path):
    """Check supplied fonts once, keeping fontTools an optional dependency."""
    try:
        from fontTools.ttLib import TTFont
    except ImportError:
        return None
    with TTFont(path, fontNumber=0, lazy=True) as font:
        cmap = font.getBestCmap()
        return frozenset(cmap) if cmap else None


def _smooth(x):
    x = max(0., min(1., x))
    return x*x*(3. - 2.*x)


def _blur(a, sigma):
    """Bound the radius of large glows using a small area-filtered pyramid."""
    h, w = a.shape
    step = max(1, int(sigma / 2.8))
    if step > 1:
        a = cv2.resize(a, (max(1, w // step), max(1, h // step)), interpolation=cv2.INTER_AREA)
    b = cv2.GaussianBlur(a, (0, 0), max(.35, sigma / step), borderType=cv2.BORDER_CONSTANT)
    return cv2.resize(b, (w, h)) if step > 1 else b


def _shift(a, delta):
    return cv2.warpAffine(a, np.float32([[1, 0, delta], [0, 1, delta]]), a.shape[::-1])


def _beam(a, size):
    """Short radial streaks centred on the highlighted word, stable over time."""
    h, w = a.shape
    low = cv2.resize(a, (max(1, w//3), max(1, h//3)), interpolation=cv2.INTER_AREA)
    stats = cv2.moments(low)
    mass = max(stats["m00"], .0001)
    center = (stats["m10"]/mass, stats["m01"]/mass)
    streak = np.zeros_like(low)
    for i in range(1, 12):
        matrix = cv2.getRotationMatrix2D(center, 0, 1 + .018*i)
        streak += cv2.warpAffine(low, matrix, low.shape[::-1]) * ((12-i)/66)
    return cv2.resize(_blur(streak, size * .008), (w, h))


def _key(word):
    return "".join(c for c in word.casefold() if c.isalnum())


def _arrange(rows, font_path, size, w, h):
    """Fit words without clipping accents or tails, balancing two-line captions."""
    # Use large PIL masks and downsample once. This works without libraqm.
    max_lines = max(2, len(rows), min(4, math.ceil(sum(map(len, rows))/7)))
    limit = .865*w
    while True:
        font = ImageFont.truetype(font_path, size*2)
        advance = {s: font.getlength(s)*.5 for row in rows for s in row}
        gap = max(.22*size, font.getlength(" ")*.5)
        lines = []
        for row in rows:
            # Minimum line count, then smallest sum of squared whitespace.
            n = len(row)
            costs = [(0, 0, [])]
            for j in range(1, n+1):
                choices, width = [], -gap
                for i in range(j-1, -1, -1):
                    width += gap + advance[row[i]]
                    if width > limit and i < j-1:
                        break
                    count, penalty, previous = costs[i]
                    choices.append((count+1, penalty+(limit-width)**2, previous+[(row[i:j], width)]))
                costs.append(min(choices, key=lambda a: a[:2]))
            lines.extend(costs[-1][2])
        boxes = {s: font.getbbox(s, anchor="ls") for s in advance}
        ascent = -min(b[1] for b in boxes.values()) * .5
        descent = max(b[3] for b in boxes.values()) * .5
        step = math.ceil(max(1.12*size, ascent+descent+.1*size))
        height = math.ceil((len(lines)-1)*step + ascent+descent)
        widest = max(width for _, width in lines)
        if len(lines) <= max_lines and widest <= limit and height <= .78*h:
            return font, size, advance, gap, lines, boxes, ascent, step, height
        if size <= 4:
            raise ValueError("Too much text for this frame. Split the caption into shorter cues.")
        size = max(4, min(size-1, int(size * min(.94, limit/widest))))


def _word_mask(font, token, b):
    x0, y0, x1, y1 = b
    width = max(1, math.ceil((x1-x0)*.5)+4)
    height = max(1, math.ceil((y1-y0)*.5)+4)
    img = Image.new("L", (width*2, height*2), 0)
    ImageDraw.Draw(img).text((4-x0, 4-y0), token, font=font, anchor="ls", fill=255)
    return np.asarray(img.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32) / 255.


class _Cue:
    def __init__(self, w, h, c, path):
        style = c.get("style", "dialogue")
        if style not in ("dialogue", "gold", "title"):
            raise ValueError(f"Unknown caption style: {style}")
        self.hero = style == "gold"
        self.rays = c.get("rays", self.hero)
        self.start, self.end = c["start"], c["end"]
        duration = self.end - self.start
        text = unicodedata.normalize("NFC", c["text"])
        if c.get("caps", False):
            text = text.upper()
        rows = [s.split() for s in text.splitlines() if s.strip()]
        n = sum(map(len, rows))
        ref = min(w, h * 1.33)
        base = dict(dialogue=.055, gold=.09, title=.074)[style]
        size = max(5, round(ref * base * max(.5, min(2., float(c.get("scale", 1))))))
        selected = _font_path(path, self.hero)
        if path and any(ord(c) > 127 for c in text):
            cmap = _coverage(selected)
            if cmap and any(ord(c) not in cmap for c in text if c.isalpha()):
                warnings.warn(f"{selected} lacks caption letters. Using the fallback font for this cue.")
                selected = _font_path(None, self.hero)
        font, size, adv, gap, lines, boxes, ascent, step, height = _arrange(
            rows, selected, size, w, h)
        self.size = size
        y = float(c.get("y", .67 if style == "dialogue" else .55))
        safe = .055*h
        top = round(max(safe, min(h-safe-height, h*y-.5*height)))
        width = max(l[1] for l in lines)
        pad = math.ceil(1.16*size)+4
        x0 = max(0, math.floor(.5*(w-width))-pad)
        y0 = max(0, top-pad)
        self.roi = (slice(y0, min(h, top+height+pad)), slice(x0, w-x0))
        self.shape = tuple(i.stop-i.start for i in self.roi)
        self.texture = None
        if self.hero:
            # Matte is locked to the baseline. Gentle warm/cool zones move
            # neither with playback order nor with the number of words shown.
            yy = (np.arange(self.shape[0], dtype=np.float32) + y0 - top)[:, None]
            xx = np.arange(self.shape[1], dtype=np.float32)[None, :] / size
            line = np.clip(np.floor((yy + .045*size) / step), 0, len(lines)-1)
            frac = np.clip((yy - line*step - ascent)/size + .84, 0., 1.)
            self.texture = np.clip(.84 + .32*frac + .05*np.sin(6*xx + 4*frac)
                                   + .04*np.sin(17*xx - 8*frac), .72, 1.15)
        self.tokens = []
        accent = c.get("accent", self.hero)
        keys = {_key(s) for s in accent.split()} if isinstance(accent, str) else set()
        words = c.get("words") or []
        timed = len(words) == n
        stagger = min(.028, .16*duration / max(1, n-1))
        self.fade = min(.075, duration*.14)
        for line, (row, line_width) in enumerate(lines):
            x = .5*(w-line_width)-x0
            baseline = top-y0 + ascent + line*step
            for token in row:
                i = len(self.tokens)
                b = boxes[token]
                mask = _word_mask(font, token, b)
                xx, yy = round(x+b[0]*.5)-2, round(baseline+b[1]*.5)-2
                marked = (_key(token) in keys if keys else bool(accent) and i == n-1)
                if timed:
                    when = max(self.start, min(self.end - 1e-4, float(words[i]["start"])))
                    span = min(self.end, float(words[i].get("end", self.end))) - when
                else:
                    when, span = self.start + i*stagger, duration
                rise = min(.124 if self.hero else .092, max(.025, .45*span), duration*.28)
                self.tokens.append((xx, yy, mask, when, rise, marked))
                x += adv[token] + gap
        self.cached = None

    def _layers(self, t):
        states = []
        for x, y, mask, when, rise, marked in self.tokens:
            age = (t-when)/rise
            states.append((_smooth(age), _smooth((age-.16)/1.24) if marked else 0.))
        if self.cached is not None and self.cached[0] == states:
            return self.cached[1:]
        a = np.zeros(self.shape, np.float32)
        amber = np.zeros_like(a)
        size = self.size
        for (x, y, mask, *_), (p, gold) in zip(self.tokens, states):
            if not p:
                continue
            if p < 1.:
                margin = max(3, math.ceil(size*.2))
                hh, ww = mask.shape
                mat = cv2.getRotationMatrix2D((ww*.5, hh*.5), 0, .94+.06*p)
                mat[:, 2] += (margin, margin + (1-p)*size*.125)
                mask = cv2.warpAffine(mask, mat, (ww+2*margin, hh+2*margin))
                mask = _blur(mask, .048*size*(1-p)) * p
                x, y = x-margin, y-margin
            hh, ww = mask.shape
            yy, xx = max(y, 0), max(x, 0)
            dst = np.s_[yy:y+hh, xx:x+ww]
            patch = mask[yy-y:yy-y+a[dst].shape[0], xx-x:xx-x+a[dst].shape[1]]
            np.maximum(a[dst], patch, out=a[dst])
            if gold > 0:
                np.maximum(amber[dst], patch*gold, out=amber[dst])

        # Down-right shadow tight to the glyphs, then darker soft separation.
        tight = _shift(_blur(a, size*.061), size*(.092 if self.hero else .072))
        wide = _blur(a, size*.285)
        if not self.hero:
            wide = _shift(wide, size*.072)
        edge = _blur(a, size*.024)
        shadow = (1.-.94*tight) * (1.-np.minimum(.68, 1.55*wide)) * (1.-.54*edge)

        # Screen halo, warm where the emphasis mask rises. A narrow highlight
        # along the upper edges and a soft lower bevel preserve fine details.
        gleam = edge - _shift(edge, size*.024)
        halo = .15*edge + .20*_blur(a, size*.13) + .19*wide
        highlighted = amber.any()
        if highlighted:
            heat = _blur(amber, size*.115) + .48*_blur(amber, size*.37)
            if self.rays:
                heat += _beam(amber, size)*.38
            if self.texture is not None:
                amber *= self.texture
        # Compute premultiplied A*x+B coefficients per channel. Avoid expanding
        # every intermediate to H x W x 3 at 4K. The hold phase uses uint8 only.
        white = cv2.addWeighted(a, .986, gleam, .16, 0)
        inv = 1. - a
        shadow *= inv
        gains, colors = [], []
        for glow, tint, pigment in ((.98, -.11, -.72), (.99, .125, -.167), (1., .33, .014)):
            if highlighted:
                light = cv2.addWeighted(halo, glow, heat, tint, 0)
                np.clip(light, 0., .9, out=light)
                ink = cv2.addWeighted(white, 1., amber, pigment, 0)
            else:
                light, ink = halo*glow, white
            gain = cv2.multiply(shadow, 1.-light, scale=255, dtype=cv2.CV_8U)
            color = cv2.addWeighted(ink, 255, cv2.multiply(light, inv), 255, 0, dtype=cv2.CV_8U)
            gains.append(gain)
            colors.append(color)
        weight, paint = cv2.merge(gains), cv2.merge(colors)
        self.cached = (states, weight, paint)
        return weight, paint

    def composite(self, canvas, t):
        weight, paint = self._layers(t)
        src = canvas[self.roi]
        blend = cv2.add(cv2.multiply(src, weight, scale=1./255), paint)
        fade = _smooth((self.end-t)/self.fade)
        src[:] = blend if fade == 1. else cv2.addWeighted(src, 1.-fade, blend, fade, 0)


class Titles:
    """Compose a sequence of caption dicts on a BGR8 frame. Input is immutable.

    Fields: start, end, text, y (centre as fraction from top), style (dialogue,
    gold, title), accent (word or True for last), optional scale, rays, caps,
    words (one absolute word timing per displayed token). Without a timing
    match the full phrase appears with a short stagger, never guessed ASR.
    """
    def __init__(self, width, height, captions, font=None):
        self.width, self.height, self.font = int(width), int(height), font
        self.captions = []
        for cue in captions:
            start, end = float(cue["start"]), float(cue["end"])
            if not math.isfinite(start) or not math.isfinite(end) or end <= start:
                raise ValueError("Caption times must be finite with end > start")
            if cue["text"].strip():
                self.captions.append(dict(cue, start=start, end=end))
        self.captions.sort(key=lambda c: c["start"])
        self.starts = [c["start"] for c in self.captions]
        self.ends = np.maximum.accumulate([c["end"] for c in self.captions]).tolist()
        self.cache = OrderedDict()

    def draw(self, frame, t):
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            raise ValueError("Expected BGR uint8 frame with matching dimensions")
        out = frame
        for i in range(bisect.bisect_right(self.ends, t), bisect.bisect_right(self.starts, t)):
            c = self.captions[i]
            if c["end"] <= t:
                continue
            if i not in self.cache:
                self.cache[i] = _Cue(self.width, self.height, c, self.font)
                if len(self.cache) > 3:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(i)
            if out is frame:
                out = frame.copy()
            self.cache[i].composite(out, t)
        return out
