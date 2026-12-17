"""Finish an SDR video locally with the Peggy film look and word-timed captions."""
import argparse
import json
import math
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from peggy_camera import Camera
from peggy_look import finish_frame
from peggy_span import Span2x
from studio_models import CACHE, models
from style_subs import render, position


def dimensions(w, h, size):
    """Fit the long side, preserving orientation and even dimensions for YUV420."""
    if size == "source":
        return w, h
    long_edge = {"4k": 3840, "1080p": 1920}[size]
    scale = long_edge / max(w, h)
    result = tuple(2 * round(d * scale / 2) for d in (w, h))
    if min(result) < 64:
        raise ValueError("Unsupported aspect ratio")
    return result


class Studio:
    def __init__(self, *, size="4k", plan=None, no_subs=False, ai=True, provider="auto",
                 tile=512, model_dir=CACHE, max_zoom=1.09):
        self.size = size
        self.plan = plan
        self.no_subs = no_subs
        self.ai = ai
        self.provider = provider
        self.tile = tile
        self.model_dir = model_dir
        self.max_zoom = max_zoom
        self.sr = None

    def captions(self):
        if self.no_subs:
            return dict(version=1, style="peggy", clock="source seconds", cues=[])
        if self.plan is None:
            return None
        data = json.loads(Path(self.plan).read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or not isinstance(data.get("cues"), list) or not data["cues"]:
            raise ValueError("A Peggy plan must include a nonempty cues list")
        if data.get("clock", "source seconds") != "source seconds":
            raise ValueError("Use original source timestamps in seconds")
        return data

    def prepare(self, w, h, cues):
        self.output = dimensions(w, h, self.size)
        self.frames = self.tracked = 0
        face = None
        # Avoid downsampling a large source just to upscale it again.
        if self.ai and max(w, h) <= 1920:
            model, face = models(self.model_dir)
            self.sr = Span2x(model, provider=self.provider, tile=self.tile)
        elif self.ai:
            from studio_models import fetch, YUNET, YUNET_SHA256
            face = fetch(self.model_dir, YUNET, YUNET_SHA256)
            print("Source above 1920px long edge. Keeping native detail, skipping SPAN.")
        self.camera = Camera(cues, face_model=face, max_zoom=self.max_zoom)
        backend = self.sr.provider if self.sr else "native luma"
        print(f"Studio {w}x{h} -> {self.output[0]}x{self.output[1]} · {backend}", flush=True)
        return self.output

    def draw(self, frame, t):
        eyes, pulse, zoom, ax, ay = self.camera.step(frame, t)
        self.frames += 1
        self.tracked += int(eyes is not None)
        y = self.sr(frame) if self.sr else cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        image = finish_frame(frame, y, eyes, pulse)
        w, h = self.output
        if zoom == 1 and image.shape[:2] == (h, w):
            return image
        sx, sy = w * zoom / image.shape[1], h * zoom / image.shape[0]
        transform = np.float32([[sx, 0, (1-zoom)*w*ax + (sx-1)/2],
                                [0, sy, (1-zoom)*h*ay + (sy-1)/2]])
        return cv.warpAffine(image, transform, (w, h), flags=cv.INTER_CUBIC,
                             borderMode=cv.BORDER_REPLICATE)

    def report(self):
        return dict(width=self.output[0], height=self.output[1], frames=self.frames,
                    frames_with_eyes=self.tracked, provider=self.sr.provider if self.sr else None,
                    span=bool(self.sr), yunet=self.ai, max_zoom=self.max_zoom)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="New MP4 path")
    parser.add_argument("--size", choices=("4k", "1080p", "source"), default="4k")
    parser.add_argument("--start", type=float, default=0., help="Source seconds")
    parser.add_argument("--duration", type=float, help="Preview length in seconds")
    captions = parser.add_mutually_exclusive_group()
    captions.add_argument("--srt", type=Path, help="Default: matching SRT if present, else speech")
    captions.add_argument("--plan", type=Path, help="Reuse a previous Peggy JSON, on the source clock")
    captions.add_argument("--no-subs", action="store_true", help="Picture only, preserve audio")
    parser.add_argument("--font", type=Path, help="Local TTF or OTF font")
    parser.add_argument("--y", type=position, help="New caption position as fraction of frame height")
    parser.add_argument("--timing", choices=("auto", "speech", "srt"), default="auto")
    parser.add_argument("--speech-model", default="base")
    parser.add_argument("--language", help="Spoken language, e.g. en or vi")
    parser.add_argument("--max-zoom", type=float, default=1.09, help="1 disables camera moves")
    parser.add_argument("--no-ai", action="store_true", help="Disable SPAN and YuNet, keep grade")
    parser.add_argument("--provider", choices=("auto", "cpu", "cuda", "dml"), default="auto")
    parser.add_argument("--tile", type=int, default=512, help="Max SPAN tile edge in pixels")
    parser.add_argument("--model-dir", type=Path, default=CACHE)
    args = parser.parse_args()
    if not math.isfinite(args.max_zoom) or not 1 <= args.max_zoom <= 1.5:
        parser.error("--max-zoom must be between 1 and 1.5")
    if args.tile < 64:
        parser.error("--tile must be at least 64")
    if (args.no_subs or args.plan) and (args.timing != "auto" or args.language or args.y is not None):
        parser.error("--timing, --language and --y apply to new captions only")
    srt = args.srt
    if not (srt or args.plan or args.no_subs):
        sibling = args.video.with_suffix(".srt")
        if sibling.is_file():
            srt = sibling
    studio = Studio(size=args.size, plan=args.plan, no_subs=args.no_subs, ai=not args.no_ai,
                    provider=args.provider, tile=args.tile, model_dir=args.model_dir,
                    max_zoom=args.max_zoom)
    output = args.output or args.video.with_suffix(f".studio-{args.size}.mp4")
    try:
        path = render(args.video, srt, style="peggy", font=args.font, y=args.y,
                      output=output, start=args.start, duration=args.duration,
                      timing=args.timing, model=args.speech_model, language=args.language,
                      studio=studio)
    except (ValueError, OSError, subprocess.CalledProcessError, RuntimeError, ImportError,
            cv.error, KeyError, TypeError) as error:
        parser.exit(1, f"Studio error: {error}\n")
    print(path)


if __name__ == "__main__":
    main()
