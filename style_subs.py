"""Burn Zyphx Studio captions into a separate MP4, locally or after download."""
import argparse
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


STYLES = {"zyphx": "dialogue", "zyphx-gold": "gold", "zyphx-title": "title"}


def dependencies(font=None):
    """Check optional packages before starting a potentially long download."""
    try:
        import av
        import cv2
        import zyphx_titles
    except ImportError as error:
        raise ValueError("Install caption dependencies with python -m pip install -r requirements-subs.txt"
                         f" ({error})") from error
    if font and not Path(font).is_file():
        raise ValueError(f"Font not found: {font}")
    return av, cv2, zyphx_titles


def position(value):
    y = float(value)
    if not .05 <= y <= .95:
        raise argparse.ArgumentTypeError("Choose a vertical position from 0.05 to 0.95")
    return y


def add_style_args(parser, *, local=False):
    parser.add_argument("--sub-style", choices=STYLES, default="zyphx" if local else None,
                        help="Burn captions into a separate MP4")
    if not local:
        parser.add_argument("--sub-lang", help="Spotify caption language code, e.g. en-US")
    parser.add_argument("--sub-font", type=Path, help="Local bold TTF/OTF font file")
    parser.add_argument("--sub-y", type=position, help="Caption centre as fraction from the top")


def phrases(words, seconds):
    """Balance short phrases, avoiding isolated words and very brief flashes."""
    n = len(words)
    if n <= 5 or seconds < .75:
        yield 0, n
        return
    groups = min(math.ceil(n / 4), max(1, int(seconds / .43)))
    lo = 0
    for left in range(groups, 1, -1):
        target = (n - lo) / left

        def cost(i):
            last = words[i - 1]
            stop = 1.8 if last.endswith((".", "?", "!")) else 1.2 if last.endswith((",", ";", ":")) else 0
            link = last.casefold() in {"a", "an", "the", "to", "of", "about", "with", "and"}
            return abs(i - lo - target) - stop - 1.4 * words[i].startswith(("–", "—")) + 1.2 * link

        hi = min(range(lo + max(2, int(target) - 1),
                       min(n - 2 * (left - 1), lo + max(5, math.ceil(target) + 1)) + 1), key=cost)
        yield lo, hi
        lo = hi
    yield lo, n


def prepare(cues, style="zyphx", y=None):
    """Keep SRT boundaries. Estimate subdivisions only within each cue."""
    if style not in STYLES or (y is not None and not .05 <= y <= .95):
        raise ValueError("Invalid caption style or position")
    merged = []
    for cue in sorted(cues, key=lambda c: c["start"]):
        if not cue["text"].strip():
            continue
        if merged and cue["start"] == merged[-1]["start"]:
            merged[-1]["text"] += " " + cue["text"]
            merged[-1]["end"] = max(merged[-1]["end"], cue["end"])
        else:
            if merged:
                merged[-1]["end"] = min(merged[-1]["end"], cue["start"])
            merged.append(cue.copy())
    for cue in merged:
        a, b = cue["start"], cue["end"]
        words = re.sub(r"(?<!\S)([–—-])\s+", r"\1", cue["text"]).split()
        weights = [0.]
        for word in words:
            weights.append(weights[-1] + math.sqrt(max(2, len(word))) +
                           .8 * word.endswith((",", ".", "?", "!")))
        for lo, hi in phrases(words, b - a):
            t0 = a + (b - a) * (weights[lo] / weights[-1])
            t1 = b if hi == len(words) else a + (b - a) * (weights[hi] / weights[-1])
            part = dict(start=t0, end=t1, text=" ".join(words[lo:hi]), style=STYLES[style])
            if style == "zyphx-gold":
                part.update(caps=True, accent=True, y=.66, scale=.82)
            if y is not None:
                part["y"] = y
            yield part


def _encode(av, titles, video, silent, cues, font, start, duration):
    """Preserve decoded timestamps, including variable frame intervals."""
    with av.open(str(video)) as src:
        track = next((s for s in src.streams.video
                      if not s.disposition & av.stream.Disposition.attached_pic), None)
        if track is None:
            raise ValueError("No video stream")
        ctx = track.codec_context
        w, h = ctx.width, ctx.height
        if w % 2 or h % 2 or min(w, h) < 64:
            raise ValueError("Use a video with even dimensions of at least 64 pixels")
        if ctx.color_trc in (16, 18) or ctx.color_primaries == 9:
            raise ValueError("Convert HDR to SDR before styling")
        painter = titles(w, h, cues, font)
        rate = track.base_rate or track.average_rate
        tb = track.time_base
        zero = track.start_time or 0
        if start:
            src.seek(zero + int(start / tb), stream=track, backward=True)
        ctx.thread_type = "AUTO"
        count = 0
        until = start + duration if duration is not None else math.inf
        with av.open(str(silent), "w") as dst:
            output = dst.add_stream("libx264", rate=rate)
            enc = output.codec_context
            enc.width, enc.height, enc.pix_fmt = w, h, "yuv420p"
            enc.time_base = tb
            enc.thread_count = 6
            enc.options = {"crf": "16", "preset": "veryfast"}
            if track.sample_aspect_ratio:
                enc.sample_aspect_ratio = track.sample_aspect_ratio
            matrix = ctx.colorspace if ctx.colorspace in (1, 5, 6) else (1 if h >= 720 else 5)
            enc.colorspace, enc.color_trc, enc.color_primaries = matrix, ctx.color_trc, ctx.color_primaries
            enc.color_range = 1
            for frame in src.decode(track):
                if frame.pts is None:
                    raise ValueError("Missing frame timestamp")
                t = float((frame.pts - zero) * tb)
                if t < start - 1e-7:
                    continue
                if t >= until - 1e-7:
                    break
                if count == 0:
                    if getattr(frame, "rotation", 0) % 360:
                        raise ValueError("Apply the video rotation before styling")
                    first = frame.pts
                if (frame.width, frame.height) != (w, h):
                    raise ValueError("Video dimensions changed mid-stream")
                pixels = frame.to_ndarray(format="bgr24", src_colorspace=matrix)
                stamped = painter.draw(pixels, t)
                new = av.VideoFrame.from_ndarray(stamped, format="bgr24").reformat(
                    format="yuv420p", dst_colorspace=matrix)
                new.pts, new.time_base = frame.pts - first, tb
                for packet in output.encode(new):
                    dst.mux(packet)
                count += 1
                if count % 900 == 0:
                    print(f"Captions {t:.1f}s · {count} frames", flush=True)
            if not count:
                raise ValueError("No video in selected interval")
            if not any(c["start"] <= t and c["end"] > float((first - zero) * tb) for c in cues):
                raise ValueError("No captions in selected interval")
            for packet in output.encode():
                dst.mux(packet)
        return float((first - zero) * tb), count


def render(video, srt, *, style="zyphx", font=None, y=None, output=None, start=0., duration=None):
    """Style an existing video. The source and original SRT are never edited."""
    video, srt = Path(video).resolve(strict=True), Path(srt).resolve(strict=True)
    if style not in STYLES:
        raise ValueError("Unknown subtitle style")
    if not math.isfinite(start) or start < 0 or (duration is not None and
                                               (not math.isfinite(duration) or duration <= 0)):
        raise ValueError("Use a nonnegative start and positive duration in seconds")
    target = Path(output) if output else video.with_suffix(f".{style}.mp4")
    if target.suffix.lower() != ".mp4" or target.exists():
        raise ValueError(f"Choose a new .mp4 output path ({target})")
    if not shutil.which("ffmpeg"):
        raise ValueError("Install FFmpeg and add it to PATH")
    av, cv2, titles = dependencies(font)
    cv2.setNumThreads(3)
    end = start + duration if duration is not None else math.inf
    cues = [c for c in prepare(titles.parse_srt(srt), style, y)
            if c["start"] < end and c["end"] > start]
    if not cues:
        raise ValueError("No captions in selected interval")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        silent = Path(tmp) / "picture.mp4"
        ready = Path(tmp) / "styled.mp4"
        offset, frames = _encode(av, titles.Titles, video, silent, cues, font, start, duration)
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-n", "-xerror", "-i", str(silent)]
        if offset:
            cmd.extend(["-ss", str(offset)])
        if duration is not None or offset:
            # Trim only the audio input. A shorter audio track must never cut picture.
            with av.open(str(silent)) as picture:
                v = picture.streams.video[0]
                cmd.extend(["-t", str(float(v.duration * v.time_base))])
            audio = ["-c:a", "aac", "-b:a", "192k"]
        else:
            audio = ["-c:a", "copy"]
        cmd.extend(["-i", str(video), "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", *audio])
        subprocess.run([*cmd, "-movflags", "+faststart", str(ready)], check=True)
        with av.open(str(ready)) as check, av.open(str(video)) as src:
            if check.streams.video[0].frames != frames or len(check.streams.audio) != len(src.streams.audio):
                raise ValueError("Output frame or audio track count differs")
        # Publish only the finished file. Never overwrite an existing destination.
        if os.name == "nt":
            ready.rename(target)
        else:
            os.link(ready, target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--srt", type=Path, help="Default is the video path with .srt")
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--start", type=float, default=0., help="Source seconds")
    parser.add_argument("--duration", type=float, help="Preview length in seconds")
    add_style_args(parser, local=True)
    args = parser.parse_args()
    try:
        print(render(args.video, args.srt or args.video.with_suffix(".srt"),
                     style=args.sub_style, font=args.sub_font, y=args.sub_y, output=args.output,
                     start=args.start, duration=args.duration))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Caption error: {exc}\n")


if __name__ == "__main__":
    main()
