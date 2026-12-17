"""Burn Zyphx Studio captions into a separate MP4, locally or after download."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


STYLES = {"zyphx": "dialogue", "zyphx-gold": "gold", "zyphx-title": "title"}
PEGGY = "peggy"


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
    parser.add_argument("--sub-style", choices=(*STYLES, PEGGY), default="zyphx" if local else None,
                        help="Burn captions into a separate MP4")
    if not local:
        parser.add_argument("--sub-lang", help="Spotify caption language code, e.g. en-US")
    parser.add_argument("--sub-font", type=Path, help="Local bold TTF/OTF font file")
    parser.add_argument("--sub-y", type=position, help="Caption centre as fraction from the top")
    parser.add_argument("--sub-timing", choices=("auto", "speech", "srt"),
                        help="Peggy word timing: auto, require speech, or estimate from SRT")
    parser.add_argument("--sub-model", help="Peggy faster-whisper model name or local directory (base)")
    parser.add_argument("--speech-lang", help="Spoken language for Peggy, e.g. en or vi (auto-detected by default)")


def peggy_options(parser, args):
    if args.sub_style != PEGGY:
        if any(v is not None for v in (args.sub_timing, args.sub_model, args.speech_lang)):
            parser.error("--sub-timing, --sub-model and --speech-lang require --sub-style peggy")
        return {}
    if args.sub_timing == "srt" and (args.speech_lang or args.sub_model):
        parser.error("--sub-timing srt does not use a speech model or spoken language")
    return dict(timing=args.sub_timing or "auto", model=args.sub_model or "base",
                language=args.speech_lang)


def peggy_plan(video, subtitles, *, start, duration, timing, model, language, y):
    from peggy_plan import plan
    from peggy_sync import align, transcribe
    if timing not in ("auto", "srt", "speech"):
        raise ValueError("Invalid Peggy timing mode")
    if timing == "srt" and not subtitles:
        raise ValueError("Peggy SRT timing needs a nonempty SRT file")
    end = start + duration if duration is not None else math.inf
    local = [c for c in subtitles if c["start"] < end and c["end"] > start]
    heard = []
    if timing != "srt":
        try:
            heard = transcribe(video, model=model, language=language, start=start, duration=duration)
        except (ValueError, OSError) as exc:
            if timing == "speech" or not local:
                raise
            print(f"Speech timing unavailable ({exc}). Estimating from SRT.", file=sys.stderr)
    if timing == "speech" and not heard:
        raise ValueError("No speech detected in the selected interval")
    if subtitles:
        words = align(local, heard)
    else:
        words = [dict(w, timing="speech") for w in heard]
    # Only display words spoken inside the preview, even for a cut across an SRT cue.
    words = [w for w in words if w["start"] < end and w["end"] > start]
    cues = plan(words, y)
    if not cues:
        raise ValueError("No Peggy captions in the selected interval")
    totals = Counter(w["timing"] for c in cues for w in c["words"])
    if timing == "speech" and not (totals["aligned"] or totals["speech"]):
        raise ValueError("No speech anchors matched the SRT. Check language and time offsets.")
    print(f"Peggy: {len(cues)} phrases. Word timing: {dict(totals)}", flush=True)
    return dict(version=1, style=PEGGY, clock="source seconds", start=start, duration=duration,
                timing=timing, model=Path(model).name if heard else None,
                word_counts=dict(totals), cues=cues)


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


def _encode(av, titles, video, silent, cues, font, start, duration, studio=None):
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
        size = studio.prepare(w, h, cues) if studio else (w, h)
        painter = titles(*size, cues, font) if cues else None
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
            enc.width, enc.height = size
            enc.pix_fmt = "yuv420p"
            enc.time_base = tb
            enc.thread_count = 6
            enc.options = {"crf": "16", "preset": "veryfast"}
            if track.sample_aspect_ratio:
                enc.sample_aspect_ratio = track.sample_aspect_ratio
            matrix = ctx.colorspace if ctx.colorspace in (1, 5, 6) else (1 if h >= 720 else 5)
            output_matrix = 1 if studio else matrix
            enc.colorspace, enc.color_trc, enc.color_primaries = output_matrix, ctx.color_trc, ctx.color_primaries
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
                if studio:
                    pixels = studio.draw(pixels, t)
                stamped = painter.draw(pixels, t) if painter else pixels
                new = av.VideoFrame.from_ndarray(stamped, format="bgr24").reformat(
                    format="yuv420p", dst_colorspace=output_matrix)
                new.pts, new.time_base = frame.pts - first, tb
                for packet in output.encode(new):
                    dst.mux(packet)
                count += 1
                if studio and (count == 1 or count % 25 == 0):
                    print(f"Studio {t:.2f}s · {count} frames", flush=True)
                elif count % 900 == 0:
                    print(f"Captions {t:.1f}s · {count} frames", flush=True)
            if not count:
                raise ValueError("No video in selected interval")
            if cues and not any(c["start"] <= t and c["end"] > float((first - zero) * tb) for c in cues):
                raise ValueError("No captions in selected interval")
            for packet in output.encode():
                dst.mux(packet)
        return float((first - zero) * tb), count


def render(video, srt=None, *, style="zyphx", font=None, y=None, output=None, start=0., duration=None,
           timing="auto", model="base", language=None, studio=None):
    """Style an existing video. The source and original SRT are never edited."""
    video = Path(video).resolve(strict=True)
    if srt is not None:
        srt = Path(srt).resolve(strict=True)
    if style != PEGGY and srt is None:
        raise ValueError("An SRT file is required for this style")
    if style not in STYLES and style != PEGGY:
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
    subtitles = titles.parse_srt(srt) if srt else []
    if srt and not subtitles:
        raise ValueError("Empty subtitle file")
    if style == PEGGY:
        from peggy_titles import PeggyTitles
        painter = PeggyTitles
        if not font:
            default_font = Path(__file__).resolve().parent / "fonts" / "Bestoom Bold.otf"
            if default_font.is_file():
                font = default_font
        sidecar = target.with_suffix(".json")
        if sidecar.exists():
            raise ValueError(f"Caption plan already exists: {sidecar}")
        plan = studio.captions() if studio else None
        if plan is None:
            plan = peggy_plan(video, subtitles, start=start, duration=duration, timing=timing,
                              model=model, language=language, y=y)
        cues = plan["cues"]
    else:
        painter = titles.Titles
        cues = [c for c in prepare(subtitles, style, y) if c["start"] < end and c["end"] > start]
    if not cues and not (studio and studio.no_subs):
        raise ValueError("No captions in selected interval")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        silent = Path(tmp) / "picture.mp4"
        ready = Path(tmp) / "styled.mp4"
        offset, frames = _encode(av, painter, video, silent, cues, font, start, duration, studio)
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
        if style == PEGGY:
            plan["first_frame"] = offset
            if studio:
                plan.update(start=start, duration=duration, studio=studio.report())
            with sidecar.open("x", encoding="utf8") as stream:
                json.dump(plan, stream, ensure_ascii=False, indent=2, allow_nan=False)
            print(f"Peggy plan: {sidecar}")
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
    options = peggy_options(parser, args)
    srt = args.srt or args.video.with_suffix(".srt")
    if args.sub_style == PEGGY and not args.srt and not srt.is_file():
        srt = None
    try:
        print(render(args.video, srt,
                     style=args.sub_style, font=args.sub_font, y=args.sub_y, output=args.output,
                     start=args.start, duration=args.duration, **options))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Caption error: {exc}\n")


if __name__ == "__main__":
    main()
