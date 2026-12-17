"""Save a public Spotify video podcast as an MP4."""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import requests


HEADERS = {"Origin": "https://open.spotify.com", "Referer": "https://open.spotify.com/"}
LOCAL = threading.local()


def fetch(url):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    for attempt in range(4):
        try:
            response = LOCAL.session.get(url, headers=HEADERS, timeout=(8, 25))
            response.raise_for_status()
            return response.content
        except requests.RequestException as exc:
            status = exc.response.status_code if exc.response is not None else 0
            if attempt == 3 or (400 <= status < 500 and status != 429):
                raise ValueError(f"Request failed at {urlsplit(url).hostname} ({status or 'network error'})") from None
            time.sleep(2 ** attempt)


def episode_info(url):
    match = re.fullmatch(
        r"https://open\.spotify\.com/(?:intl-[\w-]+/|embed/)?episode/([A-Za-z0-9]{22})(?:/video)?/?(?:[?#].*)?",
        url.strip(),
    )
    if not match:
        raise ValueError("Expected an open.spotify.com episode link")
    episode = match[1]
    page = fetch(f"https://open.spotify.com/embed/episode/{episode}/video").decode()
    state = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', page, re.S)
    if not state:
        raise ValueError("No embed data found")
    data = json.loads(state[1])["props"]["pageProps"]["state"]["data"]
    videos = (data.get("defaultAudioFileObject") or {}).get("video") or []
    video = next((v for v in videos if v.get("requiresDRM") is False), None)
    if not video:
        raise ValueError("No public unencrypted video available")
    manifest = json.loads(fetch(
        "https://spclient.wg.spotify.com/manifests/v9/unauth/json/sources/"
        + video["manifestId"] + "/options/supports_drm"
    ))
    content, = manifest["contents"]
    if content.get("encryption_infos") or content["start_time_millis"] != 0:
        raise ValueError("Encrypted or offset streams are unsupported")
    return episode, data["entity"]["title"], manifest, content


def download(manifest, content, folder, workers):
    profiles = content["profiles"]
    video = [p for p in profiles if p.get("video_codec", "").startswith("avc1")]
    audio = [p for p in profiles if p.get("audio_codec", "").startswith("mp4a")]
    if not video or not audio:
        raise ValueError("Missing H.264 or AAC stream")
    best = max(video, key=lambda p: (p["video_height"], p["video_bitrate"]))
    tracks = [best, max(audio, key=lambda p: p["audio_bitrate"])]
    print(f"Selected {best['video_height']}p", flush=True)
    times = [-1, *range(0, (content["end_time_millis"] + 999) // 1000, content["segment_length"])]

    def part(job):
        index, ts = job
        profile = tracks[index]
        template = manifest["initialization_template" if ts == -1 else "segment_template"]
        path = (template.replace("{{profile_id}}", str(profile["id"]))
                .replace("{{segment_timestamp}}", str(ts))
                .replace("{{file_type}}", profile["file_type"]))
        for base in manifest["base_urls"]:
            try:
                blob = fetch(base + path)
            except ValueError:
                continue
            if (b"ftyp" if ts == -1 else b"moof") in blob[:512]:
                (folder / f"{index}_{ts}.part").write_bytes(blob)
                return
        raise ValueError(f"Failed to fetch track {index} at {ts}s")

    jobs = [(i, ts) for ts in times for i in range(2)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Bound outstanding requests so a failed download stops promptly.
        for start in range(0, len(jobs), 128):
            batch = jobs[start:start + 128]
            list(pool.map(part, batch))
            print(f"{start + len(batch)}/{len(jobs)}", flush=True)
    for i in range(2):
        with (folder / f"{i}.mp4").open("wb") as stream:
            for ts in times:
                chunk = folder / f"{i}_{ts}.part"
                stream.write(chunk.read_bytes())
                chunk.unlink()


def subtitle_tracks(manifest, target):
    """Use the same manifest order and filenames for saving and rendering."""
    languages = manifest.get("subtitle_language_codes") or []
    if not isinstance(languages, list):
        return []
    return [
        (lang, target.with_suffix(".srt" if len(languages) == 1 else f".{lang}.srt"))
        for lang in languages if isinstance(lang, str) and re.fullmatch(r"[a-zA-Z0-9_-]+", lang)
    ]


def select_subtitle(manifest, target, language=None):
    tracks = subtitle_tracks(manifest, target)
    if language is not None:
        tracks = [(lang, path) for lang, path in tracks if lang.casefold() == language.casefold()]
    else:
        tracks.sort(key=lambda item: {"en": 0, "en-us": 1}.get(item[0].casefold(), 2))
    for lang, path in tracks:
        if path.is_file() and path.stat().st_size:
            print(f"Rendering subtitles ({lang}): {path}", flush=True)
            return path
    requested = f" for {language}" if language is not None else ""
    raise ValueError(f"No usable Spotify subtitles{requested}. Original video kept at {target}")


def save_subtitles(manifest, target):
    tracks = subtitle_tracks(manifest, target)
    if not tracks:
        print("No subtitles listed by Spotify.", file=sys.stderr)
        return False
    complete = len(tracks) == len(manifest["subtitle_language_codes"])
    for lang, output in tracks:
        if output.exists():
            print(f"Keeping existing file: {output}")
            continue
        try:
            path = manifest["subtitle_template"].replace("{{language_code}}", lang)
            for base in manifest["subtitle_base_urls"]:
                try:
                    data = fetch(base + path)
                except ValueError:
                    continue
                if data.decode("utf-8-sig", errors="replace").lstrip().startswith("WEBVTT"):
                    break
            else:
                raise ValueError("No readable WebVTT track")
            result = subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-f", "webvtt", "-i", "pipe:0",
                "-map", "0:s:0", "-f", "srt", "pipe:1",
            ], input=data, stdout=subprocess.PIPE, check=True)
            if b" --> " not in result.stdout:
                raise ValueError("Empty subtitles")
            with output.open("xb") as stream:
                stream.write(result.stdout)
            print(f"Subtitles ({lang}): {output}")
        except (OSError, KeyError, ValueError, TypeError, subprocess.CalledProcessError) as error:
            print(f"Subtitle error ({lang}): {error}", file=sys.stderr)
            complete = False
    return complete


def validate_style_args(parser, args):
    from style_subs import peggy_options
    options = peggy_options(parser, args)
    if not args.sub_style and any(v is not None for v in (args.sub_lang, args.sub_font, args.sub_y)):
        parser.error("--sub-lang, --sub-font and --sub-y require --sub-style")
    return options


def main():
    from style_subs import add_style_args, dependencies, render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("-j", "--workers", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--subs-only", action="store_true", help="Save subtitles without downloading video")
    mode.add_argument("--no-subs", action="store_true", help="Skip subtitles")
    add_style_args(parser)
    args = parser.parse_args()
    options = validate_style_args(parser, args)
    if args.sub_style and (args.subs_only or args.no_subs):
        parser.error("--sub-style cannot be used with --subs-only or --no-subs")
    if not shutil.which("ffmpeg"):
        parser.error("Install FFmpeg and add it to PATH")
    if not 1 <= args.workers <= 16:
        parser.error("Choose 1 to 16 workers")
    if args.sub_style:
        dependencies(args.sub_font)
    episode, title, manifest, content = episode_info(args.url)
    print(title, flush=True)
    target = args.output or Path(f"{episode}.mp4")
    if target.suffix.lower() != ".mp4" or (target.exists() and not args.subs_only):
        parser.error("Choose a new .mp4 output path")
    if args.sub_style and target.with_suffix(f".{args.sub_style}.mp4").exists():
        parser.error("Styled output already exists. Choose a new output name.")
    if options and target.with_suffix(".peggy.json").exists():
        parser.error("Peggy plan already exists. Choose a new output name.")
    target.parent.mkdir(parents=True, exist_ok=True)
    if args.subs_only:
        if not save_subtitles(manifest, target):
            raise SystemExit(1)
        return
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp)
        download(manifest, content, folder, args.workers)
        result = folder / "result.mp4"
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", folder / "0.mp4",
            "-i", folder / "1.mp4", "-map", "0:v:0", "-map", "1:a:0",
            "-c", "copy", "-movflags", "+faststart", "-metadata", f"title={title}",
            "-metadata", f"comment=https://open.spotify.com/episode/{episode}", result,
        ], check=True)
        if target.exists():
            raise FileExistsError(target)
        result.rename(target)
    print(target.resolve())
    if not args.no_subs:
        save_subtitles(manifest, target)
    if args.sub_style:
        try:
            srt = select_subtitle(manifest, target, args.sub_lang)
        except ValueError:
            if not options or args.sub_lang or args.sub_timing == "srt":
                raise
            print("No Spotify subtitles. Peggy will transcribe the original audio.")
            srt = None
        styled = render(target, srt, style=args.sub_style, font=args.sub_font, y=args.sub_y, **options)
        print(f"Styled video: {styled.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Download failed: {error}") from None
