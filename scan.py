"""Scan recent public Spotify video podcast episodes and compare YouTube results."""
import argparse
import concurrent.futures as cf
import json
import re
import sys
import subprocess
import time
from datetime import date
from pathlib import Path
from urllib.parse import quote_plus

import yt_dlp
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from download import episode_info, fetch, validate_style_args

SHOWS = {
    "The Goop Guide": "1PyphXayU14C9VmJfdIt9M",
    "On Purpose": "5EqqB52m2bsr4k1Ii7sStc",
    "The Big Picture": "6mTel3azvnK8isLs4VujvF",
    "The Rewatchables": "1lUPomulZRPquVAOOd56EW",
    "The Dave Chang Show": "0y4DksD5a6sJvcVR6okX5r",
    "Recipe Club": "0Tv3rehjopiBcriATdn9Mm",
    "The Bill Simmons Podcast": "07SjDmKb9iliEzpNcN2xGD",
}
BASE = "https://open.spotify.com/episode/"
STOP = set("a is it the of and on in to for from with at full episode podcast video plus".split())


def words(s):
    return set(re.findall(r"\w+", s.lower())) - STOP


def classify(show, title, seconds, hits):
    key = words(title) - words(show)
    best = (0, "Chưa thấy bản đủ", "")
    for h in hits:
        if not h.get("id") or not h.get("duration"):
            continue
        overlap = len(key & words(h["title"])) / max(len(key), 1)
        ratio = h["duration"] / seconds
        if overlap < .45 or len(key) < 2:
            continue
        if .89 <= ratio <= 1.12 and overlap >= .7:
            level, status = 3, "Có thể đủ tập"
        elif ratio < .55 and overlap >= .65:
            level, status = 1, "Có thể là clip"
        else:
            level, status = 2, "Cần đối chiếu"
        best = max(best, (level, status, "https://www.youtube.com/watch?v=" + h["id"]))
    return best[1:]


def recent(pair):
    show, code = pair
    page = fetch("https://open.spotify.com/show/" + code).decode()
    ids = dict.fromkeys(re.findall(r"/episode/([a-zA-Z0-9]{22})", page))
    if not ids:
        raise ValueError("No episode links found")
    return [(show, i) for i in list(ids)[:args.limit]]


def check(pair):
    show, code = pair
    _, title, manifest, content = episode_info(BASE + code)
    seconds = content["end_time_millis"] / 1000
    height = max(p.get("video_height", 0) for p in content["profiles"]
                 if p.get("video_codec", "").startswith("avc1"))
    if height < 1080 or seconds <= 1800:
        return
    query = show + " " + title
    guest = re.split(r"\bwith\b|:", title, flags=re.I)
    short = guest[-1] if len(guest) > 1 and " with " in title.lower() else guest[0]
    queries = list(dict.fromkeys([query, show + " " + short.strip()[:65] + " full episode"]))
    hits = {}
    failed = False
    with yt_dlp.YoutubeDL(dict(quiet=True, extract_flat=True, no_warnings=True,
                               socket_timeout=12, retries=1, extractor_retries=1)) as y:
        for q in queries:
            try:
                result = y.extract_info("ytsearch15:" + q, download=False)
                for h in result["entries"]:
                    if h and h.get("id"):
                        hits[h["id"]] = h
            except yt_dlp.utils.DownloadError:
                failed = True
    status, link = classify(show, title, seconds, hits.values())
    if failed or (len(hits) < 5 and not link):
        status = "Thiếu kết quả"
    return dict(show=show, title=title, minutes=round(seconds / 60, 1), height=height,
                subs=", ".join(manifest.get("subtitle_language_codes") or []) or "—",
                status=status, count=len(hits), spotify=BASE + code,
                search="https://www.youtube.com/results?search_query=" + quote_plus(query),
                match=link, checked=date.today().isoformat())


def run():
    path = args.output
    data = json.loads(path.read_text("utf8")) if path.exists() else {}
    if args.download:
        flags = []
        for flag in ("sub_style", "sub_lang", "sub_font", "sub_y",
                     "sub_timing", "sub_model", "speech_lang"):
            value = getattr(args, flag)
            if value is not None:
                flags.extend(["--" + flag.replace("_", "-"), str(value)])
        for code in args.download:
            if code not in data or not re.fullmatch(r"[a-zA-Z0-9]{22}", code):
                raise SystemExit("Select an episode ID from the scan results")
        for code in args.download:
            subprocess.run([sys.executable, Path(__file__).with_name("download.py"),
                            BASE + code, *flags], check=True)
        return
    shows = SHOWS
    if args.show:
        shows = {}
        for url in args.show:
            match = re.fullmatch(r"https://open.spotify.com/show/(\w{22})(?:\?.*)?", url)
            if not match:
                raise ValueError("Expected Spotify show URL")
            code = match[1]
            shows[json.loads(fetch("https://open.spotify.com/oembed?url=https://open.spotify.com/show/" + code))["title"]] = code
    pairs = []
    for item in shows.items():
        try:
            pairs.extend(recent(item))
        except Exception as exc:
            print(item[0], exc, file=sys.stderr)
    if not pairs:
        raise SystemExit("No shows available")
    yt_dlp.YoutubeDL({"quiet": True})
    with cf.ThreadPoolExecutor(3) as pool:
        tasks = {pool.submit(check, p): p for p in pairs
                 if args.refresh or p[1] not in data or data[p[1]]["status"] == "Thiếu kết quả"}
        for task in cf.as_completed(tasks):
            show, code = tasks[task]
            try:
                row = task.result()
            except Exception as exc:
                print(code, exc, file=sys.stderr)
                continue
            if row:
                row["first_seen"] = data.get(code, {}).get("first_seen", row["checked"])
                data[code] = row
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf8")
                tmp.replace(path)
                print(len(data), show, code, row["status"], flush=True)
    book = Workbook()
    sheet = book.active
    sheet.title = "Podcast"
    sheet.append(["Kênh", "Tập", "Phút", "Độ cao (px)", "Phụ đề", "YouTube", "Số kết quả",
                  "Spotify", "Tìm kiếm", "Ứng viên", "Ngày kiểm tra", "Lần đầu thấy"])
    for row in sorted(data.values(), key=lambda r: (r["show"], r["title"])):
        sheet.append([row[key] for key in ("show", "title", "minutes", "height", "subs",
                      "status", "count", "spotify", "search", "match", "checked", "first_seen")])
        for cell in sheet[sheet.max_row]:
            if cell.data_type == "f":
                cell.data_type = "s"
            if cell.column in (8, 9, 10) and cell.value:
                cell.hyperlink = cell.value
                cell.value = ("Spotify", "YouTube", "Xem thử")[cell.column - 8]
                cell.style = "Hyperlink"
    for cell in sheet[1]:
        cell.font = Font(color="FFFFFF", bold=True)
        cell.fill = PatternFill("solid", fgColor="154C49")
    for col, width in enumerate([28, 95, 10, 14, 14, 24, 14, 14, 14, 14, 18, 18], 1):
        sheet.column_dimensions[get_column_letter(col)].width = width
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = sheet.dimensions
    book.save(path.with_suffix(".xlsx"))


if __name__ == "__main__":
    from style_subs import add_style_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="append", help="Spotify show URL, repeatable")
    parser.add_argument("--limit", type=int, default=10, choices=range(1, 51))
    parser.add_argument("--refresh", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--daily", action="store_true")
    mode.add_argument("--download", nargs="+", metavar="EPISODE_ID")
    parser.add_argument("--output", type=Path, default=Path("episodes.json"))
    add_style_args(parser)
    args = parser.parse_args()
    validate_style_args(parser, args)
    if args.sub_style and not args.download:
        parser.error("--sub-style requires --download")
    if args.output.suffix != ".json":
        parser.error("Use a .json path")
    while True:
        run()
        if not args.daily:
            break
        time.sleep(86400)
