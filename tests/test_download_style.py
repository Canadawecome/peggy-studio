"""Offline integration checks for the downloader and scan entry points."""
import contextlib
import io
import json
import runpy
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import download
import style_subs


class DownloadStyleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.target = Path(temp.name) / "my.episode.mp4"
        self.captions = "1\n00:00:00,000 --> 00:00:01,000\nHello\n"

    def test_manifest_track_selection(self):
        manifest = {"subtitle_language_codes": ["fr", "EN-us", "en", "../unsafe"]}
        french, american, english = [path for _, path in download.subtitle_tracks(manifest, self.target)]
        self.target.with_suffix(".srt").write_text(self.captions)
        with self.assertRaises(ValueError):
            download.select_subtitle(manifest, self.target)
        french.write_text(self.captions)
        american.write_text(self.captions)
        english.touch()
        self.assertEqual(download.select_subtitle(manifest, self.target), american)
        english.write_text(self.captions)
        self.assertEqual(download.select_subtitle(manifest, self.target), english)
        self.assertEqual(download.select_subtitle(manifest, self.target, "FR"), french)
        with self.assertRaises(ValueError):
            download.select_subtitle(manifest, self.target, "vi")

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_offline_webvtt_to_srt_with_one_missing_track(self):
        manifest = dict(subtitle_language_codes=["en", "vi"], subtitle_template="{{language_code}}",
                        subtitle_base_urls=["offline/"])
        vtt = "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nChào bạn\n".encode("utf8")
        with patch("download.fetch", side_effect=[ValueError("missing"), vtt]):
            self.assertFalse(download.save_subtitles(manifest, self.target))
        track = download.select_subtitle(manifest, self.target)
        self.assertEqual(track, self.target.with_suffix(".vi.srt"))
        self.assertIn("Chào bạn", track.read_text("utf8"))
        with self.assertRaises(ValueError):
            download.select_subtitle(manifest, self.target, "en")

    def test_styling_after_mux_keeps_originals(self):
        manifest = {"subtitle_language_codes": ["vi"]}
        srt = self.target.with_suffix(".srt")
        srt.write_text(self.captions)
        styled = self.target.with_suffix(".zyphx.mp4")
        argv = ["download.py", "offline", "-o", str(self.target), "--sub-style", "zyphx",
                "--sub-lang", "VI", "--sub-y", "0.7"]
        with (patch.object(sys, "argv", argv),
              patch("download.shutil.which", return_value="ffmpeg"),
              patch("download.episode_info", return_value=("id", "title", manifest, {})),
              patch("download.download"),
              patch("download.subprocess.run", side_effect=lambda cmd, **kw: cmd[-1].write_bytes(b"video")),
              patch.object(style_subs, "render", return_value=styled) as render):
            download.main()
        render.assert_called_once_with(self.target, srt, style="zyphx", font=None, y=0.7)
        self.assertEqual(self.target.read_bytes(), b"video")
        self.assertEqual(srt.read_text(), self.captions)

    def test_bad_flags_rejected_before_fetch(self):
        for flags in (["--subs-only", "--sub-style", "zyphx"], ["--no-subs", "--sub-style", "zyphx"],
                      ["--sub-y", "0.6"], ["--sub-lang", "en"], ["--sub-font", "any.ttf"]):
            with (self.subTest(flags=flags), patch.object(sys, "argv", ["download.py", "offline", *flags]),
                  patch("download.episode_info") as info, contextlib.redirect_stderr(io.StringIO())):
                with self.assertRaises(SystemExit) as exc:
                    download.main()
                self.assertEqual(exc.exception.code, 2)
                info.assert_not_called()

    def test_batch_forwards_flags_to_each_download(self):
        codes = ["a" * 22, "b" * 22]
        data = self.target.with_suffix(".json")
        data.write_text(json.dumps(dict.fromkeys(codes)))
        flags = ["--sub-style", "zyphx-gold", "--sub-lang", "en-US",
                 "--sub-font", "my font.ttf", "--sub-y", "0.64"]
        argv = ["scan.py", "--output", str(data), "--download", *codes, *flags]
        with patch.object(sys, "argv", argv), patch("subprocess.run") as run:
            runpy.run_path(str(Path(download.__file__).with_name("scan.py")), run_name="__main__")
        jobs = [c.args[0][2:] for c in run.call_args_list if len(c.args[0]) > 1
                and str(c.args[0][1]).endswith("download.py")]
        self.assertEqual(jobs, [["https://open.spotify.com/episode/" + code, *flags] for code in codes])
