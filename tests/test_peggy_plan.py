"""Offline end-to-end checks for automatic Peggy direction and CLI routing."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import av

import download
from peggy_plan import PALETTE, classify, plan
from peggy_sync import align
from style_subs import add_style_args, peggy_options, peggy_plan, render


def line(text, a=0., b=1.):
    return dict(text=text, start=a, end=b)


def words(text, start=0.):
    return [line(t, start+i*.28, start+(i+1)*.28) for i, t in enumerate(text.split())]


class PlanTests(unittest.TestCase):
    def test_color_has_context_and_negation(self):
        self.assertEqual(classify(words("That is funny."))[0], "lime")
        self.assertEqual(classify(words("That isn't funny."))[0], "red")
        self.assertEqual(classify(words("Why did it work?"))[2], "question")
        self.assertEqual(classify(words("Không vui đâu"))[0], "red")
        self.assertEqual(classify(words("Tuyệt!"))[1], "impact")

    def test_callback_and_pause(self):
        cues = plan(words("I love music.") + words("I love art.", 3.) + words("I love music.", 7.))
        self.assertEqual(len(cues), 3)
        self.assertEqual(cues[2]["reason"], "callback")
        self.assertEqual(cues[2]["color"], cues[0]["color"])
        self.assertLess(cues[0]["end"], 2.)
        self.assertTrue(all(c["slot"] == "single" for c in cues))

    def test_two_tone_caption_and_no_collisions(self):
        rows = words("If it breaks, it's not funny. But what happens next?")
        cues = plan(rows)
        self.assertEqual(cues[0]["slot"], "upper")
        self.assertEqual(cues[1]["slot"], "lower")
        self.assertNotEqual(cues[0]["color"], cues[1]["color"])
        self.assertEqual(" ".join(c["text"] for c in cues), " ".join(w["text"] for w in rows))
        for c in cues:
            self.assertLess(c["start"], c["end"])
            self.assertIn(c["color"], PALETTE.values())
            live = [p["slot"] for p in cues if p["start"] <= c["start"] < p["end"]]
            self.assertIn(live, [["single"], ["upper"], ["upper", "lower"]])

    def test_gap_turn_and_diacritics(self):
        sequence = align([line("– Chào bạn!", 0, 1), line("– Xin chào.", 1, 2),
                          line("Hẹn gặp lại.", 3, 4)], [])
        result = plan(sequence)
        self.assertEqual([x["text"] for x in result], ["Chào bạn!", "Xin chào.", "Hẹn gặp lại."])
        self.assertTrue(all(x["slot"] == "single" for x in result))

    @patch("peggy_sync.transcribe")
    def test_auto_fallback_and_required_speech(self, hear):
        hear.side_effect = ValueError("model unavailable")
        opts = dict(model="base", language=None, start=0., duration=1., y=None)
        cues = [line("Hello friend.")]
        with contextlib.redirect_stderr(io.StringIO()):
            info = peggy_plan(None, cues, timing="auto", **opts)
        self.assertEqual(info["word_counts"], {"estimated": 2})
        with self.assertRaisesRegex(ValueError, "unavailable"):
            peggy_plan(None, cues, timing="speech", **opts)
        with self.assertRaises(ValueError):
            peggy_plan(None, [], timing="auto", **opts)

    @patch("peggy_sync.transcribe")
    def test_preview_bounds_and_word_provenance(self, hear):
        hear.return_value = words("Great news!", 3.)
        p = peggy_plan(None, [line("Earlier words", 2, 3), line("Great news!", 3, 3.6)],
                       start=3., duration=.6, timing="auto", language="en", model="base", y=.7)
        self.assertEqual(p["word_counts"], {"aligned": 2})
        self.assertEqual(p["cues"][0]["text"], "Great news!")
        self.assertEqual(p["cues"][0]["y"], .7)

    def test_cli_rejects_incompatible_flags(self):
        parser = argparse.ArgumentParser()
        add_style_args(parser)
        for flags in (["--sub-style", "zyphx", "--sub-model", "small"],
                      ["--sub-style", "peggy", "--sub-timing", "srt", "--speech-lang", "vi"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                peggy_options(parser, parser.parse_args(flags))

    def test_scan_forwarding(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / "episodes.json"
            episode = "a" * 22
            data.write_text(json.dumps({episode: {}}))
            flags = ["--sub-style", "peggy", "--sub-timing", "speech", "--sub-model", "tiny",
                     "--speech-lang", "en"]
            argv = ["scan.py", "--output", str(data), "--download", episode, *flags]
            with patch.object(sys, "argv", argv), patch("subprocess.run") as run:
                runpy.run_path(str(Path(download.__file__).with_name("scan.py")), run_name="__main__")
            self.assertEqual(run.call_args.args[0][3:], flags)


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
class PeggyOutputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "clip.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                        "color=s=180x320:r=15:d=1", "-c:v", "libx264", str(self.src)], check=True)

    @patch("peggy_sync.transcribe")
    def test_srt_only_never_loads_model_and_protects_existing_plan(self, hear):
        srt = self.src.with_suffix(".srt")
        srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nVui quá!\n", encoding="utf8")
        result = render(self.src, srt, style="peggy", timing="srt")
        sidecar = result.with_suffix(".json")
        data = json.loads(sidecar.read_text(encoding="utf8"))
        self.assertEqual(data["word_counts"], {"estimated": 2})
        with av.open(str(result)) as clip:
            self.assertEqual(clip.streams.video[0].frames, 15)
            self.assertGreater(list(clip.decode(video=0))[10].to_ndarray(format="bgr24").max(), 110)
        result.unlink()
        with self.assertRaisesRegex(ValueError, "already exists"):
            render(self.src, srt, style="peggy", timing="srt")
        hear.assert_not_called()

    @patch("peggy_sync.transcribe")
    def test_download_without_subtitles(self, hear):
        hear.return_value = words("Wow! Really?")
        target = self.src.with_name("second.mp4")
        argv = ["download.py", "offline", "-o", str(target), "--sub-style", "peggy"]
        real_run = subprocess.run

        def mux(cmd, **kwargs):
            if str(cmd[-1]).endswith("result.mp4"):
                shutil.copyfile(self.src, cmd[-1])
                return
            return real_run(cmd, **kwargs)

        with (patch.object(sys, "argv", argv), patch("download.download"),
              patch("download.episode_info", return_value=("id", "title", {}, {})),
              patch("download.subprocess.run", side_effect=mux)):
            download.main()
        self.assertTrue(target.is_file())
        self.assertTrue(target.with_suffix(".peggy.mp4").is_file())
        p = json.loads(target.with_suffix(".peggy.json").read_text(encoding="utf8"))
        self.assertEqual(p["word_counts"], {"speech": 2})


if __name__ == "__main__":
    unittest.main()
