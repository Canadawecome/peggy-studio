import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import av

from studio import Studio, dimensions
from studio_models import fetch
from style_subs import render


class StudioTests(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(dimensions(1080, 1920, "4k"), (2160, 3840))
        self.assertEqual(dimensions(1920, 1080, "4k"), (3840, 2160))
        self.assertEqual(dimensions(720, 1280, "1080p"), (1080, 1920))
        self.assertEqual(dimensions(1280, 720, "source"), (1280, 720))

    @patch("studio_models.urlopen")
    def test_model_cache_fails_closed(self, network):
        url = "https://example.org/weights.onnx"
        digest = hashlib.sha256(b"verified").hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            network.return_value.__enter__.return_value.read.return_value = b"unexpected"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                fetch(tmp, url, digest)
            self.assertFalse(list(Path(tmp).iterdir()))
            path = Path(tmp) / "weights.onnx"
            path.write_bytes(b"verified")
            self.assertEqual(fetch(tmp, url, digest), path)
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                fetch(tmp, url, digest)
            self.assertEqual(network.call_count, 1)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_caption_plan_replay_and_picture_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "a clip.mp4"
            sub = src.with_suffix(".srt")
            sub.write_text("1\n00:00:00,000 --> 00:00:00,500\nOn fire!\n", encoding="utf8")
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi",
                            "-i", "testsrc2=s=180x320:r=8:d=0.5", "-f", "lavfi",
                            "-i", "sine=frequency=340:duration=0.5", "-c:v", "libx264",
                            "-c:a", "aac", str(src)], check=True)
            def run(name, **opts):
                return render(src, sub if not opts else None, style="peggy", timing="srt",
                              output=src.with_name(name), studio=Studio(ai=False, size="source", **opts))
            first = run("first.mp4")
            plan = first.with_suffix(".json")
            self.assertEqual(json.loads(plan.read_text("utf8"))["studio"]["frames"], 4)
            again = run("second.mp4", plan=plan)
            clean = run("clean.mp4", no_subs=True)

            def data(path, stream):
                with av.open(str(path)) as reader:
                    return b"".join(bytes(p) for p in reader.demux(**{stream: 0}))

            self.assertEqual(data(first, "video"), data(again, "video"))
            self.assertNotEqual(data(first, "video"), data(clean, "video"))
            self.assertEqual(data(src, "audio"), data(clean, "audio"))
            with self.assertRaisesRegex(ValueError, "new .mp4"):
                run("first.mp4")
