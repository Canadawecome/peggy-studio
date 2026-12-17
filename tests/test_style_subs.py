"""No account, network, external footage or downloaded models needed."""
import hashlib
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import av
import numpy as np

from style_subs import prepare, render, STYLES
from zyphx_titles import parse_srt, Titles


class SubtitleTests(unittest.TestCase):
    def test_phrases_preserve_words_and_boundaries(self):
        cue = dict(start=1.25, end=6.5, text="We were hanging out on the set of Avengers, you and I.")
        parts = list(prepare([cue]))
        self.assertGreater(len(parts), 1)
        self.assertEqual(" ".join(p["text"] for p in parts), cue["text"])
        self.assertEqual(parts[0]["start"], cue["start"])
        self.assertEqual(parts[-1]["end"], cue["end"])
        for a, b in zip(parts, parts[1:]):
            self.assertEqual(a["end"], b["start"])
            self.assertLess(a["start"], a["end"])

    def test_styles_and_vietnamese(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Tiếng Việt.srt"
            path.write_text("1\n00:00:00,100 --> 00:00:01,100\n<i>Những ánh mắt</i>\n",
                            encoding="utf-8-sig")
            cues = parse_srt(path)
        self.assertEqual(cues[0]["text"], "Những ánh mắt")
        frame = np.zeros((640, 360, 3), dtype=np.uint8)
        images = []
        for style in STYLES:
            titles = Titles(360, 640, prepare(cues, style, .66))
            self.assertIs(titles.draw(frame, .08), frame)
            self.assertIs(titles.draw(frame, 1.1), frame)
            image = titles.draw(frame, .7)
            images.append(image)
            self.assertGreater(image[345:500].max(), 170)
            self.assertFalse(frame.any())
            self.assertFalse(np.array_equal(image, titles.draw(frame, .13)))
            np.testing.assert_array_equal(image, titles.draw(frame, .7))
        self.assertFalse(np.array_equal(images[0], images[2]))
        self.assertTrue(((images[1][:, :, 2].astype(int) - images[1][:, :, 0]) > 90).any())

    def test_bad_timing_and_position(self):
        with self.assertRaises(ValueError):
            list(prepare([], y=float("nan")))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.srt"
            path.write_text("1\n00:00:03,000 --> 00:00:01,000\nFail\n")
            with self.assertRaises(ValueError):
                parse_srt(path)


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
class VideoTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.src = Path(temp.name) / "test clip.mp4"
        self.srt = self.src.with_suffix(".srt")
        self.srt.write_text("1\n00:00:00,400 --> 00:00:01,900\nTest clip\n")
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                        "color=c=black:s=320x180:r=24:d=2", "-f", "lavfi", "-i",
                        "sine=frequency=440:duration=1.5:sample_rate=48000",
                        "-vf", r"select=not(eq(n\,12))", "-fps_mode", "vfr",
                        "-c:v", "libx264", "-c:a", "aac", str(self.src)], check=True)

    @staticmethod
    def audio(path):
        with av.open(str(path)) as src:
            return hashlib.sha256(b"".join(bytes(p) for p in src.demux(audio=0))).digest()

    def test_full_length_preserves_pts_audio_and_originals(self):
        originals = [p.read_bytes() for p in (self.src, self.srt)]
        result = render(self.src, self.srt)
        self.assertEqual(result.name, "test clip.zyphx.mp4")
        with av.open(str(self.src)) as a, av.open(str(result)) as b:
            pts = [f.pts * f.time_base for f in a.decode(video=0)]
            frames = list(b.decode(video=0))
            self.assertEqual(len(pts), 47)
            self.assertEqual(pts, [f.pts * f.time_base for f in frames])
            self.assertLess(frames[0].to_ndarray(format="bgr24").max(), 10)
            self.assertGreater(frames[24].to_ndarray(format="bgr24").max(), 170)
        self.assertEqual(self.audio(result), self.audio(self.src))
        self.assertEqual(originals, [p.read_bytes() for p in (self.src, self.srt)])
        with self.assertRaises(ValueError):
            render(self.src, self.srt)

    def test_preview_uses_source_clock_and_keeps_picture_past_audio(self):
        result = render(self.src, self.srt, start=1., duration=1., style="zyphx-gold")
        with av.open(str(result)) as clip:
            self.assertEqual(clip.streams.video[0].frames, 24)
            self.assertEqual(clip.streams.video[0].start_time, 0)
            self.assertGreater(next(clip.decode(video=0)).to_ndarray(format="bgr24").max(), 170)
        with self.assertRaises(ValueError):
            render(self.src, self.srt, start=0., duration=.25)
        self.assertFalse(self.src.with_suffix(".zyphx.mp4").exists())


if __name__ == "__main__":
    unittest.main()
