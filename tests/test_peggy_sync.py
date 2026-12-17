"""Offline checks for caption timing. No speech model or network required."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import peggy_sync


def line(text, a, b):
    return dict(text=text, start=a, end=b)


class AlignmentTests(unittest.TestCase):
    def check_times(self, words):
        previous = 0.
        for word in words:
            self.assertGreaterEqual(word["start"], previous)
            self.assertGreater(word["end"], word["start"])
            previous = word["end"]

    def test_preserve_written_names_and_interpolate_gaps(self):
        cues = [line("Steve Carell, really on fire!", 4, 7)]
        heard = [line("Steve", 4.11, 4.51), line("Carrell", 4.51, 4.9),
                 line("on", 5.6, 5.7), line("fire", 5.8, 6.2)]
        words = peggy_sync.align(cues, heard)
        self.check_times(words)
        self.assertEqual(" ".join(w["text"] for w in words), cues[0]["text"])
        self.assertEqual([w["timing"] for w in words],
                         ["aligned", "aligned", "estimated", "aligned", "aligned"])
        self.assertEqual((words[2]["start"], words[2]["end"]), (4.9, 5.6))
        self.assertEqual(words[4]["start"], 5.8)

    def test_foreign_text_does_not_borrow_isolated_anchor(self):
        cue = [line("Tôi là Steve đây.", 0, 4)]
        words = peggy_sync.align(cue, [line("Hello", 0., 1.), line("Steve", 1., 1.1)])
        self.assertEqual(words, peggy_sync.align(cue, []))
        self.assertTrue(all(w["timing"] == "estimated" for w in words))

    def test_repeated_words_and_missing_syllables(self):
        cue = [line("I love you, I love music.", 0, 1)]
        heard = [line("I", 0, .2), line("love", .2, .3), line("I", .3, .4),
                 line("love", .4, .7), line("music", .7, 1.)]
        words = peggy_sync.align(cue, heard)
        self.check_times(words)
        self.assertEqual(words[2]["timing"], "estimated")
        self.assertEqual(words[3]["start"], .3)
        self.assertEqual(words[4]["start"], .4)

    def test_weighted_timing_with_overlap_and_gaps(self):
        cues = [line("A revolution!", 2, 4), line("Hi", 3, 5), line("OK.", 3, 4),
                line("After the pause", 6, 7)]
        words = peggy_sync.align(cues, [])
        self.check_times(words)
        self.assertEqual(words[0]["start"], 2.)
        self.assertLess(words[0]["end"], 2.5)
        self.assertEqual(words[1]["end"], 3.)
        self.assertEqual(words[3]["end"], 5.)
        self.assertEqual(words[4]["start"], 6.)
        self.assertEqual(words[-1]["end"], 7.)
        self.assertEqual(cues[0]["end"], 4.)

    def test_large_cue_and_invalid_input(self):
        text = " ".join(["long cue"] * 270)
        words = peggy_sync.align([line(text, 1, 120)], [])
        self.check_times(words)
        self.assertEqual(len(words), 540)
        self.assertEqual(words[-1]["end"], 120.)
        self.assertEqual(peggy_sync.align([], []), [])
        with self.assertRaises(ValueError):
            peggy_sync.align([line("bad", 2, 2)], [])


def segment(*words):
    return ([SimpleNamespace(words=[
        SimpleNamespace(word=t, start=a, end=b, probability=.9) for t, a, b in words])], None)


class SpeechTests(unittest.TestCase):
    @patch("peggy_sync._speech_present", lambda samples: False)
    @patch("peggy_sync._audio")
    @patch("peggy_sync._load_model")
    def test_preview_source_clock_with_handles(self, load, audio):
        audio.return_value = range(16000 * 7)
        engine = load.return_value
        engine.transcribe.return_value = segment(
            ("prior", 0., .6), (" Hello", 2.2, 2.5), (" world!", 4.7, 5.1), ("next", 6, 7))
        out = peggy_sync.transcribe(__file__, model="tiny", start=30, duration=3, language="en-US")
        load.assert_called_once_with("tiny")
        self.assertEqual(audio.call_args.args, (Path(__file__).resolve(), 28., 7.))
        self.assertEqual(engine.transcribe.call_args.kwargs["language"], "en")
        self.assertTrue(engine.transcribe.call_args.kwargs["word_timestamps"])
        self.assertEqual([w["text"] for w in out], ["Hello", "world!"])
        self.assertEqual(out[0]["start"], 30.2)
        self.assertEqual(out[-1]["end"], 33.)
        self.assertEqual(out[1]["confidence"], .9)

    @patch("peggy_sync._speech_present", lambda samples: False)
    @patch("peggy_sync._CHUNK", 5.)
    @patch("peggy_sync._audio")
    @patch("peggy_sync._load_model")
    def test_chunk_ownership_at_boundary(self, load, audio):
        audio.side_effect = [range(7 * 16000), range(5 * 16000)]
        engine = Mock()
        load.return_value = engine
        engine.transcribe.side_effect = [
            segment(("first", 4.2, 4.7), ("two", 4.8, 5.3)),
            segment(("first", 1.2, 1.7), ("two", 1.8, 2.3), ("end", 4.8, 5.0))]
        words = peggy_sync.transcribe(__file__)
        self.assertEqual([w["text"] for w in words], ["first", "two", "end"])
        self.assertEqual(words[-1]["end"], 8.)
        self.assertEqual(load.call_count, 1)

    @patch("peggy_sync._speech_present", lambda samples: True)
    def test_voice_gap_recovers_sentence_without_context_words(self):
        engine = Mock()
        # Gap 13–17 s, padded window starts at 11.5 s.
        engine.transcribe.return_value = segment(
            ("first", 1., 1.5), ("recover", 2., 2.5), ("this", 2.8, 3.),
            ("sentence", 3., 4.), ("next", 5.2, 5.5))
        before = [line("first", 12., 13.), line("Next!", 17., 18.)]
        words = peggy_sync._recover_gaps(engine, range(160000), 10., "en", before, 12., 18.)
        self.assertEqual([w["text"] for w in words], ["first", "recover", "this", "sentence", "Next!"])
        self.assertEqual(words[1]["start"], 13.5)
        self.assertEqual(engine.transcribe.call_count, 1)

    @patch("peggy_sync._speech_present")
    def test_skip_silence_and_discard_repetitions(self, present):
        engine = Mock()
        present.return_value = False
        self.assertEqual(peggy_sync._recover_gaps(engine, range(64000), 0., "en", [], 0., 4.), [])
        engine.transcribe.assert_not_called()
        present.return_value = True
        engine.transcribe.return_value = segment(("Oh", .2, .6), ("Oh", .6, 1.), ("oh!", 1., 1.5))
        self.assertEqual(peggy_sync._recover_gaps(engine, range(64000), 0., "en", [], 0., 4.), [])

    def test_invalid_duration(self):
        with self.assertRaises(ValueError):
            peggy_sync.transcribe(__file__, duration=0.)


if __name__ == "__main__":
    unittest.main()
