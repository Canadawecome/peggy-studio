"""Local word recognition and time-constrained subtitle alignment."""
from bisect import bisect_left
from difflib import SequenceMatcher
import math
import os
from pathlib import Path
import re
import subprocess
import unicodedata


_CHUNK = 180.0
_HANDLE = 2.0


def _key(text):
    return "".join(c for c in unicodedata.normalize("NFC", text).casefold() if c.isalnum())


def _load_model(model):
    try:
        from faster_whisper import WhisperModel
        from huggingface_hub.errors import LocalEntryNotFoundError
    except ImportError as exc:
        raise ValueError("Word recognition requires faster-whisper. "
                         "Install with python -m pip install faster-whisper") from exc
    options = dict(device="cpu", compute_type="int8", cpu_threads=min(8, os.cpu_count() or 1))
    try:
        return WhisperModel(str(model), local_files_only=True, **options)
    except LocalEntryNotFoundError:
        print(f"Downloading caption model {model} from Hugging Face...", flush=True)
        return WhisperModel(str(model), **options)


def _audio(video, offset, seconds):
    import numpy as np

    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-ss", str(offset), "-i", str(video),
         "-t", str(seconds), "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
        capture_output=True)
    if result.returncode:
        raise ValueError("Cannot read audio for word timing: " +
                         result.stderr.decode("utf-8", "replace").strip()[-400:])
    return np.frombuffer(result.stdout, dtype="<i2").astype(np.float32) / 32768.


def _speech_present(samples):
    """Skip silent gaps, music beds and isolated sounds before retrying ASR."""
    from faster_whisper.vad import get_speech_timestamps

    regions = get_speech_timestamps(samples, speech_pad_ms=0, min_silence_duration_ms=200)
    voiced = sum(r["end"] - r["start"] for r in regions)
    return voiced >= max(12000, .25 * len(samples))


def _recover_gaps(engine, audio, offset, language, words, left, right):
    """Recover material lost at decoder window boundaries, never recursively."""
    gaps = []
    for i in range(len(words) + 1):
        a = words[i - 1]["end"] if i else left
        b = words[i]["start"] if i < len(words) else right
        if 2.0 <= b - a <= 30.:
            gaps.append((b - a, i, a, b))
    additions = []
    attempts = 0
    for _, i, a, b in sorted(gaps, reverse=True):
        lo, hi = round((a - offset) * 16000), round((b - offset) * 16000)
        if not _speech_present(audio[lo:hi]):
            continue
        # Limit the cost to three short passes per 180 s chunk.
        if attempts >= 3:
            break
        attempts += 1
        first = max(0, lo - 24000)
        window = audio[first:hi + 24000]
        origin = offset + first / 16000
        segments, _ = engine.transcribe(
            window, language=language, word_timestamps=True, vad_filter=False,
            temperature=0., condition_on_previous_text=False)
        extra = []
        for segment in segments:
            for w in segment.words or ():
                begin, finish = origin + float(w.start), origin + float(w.end)
                text = w.word.strip()
                if not text or not a <= (begin + finish) / 2 < b:
                    continue
                begin = max(a, begin, extra[-1]["end"] if extra else a)
                finish = min(b, finish)
                if finish > begin:
                    extra.append(dict(text=text, start=begin, end=finish, confidence=float(w.probability)))
        if extra and i and extra[0]["start"] < a + .12 and _key(extra[0]["text"]) == _key(words[i-1]["text"]):
            extra.pop(0)
        if (extra and i < len(words) and extra[-1]["end"] > b - .12
                and _key(extra[-1]["text"]) == _key(words[i]["text"])):
            extra.pop()
        if (len({_key(w["text"]) for w in extra}) >= max(2, .25 * len(extra))
                and sum(w["confidence"] for w in extra) >= .50 * len(extra)):
            additions.extend(extra)
            print(f"Recovered {len(extra)} words at {a:.2f}–{b:.2f}s", flush=True)
    if additions:
        words.extend(additions)
        words.sort(key=lambda w: w["start"])
    return words


def transcribe(video, *, model="base", language=None, start=0., duration=None):
    """Recognize source-time words in bounded overlapping windows. Audio stays local."""
    if not math.isfinite(start) or start < 0 or (duration is not None and
                                               (not math.isfinite(duration) or duration <= 0)):
        raise ValueError("Invalid transcription interval")
    video = Path(video).resolve(strict=True)
    language = re.split("[-_]", language.lower())[0] if language else None
    end = start + duration if duration is not None else math.inf
    words = []
    engine = None
    left = start
    while left < end:
        right = min(left + _CHUNK, end)
        offset = max(0., left - _HANDLE)
        seconds = right + _HANDLE - offset
        audio = _audio(video, offset, seconds)
        audio_end = offset + len(audio) / 16000
        if audio_end <= left:
            break
        print(f"Timing speech {left:.1f}–{min(right, audio_end):.1f}s ({model})", flush=True)
        try:
            if engine is None:
                engine = _load_model(model)
            first_word = len(words)
            segments, info = engine.transcribe(
                audio, language=language, word_timestamps=True, vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500}, condition_on_previous_text=False)
            for segment in segments:
                for w in segment.words or ():
                    token = w.word.strip()
                    a, b = offset + float(w.start), offset + float(w.end)
                    # Each boundary token belongs to the window containing its midpoint.
                    # For preview edges include a word even if it straddles the cut.
                    middle = (a + b) / 2
                    if not token or (left > start and middle < left) or (right < end and middle >= right):
                        continue
                    if words and a < words[-1]["end"] and _key(token) == _key(words[-1]["text"]):
                        continue
                    a = max(start, a, words[-1]["end"] if words else start)
                    b = min(end, audio_end, b)
                    if b > a:
                        words.append(dict(text=token, start=a, end=b, confidence=float(w.probability)))
            floor = max(left, words[first_word-1]["end"]) if first_word else left
            words[first_word:] = _recover_gaps(
                engine, audio, offset, language or getattr(info, "language", None),
                words[first_word:], floor, min(right, audio_end))
        except Exception as exc:
            raise ValueError(f"Cannot time speech using {model}: {exc}") from exc
        if audio_end < right:
            break
        left = right
    return words


def _weight(token):
    return math.sqrt(max(2, len(token))) + .8 * token.endswith((".", "?", "!", ",", ";", ":"))


def _anchors(tokens, heard, start, end):
    """Maximum-score, in-order token matches. Each block spans at most 64 SRT tokens."""
    if not heard:
        return {}
    keys = [_key(w["text"]) for w in heard]
    n, m = len(tokens), len(keys)
    # Store only score rows and compact back-pointers, even on fast dialogue.
    moves = [bytearray(m + 1) for _ in range(n + 1)]
    scores = [0.] * (m + 1)
    for i, token in enumerate(tokens, 1):
        key = _key(token)
        expected = start + (i - .5) * (end - start) / n
        row = [0.]
        for j, other in enumerate(keys, 1):
            if row[-1] > scores[j]:
                row.append(row[-1])
                moves[i][j] = 1
            else:
                row.append(scores[j])
            if not key or not other:
                continue
            if key == other:
                match = 1.
            elif min(len(key), len(other)) >= 4 and abs(len(key) - len(other)) <= 2:
                match = SequenceMatcher(None, key, other, autojunk=False).ratio()
                if match < .78:
                    continue
                match *= .8
            else:
                continue
            word = heard[j - 1]
            delta = abs((word["start"] + word["end"]) / 2 - expected)
            score = scores[j - 1] + match - .24 * min(1., delta / max(.2, (end - start) / n))
            if score > row[-1]:
                row[-1] = score
                moves[i][j] = 2
        scores = row
    result = {}
    i, j = n, m
    while i and j:
        move = moves[i][j]
        if move == 2:
            result[i - 1] = heard[j - 1]
        i -= move != 1
        j -= move != 0
    # A translated line can still share a name or number with the audio.
    minimum = 1 if n == 1 else max(2, math.ceil(.30 * n))
    return result if len(result) >= minimum else {}


def _timed(tokens, heard, start, end):
    matches = _anchors(tokens, heard, start, end)
    epsilon = min(.045, .5 * (end - start) / len(tokens))
    # Reserve a positive interval for every unmatched token between anchors.
    anchors = []
    earliest = start
    last = 0
    for i, word in sorted(matches.items()):
        onset = max(earliest + (i - last) * epsilon,
                    min(word["start"], end - (len(tokens) - i) * epsilon))
        anchors.append((i, onset, word["end"]))
        earliest, last = onset, i
    anchors.append((len(tokens), end, end))
    cursor, index = start, 0
    for k, (i, onset, off) in enumerate(anchors):
        weight = sum(_weight(t) for t in tokens[index:i])
        for j in range(index, i):
            unit = _weight(tokens[j])
            stop = onset if j == i - 1 else cursor + (onset - cursor) * unit / weight
            yield dict(text=tokens[j], start=cursor, end=stop, timing="estimated")
            weight -= unit
            cursor = stop
        if i < len(tokens):
            following, limit, _ = anchors[k + 1]
            stop = min(max(off, onset + epsilon), limit - (following - i - 1) * epsilon)
            yield dict(text=tokens[i], start=onset, end=stop, timing="aligned")
            cursor, index = stop, i + 1


def align(cues, heard):
    """Keep subtitle spelling, using local speech anchors or weighted interpolation."""
    lines = []
    for cue in sorted(cues, key=lambda c: float(c["start"])):
        start, end = float(cue["start"]), float(cue["end"])
        if not 0 <= start < end or not math.isfinite(end):
            raise ValueError("Invalid subtitle times")
        tokens = cue["text"].split()
        if not tokens:
            continue
        if lines and lines[-1][0] == start:
            lines[-1][1] = max(lines[-1][1], end)
            lines[-1][2].extend(tokens)
        else:
            if lines:
                lines[-1][1] = min(lines[-1][1], start)
            lines.append([start, end, tokens])

    def mid(w):
        return (w["start"] + w["end"]) / 2

    words = sorted((w for w in heard if w["start"] < w["end"]), key=mid)
    mids = [mid(w) for w in words]
    result = []
    for start, end, tokens in lines:
        # Avoid a quadratic full-episode alignment if the SRT has one giant line.
        size = 64
        for index in range(0, len(tokens), size):
            subset = tokens[index:index + size]
            a = start + (end - start) * index / len(tokens)
            b = end if index + size >= len(tokens) else start + (end - start) * (index + size) / len(tokens)
            local = words[bisect_left(mids, a):bisect_left(mids, b)]
            result.extend(_timed(subset, local, a, b))
    return result
