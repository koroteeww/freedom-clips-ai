"""Lines of speech with the times at which they are really spoken."""
from __future__ import annotations

import re
import unicodedata
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..ffmpeg import run

RATE = 16000
PAUSE_SEC = 2.0       # silence that ends a line even without a full stop
UPLOAD_LIMIT_BYTES = 24_000_000  # OpenRouter takes files up to 25 MB
EDGE_SEC = 0.2        # how far a line may reach past the edge of the part
FASTEST_SPEECH = 24.0 # letters a second; a line that seems faster was not heard where it is
SINGING = "singing"   # the speaker of words that are sung; they are never dubbed
MINOR_SPEAKER = 0.1   # share of a line above which a second speaker is worth a look


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float
    speaker: str | None = None
    guessed: bool = False  # nobody heard this word, so its time comes from its neighbours


Token = tuple[str, str | None]  # text, speaker

_CREDITS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"(редактор|корректор|перевод|расшифровка|автор)\s+субтитров",
        r"субтитр\w*\s+(сделал|создал|подготовил|предоставил)",
        r"продолжение\s+следует",
        r"спасибо\s+за\s+просмотр",
        r"подписывайтесь\s+на\s+канал",
    )
]


def is_subtitle_credit(text: str) -> bool:
    """Phrases that speech models invent from subtitle files when nobody is speaking."""
    return any(pattern.search(text) for pattern in _CREDITS)


def normalize(text: str) -> str:
    """Letters, marks and digits only. Marks matter: without them Hindi words fall apart."""
    text = unicodedata.normalize("NFC", text).lower().replace("ё", "е")
    return "".join(ch for ch in text if unicodedata.category(ch)[0] in "LMN")


def upload_bitrate(duration: float) -> int:
    """Bits per second at which a recording of this length is small enough to upload."""
    rate = min(int(UPLOAD_LIMIT_BYTES * 8 / duration * 0.9), 48_000)  # Opus may go a little over its target
    if rate < 16_000:
        raise ValueError(f"{duration / 3600:.1f} hours is too long for one request. Dub the film in parts.")
    return rate


def extract_speech(video: Path, out: Path, start: float, duration: float) -> Path:
    """Mono sound at 16 kHz: WAV, or Opus small enough to upload if the file name ends in .ogg."""
    packed = ["-c:a", "libopus", "-b:a", str(upload_bitrate(duration))] if out.suffix == ".ogg" else []
    run([
        "ffmpeg", "-y", "-ss", f"{start:.6f}", "-i", str(video), "-t", f"{duration:.6f}",
        "-vn", "-ac", "1", "-ar", str(RATE), *packed, str(out),
    ])
    return out


def read_wav(path: Path) -> Any:
    import numpy as np

    with wave.open(str(path), "rb") as file:
        return np.frombuffer(file.readframes(file.getnframes()), np.int16).astype("float32") / 32768.0


@lru_cache(maxsize=1)
def _whisper(model_name: str) -> Any:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("Local speech recognition is not installed. Run: pip install -e .[dub]") from exc
    return WhisperModel(model_name, device="cpu", compute_type="int8")


def hear(
    audio: Any, language: str, model_name: str = "medium", on_progress: Callable[[float], None] | None = None
) -> list[Word]:
    """Words with times from a local Whisper model. ``audio`` is 16 kHz mono float32."""
    segments, _ = _whisper(model_name).transcribe(audio, language=language, word_timestamps=True, condition_on_previous_text=False)
    words: list[Word] = []
    for segment in segments:
        words += [Word(w.word.strip(), float(w.start), float(w.end)) for w in segment.words or [] if w.word.strip()]
        if on_progress:
            on_progress(segment.end)
    return words


def split_words(text: str) -> list[Token]:
    return [(word, None) for word in text.split()]


def _ends_sentence(text: str) -> bool:
    return text.rstrip("\"'»”’) -–—").endswith((".", "!", "?", "…"))


def match_times(tokens: Sequence[Token], heard: Sequence[Word]) -> list[Word]:
    """Give each word of a better text the time at which that word was heard."""
    spoken: list[Token] = []
    for text, speaker in tokens:
        if normalize(text):
            spoken.append((text, speaker))
        elif spoken:  # a dash or other lone sign belongs to the word before it
            spoken[-1] = (f"{spoken[-1][0]} {text}", spoken[-1][1])
    heard = [word for word in heard if normalize(word.text)]
    matcher = SequenceMatcher(
        a=[normalize(text) for text, _ in spoken], b=[normalize(word.text) for word in heard], autojunk=False
    )
    result: list[Word] = []
    for kind, a1, a2, b1, b2 in matcher.get_opcodes():
        block = spoken[a1:a2]
        if kind == "delete":
            for text, speaker in block:
                begins = not result or _ends_sentence(result[-1].text)
                at = heard[b1].start if begins and b1 < len(heard) else (result[-1].end if result else 0.0)
                result.append(Word(text, at, at, speaker, guessed=True))
        elif len(block) == b2 - b1:
            result += [Word(t, w.start, w.end, s) for (t, s), w in zip(block, heard[b1:b2])]
        elif block:  # a different number of words: share the time they take together
            begin, step = heard[b1].start, (heard[b2 - 1].end - heard[b1].start) / len(block)
            result += [Word(t, begin + i * step, begin + (i + 1) * step, s) for i, (t, s) in enumerate(block)]
    return result


def _line(words: list[Word], duration: float, expect_speaker: bool) -> dict[str, Any]:
    review: list[str] = []
    start, end = words[0].start, words[-1].end
    inside = start >= -EDGE_SEC and end <= duration + EDGE_SEC
    sung = words[0].speaker == SINGING
    if sung:
        review.append("singing, stays as it is in the film")
    elif not inside:
        review.append("cut by the edge of the part, will not be dubbed")
    if words[0].guessed or words[-1].guessed:
        review.append("the first or last word was not heard, check the time")

    spoken: dict[str, float] = {}
    for word in words:
        if word.speaker is not None:
            spoken[word.speaker] = spoken.get(word.speaker, 0.0) + max(word.end - word.start, 0.05)
    ranked = sorted(spoken, key=lambda name: -spoken[name])
    if len(ranked) > 1 and spoken[ranked[1]] > MINOR_SPEAKER * sum(spoken.values()):
        review.append(f"{ranked[1]} also speaks here")
    if not ranked and expect_speaker:
        review.append("speaker not found")
    return {
        "id": 0,
        "start": round(max(start, 0.0), 3),
        "end": round(min(end, duration), 3),
        "text": " ".join(word.text for word in words).replace('"', "").strip(),
        "speaker": ranked[0] if ranked else "unknown",
        "dub": inside and not sung,
        "review": review,
    }


def build_lines(words: Sequence[Word], duration: float) -> list[dict[str, Any]]:
    """Whole sentences inside a part that lasts ``duration`` seconds. Times count from its beginning."""
    groups: list[list[Word]] = []
    for word in words:
        if (
            not groups
            or _ends_sentence(groups[-1][-1].text)
            or word.start - groups[-1][-1].end >= PAUSE_SEC
            or (word.speaker == SINGING) != (groups[-1][-1].speaker == SINGING)
        ):
            groups.append([])
        groups[-1].append(word)
    labelled = any(word.speaker is not None for word in words)
    lines = [
        _line(group, duration, labelled)
        for group in groups
        if group[-1].end > EDGE_SEC and group[0].start < duration - EDGE_SEC
    ]
    lines = [line for line in lines if not is_subtitle_credit(line["text"])]
    for number, line in enumerate(lines, 1):
        line["id"] = number
    return lines


def shift(words: Sequence[Word], seconds: float) -> list[Word]:
    return [replace(word, start=word.start + seconds, end=word.end + seconds) for word in words]


def _rushed(line: dict[str, Any]) -> bool:
    return line["dub"] and len(line["text"]) > FASTEST_SPEECH * max(line["end"] - line["start"], 0.05)


def listen_again(lines: list[dict[str, Any]], listen: Callable[[float, float], Sequence[Word]]) -> list[int]:
    """Correct the times of lines that Whisper skipped in a long recording, by hearing only their place again.

    ``listen`` gets the start and end of a piece and returns its words, timed from its start.
    Returns the ids of the corrected lines. Lines that are still too fast are marked.
    """
    corrected: list[int] = []
    first = 0
    while first < len(lines):
        if not _rushed(lines[first]):
            first += 1
            continue
        last = first
        while last + 1 < len(lines) and _rushed(lines[last + 1]):
            last += 1
        # The neighbours are heard too, because they show where this place is.
        near = lines[max(first - 1, 0): last + 2]
        begin, end = max(near[0]["start"] - 0.5, 0.0), near[-1]["end"] + 0.5
        tokens = [(word, str(line["id"])) for line in near for word in line["text"].split()]
        heard = [word for word in listen(begin, end) if normalize(word.text)]
        known = {normalize(word.text) for word in heard}
        timed = match_times(tokens, heard) if heard else []
        for line in near:
            if not _rushed(line):
                continue
            own = [word for word in timed if word.speaker == str(line["id"])]
            found = sum(normalize(word.text) in known for word in own)
            if own and found >= len(own) / 2:
                start, stop = begin + own[0].start, begin + own[-1].end
                place = lines.index(line)
                in_order = place == 0 or start >= lines[place - 1]["start"]
                if in_order and len(line["text"]) <= FASTEST_SPEECH * (stop - start):
                    line["start"], line["end"] = round(start, 3), round(stop, 3)
                    corrected.append(line["id"])
                    continue
            line["review"].append("spoken too fast to be true, check the time")
        first = last + 1
    return corrected
