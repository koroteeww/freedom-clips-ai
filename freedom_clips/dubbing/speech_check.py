"""Was the line spoken as written? Listens with local Whisper and compares."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from .transcript import extract_speech, hear, normalize, read_wav
from .voices import RATE, read_pcm, seconds, write_wav

MIN_SCORE = 0.8
MAX_EXTRA = 10  # letters in a row that were added or left out
BETWEEN_SEC = 1.5


@dataclass(frozen=True)
class Match:
    score: float
    ok: bool


def compare(script: str, heard: str) -> Match:
    """Compare letters, not words: a speech model spells the same sound in different ways."""
    a = "".join(normalize(word) for word in script.split())
    b = "".join(normalize(word) for word in heard.split())
    matcher = SequenceMatcher(a=a, b=b, autojunk=False)
    extra = max((abs((a2 - a1) - (b2 - b1)) for kind, a1, a2, b1, b2 in matcher.get_opcodes() if kind != "equal"),
                default=0)
    score = round(matcher.ratio(), 3)
    return Match(score, score >= MIN_SCORE and extra < MAX_EXTRA)


def listen_back(
    paths: Sequence[Path], scripts: Sequence[str], language: str, model: str, work: Path, on_progress: Callable[[str], None]
) -> list[str]:
    """What is heard in each file.

    The files are joined first, which is much faster than one by one. Whisper sometimes skips
    a piece of a long recording, so a line that does not match is heard again on its own.
    """
    if not paths:
        return []
    joined, places, at = b"", [], 0.0
    gap = bytes(int(BETWEEN_SEC * RATE) * 2)
    for path in paths:
        pcm = read_pcm(path)
        places.append((at - BETWEEN_SEC / 2, at + seconds(pcm) + BETWEEN_SEC / 2))
        joined += pcm + gap
        at += seconds(pcm) + BETWEEN_SEC
    whole = write_wav(work / "check_24k.wav", joined)
    audio = read_wav(extract_speech(whole, work / "check_16k.wav", 0.0, at))
    words = hear(audio, language, model, lambda t: on_progress(f"checked {min(t, at):.0f} of {at:.0f} s"))
    heard = [
        " ".join(word.text for word in words if first <= (word.start + word.end) / 2 < last)
        for first, last in places
    ]
    for number, (path, script) in enumerate(zip(paths, scripts)):
        if compare(script, heard[number]).ok:
            continue
        on_progress(f"listening to {path.name} again on its own")
        alone = read_wav(extract_speech(path, work / "check_16k.wav", 0.0, seconds(read_pcm(path))))
        again = " ".join(word.text for word in hear(alone, language, model))
        if compare(script, again).score > compare(script, heard[number]).score:
            heard[number] = again
    return heard
