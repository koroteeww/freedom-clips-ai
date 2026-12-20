"""Who speaks each line, and whether the voice is male or female."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from ..srt import parse_srt
from .costs import CostLog, transcription_cost
from .transcript import SINGING, Token, Word, normalize

SPEAKER_MODEL = "elevenlabs/scribe-v2"
SUNG = re.compile(r"\b(по[её]т|поют|пение|sing|singing|sings|singt|singen|gesang|song)\b", re.IGNORECASE)
MALE_BELOW_HZ = 140.0
FEMALE_ABOVE_HZ = 160.0
MIN_VOICED_SEC = 0.3
OLD_TIME_ERROR_SEC = 30.0  # how wrong the times in an imported file may be


@dataclass(frozen=True)
class Label:
    start: float
    end: float
    speaker: str
    text: str


def ask_service(client: Any, audio: Path, seconds: float, language: str, model: str, costs: CostLog) -> list[Token]:
    """One paid request: the spoken words in order, each with its speaker."""
    expected = transcription_cost(model, seconds)
    costs.check(expected)
    with audio.open("rb") as file:
        response = client.audio.transcriptions.with_raw_response.create(
            model=model,
            file=file,
            language=language,
            response_format="verbose_json",
            timestamp_granularities=["word"],
            extra_body={"diarize": True},
        )
    reply = json.loads(response.text)
    cost = (reply.get("usage") or {}).get("cost")
    costs.record("prepare", model, expected if cost is None else cost, estimated=cost is None)
    words = reply.get("words") or []
    if words and all(word.get("speaker") is None for word in words):
        raise RuntimeError(f"{model} returned no speaker labels")
    return [
        (word["word"], None if word.get("speaker") is None else f"speaker_{word['speaker']}") for word in words
    ]


def drop_sound_notes(tokens: Sequence[Token]) -> list[Token]:
    """Remove notes such as ``[background music]``, which may be spread over several words.

    Words that follow a note such as ``[choir sings]`` get the speaker ``singing``, until
    another note or another speaker.
    """
    result: list[Token] = []
    inside, note, sung, singer = False, "", False, None
    for text, speaker in tokens:
        kept = ""
        for char in text:
            if char == "[":
                inside, note = True, ""
            elif char == "]":
                inside = False
                sung, singer = bool(SUNG.search(note)), speaker
            elif inside:
                note += char
            else:
                kept += char
        note += " "
        if kept.strip():
            sung = sung and speaker == singer
            result.append((kept.strip(), SINGING if sung else speaker))
    return result


def read_labels(path: Path, offset: float = 0.0) -> list[Label]:
    """Labels from an SRT whose lines begin with ``[SPEAKER]``, or from JSON rows with ``speaker``.

    ``offset`` is added to the file's times to get the time in the video.
    """
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data["items"] if isinstance(data, dict) else data
        return [
            Label(row["start"] + offset, row["end"] + offset, row["speaker"], row.get("ru") or row.get("text") or "")
            for row in rows
        ]
    labels = []
    for cue in parse_srt(path):
        match = re.match(r"\[([^\]]+)\]\s*(.*)", cue.text)
        if match:
            labels.append(Label(cue.start + offset, cue.end + offset, match[1].strip(), match[2]))
    if not labels:
        raise ValueError(f"No [SPEAKER] labels found in {path}")
    return labels


def apply_labels(words: Sequence[Word], labels: Sequence[Label]) -> list[Word]:
    """Find each label's words in the transcript. The old times only narrow the search."""
    if not words:
        return []
    first, last = words[0].start - OLD_TIME_ERROR_SEC, words[-1].end + OLD_TIME_ERROR_SEC
    old = [
        (normalize(word), label.speaker)
        for label in labels
        if label.end > first and label.start < last
        for word in label.text.split()
        if normalize(word)
    ]
    matcher = SequenceMatcher(a=[word for word, _ in old], b=[normalize(word.text) for word in words], autojunk=False)
    result = [replace(word, speaker=None) for word in words]
    for a, b, size in matcher.get_matching_blocks():
        for i in range(size):
            result[b + i] = replace(result[b + i], speaker=old[a + i][1])
    return result


def _voiced_pitch(audio: Any, rate: int) -> Any:
    """Pitch in Hz for every 20 ms of voiced sound."""
    import librosa
    import numpy as np

    if len(audio) < rate // 5:
        return np.array([])
    pitch, voiced, _ = librosa.pyin(audio, fmin=65, fmax=400, sr=rate, frame_length=1024, hop_length=rate // 50)
    return pitch[voiced & ~np.isnan(pitch)]


def _voice(pitches: Any) -> tuple[str, float | None]:
    import numpy as np

    if len(pitches) < MIN_VOICED_SEC * 50:
        return "unknown", None
    hz = round(float(np.median(pitches)), 1)
    return ("male" if hz < MALE_BELOW_HZ else "female" if hz > FEMALE_ABOVE_HZ else "unknown"), hz


def build_cast(lines: list[dict[str, Any]], audio: Any, rate: int) -> dict[str, dict[str, Any]]:
    """Decide male or female per speaker. Adds a note to every line that does not fit."""
    import numpy as np

    measured = [_voiced_pitch(audio[int(line["start"] * rate): int(line["end"] * rate)], rate) for line in lines]
    speakers: dict[str, dict[str, Any]] = {}
    for name in dict.fromkeys(line["speaker"] for line in lines):
        own = [pitch for line, pitch in zip(lines, measured) if line["speaker"] == name]
        voice, hz = _voice(np.concatenate(own))
        speakers[name] = {"voice": voice, "pitch_hz": hz, "lines": len(own), "voices": {}}
    for line, pitch in zip(lines, measured):
        voice, hz = _voice(pitch)
        expected = speakers[line["speaker"]]["voice"]
        if hz is None:
            line["review"].append("too little voice to measure pitch")
        elif voice != expected and "unknown" not in (voice, expected):
            line["review"].append(f"sounds {voice} ({hz:.0f} Hz), but the speaker is {expected}")
    return speakers
