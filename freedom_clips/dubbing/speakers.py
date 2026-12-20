"""Compares how voices sound, so that one person keeps one name through the whole film.

The service that writes the transcript sometimes gives one person several names.
"""
from __future__ import annotations

import hashlib
import os
import re
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .transcript import SINGING

MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
    "wespeaker_en_voxceleb_resnet34_LM.onnx"
)
MODEL_SHA256 = "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b"
CACHE = Path.home() / ".cache" / "freedom-clips"

SHORTEST_SEC = 1.0    # less sound than this says nothing about a voice
CLEAR_SEC = 2.5       # lines at least this long decide which voices there are
LONGEST_SEC = 20.0    # more sound adds time and no certainty
SAME_VOICE = 0.6      # average likeness above which two groups of lines are one person
KNOWN_VOICE = 0.5     # likeness at which a line is given to a person
CLEARLY_CLOSER = 0.1  # and how much closer it must be to that person than to the next one


def _model() -> Path:
    """The voice model (27 MB), downloaded once."""
    path = CACHE / MODEL_URL.rsplit("/", 1)[1]
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        urllib.request.urlretrieve(MODEL_URL, temporary)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != MODEL_SHA256:
            temporary.unlink()
            raise RuntimeError(f"The voice model from {MODEL_URL} is damaged. Try again.")
        os.replace(temporary, path)
    return path


def voice_prints(
    lines: Sequence[dict[str, Any]], audio: Any, rate: int, note: Callable[[str], None]
) -> dict[int, Any]:
    """Line id -> a vector that is alike for lines of the same person."""
    import numpy as np

    try:
        import sherpa_onnx
    except ImportError as exc:
        raise RuntimeError("sherpa-onnx is not installed. Run: pip install -e .[dub]") from exc
    reader = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(_model()), num_threads=2)
    )
    prints = {}
    for number, line in enumerate(lines, 1):
        if number % 100 == 0:
            note(f"comparing voices: line {number} of {len(lines)}")
        length = line["end"] - line["start"]
        if length < SHORTEST_SEC or line["speaker"] == SINGING:
            continue
        start = int(line["start"] * rate)
        stream = reader.create_stream()
        stream.accept_waveform(rate, audio[start: start + int(min(length, LONGEST_SEC) * rate)])
        stream.input_finished()
        vector = np.array(reader.compute(stream))
        prints[line["id"]] = vector / np.linalg.norm(vector)
    return prints


def _groups(ids: list[int], prints: Mapping[int, Any]) -> dict[int, int]:
    """Line id -> number of its voice."""
    import numpy as np
    from scipy.cluster.hierarchy import fcluster, linkage

    if len(ids) < 2:
        return {number: 1 for number in ids}
    tree = linkage(np.array([prints[number] for number in ids]), method="average", metric="cosine")
    return dict(zip(ids, (int(group) for group in fcluster(tree, 1 - SAME_VOICE, criterion="distance"))))


def match_speakers(lines: list[dict[str, Any]], prints: Mapping[int, Any]) -> None:
    """Rename the speakers so that every voice has one name. Doubtful lines get a note."""
    import numpy as np

    spoken = [line for line in lines if line["speaker"] != SINGING]
    group = _groups([x["id"] for x in spoken if x["id"] in prints and x["end"] - x["start"] >= CLEAR_SEC], prints)
    if not group:
        return
    # A voice heard in one line only is usually that line's noise or two people at once, not a new person.
    size = Counter(group.values())
    if max(size.values()) > 1:
        group = {number: voice for number, voice in group.items() if size[voice] > 1}
    centre = {}
    for voice in set(group.values()):
        total = np.sum([prints[number] for number in group if group[number] == voice], axis=0)
        centre[voice] = total / np.linalg.norm(total)
    sure = [line for line in spoken if line["id"] in group]

    def by_label(line: dict[str, Any], label: str) -> int | None:
        """The voice that this label means near this line."""
        same = [other for other in sure if other["speaker"] == label]
        return group[min(same, key=lambda other: abs(other["start"] - line["start"]))["id"]] if same else None

    chosen: dict[int, int | None] = dict(group)
    doubtful: set[int] = set()
    for line in spoken:
        number = line["id"]
        if number in group:
            continue
        named = by_label(line, line["speaker"])
        chosen[number] = named
        if number in prints:
            likeness = sorted(((float(prints[number] @ centre[voice]), voice) for voice in centre), reverse=True)
            best, voice = likeness[0]
            second = likeness[1][0] if len(likeness) > 1 else -1.0
            if best >= KNOWN_VOICE and best - second >= CLEARLY_CLOSER:
                chosen[number] = voice
            elif best < KNOWN_VOICE or voice != named:
                doubtful.add(number)
        elif named is None:
            doubtful.add(number)

    # Labels are replaced only now, because by_label needs the old ones.
    also = {
        line["id"]: [
            by_label(line, found[1]) if (found := re.fullmatch(r"(\S+) also speaks here", text)) else text
            for text in line["review"]
        ]
        for line in spoken
    }
    names: dict[Any, str] = {}
    for line in spoken:
        voice = chosen[line["id"]]
        key = line["speaker"] if voice is None else voice
        names.setdefault(key, f"speaker_{len(names)}")
        line["speaker"] = names[key]
    for line in spoken:
        line["review"] = [
            text if isinstance(text, str) else f"{names[text]} also speaks here"
            for text in also[line["id"]]
            if text is not None and (isinstance(text, str) or names[text] != line["speaker"])
        ]
        if line["id"] in doubtful:
            line["review"].append("not sure who speaks")
