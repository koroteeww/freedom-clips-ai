"""Matching speakers by how they sound. Voices are invented vectors; no model is needed."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from freedom_clips.dubbing.speakers import match_speakers  # noqa: E402

PEOPLE = np.eye(8)[:3]


def film(*rows: tuple[str, int, float], loudness_of_noise: float = 0.3) -> tuple[list[dict], dict[int, np.ndarray]]:
    """Rows of (service label, real person, seconds). Every line sounds a little different."""
    random = np.random.default_rng(1)
    lines, prints = [], {}
    for number, (label, person, seconds) in enumerate(rows, 1):
        lines.append({"id": number, "start": number * 10.0, "end": number * 10.0 + seconds, "speaker": label,
                      "text": "x", "dub": True, "review": []})
        if seconds >= 1:
            noise = random.normal(size=8)
            vector = PEOPLE[person] + loudness_of_noise * noise / np.linalg.norm(noise)
            prints[number] = vector / np.linalg.norm(vector)
    return lines, prints


def names(lines: list[dict]) -> list[str]:
    return [line["speaker"][-1] for line in lines]


def test_one_person_with_two_labels_becomes_one_speaker():
    lines, prints = film(("speaker_13", 0, 5), ("speaker_13", 0, 5), ("speaker_4", 1, 5), ("speaker_4", 1, 5),
                         ("speaker_15", 0, 5), ("speaker_15", 0, 5))
    match_speakers(lines, prints)
    assert names(lines) == list("001100")


def test_two_people_under_one_label_are_told_apart():
    lines, prints = film(("a", 0, 5), ("a", 0, 5), ("a", 1, 5), ("b", 1, 5), ("a", 1, 1.5))
    match_speakers(lines, prints)
    assert names(lines) == list("00111")
    assert lines[4]["review"] == []


def test_line_too_short_to_compare_follows_its_label_near_by():
    lines, prints = film(("a", 0, 5), ("a", 0, 5), ("b", 1, 5), ("b", 1, 5), ("b", 1, 0.5))
    match_speakers(lines, prints)
    assert names(lines) == list("00111")


def test_voice_unlike_all_others_is_marked():
    lines, prints = film(("a", 0, 5), ("a", 0, 5), ("a", 2, 4))
    match_speakers(lines, prints)
    assert names(lines) == list("000")
    assert lines[2]["review"] == ["not sure who speaks"]


def test_singing_keeps_its_label_and_notes_use_the_new_names():
    lines, prints = film(("a", 0, 5), ("a", 0, 5), ("b", 1, 5), ("b", 1, 5), ("c", 0, 5), ("singing", 2, 5))
    lines[0]["review"] = ["b also speaks here"]
    lines[1]["review"] = ["c also speaks here", "other note"]
    match_speakers(lines, prints)
    assert lines[5]["speaker"] == "singing"
    assert lines[0]["review"] == ["speaker_1 also speaks here"]
    assert lines[1]["review"] == ["other note"]  # c turned out to be the same person


def test_nothing_to_compare_changes_nothing():
    lines, _ = film(("a", 0, 5), ("b", 1, 5))
    match_speakers(lines, {})
    assert [line["speaker"] for line in lines] == ["a", "b"]
