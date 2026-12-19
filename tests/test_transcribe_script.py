"""The older transcription script: line times must follow the speech, not the length of the text."""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("openai")

import transcribe_ru_diarized_srt_openai as script  # noqa: E402
from freedom_clips.dubbing.transcript import Word  # noqa: E402
from freedom_clips.srt import parse_srt  # noqa: E402


def test_second_sentence_of_a_segment_starts_after_the_pause(tmp_path: Path):
    segments = [script.Segment(0.0, 20.0, "SPEAKER_A", "Она ушла из дома рано утром. Потом она вернулась.")]
    heard = [
        Word("Она", 0.0, 0.3), Word("ушла", 0.3, 0.7), Word("из", 0.7, 0.8), Word("дома", 0.8, 1.2),
        Word("рано", 1.2, 1.6), Word("утром.", 1.6, 2.0),
        Word("Потом", 18.0, 18.5), Word("она", 18.5, 18.8), Word("вернулась.", 18.8, 19.6),
    ]
    out = tmp_path / "out.srt"
    script.write_srt(segments, heard, out)
    first, second = parse_srt(out)
    assert (first.start, first.end) == (0.0, 2.0)
    assert (second.start, second.end) == (18.0, 19.6)
    assert second.text == "[SPEAKER_A] Потом она вернулась."


def test_option_names_say_what_they_do():
    parse = script.build_parser().parse_args
    required = ["--input", "a.mp4", "--outdir", "out"]
    assert parse(required).keep_subtitle_credits is False
    assert parse([*required, "--keep_subtitle_credits"]).keep_subtitle_credits is True
    assert parse([*required, "--keep_hallucination_filter"]).keep_subtitle_credits is True  # old name, same effect
