from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from freedom_clips.dubbing import cast
from freedom_clips.dubbing.costs import CostLog, SpendingLimitReached
from freedom_clips.dubbing.transcript import Word, build_lines

pytest.importorskip("librosa")
RATE = 16000


def tone(hz: float, seconds: float) -> np.ndarray:
    t = np.arange(int(RATE * seconds)) / RATE
    return (0.2 * sum(np.sin(2 * np.pi * hz * n * t) / n for n in range(1, 6))).astype("float32")


def line(index: int, start: float, end: float, speaker: str) -> dict:
    return {"id": index, "start": start, "end": end, "text": "x", "speaker": speaker, "dub": True, "review": []}


@pytest.mark.parametrize("hz, voice", [(85.0, "male"), (200.0, "female"), (150.0, "unknown")])
def test_pitch_decides_the_voice(hz: float, voice: str):
    lines = [line(1, 0.0, 2.0, "a")]
    speakers = cast.build_cast(lines, tone(hz, 2.0), RATE)
    assert speakers["a"]["voice"] == voice
    assert speakers["a"]["pitch_hz"] == pytest.approx(hz, rel=0.05)


def test_line_too_quiet_to_measure_keeps_the_speakers_voice_and_is_marked():
    audio = np.concatenate([tone(200, 2.0), np.zeros(2 * RATE, "float32")])
    lines = [line(1, 0.0, 2.0, "a"), line(2, 2.0, 4.0, "a")]
    speakers = cast.build_cast(lines, audio, RATE)
    assert speakers["a"]["voice"] == "female"
    assert lines[0]["review"] == []
    assert "pitch" in lines[1]["review"][0]


def test_one_odd_line_does_not_change_the_speaker_but_is_marked():
    audio = np.concatenate([tone(200, 1.0)] * 9 + [tone(85, 1.0)])
    lines = [line(i + 1, float(i), i + 1.0, "a") for i in range(10)]
    speakers = cast.build_cast(lines, audio, RATE)
    assert speakers["a"]["voice"] == "female"
    assert [bool(item["review"]) for item in lines] == [False] * 9 + [True]
    assert "male" in lines[9]["review"][0]


def test_line_with_two_speakers_takes_the_longer_one_and_is_marked():
    words = [Word("Она", 0, 1.0, "a"), Word("сказала", 1.0, 2.5, "a"), Word("да.", 2.5, 3.5, "b")]
    (item,) = build_lines(words, duration=5.0)
    assert item["speaker"] == "a"
    assert "b" in item["review"][0]


def test_old_labels_land_on_the_right_lines_even_when_their_times_are_wrong(tmp_path: Path):
    # The old file starts 132.12 s later than the video, and its times are 8 s early as well.
    old = [("SHE", "Уже вторые сутки я живу без моего дорогого друга.", 36.0), ("HE", "Ангел мой, милая Верочка.", 40.0)]
    path = tmp_path / "old.srt"
    path.write_text(
        "\n".join(
            f"{n}\n00:00:{start:02.0f},000 --> 00:00:{start + 3:02.0f},000\n[{who}] {text}\n"
            for n, (who, text, start) in enumerate(old, 1)
        ),
        encoding="utf-8",
    )
    spoken = "Уже вторые сутки я живу без моего дорогого друга. Ангел мой, милая Верочка.".split()
    words = [Word(text, 176.12 + i, 176.9 + i) for i, text in enumerate(spoken)]
    labelled = cast.apply_labels(words, cast.read_labels(path, offset=132.12))
    assert [item["speaker"] for item in build_lines(labelled, duration=400.0)] == ["SHE", "HE"]


def test_labels_are_read_from_the_old_json_too(tmp_path: Path):
    path = tmp_path / "old.json"
    path.write_text(
        json.dumps({"items": [{"start": 1.0, "end": 2.0, "speaker": "HE", "ru": "Верочка.", "en": "Vera."}]}),
        encoding="utf-8",
    )
    assert cast.read_labels(path, offset=10.0) == [cast.Label(11.0, 12.0, "HE", "Верочка.")]


def test_notes_about_sounds_are_not_speech():
    tokens = [("[фоновая", "a"), ("музыка]", "a"), ("В", "b"), ("[смех]", "b"), ("семье", "b"), ("[music] была", "b")]
    assert cast.drop_sound_notes(tokens) == [("В", "b"), ("семье", "b"), ("была", "b")]


def test_singing_is_a_line_of_its_own_and_is_not_dubbed():
    tokens = cast.drop_sound_notes([
        ("[поет", "a"), ("хор]", "a"), ("Святый", "a"), ("Боже", "a"), ("Он", "b"), ("верил.", "b"),
        ("[поет]", "a"), ("Слава", "a"), ("[музыка]", "a"), ("Вот.", "a"),
    ])
    assert [speaker for _, speaker in tokens] == ["singing", "singing", "b", "b", "singing", "a"]
    lines = build_lines([Word(text, i, i + 0.9, speaker) for i, (text, speaker) in enumerate(tokens)], duration=10.0)
    assert [(item["text"], item["dub"]) for item in lines] == [
        ("Святый Боже", False), ("Он верил.", True), ("Слава", False), ("Вот.", True)]
    assert "singing" in lines[0]["review"][0]


class FakeService:
    def __init__(self, reply: dict):
        self.calls: list[dict] = []
        self.reply = reply
        raw = SimpleNamespace(create=self._create)
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(with_raw_response=raw))

    def _create(self, **request):
        self.calls.append(request)
        return SimpleNamespace(text=json.dumps(self.reply, ensure_ascii=False))


REPLY = {
    "usage": {"seconds": 60, "cost": 0.0031},
    "words": [
        {"word": "Ангел", "start": 0, "end": 0.5, "speaker": 2},
        {"word": "мой.", "start": 0.5, "end": 1.0, "speaker": 2},
    ],
}


def test_service_words_come_with_speakers_and_their_cost_is_recorded(tmp_path: Path):
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"x")
    costs = CostLog(tmp_path / "costs.jsonl")
    service = FakeService(REPLY)
    tokens = cast.ask_service(service, audio, 60.0, "ru", "elevenlabs/scribe-v2", costs)
    assert tokens == [("Ангел", "speaker_2"), ("мой.", "speaker_2")]
    assert service.calls[0]["extra_body"] == {"diarize": True}
    assert costs.total_usd == pytest.approx(0.0031)


def test_service_is_not_called_past_the_spending_limit(tmp_path: Path):
    service = FakeService(REPLY)
    with pytest.raises(SpendingLimitReached):
        cast.ask_service(
            service, tmp_path / "a.mp3", 600.0, "ru", "elevenlabs/scribe-v2", CostLog(tmp_path / "c.jsonl", 0.001)
        )
    assert service.calls == []


def test_reply_without_speakers_is_an_error_not_one_speaker(tmp_path: Path):
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"x")
    costs = CostLog(tmp_path / "costs.jsonl")
    reply = {"usage": {"cost": 0.003}, "words": [{"word": "Да.", "start": 0, "end": 1}]}
    with pytest.raises(RuntimeError, match="speaker"):
        cast.ask_service(FakeService(reply), audio, 60.0, "ru", "elevenlabs/scribe-v2", costs)
    assert costs.total_usd == pytest.approx(0.003)
