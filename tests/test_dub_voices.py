from __future__ import annotations

import base64
import json
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from freedom_clips.dubbing import fit, speech_check, voices
from freedom_clips.dubbing.costs import CostLog
from freedom_clips.dubbing.speech_check import compare
from freedom_clips.dubbing.transcript import Word

pytest.importorskip("websocket")


def tone(seconds: float) -> bytes:
    t = np.arange(int(voices.RATE * seconds)) / voices.RATE
    return (8000 * np.sin(2 * np.pi * 200 * t)).astype("<i2").tobytes()


@pytest.fixture()
def costs(tmp_path: Path) -> CostLog:
    return CostLog(tmp_path / "costs.jsonl")


# ---------- engines ----------

class FakeSpeech:
    def __init__(self, audio: bytes):
        self.calls: list[dict] = []
        self._audio = audio
        self.audio = SimpleNamespace(speech=SimpleNamespace(with_raw_response=SimpleNamespace(create=self._create)))

    def _create(self, **request):
        self.calls.append(request)
        return SimpleNamespace(content=self._audio, headers={"x-generation-id": "gen-7"})


def test_speech_service_audio_becomes_a_wav_and_its_cost_is_estimated(tmp_path: Path, costs: CostLog, monkeypatch):
    client = FakeSpeech(tone(3.0))
    monkeypatch.setattr(voices, "get_client", lambda provider: client)
    pcm = voices.speak(voices.ENGINES["gemini"], "Charon", "Guten Tag.", "German", "Calm.", costs, "voice")
    path = voices.write_wav(tmp_path / "a.wav", pcm)
    with wave.open(str(path)) as file:
        assert (file.getframerate(), file.getnchannels(), file.getnframes()) == (24000, 1, 72000)
    assert client.calls[0]["voice"] == "Charon" and client.calls[0]["instructions"] == "Calm."
    row = json.loads(costs.path.read_text(encoding="utf-8"))
    assert (row["cost_source"], row["request_id"]) == ("estimated", "gen-7") and row["cost_usd"] > 0


def test_engine_without_directions_is_not_sent_any(costs: CostLog, monkeypatch):
    client = FakeSpeech(tone(1.0))
    monkeypatch.setattr(voices, "get_client", lambda provider: client)
    voices.speak(voices.ENGINES["eleven"], "george", "Hi.", "English", "Calm.", costs, "voice")
    assert "instructions" not in client.calls[0]


class FakeSocket:
    def __init__(self, events: list[dict]):
        self.events = [json.dumps({"type": "session.created"}), *map(json.dumps, events)]
        self.sent: list[dict] = []
        self.closed = False

    def recv(self) -> str:
        return self.events.pop(0) if self.events else ""  # an empty message: the connection was closed

    def send(self, message: str) -> None:
        self.sent.append(json.loads(message))

    def close(self) -> None:
        self.closed = True


def delta(pcm: bytes) -> dict:
    return {"type": "response.output_audio.delta", "delta": base64.b64encode(pcm).decode()}


DONE = {"type": "response.done", "response": {
    "id": "resp_1", "status": "completed",
    "usage": {"input_tokens": 91, "output_tokens": 228, "output_token_details": {"text_tokens": 92, "audio_tokens": 136}},
}}


def realtime(events: list[dict], costs: CostLog, monkeypatch) -> tuple[bytes, FakeSocket]:
    socket = FakeSocket(events)
    monkeypatch.setattr(voices, "_connect", lambda model: socket)
    return voices.speak(voices.ENGINES["realtime"], "cedar", "Leb wohl.", "German", "Calm.", costs, "voice"), socket


def test_realtime_voice_reads_the_text_and_reports_its_real_cost(costs: CostLog, monkeypatch):
    pcm, socket = realtime([delta(tone(1.0)), delta(tone(0.5)), DONE], costs, monkeypatch)
    assert len(pcm) == 24000 * 1.5 * 2
    assert socket.closed
    assert socket.sent[0]["session"]["audio"]["output"]["voice"] == "cedar"
    assert "German" in socket.sent[0]["session"]["instructions"]
    assert socket.sent[1]["item"]["content"][0]["text"] == "Leb wohl."
    row = json.loads(costs.path.read_text(encoding="utf-8"))
    assert row["cost_usd"] == pytest.approx((91 * 0.6 + 92 * 2.4 + 136 * 20) / 1e6)
    assert row["cost_source"] == "reported"


def test_connection_lost_in_the_middle_of_a_line_gives_no_audio(costs: CostLog, monkeypatch):
    with pytest.raises(RuntimeError, match="closed"):
        realtime([delta(tone(1.0))], costs, monkeypatch)


def test_unfinished_realtime_answer_is_an_error(costs: CostLog, monkeypatch):
    cut = json.loads(json.dumps(DONE))
    cut["response"]["status"] = "incomplete"
    with pytest.raises(RuntimeError, match="incomplete"):
        realtime([delta(tone(1.0)), cut], costs, monkeypatch)


def test_silence_around_the_speech_is_trimmed():
    pcm = bytes(24000 * 2) + tone(2.0) + bytes(24000)
    assert voices.seconds(voices.trim(pcm)) == pytest.approx(2.1, abs=0.06)


# ---------- choosing voices ----------

LINES = [{"id": i, "speaker": s, "dub": d} for i, (s, d) in enumerate(
    [("edge", False), ("narrator", True), ("narrator", True), ("vera", True), ("pavel", True)], 1)]


def people() -> dict:
    genders = {"edge": "unknown", "narrator": "female", "vera": "female", "pavel": "male"}
    return {name: {"voice": gender, "voices": {}} for name, gender in genders.items()}


def test_every_dubbed_speaker_gets_an_own_voice_of_the_right_kind():
    engine = voices.ENGINES["realtime"]
    chosen = voices.assign(engine, LINES, people())
    assert set(chosen) == {"narrator", "vera", "pavel"}
    assert chosen["narrator"] != chosen["vera"]
    assert [engine.voices[chosen[name]] for name in ("narrator", "vera", "pavel")] == ["female", "female", "male"]


@pytest.mark.parametrize("wish, message", [
    ({"pavel": "marin"}, "pavel.*male.*marin.*female"),
    ({"pavel": "Charon"}, "no voice.*Charon"),
    ({"nobody": "cedar"}, "nobody"),
])
def test_impossible_voice_is_refused(wish: dict, message: str):
    with pytest.raises(ValueError, match=message):
        voices.assign(voices.ENGINES["realtime"], LINES, people(), wish)


def test_speaker_without_a_known_voice_must_be_decided_first():
    cast = people()
    cast["vera"]["voice"] = "unknown"
    with pytest.raises(ValueError, match="vera"):
        voices.assign(voices.ENGINES["gemini"], LINES, cast)


# ---------- wording check ----------

@pytest.mark.parametrize("script, heard", [
    ("Auf dem ganzen Weg nach Paris habe ich mir Sorgen gemacht.", "Auf den ganzen Weg nach Paris hab ich mir Sorgen gemacht."),
    ("मेरी फ़रिश्ता, मेरी प्यारी, मेरी अनमोल वेरोच्का।", "मेरी फरिष्ता, मेरी प्यारी, मेरी अन्मोल विरोज्का"),
    ("Vor vierzehn Jahren begann unser gemeinsames Leben.", "Vor 14 Jahren begann unser gemeinsames Leben."),
])
def test_spelling_differences_are_accepted(script: str, heard: str):
    assert compare(script, heard).ok


@pytest.mark.parametrize("heard", [
    "Sure, here it is. Auf dem ganzen Weg nach Paris habe ich mir die ganze Zeit große Sorgen um dich gemacht, mein Engel.",
    "Auf dem ganzen Weg nach Paris habe ich mir die ganze Zeit große Sorgen",
    "Danke, mir geht es gut. Wie kann ich dir heute helfen?",
    "",
])
def test_added_missing_or_different_words_are_caught(heard: str):
    script = "Auf dem ganzen Weg nach Paris habe ich mir die ganze Zeit große Sorgen um dich gemacht, mein Engel."
    assert not compare(script, heard).ok


def test_line_lost_in_the_joined_recording_is_heard_again_alone(tmp_path: Path, monkeypatch):
    texts = ["Er schrieb ihr jeden Tag.", "Sie wartete auf den Brief."]
    paths = [voices.write_wav(tmp_path / f"{i}.wav", tone(2.0)) for i in range(2)]
    lengths = []

    def hear(audio, language, model, on_progress=None):
        lengths.append(round(len(audio) / 16000, 1))
        said = texts[0] if len(lengths) == 1 else texts[1]  # the joined recording loses the second line
        return [Word(word, 0.1 * i, 0.1 * i + 0.1) for i, word in enumerate(said.split())]

    monkeypatch.setattr(speech_check, "hear", hear)
    assert speech_check.listen_back(paths, texts, "de", "m", tmp_path, lambda message: None) == texts
    assert lengths == [7.0, 2.0]


# ---------- fitting ----------

class Studio:
    """Speaks ten characters a second and hears what it is told to hear."""

    def __init__(self, heard: dict[tuple[str, int], str] | None = None, shorter: dict[str, str] | None = None):
        self.said: list[tuple[str, int]] = []
        self.asked: list[list[tuple[int, int]]] = []
        self.heard = heard or {}
        self.shorter = shorter or {}

    def say(self, row: dict, take: int) -> fit.Take:
        self.said.append((row["text"], take))
        return fit.Take((row["text"], take), len(row["text"]) / 10)

    def listen(self, takes: list[fit.Take], texts: list[str]) -> list[str]:
        return [self.heard.get(take.audio, take.audio[0]) for take in takes]

    def shorten(self, rows: list[tuple[dict, int]]) -> dict[int, str]:
        self.asked.append([(row["id"], limit) for row, limit in rows])
        return {row["id"]: self.shorter.get(row["text"], row["text"]) for row, _ in rows}


def row(number: int, text: str) -> dict:
    return {"id": number, "source": "исходный", "text": text, "review": []}


def run(studio: Studio, rows: list[dict], seconds: dict[int, float]) -> list[fit.Voiced]:
    return fit.voice_lines(rows, seconds, studio.say, studio.listen, studio.shorten, lambda message: None)


def test_long_line_is_reworded_before_it_is_sped_up():
    long, short = "a" * 48, "b" * 33
    studio = Studio(shorter={long: short})
    rows = [row(1, long)]
    (result,) = run(studio, rows, {1: 3.0})  # needs 1.6x, then 1.1x
    assert studio.asked == [[(1, 30)]]
    assert (rows[0]["text"], rows[0]["approved"]) == (short, long)
    assert result.tempo == pytest.approx(1.1) and result.fits


def test_line_that_fits_is_left_alone():
    studio = Studio()
    (result,) = run(studio, [row(1, "a" * 31)], {1: 3.0})
    assert studio.asked == [] and result.tempo == pytest.approx(31 / 30)


def test_short_line_is_never_slowed_down():
    (result,) = run(Studio(), [row(1, "a" * 10)], {1: 3.0})
    assert result.tempo == 1.0


def test_line_that_cannot_be_shortened_enough_is_named_after_two_tries():
    texts = ["a" * 60, "b" * 50, "c" * 42, "d" * 30]
    studio = Studio(shorter=dict(zip(texts, texts[1:])))
    rows = [row(1, texts[0])]
    (result,) = run(studio, rows, {1: 3.0})
    assert len(studio.asked) == 2
    assert not result.fits and "1.40x" in result.review[0]
    assert rows[0]["approved"] == texts[0]
    run(studio, rows, {1: 3.0})
    assert len(studio.asked) == 2  # a second start does not keep shortening


def test_wrong_wording_is_voiced_once_more_and_the_good_take_is_kept():
    text = "Auf dem ganzen Weg nach Paris"
    studio = Studio(heard={(text, 1): "Danke, mir geht es gut"})
    (result,) = run(studio, [row(1, text)], {1: 5.0})
    assert studio.said == [(text, 1), (text, 2)]
    assert result.take.audio == (text, 2) and result.review == []


def test_line_wrong_twice_is_marked_and_not_voiced_a_third_time():
    text = "Auf dem ganzen Weg nach Paris"
    studio = Studio(heard={(text, 1): "Danke, mir geht es gut", (text, 2): "Auf dem ganzen Weg"})
    (result,) = run(studio, [row(1, text)], {1: 5.0})
    assert len(studio.said) == 2
    assert result.take.audio == (text, 2)  # the closer one
    assert "Auf dem ganzen Weg" in result.review[0]
