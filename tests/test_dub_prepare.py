"""The prepare command from end to end. Only speech recognition is faked."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

import dub_video
from freedom_clips.dubbing.transcript import Word

pytest.importorskip("librosa")
pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")

# Times are in the sound that is listened to, which begins 4 s before the part (the film starts there).
HEARD = [
    Word("обсуждали", 3.0, 3.8), Word("вместе.", 3.9, 4.6),
    Word("Он", 5.0, 5.4), Word("писал.", 5.5, 6.8),
    Word("Она", 7.0, 7.4), Word("ответила.", 7.5, 8.8),
]


@pytest.fixture()
def video(tmp_path: Path) -> Path:
    """20 s: a low voice until 7 s, a high one after."""
    path = tmp_path / "Фильм.mp4"
    sound = "aevalsrc='0.3*sin(2*PI*t*if(lt(t,7),90,210))+0.15*sin(4*PI*t*if(lt(t,7),90,210))':s=48000:d=20"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=gray:s=160x90:r=25:d=20", "-f", "lavfi", "-i", sound,
         "-c:v", "libx264", "-c:a", "aac", str(path)],
        check=True,
    )
    return path


@pytest.fixture(autouse=True)
def fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict:
    calls = {"hear": 0, "service": 0}

    def hear(audio, language, model, on_progress):
        calls["hear"] += 1
        on_progress(14.0)
        return HEARD

    def ask_service(client, audio, seconds, language, model, costs):
        calls["service"] += 1
        costs.record("prepare", model, 0.002)
        names = ["speaker_0"] * 4 + ["speaker_1"] * 2
        return [(word.text.replace("писал", "написал"), name) for word, name in zip(HEARD, names)]

    monkeypatch.setattr(dub_video.transcript, "hear", hear)
    monkeypatch.setattr(dub_video.cast, "ask_service", ask_service)
    monkeypatch.setattr(dub_video.voice_match, "voice_prints", lambda *args: {})  # without prints the labels stay
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    return calls


def command(video: Path, runs: Path, *extra: str) -> list[str]:
    return ["prepare", "--video", str(video), "--start", "0:04", "--end", "0:14", "--language", "ru",
            "--runs", str(runs), *extra]


def result(capsys) -> tuple[str, dict]:
    out = capsys.readouterr().out
    return out, json.loads(out[out.index("{\n"):])


def data(summary: dict, name: str):
    return json.loads((Path(summary["folder"]) / name).read_text(encoding="utf-8"))["data"]


def test_prepare_writes_lines_cast_and_a_review_page(video: Path, tmp_path: Path, capsys):
    assert dub_video.main(command(video, tmp_path / "runs")) == 0
    out, summary = result(capsys)
    assert "[prepare 2/5]" in out and "heard 14 of 19 s" in out
    assert summary["speakers"] == {"speaker_0": "male", "speaker_1": "female"}
    assert summary["spent_usd"] == 0.002
    lines = data(summary, "lines.json")
    assert [(x["start"], x["end"], x["text"], x["speaker"], x["dub"]) for x in lines] == [
        (0.0, 0.6, "обсуждали вместе.", "speaker_0", False),
        (1.0, 2.8, "Он написал.", "speaker_0", True),
        (3.0, 4.8, "Она ответила.", "speaker_1", True),
    ]
    page = Path(summary["review"]).read_text(encoding="utf-8")
    assert "| 2 | 00:00:05.0 | speaker_0 | Он написал. |  |" in page


def test_second_run_keeps_hand_edits_and_pays_nothing(video: Path, tmp_path: Path, capsys, fakes: dict):
    dub_video.main(command(video, tmp_path / "runs"))
    _, summary = result(capsys)
    for name, old, new in (("lines.json", "Он написал.", "Он записал."), ("cast.json", '"female"', '"male"')):
        path = Path(summary["folder"]) / name
        path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    cut = Path(summary["part"]).stat().st_mtime_ns

    assert dub_video.main(command(video, tmp_path / "runs")) == 0
    out, again = result(capsys)
    assert "cut made earlier" in out and "reviewed transcript" in out
    assert fakes == {"hear": 1, "service": 1}
    assert data(again, "lines.json")[1]["text"] == "Он записал."
    assert again["speakers"]["speaker_1"] == "male"
    assert Path(again["part"]).stat().st_mtime_ns == cut


def test_imported_labels_replace_the_paid_request(video: Path, tmp_path: Path, capsys, fakes: dict):
    labels = tmp_path / "old.json"
    rows = [{"start": -99.0, "end": -97.0, "speaker": "HE", "ru": "Он писал."},
            {"start": -97.0, "end": -95.0, "speaker": "SHE", "ru": "Она ответила."}]
    labels.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    extra = ["--labels", str(labels), "--labels-offset", "102"]
    assert dub_video.main(command(video, tmp_path / "runs", *extra)) == 0
    _, summary = result(capsys)
    assert fakes["service"] == 0 and summary["spent_usd"] == 0
    assert [x["speaker"] for x in data(summary, "lines.json")] == ["unknown", "HE", "SHE"]


def test_corrected_transcript_keeps_times_and_speakers(video: Path, tmp_path: Path, capsys):
    text = tmp_path / "fixed.txt"
    text.write_text("обсуждали вместе. Он рисовал. Она ответила.", encoding="utf-8")
    assert dub_video.main(command(video, tmp_path / "runs", "--transcript", str(text))) == 0
    _, summary = result(capsys)
    line = data(summary, "lines.json")[1]
    assert (line["text"], line["start"], line["end"], line["speaker"]) == ("Он рисовал.", 1.0, 2.8, "speaker_0")


def test_silence_gives_a_message_and_costs_nothing(video: Path, tmp_path: Path, capsys, monkeypatch, fakes: dict):
    monkeypatch.setattr(dub_video.transcript, "hear", lambda *args: [])
    assert dub_video.main(command(video, tmp_path / "runs")) == 0
    out, summary = result(capsys)
    assert "no speech found" in out
    assert summary["lines"] == 0 and fakes["service"] == 0


def test_wrong_range_is_explained_without_a_traceback(video: Path, tmp_path: Path, capsys):
    args = ["prepare", "--video", str(video), "--start", "8", "--end", "4", "--language", "ru"]
    assert dub_video.main(args + ["--runs", str(tmp_path / "runs")]) == 2
    assert "end" in capsys.readouterr().err
