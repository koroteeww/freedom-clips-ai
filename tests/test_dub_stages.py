"""translate -> audition -> choose -> voice. The text model, the voices and Whisper are faked; files are real."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import dub_video
from freedom_clips.dubbing import voices
from freedom_clips.dubbing.project import DubProject

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")

LINES = [
    {"id": 1, "start": 0.0, "end": 1.0, "text": "хвост.", "speaker": "a", "dub": False, "review": []},
    {"id": 2, "start": 2.0, "end": 4.0, "text": "Он писал.", "speaker": "he", "dub": True, "review": []},
    {"id": 3, "start": 5.0, "end": 7.0, "text": "Она ждала.", "speaker": "she", "dub": True, "review": []},
]
CAST = {"a": {"voice": "unknown", "voices": {}}, "he": {"voice": "male", "voices": {}},
        "she": {"voice": "female", "voices": {}}}
LONG, SHORT = "Sie wartete sehr lange Zeit auf seinen nächsten schönen Brief.", "Sie wartete lange auf seinen Brief."


@pytest.fixture()
def video(tmp_path: Path) -> Path:
    path = tmp_path / "film.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=gray:s=160x90:r=25:d=10", "-f", "lavfi",
                    "-i", "sine=d=10", "-c:v", "libx264", "-c:a", "aac", str(path)], check=True)
    project = DubProject.open(video=path, start=1.0, end=9.0, root=tmp_path / "runs")
    project.part()
    project.save("lines.json", {"made": "by prepare"}, LINES)
    project.save("cast.json", {"made": "by prepare"}, CAST)
    project.save("settings.json", {}, {"language": "ru", "whisper_model": "medium"})
    return path


@pytest.fixture(autouse=True)
def world(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Voices say 12 letters a second; Whisper hears exactly what was said."""
    state = SimpleNamespace(said=[], texts={2: "Er schrieb.", 3: LONG}, requests=0, separated=0)
    by_sound: dict[bytes, str] = {}

    def create(**request):
        state.requests += 1
        payload = json.loads(request["input"])
        rows = [{"id": r["id"], "text": SHORT if "current" in r else state.texts[r["id"]]} for r in payload["lines"]]
        return SimpleNamespace(id="r", output_text=json.dumps({"lines": rows}), status="completed",
                               incomplete_details=None, usage=SimpleNamespace(input_tokens=10, output_tokens=10))

    def speak(engine, voice, text, language, style, costs, stage):
        state.said.append((engine.name, voice, text))
        costs.record(stage, engine.model, 0.001)
        t = np.arange(int(voices.RATE * len(text) / 12)) / voices.RATE
        pcm = (9000 * np.sin(2 * np.pi * (200 + len(state.said)) * t)).astype("<i2").tobytes()
        by_sound[voices.trim(pcm)[:2000]] = text
        return pcm

    def without_voice(film, out, note):
        state.separated += 1
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "8",
                        str(out)], check=True)
        return out

    monkeypatch.setattr(dub_video.separate, "without_voice", without_voice)
    monkeypatch.setattr(dub_video, "get_client", lambda *_: SimpleNamespace(responses=SimpleNamespace(create=create)))
    monkeypatch.setattr(dub_video.voices, "speak", speak)
    monkeypatch.setattr(dub_video.speech_check, "listen_back",
                        lambda paths, *_: [by_sound[voices.read_pcm(path)[:2000]] for path in paths])
    return state


def call(video: Path, stage: str, *extra: str) -> list[str]:
    return [stage, "--video", str(video), "--start", "1", "--end", "9", "--runs", str(video.parent / "runs"),
            "--to", "de", *extra]


def done(capsys, command: list[str]) -> dict:
    assert dub_video.main(command) == 0, capsys.readouterr().err
    out = capsys.readouterr().out
    return json.loads(out[out.index("{\n"):])


def refused(capsys, command: list[str]) -> str:
    assert dub_video.main(command) == 2
    return capsys.readouterr().err


def folder(video: Path) -> Path:
    return video.parent / "runs" / "film_1-9"


def test_all_stages_in_order(video: Path, capsys, world: SimpleNamespace):
    summary = done(capsys, call(video, "translate"))
    page = Path(summary["review"]).read_text(encoding="utf-8")
    assert "| 2 | 00:00:03 | male | Он писал. | Er schrieb. |" in page

    summary = done(capsys, call(video, "audition", "--engines", "realtime", "gemini"))
    assert all(Path(sample).stat().st_size > 1000 for sample in summary["samples"])
    assert len(world.said) == 4

    assert done(capsys, call(video, "choose", "--engine", "gemini", "--voice", "she=Leda"))["voices"] == {
        "he": "Charon", "she": "Leda"}

    (summary,) = done(capsys, call(video, "voice"))["engines"]
    assert (summary["lines"], summary["shortened"], summary["to_listen"], summary["do_not_fit"]) == (2, 1, [], [])
    manifest = json.loads((folder(video) / "de" / "gemini" / "manifest.json").read_text(encoding="utf-8"))
    assert [(row["index"], row["start"], row["text"]) for row in manifest] == [(2, 2.0, "Er schrieb."), (3, 5.0, SHORT)]
    assert 1.0 <= manifest[1]["tempo"] <= 1.1
    assert all((folder(video) / "de" / "gemini" / row["audio"]).is_file() for row in manifest)
    page = Path(summary["review"]).read_text(encoding="utf-8")
    assert f"| 3 | Она ждала. | {LONG} | {SHORT} |" in page


def test_repeated_run_is_free_and_an_edit_voices_one_line(video: Path, capsys, world: SimpleNamespace):
    for command in (call(video, "translate"), call(video, "choose", "--engine", "gemini"), call(video, "voice")):
        done(capsys, command)
    said, requests = len(world.said), world.requests
    done(capsys, call(video, "translate"))
    done(capsys, call(video, "voice"))
    assert (len(world.said), world.requests) == (said, requests)

    path = folder(video) / "de" / "translation.json"
    path.write_text(path.read_text(encoding="utf-8").replace("Er schrieb.", "Er schrieb ihr."), encoding="utf-8")
    done(capsys, call(video, "voice"))
    assert world.said[said:] == [("gemini", "Charon", "Er schrieb ihr.")]


def test_render_and_report_finish_the_dub(video: Path, capsys, world: SimpleNamespace):
    run = call(video, "report")[:-2]  # the report covers every language
    assert "render" in refused(capsys, run)
    done(capsys, call(video, "translate"))
    done(capsys, call(video, "choose", "--engine", "gemini"))
    assert "voice" in refused(capsys, call(video, "render"))
    done(capsys, call(video, "voice"))
    (dub,) = done(capsys, call(video, "render"))["dubs"]
    assert Path(dub["video"]).name == "film_de_gemini.mp4"
    assert SHORT in Path(dub["subtitles"]).read_text(encoding="utf-8")
    done(capsys, call(video, "render"))
    assert world.separated == 1  # the slow separation is done once for all dubs
    summary = done(capsys, run)
    assert summary["problems"] == {"de/gemini": []}
    page = Path(summary["review"]).read_text(encoding="utf-8")
    assert "| de/gemini | 2 of 2 |" in page and "- хвост." in page


def test_two_engines_are_kept_side_by_side(video: Path, capsys, world: SimpleNamespace):
    done(capsys, call(video, "translate"))
    done(capsys, call(video, "choose", "--engine", "realtime"))
    done(capsys, call(video, "choose", "--engine", "gemini"))
    translation = (folder(video) / "de" / "translation.json").read_bytes()
    summary = done(capsys, call(video, "voice"))
    assert [item["engine"] for item in summary["engines"]] == ["realtime", "gemini"]
    for engine in ("realtime", "gemini"):
        manifest = json.loads((folder(video) / "de" / engine / "manifest.json").read_text(encoding="utf-8"))
        assert [row["text"] for row in manifest] == ["Er schrieb.", SHORT]
    # Wording shortened for one voice must not change the approved text that the other one starts from.
    assert (folder(video) / "de" / "translation.json").read_bytes() == translation
    said = len(world.said)
    assert len(done(capsys, call(video, "voice", "--engine", "gemini"))["engines"]) == 1
    assert len(world.said) == said


def test_stages_out_of_order_say_what_is_missing(video: Path, capsys, world: SimpleNamespace):
    assert "translate" in refused(capsys, call(video, "audition"))
    done(capsys, call(video, "translate"))
    assert "choose" in refused(capsys, call(video, "voice"))
    other = [*call(video, "translate")[:4], "2", *call(video, "translate")[5:]]
    assert "prepare" in refused(capsys, other)
    assert world.said == []


def test_service_failure_is_reported_and_finished_lines_are_kept(video: Path, capsys, world: SimpleNamespace, monkeypatch):
    import openai

    done(capsys, call(video, "translate"))
    done(capsys, call(video, "choose", "--engine", "gemini"))
    working = dub_video.voices.speak

    def fail_on_second(*args):
        if world.said:
            raise openai.OpenAIError("the service is overloaded")
        return working(*args)

    monkeypatch.setattr(dub_video.voices, "speak", fail_on_second)
    assert "overloaded" in refused(capsys, call(video, "voice"))
    monkeypatch.setattr(dub_video.voices, "speak", working)
    done(capsys, call(video, "voice"))
    assert [text for _, _, text in world.said].count("Er schrieb.") == 1


def test_untranslated_line_is_never_voiced(video: Path, capsys, world: SimpleNamespace):
    world.texts[2] = "Он писал."
    assert done(capsys, call(video, "translate"))["lines_to_check"] == 1
    done(capsys, call(video, "choose", "--engine", "gemini"))
    assert "line 2" in refused(capsys, call(video, "voice"))
    assert world.said == []


def test_unsuitable_voice_written_by_hand_is_refused_before_paying(video: Path, capsys, world: SimpleNamespace):
    done(capsys, call(video, "translate"))
    done(capsys, call(video, "choose", "--engine", "gemini"))
    path = folder(video) / "cast.json"
    path.write_text(path.read_text(encoding="utf-8").replace("Charon", "Kore"), encoding="utf-8")
    assert "he is male" in refused(capsys, call(video, "voice"))
    assert world.said == []


def test_a_stopped_check_keeps_what_was_heard_and_the_shorter_wording(video, world, capsys, monkeypatch):
    done(capsys, call(video, "translate"))
    done(capsys, call(video, "choose", "--engine", "gemini"))
    monkeypatch.setattr(dub_video, "LISTEN_AT_ONCE", 1)
    whole, calls = dub_video.speech_check.listen_back, []

    def stops(paths, *rest):
        calls.append(len(paths))
        if len(calls) == 2:
            raise KeyboardInterrupt
        return whole(paths, *rest)

    monkeypatch.setattr(dub_video.speech_check, "listen_back", stops)
    with pytest.raises(KeyboardInterrupt):
        dub_video.main(call(video, "voice"))
    said, requests = len(world.said), world.requests
    done(capsys, call(video, "voice"))
    assert calls == [1, 1, 1]
    assert (len(world.said), world.requests) == (said, requests)


def test_the_film_can_be_made_before_the_recordings_are_checked(video, world, capsys, monkeypatch):
    done(capsys, call(video, "translate"))
    done(capsys, call(video, "choose", "--engine", "gemini"))
    checked = dub_video.speech_check.listen_back
    monkeypatch.setattr(dub_video.speech_check, "listen_back", None)
    assert done(capsys, call(video, "voice", "--no-check"))["engines"][0]["not_checked"] == 2
    done(capsys, call(video, "render"))
    done(capsys, call(video, "report")[:-2])
    assert "not checked" in (folder(video) / "report.md").read_text(encoding="utf-8")
    monkeypatch.setattr(dub_video.speech_check, "listen_back", checked)
    assert done(capsys, call(video, "voice"))["engines"][0]["not_checked"] == 0
