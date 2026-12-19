from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("flask")
requests = pytest.importorskip("requests")

from freedom_clips import config  # noqa: E402
from freedom_clips.ffmpeg import probe_media  # noqa: E402
from webrtc_preview import server  # noqa: E402


@pytest.fixture()
def openai(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    sent: list[dict] = []

    def post(url, headers, json, timeout):
        sent.append({"url": url, "headers": headers, "json": json})
        return SimpleNamespace(ok=True, status_code=200, json=lambda: {"value": "short-lived", "expires_at": 1})

    monkeypatch.setattr(server.requests, "post", post)
    monkeypatch.setenv("OPENAI_API_KEY", "long-lived")
    return sent


def ask(language: str):
    return server.app.test_client().post("/api/session", json={"targetLanguage": language})


@pytest.mark.parametrize("language", ["hi", "de"])
def test_language_is_passed_on_and_the_real_key_stays_on_the_server(openai: list[dict], language: str):
    answer = ask(language)
    assert answer.get_json()["client_secret"] == "short-lived"
    assert openai[0]["json"]["session"]["audio"]["output"]["language"] == language
    assert openai[0]["headers"]["Authorization"] == "Bearer long-lived"
    assert b"long-lived" not in answer.data


def test_unknown_language_is_refused_before_any_request(openai: list[dict]):
    assert ask("xx").status_code == 400
    assert openai == []


def test_missing_key_is_named(openai: list[dict], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setattr(config, "REPO_ROOT", Path("nowhere"))
    answer = ask("de")
    assert answer.status_code == 500 and "OPENAI_API_KEY" in answer.get_json()["error"]
    assert openai == []


def test_page_offers_exactly_the_languages_the_server_accepts():
    page = (Path(server.__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
    assert set(re.findall(r'<option value="(\w+)"', page)) == set(server.SUPPORTED_LANGUAGES)


def test_server_is_reachable_only_from_this_computer(monkeypatch: pytest.MonkeyPatch):
    source = Path(server.__file__).read_text(encoding="utf-8")
    assert 'host="127.0.0.1"' in source and "0.0.0.0" not in source


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_result_is_sent_from_disk_and_cleaned_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    film, voice, work = tmp_path / "film.mp4", tmp_path / "voice.webm", tmp_path / "work"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=gray:s=160x90:r=25:d=3", "-c:v", "libx264",
                    str(film)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=4", "-c:a", "libopus", str(voice)], check=True)
    monkeypatch.setattr(server.tempfile, "mkdtemp", lambda prefix: (work.mkdir(), str(work))[1])
    with film.open("rb") as source, voice.open("rb") as translated:
        answer = server.app.test_client().post("/api/mux", data={
            "source": (source, "film.mp4"), "translated": (translated, "t.webm"), "language": "hi",
        })
        assert answer.status_code == 200, answer.data[:300]
        saved = tmp_path / "saved.mp4"
        saved.write_bytes(answer.data)
        answer.close()
    audio = next(s for s in probe_media(saved)["streams"] if s["codec_type"] == "audio")
    assert audio["tags"]["language"] == "hin"
    assert float(audio["duration"]) == pytest.approx(3.0, abs=0.1)
    assert not work.exists()
