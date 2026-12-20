"""Mixing and the report, with real ffmpeg and generated sound."""
from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from freedom_clips.dubbing import quality, render, voices
from freedom_clips.ffmpeg import probe_media

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
LENGTH = 20.0


def tone(hz: float, seconds: float, level: float = 0.3) -> np.ndarray:
    t = np.arange(round(voices.RATE * seconds)) / voices.RATE
    return (32767 * level * np.sin(2 * np.pi * hz * t)).astype("<i2")


@pytest.fixture(scope="module")
def film(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """20 s of film whose whole sound is a steady 440 Hz tone."""
    path = tmp_path_factory.mktemp("film") / "part.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=s=160x90:r=25:d={LENGTH}", "-f", "lavfi",
                    "-i", f"sine=440:d={LENGTH}:r=48000,volume=6dB", "-c:v", "libx264", "-c:a", "aac", str(path)],
                   check=True)
    return path


# The original speaker talks at 4-8 s and 12-14 s.
LINES = [
    {"id": 1, "start": 4.0, "end": 8.0, "text": "a", "speaker": "he", "dub": True, "review": []},
    {"id": 2, "start": 12.0, "end": 14.0, "text": "b", "speaker": "she", "dub": True, "review": []},
]


def manifest(folder: Path, lengths: tuple[float, float], **changes) -> Path:
    rows = []
    for line, seconds, hz in zip(LINES, lengths, (1500, 2500)):
        voices.write_wav(folder / f"{line['id']}.wav", tone(hz, seconds, 0.05 if line["id"] == 1 else 0.5).tobytes())
        rows.append({"index": line["id"], "start": line["start"], "end": line["end"], "speaker": line["speaker"],
                     "text": f"Zeile {line['id']}", "audio": f"{line['id']}.wav", "fits": True, "tempo": 1.0,
                     "match": 1.0, "review": [], **changes})
    path = folder / "manifest.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def level(path: Path, hz: float, start: float, end: float) -> float:
    """dB of one frequency in a piece of a file."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         check=True, stdout=subprocess.PIPE).stdout
    piece = np.frombuffer(raw, "<f4")[int(start * 16000): int(end * 16000)]
    t = np.arange(len(piece)) / 16000
    return 20 * np.log10(abs(np.mean(piece * np.exp(-2j * np.pi * hz * t))) * 2 + 1e-9)


def make(film: Path, folder: Path, lengths=(2.6, 2.0), **changes) -> render.Dub:
    return render.render_dub(film, manifest(folder, lengths, **changes), LINES, folder / "out", "de", LENGTH,
                             lambda message: None)


def test_film_is_lowered_while_either_voice_speaks_and_full_elsewhere(film: Path, tmp_path: Path):
    dub = make(film, tmp_path)  # the first dubbed line ends at 6.6 s, the original speaker only at 8 s
    full = level(dub.video, 440, 0.5, 3.0)
    assert level(dub.video, 440, 4.5, 6.4) <= full - 10
    assert level(dub.video, 440, 6.9, 7.8) <= full - 10  # no Russian voice coming back early
    assert level(dub.video, 440, 9.2, 10.8) == pytest.approx(full, abs=1.0)
    assert level(dub.video, 440, 16.0, 19.0) == pytest.approx(full, abs=1.0)


def test_original_voice_is_gone_when_the_music_is_separated(film: Path, tmp_path: Path, monkeypatch):
    """440 Hz stands for the film with its voice, 880 Hz for the music alone."""
    monkeypatch.setattr(render, "LONGEST_STRAY_SEC", 0)  # the steady tone between lines is not a voice here
    music = tmp_path / "music.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=880:d={LENGTH}:r=48000", "-ac", "2",
                    str(music)], check=True)
    edge = {"id": 0, "start": 0.0, "end": 1.5, "text": "cut", "speaker": "he", "dub": False, "review": []}
    path = manifest(tmp_path, (2.6, 2.0))
    dub = render.render_dub(film, path, [edge, *LINES], tmp_path / "out", "de", LENGTH, lambda m: None, music)
    full, alone = level(dub.video, 440, 16.0, 19.0), level(dub.video, 880, 4.5, 6.4)
    for start, end in ((0.1, 1.4), (3.8, 8.2), (12.0, 14.0)):  # the undubbed edge too, and a little around a line
        assert level(dub.video, 440, start, end) < full - 35
        assert level(dub.video, 880, start, end) == pytest.approx(alone, abs=1.5)
    assert level(dub.video, 440, 9.2, 10.8) == pytest.approx(full, abs=1.0)  # between lines the film is untouched
    assert level(dub.video, 880, 9.2, 10.8) < alone - 35

    sung = {**edge, "speaker": "singing"}
    dub = render.render_dub(film, path, [sung, *LINES], tmp_path / "sung", "de", LENGTH, lambda m: None, music)
    assert level(dub.video, 440, 0.1, 1.4) == pytest.approx(level(dub.video, 440, 16.0, 19.0), abs=1.0)


def test_short_voice_missing_from_the_transcript_is_found_and_singing_is_kept(tmp_path: Path):
    """A 0.5 s word at 3 s, a spoken line at 6-8 s, and 7 s of singing from 11 s."""
    t = np.arange(48000 * 20) / 48000
    voice = 0.3 * np.sin(2 * np.pi * 300 * t) * (((t >= 3) & (t < 3.5)) | ((t >= 6) & (t < 8)) | ((t >= 11) & (t < 18)))
    music = 0.05 * np.sin(2 * np.pi * 900 * t)
    for name, sound in (("film", voice + music), ("music", music)):
        with wave.open(str(tmp_path / f"{name}.wav"), "wb") as file:
            file.setparams((2, 2, 48000, 0, "NONE", ""))
            file.writeframes((32767 * np.repeat(sound, 2)).astype("<i2").tobytes())
    (found,) = render.stray_voice(tmp_path / "film.wav", tmp_path / "music.wav", [(5.7, 8.3)])
    assert found == pytest.approx((2.7, 3.8), abs=0.06)


def test_dub_is_in_place_and_speakers_are_equally_loud(film: Path, tmp_path: Path):
    dub = make(film, tmp_path)
    first, second = level(dub.video, 1500, 4.3, 6.3), level(dub.video, 2500, 12.3, 13.7)
    assert first == pytest.approx(second, abs=1.5)  # they were recorded 20 dB apart
    assert level(dub.video, 1500, 1.0, 3.8) < first - 40
    assert dub.subtitles.read_text(encoding="utf-8").startswith("1\n00:00:04,000 --> 00:00:06,600\nZeile 1")


def test_files_have_the_films_length_loudness_and_a_notice(film: Path, tmp_path: Path):
    dub = make(film, tmp_path)
    info = probe_media(dub.video)
    tracks = {stream["codec_type"]: stream for stream in info["streams"]}
    assert abs(float(tracks["audio"]["duration"]) - float(tracks["video"]["duration"])) < 0.03
    assert tracks["audio"]["tags"]["language"] == "deu"
    assert "AI-generated" in info["format"]["tags"]["comment"]
    before, after = quality.loudness(film), quality.loudness(dub.video)
    assert after.integrated == pytest.approx(before.integrated, abs=1.0)
    assert after.true_peak <= -1.0
    assert float(probe_media(dub.audio)["format"]["duration"]) == pytest.approx(LENGTH, abs=0.1)
    assert level(dub.audio, 440, 0.5, 3.0) < -60  # the separate file holds the dubbed voice only


def test_line_that_needs_too_much_speed_stops_the_render(film: Path, tmp_path: Path):
    rows = [dict(LINES[0]), {**LINES[1], "start": 9.0}]
    path = manifest(tmp_path, (7.0, 2.0))  # 7 s of speech, and the next line starts after 5 s
    data = json.loads(path.read_text(encoding="utf-8"))
    data[1]["start"] = 9.0
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RuntimeError, match="line 1"):
        render.render_dub(film, path, rows, tmp_path / "out", "de", LENGTH, lambda message: None)
    assert not list((tmp_path / "out").glob("*.mp4"))


def test_missing_recording_stops_the_render(film: Path, tmp_path: Path):
    path = manifest(tmp_path, (2.0, 2.0))
    (tmp_path / "2.wav").unlink()
    with pytest.raises(FileNotFoundError, match="line 2"):
        render.render_dub(film, path, LINES, tmp_path / "out", "de", LENGTH, lambda message: None)


def test_transcript_changed_after_voicing_must_be_voiced_again(film: Path, tmp_path: Path):
    moved = [LINES[0], {**LINES[1], "start": 13.0}]
    with pytest.raises(RuntimeError, match="voice stage"):
        render.render_dub(film, manifest(tmp_path, (2.0, 2.0)), moved, tmp_path / "out", "de", LENGTH, lambda m: None)


def test_report_names_late_quiet_and_doubtful_lines(film: Path, tmp_path: Path):
    dub = make(film, tmp_path)
    good = quality.check(film, dub, LINES)
    assert good["problems"] == []
    assert good["lines"] == 2 and good["median_start_error"] < 0.1

    with wave.open(str(dub.speech), "rb") as file:
        params, sound = file.getparams(), file.readframes(file.getnframes())
    late = bytes(int(1.4 * params.framerate) * params.nchannels * 2) + sound
    with wave.open(str(dub.speech), "wb") as file:
        file.setparams(params)
        file.writeframes(late[: len(sound)])
    rows = json.loads(dub.manifest.read_text(encoding="utf-8"))
    rows[1]["review"] = ["listen to it, this was heard: nichts"]
    dub.manifest.write_text(json.dumps(rows), encoding="utf-8")
    quiet = tmp_path / "quiet.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(dub.video), "-af", "volume=-6dB", "-c:v", "copy", str(quiet)],
                   check=True)
    bad = quality.check(film, render.Dub(quiet, dub.audio, dub.subtitles, dub.speech, dub.manifest), LINES)
    text = "\n".join(bad["problems"])
    assert "line 1" in text and "1.4 s late" in text
    assert "line 2: listen" in text
    assert "quieter" in text
