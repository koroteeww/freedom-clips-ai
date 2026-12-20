"""Voice removal, with Demucs replaced by a small script. ffmpeg is real."""
from __future__ import annotations

import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from freedom_clips.dubbing import separate

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")

FAKE = """
import pathlib, shutil, sys
if {fail}:
    sys.exit("no such model")
for percent in range(0, 101, 4):
    sys.stderr.write(f"\\r {{percent:3d}}%|###   | 1/9 [00:01<00:02]")
out, sound = pathlib.Path(sys.argv[-2]), pathlib.Path(sys.argv[-1])
folder = out / "htdemucs" / sound.stem
folder.mkdir(parents=True)
shutil.copy(sound, folder / "no_vocals.wav")
"""


@pytest.fixture()
def film(tmp_path: Path) -> Path:
    path = tmp_path / "film.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=gray:s=160x90:d=2", "-f", "lavfi", "-i",
                    "sine=d=2", "-c:a", "aac", str(path)], check=True)
    return path


def fake_demucs(monkeypatch: pytest.MonkeyPatch, fail: bool = False) -> None:
    popen = subprocess.Popen

    def start(command, **options):
        if command[:3] == [sys.executable, "-m", "demucs"]:
            command = [sys.executable, "-c", FAKE.format(fail=fail), *command[3:]]
        return popen(command, **options)

    monkeypatch.setattr(separate.importlib.util, "find_spec", lambda name: True)
    monkeypatch.setattr(separate.subprocess, "Popen", start)


def test_music_is_written_for_the_mix_and_progress_is_shown(film: Path, tmp_path: Path, monkeypatch):
    fake_demucs(monkeypatch)
    notes: list[str] = []
    out = separate.without_voice(film, tmp_path / "music.wav", notes.append)
    with wave.open(str(out), "rb") as sound:
        assert (sound.getframerate(), sound.getnchannels(), sound.getsampwidth()) == (48000, 2, 2)
        assert sound.getnframes() / 48000 == pytest.approx(2.0, abs=0.1)
    assert 15 <= len(notes) <= 20 and "100%" in notes[-1]
    assert not (tmp_path / "music_work").exists()


def test_long_sound_goes_in_pieces_that_meet_exactly(tmp_path: Path, monkeypatch):
    """The fake returns its input, so the joined pieces must equal the film's own sound."""
    film = tmp_path / "long.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "aevalsrc='0.3*sin(2*PI*(200+40*t)*t)':s=44100:d=7.3",
                    "-ac", "2", str(film)], check=True)
    monkeypatch.setattr(separate, "PIECE_SEC", 2)
    monkeypatch.setattr(separate, "AROUND_SEC", 1)
    fake_demucs(monkeypatch)
    notes: list[str] = []
    out = separate.without_voice(film, tmp_path / "music.wav", notes.append)

    def samples(path: Path) -> np.ndarray:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ar", "48000", "-ac", "1", "-f", "s16le", "-"],
                             check=True, stdout=subprocess.PIPE).stdout
        return np.frombuffer(raw, "<i2").astype(float)

    before, after = samples(film), samples(out)
    assert len(after) == pytest.approx(len(before), abs=2)
    length = min(len(before), len(after))
    assert np.abs(before[:length] - after[:length]).max() < 60  # of 32768
    assert "piece 4 of 4" in notes[-1]


def test_interrupted_run_goes_on_from_the_finished_pieces(tmp_path: Path, monkeypatch):
    film = tmp_path / "long.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=5:r=44100", "-ac", "2", str(film)], check=True)
    monkeypatch.setattr(separate, "PIECE_SEC", 2)
    monkeypatch.setattr(separate, "AROUND_SEC", 1)
    fake_demucs(monkeypatch)
    real, made = separate._separate_piece, []

    def piece(film, first, frames, out, on_percent):
        if out.name == "piece_002.wav" and len(made) == 2:
            made.append("stopped")
            raise RuntimeError("power cut")
        made.append(out.name)
        real(film, first, frames, out, on_percent)

    monkeypatch.setattr(separate, "_separate_piece", piece)
    with pytest.raises(RuntimeError, match="power cut"):
        separate.without_voice(film, tmp_path / "music.wav", lambda text: None)
    assert not (tmp_path / "music.wav").exists()
    separate.without_voice(film, tmp_path / "music.wav", lambda text: None)
    assert made == ["piece_000.wav", "piece_001.wav", "stopped", "piece_002.wav"]


def test_failure_is_explained_and_leaves_no_file(film: Path, tmp_path: Path, monkeypatch):
    fake_demucs(monkeypatch, fail=True)
    with pytest.raises(RuntimeError, match="no such model"):
        separate.without_voice(film, tmp_path / "music.wav", lambda text: None)
    assert not (tmp_path / "music.wav").exists()


def test_missing_demucs_says_how_to_install_it(film: Path, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(separate.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="keep-voice"):
        separate.without_voice(film, tmp_path / "music.wav", lambda text: None)
