from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import build_exact_dub_mp3_from_manifest as script
from freedom_clips.dubbing import voices
from freedom_clips.ffmpeg import media_duration

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def manifest(folder: Path, seconds: float) -> Path:
    t = np.arange(int(voices.RATE * seconds)) / voices.RATE
    voices.write_wav(folder / "audio_raw" / "0001.wav", (9000 * np.sin(2000 * t)).astype("<i2").tobytes())
    rows = [{"index": 1, "start": 2.0, "end": 4.0, "raw_mp3": r"D:\moved\audio_raw\0001.wav", "en": "Hello."},
            {"index": 2, "start": 5.0, "end": 7.0, "raw_mp3": r"D:\moved\audio_raw\0001.wav", "en": "Bye."}]
    path = folder / "tts_manifest.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def test_lines_are_placed_on_one_track_of_the_asked_length(tmp_path: Path):
    path = manifest(tmp_path, 1.5)
    assert script.main(["--tts_manifest", str(path), "--outdir", str(tmp_path / "out"), "--total_duration", "10"]) == 0
    (mp3,) = (tmp_path / "out").glob("*.mp3")
    assert media_duration(mp3) == pytest.approx(10.0, abs=0.1)
    report = json.loads((tmp_path / "out" / "join_report.json").read_text(encoding="utf-8"))
    assert report["summary"]["lines"] == 2 and report["summary"]["lines_trimmed"] == 0


def test_line_that_does_not_fit_is_named_and_nothing_is_written(tmp_path: Path, capsys):
    path = manifest(tmp_path, 6.0)
    args = ["--tts_manifest", str(path), "--outdir", str(tmp_path / "out"), "--total_duration", "10"]
    assert script.main(args) == 2
    assert "line 1" in capsys.readouterr().err
    assert not list((tmp_path / "out").glob("*.mp3"))
    assert script.main([*args, "--max_speed", "2.5"]) == 0
