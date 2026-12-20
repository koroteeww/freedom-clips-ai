"""Takes the voices out of a film's sound with Demucs, which runs on this computer."""
from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from ..ffmpeg import run

MODEL = "htdemucs"
REPORT_EVERY_PERCENT = 10


def _demucs(sound: Path, out: Path, note: Callable[[str], None]) -> Path:
    """Run Demucs and return its track without voices."""
    if importlib.util.find_spec("demucs") is None:
        raise RuntimeError("Demucs is not installed. Run: pip install -e .[dub] (or render with --keep-voice).")
    command = [sys.executable, "-m", "demucs", "-n", MODEL, "--two-stems", "vocals",
               "--float32", "--clip-mode", "none", "-o", str(out), str(sound)]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", env={**os.environ, "PYTHONUTF8": "1"})
    said, reported = [], 0
    for line in process.stdout:  # the progress bar ends its lines with \r, which text mode also splits on
        percent = re.match(r"\s*(\d+)%\|", line)
        if percent is None:
            said.append(line.rstrip())
        elif int(percent[1]) >= reported + REPORT_EVERY_PERCENT:
            reported = int(percent[1]) // REPORT_EVERY_PERCENT * REPORT_EVERY_PERCENT
            note(f"removing the original voice: {reported}%")
    if process.wait() != 0:
        raise RuntimeError("Demucs failed:\n" + "\n".join(said[-15:]))
    return out / MODEL / sound.stem / "no_vocals.wav"


def without_voice(film: Path, out: Path, note: Callable[[str], None]) -> Path:
    """Write the film's music and noises, without any voice, to ``out``."""
    work = out.with_name(out.stem + "_work")
    work.mkdir(parents=True, exist_ok=True)
    try:
        sound = work / "film.wav"
        run(["ffmpeg", "-y", "-i", str(film), "-vn", "-map", "0:a:0", "-ar", "44100", "-ac", "2", str(sound)])
        music = _demucs(sound, work, note)
        finished = work / out.name
        run(["ffmpeg", "-y", "-i", str(music), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(finished)])
        os.replace(finished, out)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return out
