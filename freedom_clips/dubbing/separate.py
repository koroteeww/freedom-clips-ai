"""Takes the voices out of a film's sound with Demucs, which runs on this computer."""
from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import wave
from collections.abc import Callable
from pathlib import Path

from ..ffmpeg import run

MODEL = "htdemucs"
RATE = 44100             # what the model was trained on
PIECE_SEC = 300          # Demucs holds a whole recording in memory, so a film goes through it in pieces
AROUND_SEC = 5           # sound given on both sides of a piece, so that its edges are separated well
CROSSFADE_SEC = 0.5      # two pieces are blended where they meet
REPORT_EVERY_PERCENT = 5


def _demucs(sound: Path, out: Path, on_percent: Callable[[int], None]) -> Path:
    """Run Demucs and return its track without voices."""
    if importlib.util.find_spec("demucs") is None:
        raise RuntimeError("Demucs is not installed. Run: pip install -e .[dub] (or render with --keep-voice).")
    command = [sys.executable, "-m", "demucs", "-n", MODEL, "--two-stems", "vocals",
               "--float32", "--clip-mode", "none", "-o", str(out), str(sound)]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", env={**os.environ, "PYTHONUTF8": "1"})
    said = []
    for line in process.stdout:  # the progress bar ends its lines with \r, which text mode also splits on
        percent = re.match(r"\s*(\d+)%\|", line)
        if percent:
            on_percent(int(percent[1]))
        else:
            said.append(line.rstrip())
    if process.wait() != 0:
        raise RuntimeError("Demucs failed:\n" + "\n".join(said[-15:]))
    return out / MODEL / sound.stem / "no_vocals.wav"


def _separate_piece(film: Path, first: int, frames: int, out: Path, on_percent: Callable[[int], None]) -> None:
    """Write the music of ``frames`` frames of the film, beginning at ``first``."""
    sound = out.with_name(out.stem + "_film.wav")
    with wave.open(str(film), "rb") as source, wave.open(str(sound), "wb") as target:
        target.setparams(source.getparams())
        source.setpos(first)
        target.writeframes(source.readframes(frames))
    music = _demucs(sound, out.parent, on_percent)
    finished = out.with_name(out.stem + "_tmp.wav")
    run(["ffmpeg", "-y", "-i", str(music), "-c:a", "pcm_s16le", str(finished)])
    shutil.rmtree(music.parent)
    sound.unlink()
    os.replace(finished, out)


def _join(pieces: list[tuple[Path, int, int]], out: Path) -> None:
    """Join (file, frames to skip at its beginning, frames to use), blending each piece into the next one."""
    import numpy as np

    blend = round(CROSSFADE_SEC * RATE)
    rising = np.linspace(0, 1, blend, dtype="float32")[:, None]
    tail = None
    with wave.open(str(out), "wb") as target:
        target.setparams((2, 2, RATE, 0, "NONE", ""))
        for path, skip, frames in pieces:
            with wave.open(str(path), "rb") as source:
                source.setpos(skip)
                sound = np.frombuffer(source.readframes(frames + blend), "<i2").reshape(-1, 2).astype("float32")
            if tail is not None:
                length = min(blend, len(sound), len(tail))
                sound[:length] = tail[:length] * (1 - rising[:length]) + sound[:length] * rising[:length]
            target.writeframes(sound[:frames].astype("<i2").tobytes())
            tail = sound[frames:]


def without_voice(film: Path, out: Path, note: Callable[[str], None]) -> Path:
    """Write the film's music and noises, without any voice, to ``out``.

    Finished pieces are kept until the whole film is done, so an interrupted run goes on from there.
    """
    stat = film.stat()
    work = out.with_name(f"{out.stem}_work") / f"{stat.st_size}_{stat.st_mtime_ns}"
    work.mkdir(parents=True, exist_ok=True)
    sound = work / "film.wav"
    run(["ffmpeg", "-y", "-i", str(film), "-vn", "-map", "0:a:0", "-ar", str(RATE), "-ac", "2", str(sound)])
    with wave.open(str(sound), "rb") as file:
        total = file.getnframes()
    starts = range(0, total, PIECE_SEC * RATE)
    pieces, reported = [], 0
    for number, start in enumerate(starts):

        def progress(percent: int) -> None:
            nonlocal reported
            done = int((number + percent / 100) / len(starts) * 100)
            if done >= reported + REPORT_EVERY_PERCENT:
                reported = done // REPORT_EVERY_PERCENT * REPORT_EVERY_PERCENT
                note(f"removing the original voice: {done}% (piece {number + 1} of {len(starts)})")

        begin = max(start - AROUND_SEC * RATE, 0)
        end = min(start + (PIECE_SEC + AROUND_SEC) * RATE, total)
        path = work / f"piece_{number:03d}.wav"
        if not path.exists():
            _separate_piece(sound, begin, end - begin, path, progress)
        pieces.append((path, start - begin, min(PIECE_SEC * RATE, total - start)))
    _join(pieces, work / "joined.wav")
    finished = work / out.name
    run(["ffmpeg", "-y", "-i", str(work / "joined.wav"), "-ar", "48000", "-c:a", "pcm_s16le", str(finished)])
    os.replace(finished, out)
    shutil.rmtree(work.parent, ignore_errors=True)
    return out
