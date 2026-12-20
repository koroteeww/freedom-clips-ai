"""Measures a finished dub and names everything worth a second look."""
from __future__ import annotations

import json
import re
import statistics
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..ffmpeg import media_duration, run

if TYPE_CHECKING:
    from .render import Dub

LATE_SEC = 1.0
LOUDNESS_TOLERANCE = 1.0
PEAK_LIMIT = -1.0


@dataclass(frozen=True)
class Loudness:
    integrated: float  # LUFS
    true_peak: float   # dBTP


def loudness(path: Path) -> Loudness:
    """EBU R128, measured by ffmpeg. Silence has a loudness of -70 LUFS."""
    log = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-map", "0:a:0", "-af", "ebur128=peak=true",
               "-f", "null", "-"]).stderr.split("Summary:")[-1]
    integrated = re.search(r"I:\s+(-?[\d.]+) LUFS", log)
    peak = re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", log)
    if not integrated or not peak:
        raise RuntimeError(f"Could not measure the loudness of {path}")
    return Loudness(float(integrated[1]), float(peak[1]) if peak[1] != "-inf" else -99.0)


def _spoken_starts(speech: Path, starts: Sequence[float]) -> list[float | None]:
    """When sound really begins in the dub track after each expected start."""
    import numpy as np

    found: list[float | None] = []
    with wave.open(str(speech), "rb") as file:
        rate, channels = file.getframerate(), file.getnchannels()
        for number, start in enumerate(starts):
            until = min(starts[number + 1] if number + 1 < len(starts) else start + 5.0, start + 5.0)
            file.setpos(min(int(start * rate), file.getnframes()))
            sound = np.frombuffer(file.readframes(int((until - start) * rate)), "<i2")[::channels]
            loud = np.flatnonzero(np.abs(sound.astype("int32")) > 600)
            found.append(start + loud[0] / rate if len(loud) else None)
    return found


def check(film: Path, dub: Dub, lines: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = json.loads(dub.manifest.read_text(encoding="utf-8"))
    checked = [row["match"] for row in rows if row["match"] is not None]
    wanted = {line["id"]: line["start"] for line in lines if line["dub"]}
    problems = [f"line {number} is missing" for number in wanted if number not in {row["index"] for row in rows}]
    errors = []
    for row, begins in zip(rows, _spoken_starts(dub.speech, [row["start"] for row in rows])):
        if begins is None:
            problems.append(f"line {row['index']}: no voice is heard")
            continue
        error = begins - wanted.get(row["index"], row["start"])
        errors.append(abs(error))
        if error > LATE_SEC:
            problems.append(f"line {row['index']}: starts {error:.1f} s late")
    problems += [f"line {row['index']}: {note}" for row in rows for note in row["review"]]

    before, after = loudness(film), loudness(dub.video)
    difference = after.integrated - before.integrated
    if abs(difference) > LOUDNESS_TOLERANCE:
        problems.append(f"the dub is {abs(difference):.1f} LU {'louder' if difference > 0 else 'quieter'} than the film")
    if after.true_peak > PEAK_LIMIT:
        problems.append(f"peaks reach {after.true_peak:.1f} dBTP, the limit is {PEAK_LIMIT:.0f}")
    length = media_duration(dub.video) - media_duration(film)
    if abs(length) > 0.1:
        problems.append(f"the dub is {length:+.2f} s longer than the film")
    tempos = [row["tempo"] for row in rows]
    return {
        "lines": len(rows),
        "median_start_error": round(statistics.median(errors), 3) if errors else None,
        "largest_start_error": round(max(errors), 3) if errors else None,
        "lines_sped_up": sum(tempo > 1.001 for tempo in tempos),
        "fastest": max(tempos, default=1.0),
        "wording_match": round(statistics.mean(checked), 3) if checked else None,
        "wording_checked": len(checked),
        "film_lufs": before.integrated,
        "dub_lufs": after.integrated,
        "true_peak": after.true_peak,
        "problems": problems,
    }
