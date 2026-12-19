"""The folder that holds one dubbing run, and the part of the video it works on."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from ..ffmpeg import has_audio, media_duration, run
from ..plan_cache import make_plan_cache_key
from ..validation import sanitize_filename

DEFAULT_ROOT = Path("dub_runs")
END_TOLERANCE_SEC = 0.05


def parse_time(text: str) -> float:
    """Seconds from ``90``, ``51:00`` or ``1:02:03.5``."""
    match = re.fullmatch(r"(?:(?:(\d+):)?(\d+):)?(\d+(?:\.\d+)?)", text.strip())
    if match:
        hours, minutes, seconds = int(match[1] or 0), int(match[2] or 0), float(match[3])
        if (match[2] is None or seconds < 60) and (match[1] is None or minutes < 60):
            return hours * 3600 + minutes * 60 + seconds
    raise ValueError(f"Not a time: {text!r}. Use seconds, MM:SS or HH:MM:SS.")


def write_text(path: Path, text: str) -> None:
    """Replace a file in one step, so an interruption cannot leave half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


class DubProject:
    def __init__(self, video: Path, folder: Path, start: float, end: float, whole: bool, source_length: float):
        self.video = video
        self.folder = folder
        self.offset = start
        self.duration = round(end - start, 3)
        self.whole = whole
        self.source_length = source_length
        stat = video.stat()
        self._input = {"size": stat.st_size, "modified": stat.st_mtime_ns, "start": start, "end": end}

    @classmethod
    def open(
        cls, video: Path, *, start: float = 0.0, end: float | None = None, root: Path = DEFAULT_ROOT
    ) -> DubProject:
        """Start a run, or continue the one for the same video and range."""
        if not video.is_file():
            raise FileNotFoundError(f"Video not found: {video}")
        length = media_duration(video)
        whole = start == 0.0 and end is None
        end = length if end is None else end
        if not 0 <= start < end or end > length + END_TOLERANCE_SEC:
            raise ValueError(
                f"Cannot use {start:.2f}-{end:.2f} s: the end must be after the start "
                f"and inside the video, which is {length:.2f} s long"
            )
        if not has_audio(video):
            raise ValueError(f"The video has no sound to dub: {video}")
        part = "whole" if whole else f"{start:g}-{end:g}"
        folder = root / f"{sanitize_filename(video.stem, 60)}_{part}"
        folder.mkdir(parents=True, exist_ok=True)
        return cls(video, folder, start, end, whole, length)

    def part_is_ready(self) -> bool:
        return self.whole or ((self.folder / "part.mp4").exists() and self.load("part.json", {}) is not None)

    def part(self) -> Path:
        """The video to dub: the source itself, or a frame-accurate cut made once."""
        if self.whole:
            if self.load("part.json", {}) is None:
                self.save("part.json", {}, {"offset": 0.0, "duration": self.duration})
            return self.video
        path = self.folder / "part.mp4"
        if self.part_is_ready():
            return path
        temporary = self.folder / "part.tmp.mp4"
        run([
            "ffmpeg", "-y", "-ss", f"{self.offset:.6f}", "-i", str(self.video), "-t", f"{self.duration:.6f}",
            "-map", "0:v:0", "-map", "0:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(temporary),
        ])
        os.replace(temporary, path)
        self.save("part.json", {}, {"offset": self.offset, "duration": self.duration})
        return path

    def _key(self, inputs: dict[str, Any]) -> str:
        return make_plan_cache_key({"source": self._input, "inputs": inputs})

    def save(self, name: str, inputs: dict[str, Any], data: Any) -> Path:
        """Store a stage's result with a key of everything it was made from."""
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text(path, json.dumps({"key": self._key(inputs), "data": data}, ensure_ascii=False, indent=2) + "\n")
        return path

    def load(self, name: str, inputs: dict[str, Any]) -> Any | None:
        """A saved result, with any edits made by hand, or None if its inputs have changed."""
        path = self.folder / name
        if not path.exists():
            return None
        stored = json.loads(path.read_text(encoding="utf-8"))
        return stored["data"] if stored["key"] == self._key(inputs) else None


    def read(self, name: str) -> Any:
        """The current result of an earlier stage, whatever settings it was made with."""
        path = self.folder / name
        if self.load("part.json", {}) is None or not path.exists():
            raise RuntimeError(f"{name} is missing or out of date for this video. Run the prepare stage first.")
        return json.loads(path.read_text(encoding="utf-8"))["data"]

    def update(self, name: str, data: Any) -> None:
        """Change a saved result without changing what it was made from."""
        path = self.folder / name
        stored = json.loads(path.read_text(encoding="utf-8"))
        write_text(path, json.dumps({**stored, "data": data}, ensure_ascii=False, indent=2) + "\n")


class Progress:
    """Prints ``[stage 2/5] 12.3s message`` and keeps the same lines in ``run.log``."""

    def __init__(self, folder: Path, stage: str, total: int):
        self._log = folder / "run.log"
        self._stage = stage
        self._total = total
        self._done = 0
        self._started = time.monotonic()

    def step(self, message: str) -> None:
        """Begin the next step."""
        self._done += 1
        self.note(message)

    def note(self, message: str) -> None:
        """Report progress inside the current step."""
        line = f"[{self._stage} {self._done}/{self._total}] {time.monotonic() - self._started:6.1f}s {message}"
        print(line, flush=True)
        with self._log.open("a", encoding="utf-8") as file:
            file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}\n")

    def finish(self, message: str) -> None:
        self._done = self._total
        self.note(message)
