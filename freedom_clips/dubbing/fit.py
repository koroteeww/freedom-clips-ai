"""Make every voiced line fit its time: first by wording, then by a little speed."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .speech_check import Match, compare

COMFORTABLE = 1.1   # speed-up that is hard to hear
FASTEST = 1.25      # speed-up that is still acceptable
MAX_REWRITES = 2


@dataclass(frozen=True)
class Take:
    audio: Any  # where the recording is
    seconds: float


@dataclass
class Voiced:
    row: dict[str, Any]
    take: Take
    slot: float
    heard: str = ""
    match: Match | None = None
    review: list[str] = field(default_factory=list)

    @property
    def needed(self) -> float:
        return self.take.seconds / self.slot

    @property
    def tempo(self) -> float:
        return max(1.0, self.needed)

    @property
    def fits(self) -> bool:
        return self.needed <= FASTEST + 1e-6


def voice_lines(
    rows: Sequence[dict[str, Any]],
    seconds: dict[int, float],
    say: Callable[[dict[str, Any], int], Take],
    listen: Callable[[list[Take], list[str]], list[str | None]],
    shorten: Callable[[list[tuple[dict[str, Any], int]]], dict[int, str]],
    note: Callable[[str], None],
) -> list[Voiced]:
    """``rows`` are changed in place when a line is shortened; the approved text is kept beside the new one.

    ``listen`` gives None for a recording that was not checked; it is used as it is.
    """
    while True:
        lines = [Voiced(row, say(row, 1), seconds[row["id"]]) for row in rows]
        long = [line for line in lines
                if line.needed > COMFORTABLE + 1e-6 and line.row.get("rewrites", 0) < MAX_REWRITES]
        if not long:
            break
        note(f"{len(long)} lines are too long, asking for shorter wording")
        shorter = shorten([(line.row, max(1, int(len(line.row["text"]) / line.needed + 1e-6))) for line in long])
        for line in long:
            row = line.row
            row["rewrites"] = row.get("rewrites", 0) + 1
            if len(shorter[row["id"]]) < len(row["text"]):
                row.setdefault("approved", row["text"])
                row["text"] = shorter[row["id"]]

    for line, heard in zip(lines, listen([line.take for line in lines], [line.row["text"] for line in lines])):
        if heard is not None:
            line.heard, line.match = heard, compare(line.row["text"], heard)
    wrong = [line for line in lines if line.match and not line.match.ok]
    if wrong:
        note(f"{len(wrong)} lines do not match their text, voicing them once more")
        second = [say(line.row, 2) for line in wrong]
        for line, take, heard in zip(wrong, second, listen(second, [line.row["text"] for line in wrong])):
            if heard is None:
                continue
            match = compare(line.row["text"], heard)
            if (match.ok, match.score) > (line.match.ok, line.match.score):
                line.take, line.heard, line.match = take, heard, match

    for line in lines:
        if not line.fits:
            line.review.append(f"does not fit: needs {line.needed:.2f}x speed, at most {FASTEST}x is allowed")
        if line.match and not line.match.ok:
            line.review.append(f"listen to it, this was heard: {line.heard or 'nothing'}")
    return lines
