"""Puts the voiced lines over the film's own sound."""
from __future__ import annotations

import json
import os
import shutil
import wave
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..dub_align import (
    SAMPLE_RATE, DubLine, lines_from_manifest, plan_alignment, render_dub_track, write_timeline_srt,
)
from ..ffmpeg import run
from . import voices
from .fit import FASTEST
from .quality import loudness
from .transcript import SINGING

UNDER_SPEECH_DB = -16.0  # the film's sound while somebody speaks, when the original voice is kept
VOICE_MARGIN_SEC = 0.3   # line times are measured, so the original voice is removed a little wider
AUDIBLE_VOICE_DB = -45.0 # separated voice above this is heard; where nobody speaks it stays below -60
SINGING_MARGIN_SEC = 5.0 # sung words are timed badly, so nothing is removed this close to them
LONGEST_STRAY_SEC = 5.0  # a longer voice that is not in the transcript is probably singing, which belongs to the film
FADE_SEC = 0.3
BRIDGE_SEC = 1.0         # a shorter pause between lines is not worth raising the film's sound for
SPEECH_LEVEL_DB = -20.0  # every speaker is brought to this level before mixing
CEILING = 0.75           # limiter, -2.5 dBFS: leaves room for what AAC adds

# Three-letter codes used in video files.
_FILE_CODES = {
    "af": "afr", "ar": "ara", "hy": "hye", "az": "aze", "be": "bel", "bs": "bos", "bg": "bul", "ca": "cat",
    "zh": "zho", "hr": "hrv", "cs": "ces", "da": "dan", "nl": "nld", "en": "eng", "et": "est", "fi": "fin",
    "fr": "fra", "gl": "glg", "de": "deu", "el": "ell", "he": "heb", "hi": "hin", "hu": "hun", "is": "isl",
    "id": "ind", "it": "ita", "ja": "jpn", "kn": "kan", "kk": "kaz", "ko": "kor", "lv": "lav", "lt": "lit",
    "mk": "mkd", "ms": "msa", "mr": "mar", "mi": "mri", "ne": "nep", "no": "nor", "fa": "fas", "pl": "pol",
    "pt": "por", "ro": "ron", "ru": "rus", "sr": "srp", "sk": "slk", "sl": "slv", "es": "spa", "sw": "swa",
    "sv": "swe", "tl": "tgl", "ta": "tam", "th": "tha", "tr": "tur", "uk": "ukr", "ur": "urd", "vi": "vie",
    "cy": "cym",
}


@dataclass(frozen=True)
class Dub:
    video: Path
    audio: Path      # the dubbed voice alone, for an editor
    subtitles: Path
    speech: Path     # the same voice as WAV, used by the report
    manifest: Path


def _level_speakers(rows: Sequence[dict[str, Any]], lines: Sequence[DubLine], work: Path) -> list[DubLine]:
    """Bring every speaker to the same level. Differences inside one speaker's lines are kept."""
    import numpy as np

    sound = {line.index: np.frombuffer(voices.read_pcm(line.audio), "<i2").astype("float32") for line in lines}
    by_speaker: dict[str, list[Any]] = defaultdict(list)
    for row in rows:
        by_speaker[row["speaker"]].append(sound[row["index"]])
    gain = {}
    for speaker, parts in by_speaker.items():
        joined = np.concatenate(parts)
        loud = joined[np.abs(joined) > 0.1 * np.abs(joined).max()]
        gain[speaker] = 32768 * 10 ** (SPEECH_LEVEL_DB / 20) / max(float(np.sqrt((loud**2).mean())), 1.0)
    result = []
    for row, line in zip(rows, lines):
        louder = np.clip(sound[line.index] * gain[row["speaker"]], -32000, 32000).astype("<i2")
        result.append(replace(line, audio=voices.write_wav(work / f"line_{line.index:05d}.wav", louder.tobytes())))
    return result


def quiet_times(
    original: Sequence[tuple[float, float]], dubbed: Sequence[tuple[float, float]]
) -> list[tuple[float, float]]:
    """When to lower the film: while the original or the dubbed voice speaks, and in short pauses between."""
    merged: list[tuple[float, float]] = []
    for start, end in sorted([*original, *dubbed]):
        if merged and start - merged[-1][1] < BRIDGE_SEC:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def stray_voice(
    film_wav: Path, music_wav: Path, quiet: Sequence[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Short sounds of a voice outside ``quiet``: words and sighs that the transcript does not have."""
    import numpy as np

    loud: list[tuple[float, float]] = []
    with wave.open(str(film_wav), "rb") as film, wave.open(str(music_wav), "rb") as music:
        channels, step, position = film.getnchannels(), film.getframerate() // 20, 0  # 50 ms
        while data := film.readframes(step * 600):
            sound = np.frombuffer(data, "<i2").astype("float32")
            under = np.frombuffer(music.readframes(step * 600), "<i2")
            length = min(len(sound), len(under)) // (step * channels) * step * channels
            voice = (sound[:length] - under[:length]).reshape(-1, step * channels)
            level = np.sqrt((voice**2).mean(axis=1))
            for index in np.flatnonzero(level > 32768 * 10 ** (AUDIBLE_VOICE_DB / 20)):
                start = (position + int(index)) / 20
                if not any(a <= start + 0.025 < b for a, b in quiet):
                    loud.append((start, start + 0.05))
            position += 600
    return [(max(start - VOICE_MARGIN_SEC, 0.0), end + VOICE_MARGIN_SEC)
            for start, end in quiet_times(loud, []) if end - start < LONGEST_STRAY_SEC]


def _duck(film_wav: Path, out: Path, quiet: Sequence[tuple[float, float]], music_wav: Path | None) -> None:
    """Under speech, change over to the music without voices, or lower the film if there is none."""
    import numpy as np

    times, levels = [0.0], [1.0]
    for start, end in quiet:
        low = 0.0 if music_wav else 10 ** (UNDER_SPEECH_DB / 20)
        times += [max(start - FADE_SEC, 0.0), start, end, end + FADE_SEC]
        levels += [1.0, low, low, 1.0]
    with (
        wave.open(str(film_wav), "rb") as source,
        wave.open(str(music_wav), "rb") if music_wav else nullcontext() as music,
        wave.open(str(out), "wb") as target,
    ):
        target.setparams(source.getparams())
        rate, channels, position = source.getframerate(), source.getnchannels(), 0
        while data := source.readframes(rate * 30):  # in pieces, so a whole film fits in memory
            sound = np.frombuffer(data, "<i2").reshape(-1, channels)
            at = (position + np.arange(len(sound))) / rate
            film_level = np.interp(at, times, levels)[:, None]
            mixed = sound * film_level
            if music:
                under = np.frombuffer(music.readframes(len(sound)), "<i2").reshape(-1, channels)
                mixed[: len(under)] += under * (1 - film_level[: len(under)])
            target.writeframes(np.clip(mixed, -32768, 32767).astype("<i2").tobytes())
            position += len(sound)


def render_dub(
    film: Path,
    manifest: Path,
    lines: Sequence[dict[str, Any]],
    out: Path,
    language: str,
    duration: float,
    note: Callable[[str], None],
    music: Path | None = None,
) -> Dub:
    """``out`` is the path of the results without an extension.

    ``music`` is the film's sound without voices (48 kHz stereo WAV). With it the original
    voice is gone; without it the original voice stays, quietly, under the dub.
    """
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if [(row["index"], row["start"]) for row in rows] != [(x["id"], x["start"]) for x in lines if x["dub"]]:
        raise RuntimeError("The transcript changed after the lines were voiced. Run the voice stage again.")
    tight = [f"line {row['index']}" for row in rows if not row["fits"]]
    if tight:
        raise RuntimeError(f"Too long even at {FASTEST}x speed: {', '.join(tight)}. Shorten the translation.")
    dub_lines = lines_from_manifest(manifest)
    plan = plan_alignment(dub_lines, duration, mode="audio", max_audio_tempo=FASTEST, max_line_delay=0)
    if plan.warnings:  # a dropped or cut line is never acceptable here
        raise RuntimeError("; ".join(plan.warnings))

    out.parent.mkdir(parents=True, exist_ok=True)
    work = out.with_name(out.name + "_work")
    work.mkdir(parents=True, exist_ok=True)
    note("placing the voiced lines")
    levelled = {line.index: line for line in _level_speakers(rows, dub_lines, work)}
    for slot in plan.slots:
        if slot.line is not None:
            slot.line = levelled[slot.line.index]
    speech, _, timeline = render_dub_track(plan, [segment.out_duration for segment in plan.segments], work)

    note("replacing the original voice with the music alone" if music else "lowering the film's sound under speech")
    film_wav, lowered = work / "film.wav", work / "film_lowered.wav"
    run(["ffmpeg", "-y", "-i", str(film), "-vn", "-map", "0:a:0", "-ar", str(SAMPLE_RATE), "-ac", "2", str(film_wav)])
    margin = VOICE_MARGIN_SEC if music else 0.0
    quiet = quiet_times(
        # Sentences cut by the edge of the part are not dubbed, but their original voice goes too.
        [(line["start"] - margin, line["end"] + margin) for line in lines
         if line["dub"] or (music and line["speaker"] != SINGING)],
        [(item["start"], item["end"]) for item in timeline],
    )
    if music:
        sung = [line for line in lines if line["speaker"] == SINGING]
        quiet = quiet_times(quiet, [
            (start, end) for start, end in stray_voice(film_wav, music, quiet)
            if not any(start < line["end"] + SINGING_MARGIN_SEC and end > line["start"] - SINGING_MARGIN_SEC
                       for line in sung)
        ])
    _duck(film_wav, lowered, quiet, music)

    note("mixing and setting the loudness")
    target = loudness(film).integrated
    voice_gain = target - loudness(speech).integrated
    mix, gain = work / "mix.wav", 0.0
    for _ in range(3):  # measure, correct, and once more because the limiter takes a little away
        run(["ffmpeg", "-y", "-i", str(speech), "-i", str(lowered), "-filter_complex",
             f"[0:a]volume={voice_gain:.2f}dB[voice];[voice][1:a]amix=inputs=2:duration=longest:normalize=0,"
             f"volume={gain:.2f}dB,alimiter=limit={CEILING}:level=disabled[mix]",
             "-map", "[mix]", "-ar", str(SAMPLE_RATE), str(mix)])
        error = target - loudness(mix).integrated
        if abs(error) < 0.2:
            break
        gain += error

    note("writing the video")
    result = Dub(*(out.with_name(out.name + end) for end in (".mp4", "_voice.mp3", ".srt", "_voice.wav")), manifest)
    notice = "AI-generated voices (synthetic dub)"
    temporary = work / "dub.mp4"
    run(["ffmpeg", "-y", "-i", str(film), "-i", str(mix), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
         "-c:a", "aac", "-b:a", "256k", "-t", f"{duration:.3f}", "-map_metadata", "-1",
         "-metadata", f"comment={notice}", "-metadata:s:a:0", f"language={_FILE_CODES[language]}",
         "-metadata:s:a:0", f"handler_name={notice}", "-movflags", "+faststart", str(temporary)])
    run(["ffmpeg", "-y", "-i", str(speech), "-b:a", "192k", "-metadata", f"comment={notice}", str(result.audio)])
    os.replace(speech, result.speech)
    write_timeline_srt(timeline, result.subtitles)
    os.replace(temporary, result.video)
    shutil.rmtree(work, ignore_errors=True)
    return result
