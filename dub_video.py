#!/usr/bin/env python3
"""Dub a video into another language, one reviewed stage at a time.

Example:
    python dub_video.py prepare --video film.mp4 --start 51:00 --end 54:00 --language ru

prepare writes lines.json (text, times, speakers), cast.json (male or female per
speaker) and review.md (both, easy to read). Edit the two JSON files by hand if
something is wrong: running prepare again keeps the edits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

from freedom_clips.config import get_client, load_dotenv
from freedom_clips.dubbing import cast, transcript
from freedom_clips.dubbing.costs import DEFAULT_LIMIT_USD, CostLog
from freedom_clips.dubbing.project import DEFAULT_ROOT, DubProject, Progress, parse_time
from freedom_clips.ffmpeg import require_ffmpeg
from freedom_clips.srt import seconds_to_srt_time

AROUND_SEC = 5.0  # sound heard on each side of the part, to find sentences cut by its edges


def _cut(project: DubProject, progress: Progress) -> Path:
    if project.whole:
        progress.step("whole video, no cut needed")
    elif project.part_is_ready():
        progress.step("using the cut made earlier")
    else:
        progress.step(f"cutting {project.duration:g} s of video")
    return project.part()


def _listen(args: argparse.Namespace, project: DubProject, progress: Progress) -> tuple[list[dict], dict]:
    """Lines and cast, from saved work where it is still valid."""
    inputs = {
        "version": 2,
        "language": args.language,
        "whisper_model": args.whisper_model,
        "speaker_model": None if args.labels else args.speaker_model,
        "labels": [hashlib.sha256(args.labels.read_bytes()).hexdigest(), args.labels_offset] if args.labels else None,
        "transcript": hashlib.sha256(args.transcript.read_bytes()).hexdigest() if args.transcript else None,
    }
    lines, speakers = project.load("lines.json", inputs), project.load("cast.json", inputs)
    if lines is not None and speakers is not None:
        progress.step("using the reviewed transcript and cast")
        return lines, speakers

    before = min(AROUND_SEC, project.offset)
    after = min(AROUND_SEC, project.source_length - project.offset - project.duration)
    begin, length = project.offset - before, before + project.duration + max(after, 0.0)
    wav = transcript.extract_speech(project.video, project.folder / "speech.wav", begin, length)
    audio = transcript.read_wav(wav)

    progress.step(f"listening to {length:.0f} s of speech with local Whisper ({args.whisper_model})")
    heard_inputs = {"language": args.language, "whisper_model": args.whisper_model}
    saved = project.load("heard.json", heard_inputs)
    if saved is None:
        words = transcript.hear(
            audio, args.language, args.whisper_model, lambda t: progress.note(f"heard {t:.0f} of {length:.0f} s")
        )
        project.save("heard.json", heard_inputs, [asdict(word) for word in words])
    else:
        words = [transcript.Word(**word) for word in saved]

    if not words:
        progress.step("no speech found")
        lines = []
    else:
        if args.labels:
            progress.step(f"reading speakers from {args.labels.name}")
            labels = cast.read_labels(args.labels, args.labels_offset - begin)
        else:
            progress.step(f"asking {args.speaker_model} who speaks (paid)")
            service_inputs = {"language": args.language, "speaker_model": args.speaker_model}
            tokens = project.load("service.json", service_inputs)
            if tokens is None:
                mp3 = transcript.extract_speech(project.video, project.folder / "speech.mp3", begin, length)
                tokens = cast.ask_service(
                    get_client("openrouter"), mp3, length, args.language, args.speaker_model,
                    CostLog(project.folder / "costs.jsonl", args.limit_usd),
                )
                project.save("service.json", service_inputs, tokens)
            tokens = cast.drop_sound_notes(tokens)
            labels = [cast.Label(0.0, length, speaker, word) for word, speaker in tokens if speaker]
        if args.transcript:
            words = transcript.match_times(transcript.split_words(args.transcript.read_text("utf-8-sig")), words)
        elif not args.labels:
            words = transcript.match_times(tokens, words)
        if args.labels or args.transcript:
            words = cast.apply_labels(words, labels)
        lines = transcript.build_lines(transcript.shift(words, -before), project.duration)

    progress.step("measuring pitch for male and female voices")
    start = round(before * transcript.RATE)
    speakers = cast.build_cast(lines, audio[start:], transcript.RATE)
    project.save("lines.json", inputs, lines)
    project.save("cast.json", inputs, speakers)
    return lines, speakers


def _write_review(project: DubProject, lines: list[dict], speakers: dict) -> Path:
    rows = ["# Transcript and cast to review", "", "| Speaker | Voice | Pitch | Lines |", "|---|---|---|---|"]
    for name, entry in speakers.items():
        pitch = "not measured" if entry["pitch_hz"] is None else f"{entry['pitch_hz']:.0f} Hz"
        rows.append(f"| {name} | {entry['voice']} | {pitch} | {entry['lines']} |")
    rows += ["", "| Line | Time in the film | Speaker | Text | Check |", "|---|---|---|---|---|"]
    for line in lines:
        time = seconds_to_srt_time(project.offset + line["start"]).replace(",", ".")[:-2]
        text = line["text"].replace("|", "/")
        rows.append(f"| {line['id']} | {time} | {line['speaker']} | {text} | {'; '.join(line['review'])} |")
    path = project.folder / "review.md"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def prepare(args: argparse.Namespace) -> dict:
    project = DubProject.open(args.video, start=args.start, end=args.end, root=args.runs)
    progress = Progress(project.folder, "prepare", total=5)
    part = _cut(project, progress)
    lines, speakers = _listen(args, project, progress)
    review = _write_review(project, lines, speakers)
    progress.finish(f"{len(lines)} lines, {len(speakers)} speakers, ready for review")
    return {
        "stage": "prepare",
        "folder": str(project.folder.resolve()),
        "part": str(part.resolve()),
        "offset": project.offset,
        "duration": project.duration,
        "lines": len(lines),
        "lines_to_check": sum(bool(line["review"]) for line in lines),
        "speakers": {name: entry["voice"] for name, entry in speakers.items()},
        "review": str(review.resolve()),
        "spent_usd": round(CostLog(project.folder / "costs.jsonl").total_usd, 4),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)

    run = argparse.ArgumentParser(add_help=False)
    run.add_argument("--video", required=True, type=Path, help="Source video")
    run.add_argument("--start", type=parse_time, default=0.0, help="Start of the part, e.g. 51:00 (default: beginning)")
    run.add_argument("--end", type=parse_time, default=None, help="End of the part, e.g. 54:00 (default: end)")
    run.add_argument("--runs", type=Path, default=DEFAULT_ROOT, help="Folder for all runs (default: dub_runs)")
    run.add_argument("--limit-usd", type=float, default=DEFAULT_LIMIT_USD, help="Spending limit for the run folder")

    stage = stages.add_parser("prepare", parents=[run], help="Cut the part; write its transcript and cast")
    stage.add_argument("--language", required=True, help="Spoken language, e.g. ru")
    stage.add_argument("--whisper-model", default="medium", help="Local Whisper model that measures times")
    stage.add_argument("--speaker-model", default=cast.SPEAKER_MODEL, help="OpenRouter model that tells speakers apart")
    stage.add_argument("--labels", type=Path, help="Existing speaker labels (SRT or JSON) instead of the paid request")
    stage.add_argument("--labels-offset", type=float, default=0.0, help="Seconds to add to times in --labels")
    stage.add_argument("--transcript", type=Path, help="Corrected text of this part; its times are still measured")
    stage.set_defaults(handler=prepare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv()
    try:
        require_ffmpeg()
        summary = args.handler(args)
    except (ValueError, OSError, RuntimeError, LookupError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
