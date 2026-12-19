#!/usr/bin/env python3
"""Join the voiced lines of a TTS manifest into one track that keeps the film's timing.

Example:
    python build_exact_dub_mp3_from_manifest.py --tts_manifest dub/tts_manifest.json --outdir dub/joined --video film.mp4 --pad_to_video_length

Every line starts at its own time, uses the pause after it, and is sped up only if
it still does not fit. Nothing is cut: lines that would need more than --max_speed
are named and no file is written. For a new dub use dub_video.py, which also
rewords long lines and mixes in the film's sound.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from freedom_clips.dub_align import lines_from_manifest, plan_alignment, render_dub_track
from freedom_clips.ffmpeg import media_duration, require_ffmpeg, run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tts_manifest", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--output_mp3", type=Path, help="Default: <outdir>/dub_full_exact.mp3")
    parser.add_argument("--video", type=Path, help="The film; needed for --pad_to_video_length")
    parser.add_argument("--pad_to_video_length", action="store_true")
    parser.add_argument("--total_duration", type=float, help="Length of the track in seconds")
    parser.add_argument("--max_speed", type=float, default=1.25, help="Largest allowed speed-up (default 1.25)")
    parser.add_argument("--bitrate", default="192k")
    # The manifest holds the times, so these are accepted only to keep old commands working.
    for old in ("--translated_json", "--srt"):
        parser.add_argument(old, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        require_ffmpeg()
        lines = lines_from_manifest(args.tts_manifest)
        if not lines:
            raise ValueError("The manifest has no lines")
        length = args.total_duration or max(line.end for line in lines)
        if args.pad_to_video_length:
            if not args.video:
                raise ValueError("--pad_to_video_length needs --video")
            length = media_duration(args.video)
        plan = plan_alignment(lines, length, mode="audio", max_audio_tempo=args.max_speed, max_line_delay=0)
        args.outdir.mkdir(parents=True, exist_ok=True)
        (args.outdir / "join_report.json").write_text(
            json.dumps(plan.to_json(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if plan.warnings:
            shown = "\n".join(plan.warnings[:20])
            raise RuntimeError(f"{len(plan.warnings)} lines do not fit:\n{shown}\nAll of them are in join_report.json.")
        output = args.output_mp3 or args.outdir / "dub_full_exact.mp3"
        work = args.outdir / "join_work"
        work.mkdir(exist_ok=True)
        print(f"joining {len(lines)} lines into {length:.1f} s of sound", flush=True)
        track, _, _ = render_dub_track(plan, [segment.out_duration for segment in plan.segments], work)
        run(["ffmpeg", "-y", "-i", str(track), "-b:a", args.bitrate, str(output)])
        shutil.rmtree(work)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"output": str(output.resolve()), **plan.summary()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
