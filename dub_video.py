#!/usr/bin/env python3
"""Dub a video into another language, one reviewed stage at a time.

Example:
    python dub_video.py prepare --video film.mp4 --start 51:00 --end 54:00
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from freedom_clips.config import load_dotenv
from freedom_clips.dubbing.project import DEFAULT_ROOT, DubProject, Progress, parse_time
from freedom_clips.ffmpeg import require_ffmpeg


def prepare(args: argparse.Namespace) -> dict:
    project = DubProject.open(args.video, start=args.start, end=args.end, root=args.runs)
    progress = Progress(project.folder, "prepare", total=1)
    if project.whole:
        progress.step("whole video, no cut needed")
    elif project.part_is_ready():
        progress.step("using the cut made earlier")
    else:
        progress.step(f"cutting {project.duration:g} s of video")
    part = project.part()
    return {
        "stage": "prepare",
        "folder": str(project.folder.resolve()),
        "part": str(part.resolve()),
        "offset": project.offset,
        "duration": project.duration,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)

    run = argparse.ArgumentParser(add_help=False)
    run.add_argument("--video", required=True, type=Path, help="Source video")
    run.add_argument("--start", type=parse_time, default=0.0, help="Start of the part, e.g. 51:00 (default: beginning)")
    run.add_argument("--end", type=parse_time, default=None, help="End of the part, e.g. 54:00 (default: end)")
    run.add_argument("--runs", type=Path, default=DEFAULT_ROOT, help="Folder for all runs (default: dub_runs)")

    stages.add_parser("prepare", parents=[run], help="Cut the part to work on").set_defaults(handler=prepare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv()
    try:
        require_ffmpeg()
        summary = args.handler(args)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
