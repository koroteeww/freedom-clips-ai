#!/usr/bin/env python3
"""Dub a video into another language, one reviewed stage at a time.

Example:
    python dub_video.py prepare --video film.mp4 --start 51:00 --end 54:00 --language ru

Stages, in order. Give every stage the same --video, --start and --end.
    prepare     lines.json (text, times, speakers), cast.json (male or female), review.md
    translate   <language>/translation.json and translation.md
    audition    <language>/audition/: the same lines in every voice engine
    choose      writes an engine and its voices into cast.json; several engines can be chosen
    voice       <language>/<engine>/: manifest.json, and voice.md with lines to check
    render      <language>/<engine>/: the dubbed video, its subtitles, and the voice alone
    report      report.md compares every finished dub

Check each stage's .md page before starting the next one. Text can be corrected in
the .json files: running a stage again keeps the corrections and pays only for
lines that changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

from openai import OpenAIError

from freedom_clips.config import get_client, load_dotenv
from freedom_clips.dubbing import cast, fit, quality, render, separate, speakers as voice_match, speech_check, transcript, translate, voices
from freedom_clips.dubbing.costs import DEFAULT_LIMIT_USD, SPEECH_PRICES, CostLog
from freedom_clips.dubbing.project import DEFAULT_ROOT, DubProject, Progress, parse_time, write_text
from freedom_clips.ffmpeg import require_ffmpeg, run as run_ffmpeg
from freedom_clips.plan_cache import make_plan_cache_key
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
                sound = transcript.extract_speech(project.video, project.folder / "speech.ogg", begin, length)
                tokens = cast.ask_service(
                    get_client("openrouter"), sound, length, args.language, args.speaker_model,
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

        def listen(start: float, end: float) -> list[transcript.Word]:
            progress.note(f"listening again to {start:.0f}-{end:.0f} s, where words were skipped")
            piece = audio[round((before + start) * transcript.RATE): round((before + end) * transcript.RATE)]
            return transcript.hear(piece, args.language, args.whisper_model)

        transcript.listen_again(lines, listen)

    progress.step("comparing voices, and measuring pitch for male and female")
    spoken = audio[round(before * transcript.RATE):]
    if not args.labels:  # labels given by hand are trusted as they are
        voice_match.match_speakers(
            lines, voice_match.voice_prints(lines, spoken, transcript.RATE, progress.note)
        )
    speakers = cast.build_cast(lines, spoken, transcript.RATE)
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
    project.save("settings.json", {}, {"language": args.language, "whisper_model": args.whisper_model})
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


# ---------- translate ----------


def _time(project: DubProject, line: dict) -> str:
    return seconds_to_srt_time(project.offset + line["start"])[:-4]


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    clean = [[str(cell).replace("|", "/").replace("\n", " ") for cell in row] for row in rows]
    return ["| " + " | ".join(row) + " |" for row in [head, ["---"] * len(head), *clean]]


def _page(path: Path, title: str, body: list[str]) -> str:
    path.write_text("\n".join([f"# {title}", "", *body]) + "\n", encoding="utf-8")
    return str(path.resolve())


def _open(args: argparse.Namespace) -> tuple[DubProject, list[dict], dict, CostLog]:
    project = DubProject.open(args.video, start=args.start, end=args.end, root=args.runs)
    costs = CostLog(project.folder / "costs.jsonl", args.limit_usd)
    return project, project.read("lines.json"), project.read("cast.json"), costs


def translate_stage(args: argparse.Namespace) -> dict:
    name = translate.language_name(args.to)
    project, lines, speakers, costs = _open(args)
    progress = Progress(project.folder, f"translate {args.to}", total=1)
    glossary = json.loads(args.glossary.read_text(encoding="utf-8-sig")).get(args.to, {}) if args.glossary else {}
    file = f"{args.to}/translation.json"
    saved = project.load(file, {}) or []
    progress.step(f"translating {sum(line['dub'] for line in lines)} lines into {name} with {args.model}")
    rows = translate.translate(
        get_client(), args.model, lines, speakers, project.read("settings.json")["language"], args.to,
        project.duration, glossary, saved, costs,
    )
    project.save(file, {}, rows)
    by_id = {line["id"]: line for line in lines}
    table = [
        [row["id"], _time(project, by_id[row["id"]]), speakers[by_id[row["id"]]["speaker"]]["voice"], row["source"],
         row["text"], "; ".join(row["review"])]
        for row in rows
    ]
    page = _page(project.folder / args.to / "translation.md", f"{name} translation to review",
                 _table(["Line", "Time", "Voice", "Original", name, "Check"], table))
    progress.finish(f"{len(rows)} lines translated")
    return {"stage": "translate", "language": args.to, "lines": len(rows),
            "lines_to_check": sum(bool(row["review"]) for row in rows), "review": page,
            "spent_usd": round(costs.total_usd, 4)}


# ---------- voices ----------


def _recorder(project: DubProject, costs: CostLog, speakers: dict, language: str, stage: str):
    """Voices a line, or finds the recording made before from exactly the same request."""
    folder = project.folder / language / "voice"

    def record(line: dict, text: str, engine: voices.Engine, voice: str, take: int = 1) -> Path:
        style = speakers[line["speaker"]].get("style") or voices.DEFAULT_STYLE
        key = make_plan_cache_key({"text": text, "model": engine.model, "voice": voice, "language": language,
                                   "style": style if engine.takes_style else "", "take": take})
        path = folder / f"{line['id']:04d}_{key[:12]}.wav"
        if not path.exists():
            pcm = voices.speak(engine, voice, text, translate.language_name(language), style, costs, stage)
            voices.write_wav(path, voices.trim(pcm))
        return path

    return record


LISTEN_AT_ONCE = 40  # recordings; what is heard is saved after each group, so a stopped run loses little


def _listener(project: DubProject, language: str, progress: Progress, check: bool = True):
    """Transcribes recordings back, each of them once. Without ``check`` only earlier results are used."""
    model = project.read("settings.json")["whisper_model"]
    file = f"{language}/heard.json"
    known = project.load(file, {"model": model}) or {}

    def listen(paths: list[Path], texts: list[str]) -> list[str | None]:
        new = {path: text for path, text in zip(paths, texts) if check and path.name not in known}
        for first in range(0, len(new), LISTEN_AT_ONCE):
            group = dict(list(new.items())[first:first + LISTEN_AT_ONCE])
            progress.note(f"checking recordings {first + 1}-{first + len(group)} of {len(new)}")
            heard = speech_check.listen_back(
                list(group), list(group.values()), language, model, project.folder / language, progress.note,
            )
            known.update(zip((path.name for path in group), heard))
            project.save(file, {"model": model}, known)
        return [known.get(path.name) for path in paths]

    return listen


def _speakable(project: DubProject, language: str) -> list[dict]:
    rows = project.load(f"{language}/translation.json", {})
    if rows is None:
        raise RuntimeError(f"There is no {language} translation yet. Run the translate stage first.")
    wrong = [str(row["id"]) for row in rows if translate.problems(row["source"], row["text"]) or not row["text"]]
    if wrong:
        raise ValueError(f"Correct the translation first, line {', '.join(wrong)} is not translated")
    return rows


def _sample_lines(lines: list[dict], rows: list[dict]) -> list[tuple[dict, dict]]:
    """Two lines of middle length for every speaker."""
    by_id = {line["id"]: line for line in lines}
    pairs = [(by_id[row["id"]], row) for row in rows]
    chosen = []
    for speaker in dict.fromkeys(line["speaker"] for line, _ in pairs):
        own = [pair for pair in pairs if pair[0]["speaker"] == speaker]
        chosen += sorted(own, key=lambda pair: abs(len(pair[0]["text"]) - 70))[:2]
    return sorted(chosen, key=lambda pair: pair[0]["id"])


def audition(args: argparse.Namespace) -> dict:
    name = translate.language_name(args.to)
    project, lines, speakers, costs = _open(args)
    samples = _sample_lines(lines, _speakable(project, args.to))
    engines = [voices.ENGINES[key] for key in args.engines]
    progress = Progress(project.folder, f"audition {args.to}", total=len(engines) + 1)
    record = _recorder(project, costs, speakers, args.to, "audition")
    seconds = translate.time_for(lines, project.duration)
    folder = project.folder / args.to / "audition"
    folder.mkdir(parents=True, exist_ok=True)
    recorded: dict[str, list[Path]] = {}
    facts: dict[str, dict] = {}
    for engine in engines:
        people = voices.assign(engine, lines, speakers)
        progress.step(f"{engine.name}: voicing {len(samples)} lines (paid)")
        spent, started = costs.total_usd, time.monotonic()
        recorded[engine.name] = [record(line, row["text"], engine, people[line["speaker"]]) for line, row in samples]
        joined = bytes(voices.RATE).join(voices.read_pcm(path) for path in recorded[engine.name])  # 0.5 s between
        wav = voices.write_wav(folder / f"{engine.name}.wav", joined)
        run_ffmpeg(["ffmpeg", "-y", "-i", str(wav), "-af", "loudnorm=I=-18:TP=-1.5", "-ar", "48000", "-b:a", "192k",
                    str(folder / f"{args.to}_{engine.name}.mp3")])
        wav.unlink()
        wait = f"{(time.monotonic() - started) / len(samples):.1f} s" if costs.total_usd > spent else "saved earlier"
        facts[engine.name] = {"people": people, "wait": wait}
    progress.step("checking the wording with local Whisper")
    heard = _listener(project, args.to, progress)(
        [path for paths in recorded.values() for path in paths], [row["text"] for _ in engines for _, row in samples]
    )
    summary, details = [], []
    for number, engine in enumerate(engines):
        own = heard[number * len(samples):(number + 1) * len(samples)]
        lengths = [voices.seconds(voices.read_pcm(path)) for path in recorded[engine.name]]
        matches = [speech_check.compare(row["text"], text) for (_, row), text in zip(samples, own)]
        too_long = sum(length > seconds[line["id"]] * fit.COMFORTABLE for (line, _), length in zip(samples, lengths))
        summary.append([
            engine.name, ", ".join(f"{who}: {voice}" for who, voice in facts[engine.name]["people"].items()),
            f"{sum(match.score for match in matches) / len(matches):.0%}", sum(not match.ok for match in matches),
            too_long, f"{sum(len(row['text']) for _, row in samples) / sum(lengths):.1f}",
            f"${SPEECH_PRICES[engine.model]:.3f}", facts[engine.name]["wait"],
        ])
        details += [[engine.name, line["id"], row["text"], text, "" if match.ok else "differs"]
                    for (line, row), text, match in zip(samples, own, matches)]
    page = _page(folder / "audition.md", f"{name} voices to choose from", [
        *_table(["Engine", "Voices", "Wording match", "Lines that differ", "Lines too long", "Letters per second",
                 "Cost per minute", "Wait per line"], summary),
        "", f"Lines in each sample: {', '.join(str(line['id']) for line, _ in samples)}.", "",
        *_table(["Engine", "Line", "Text", "Heard", "Check"], details),
    ])
    progress.finish(f"{len(engines)} samples ready to listen to")
    return {"stage": "audition", "language": args.to,
            "samples": [str((folder / f"{args.to}_{engine.name}.mp3").resolve()) for engine in engines],
            "review": page, "spent_usd": round(costs.total_usd, 4)}


def choose(args: argparse.Namespace) -> dict:
    translate.language_name(args.to)
    project, lines, speakers, _ = _open(args)
    wishes = dict(item.split("=", 1) for item in args.voice)
    people = voices.assign(voices.ENGINES[args.engine], lines, speakers, wishes)
    for name, voice in people.items():
        speakers[name]["voices"].setdefault(args.to, {})[args.engine] = voice
    project.update("cast.json", speakers)
    return {"stage": "choose", "language": args.to, "engine": args.engine, "voices": people}


def _chosen(args: argparse.Namespace, lines: list[dict], speakers: dict) -> dict[str, dict[str, str]]:
    """Engine -> speaker -> voice, for every engine chosen for this language (or only those asked for)."""
    dubbed = dict.fromkeys(line["speaker"] for line in lines if line["dub"])
    chosen: dict[str, dict[str, str]] = {}
    for speaker in dubbed:
        for engine, voice in speakers[speaker]["voices"].get(args.to, {}).items():
            chosen.setdefault(engine, {})[speaker] = voice
    if args.engine:
        chosen = {name: chosen.get(name, {}) for name in args.engine}
    if not chosen or any(len(people) < len(dubbed) for people in chosen.values()):
        raise ValueError(f"Not every speaker has a {translate.language_name(args.to)} voice. Run the choose stage first.")
    for engine, people in chosen.items():
        voices.assign(voices.ENGINES[engine], lines, speakers, people)  # refuses a voice that does not suit
    return chosen


def _voice_with(
    args: argparse.Namespace, project: DubProject, lines: list[dict], speakers: dict, costs: CostLog,
    engine: voices.Engine, people: dict[str, str],
) -> dict:
    name = translate.language_name(args.to)
    rows = _speakable(project, args.to)
    by_id = {line["id"]: line for line in lines}
    progress = Progress(project.folder, f"voice {args.to} {engine.name}", total=1)
    record = _recorder(project, costs, speakers, args.to, "voice")
    listen = _listener(project, args.to, progress, check=not args.no_check)

    # Wording shortened for this voice. The approved translation itself is never changed.
    wording_file = f"{args.to}/{engine.name}/wording.json"
    wording = {row["id"]: row for row in project.load(wording_file, {}) or []}
    for row in rows:
        if row["id"] in wording and wording[row["id"]]["approved"] == row["text"]:
            row.update(wording[row["id"]])

    def say(row: dict, take: int) -> fit.Take:
        speaker = by_id[row["id"]]["speaker"]
        path = record(by_id[row["id"]], row["text"], engine, people[speaker], take)
        progress.note(f"line {row['id']} of {rows[-1]['id']}")
        return fit.Take(path, voices.seconds(voices.read_pcm(path)))

    def shorten(long: list[tuple[dict, int]]) -> dict[int, str]:
        return translate.shorten(get_client(), args.model, long, args.to, costs)

    def save_wording() -> None:
        project.save(wording_file, {}, [
            {"id": row["id"], "approved": row.get("approved", row["text"]), "text": row["text"],
             "rewrites": row["rewrites"]}
            for row in rows if row.get("rewrites")
        ])

    def hear(takes: list[fit.Take], texts: list[str]) -> list[str | None]:
        save_wording()  # before the long check: a stopped run must not pay for other wording again
        return listen([take.audio for take in takes], texts)

    progress.step(f"voicing {len(rows)} lines in {name} (paid)")
    done = fit.voice_lines(rows, translate.time_for(lines, project.duration), say, hear, shorten,
                           progress.note)
    save_wording()

    folder = project.folder / args.to / engine.name
    manifest = [
        {"index": item.row["id"], "start": by_id[item.row["id"]]["start"], "end": by_id[item.row["id"]]["end"],
         "speaker": by_id[item.row["id"]]["speaker"], "text": item.row["text"],
         "audio": Path(os.path.relpath(item.take.audio, folder)).as_posix(),
         "raw_duration": round(item.take.seconds, 3), "tempo": round(item.tempo, 3), "fits": item.fits,
         "match": item.match.score if item.match else None, "review": item.review}
        for item in done
    ]
    write_text(folder / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    shortened = [row for row in rows if row.get("approved", row["text"]) != row["text"]]
    check = [item for item in done if item.review]
    page = _page(folder / "voice.md", f"{name} lines voiced by {engine.name}, to review", [
        "## Shortened lines", "",
        *_table(["Line", "Original", "Approved", "Now"],
                [[row["id"], row["source"], row["approved"], row["text"]] for row in shortened]),
        "", "## Lines to listen to", "",
        *_table(["Line", "File", "Text", "Why"],
                [[item.row["id"], item.take.audio.name, item.row["text"], "; ".join(item.review)] for item in check]),
    ])
    progress.finish(f"{len(done)} lines voiced, {len(shortened)} shortened, {len(check)} to listen to")
    return {"engine": engine.name, "lines": len(done), "not_checked": sum(item.match is None for item in done),
            "shortened": len(shortened),
            "to_listen": [item.row["id"] for item in check], "do_not_fit": [i.row["id"] for i in done if not i.fits],
            "fastest": round(max((item.tempo for item in done), default=1.0), 2), "review": page}


def voice(args: argparse.Namespace) -> dict:
    translate.language_name(args.to)
    project, lines, speakers, costs = _open(args)
    _speakable(project, args.to)
    results = [
        _voice_with(args, project, lines, speakers, costs, voices.ENGINES[engine], people)
        for engine, people in _chosen(args, lines, speakers).items()
    ]
    return {"stage": "voice", "language": args.to, "engines": results, "spent_usd": round(costs.total_usd, 4)}


# ---------- render and report ----------


def _dub_files(project: DubProject, language: str, engine: str) -> render.Dub:
    folder = project.folder / language / engine
    out = folder / f"{project.video.stem}_{language}_{engine}"
    return render.Dub(*(out.with_name(out.name + end) for end in (".mp4", "_voice.mp3", ".srt", "_voice.wav")),
                      folder / "manifest.json")


def _music(project: DubProject) -> Path:
    """The part's sound without voices, separated once and shared by every dub."""
    path, inputs = project.folder / "music.wav", {"model": separate.MODEL}
    progress = Progress(project.folder, "music", total=1)
    if path.exists() and project.load("music.json", inputs) is not None:
        progress.step("using the music separated earlier")
        return path
    progress.step(f"separating voice and music with local {separate.MODEL}")
    separate.without_voice(project.part(), path, progress.note)
    project.save("music.json", inputs, {"file": path.name})
    progress.finish("the original voice is removed")
    return path


def render_stage(args: argparse.Namespace) -> dict:
    name = translate.language_name(args.to)
    project, lines, _, _ = _open(args)
    voiced = [path.parent.name for path in sorted((project.folder / args.to).glob("*/manifest.json"))]
    engines = args.engine or voiced
    if not engines or set(engines) - set(voiced):
        raise RuntimeError(f"No {name} lines voiced by {', '.join(engines) or 'any engine'}. Run the voice stage first.")
    music = None if args.keep_voice else _music(project)
    results = []
    for engine in engines:
        progress = Progress(project.folder, f"render {args.to} {engine}", total=4)
        files = _dub_files(project, args.to, engine)
        dub = render.render_dub(project.part(), files.manifest, lines, files.video.with_suffix(""), args.to,
                                project.duration, progress.step, music)
        progress.finish(f"ready: {dub.video.name}")
        results.append({"engine": engine, "video": str(dub.video.resolve()), "voice": str(dub.audio.resolve()),
                        "subtitles": str(dub.subtitles.resolve())})
    return {"stage": "render", "language": args.to, "dubs": results}


def report(args: argparse.Namespace) -> dict:
    project, lines, _, costs = _open(args)
    found = sorted(path for path in project.folder.glob("*/*/manifest.json")
                   if _dub_files(project, path.parent.parent.name, path.parent.name).video.exists())
    if not found:
        raise RuntimeError("No finished dubs yet. Run the render stage first.")
    progress = Progress(project.folder, "report", total=len(found))
    results = {}
    for path in found:
        language, engine = path.parent.parent.name, path.parent.name
        progress.step(f"checking {language} {engine}")
        results[f"{language}/{engine}"] = quality.check(project.part(), _dub_files(project, language, engine), lines)
    write_text(project.folder / "report.json", json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    rows = [
        [key, f"{item['lines']} of {sum(line['dub'] for line in lines)}", f"{item['median_start_error']:.2f} s",
         f"{item['largest_start_error']:.2f} s", item["lines_sped_up"], f"{item['fastest']:.2f}x",
         f"{item['wording_match']:.0%} of {item['wording_checked']}" if item["wording_checked"] else "not checked",
         f"{item['dub_lufs']:.1f} / {item['film_lufs']:.1f}", item["true_peak"],
         len(item["problems"])]
        for key, item in results.items()
    ]
    body = _table(["Dub", "Lines", "Typical start error", "Largest", "Sped up", "Fastest", "Wording match",
                   "Loudness, dub / film", "Peak", "To check"], rows)
    for title, sung in (("cut by the edge of the part", False), ("singing", True)):
        left = [f"- {line['text']}" for line in lines
                if not line["dub"] and (line["speaker"] == transcript.SINGING) == sung]
        if left:
            body += ["", f"## Not dubbed, {title}", "", *left]
    for key, item in results.items():
        if item["problems"]:
            body += ["", f"## {key}: to check", "", *(f"- {problem}" for problem in item["problems"])]
    body += ["", f"Spent in this run folder: ${costs.total_usd:.2f}. All voices are AI-generated."]
    page = _page(project.folder / "report.md", "Dub report", body)
    return {"stage": "report", "problems": {key: item["problems"] for key, item in results.items()}, "review": page,
            "spent_usd": round(costs.total_usd, 4)}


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

    to = argparse.ArgumentParser(add_help=False)
    to.add_argument("--to", required=True, help="Language of the dub, e.g. de, hi or en")
    wording = argparse.ArgumentParser(add_help=False)
    wording.add_argument("--model", default=translate.DEFAULT_MODEL, help="OpenAI model that writes the translation")

    stage = stages.add_parser("translate", parents=[run, to, wording], help="Translate the lines")
    stage.add_argument("--glossary", type=Path, help='JSON such as {"de": {"original term": "translation"}}')
    stage.set_defaults(handler=translate_stage)

    stage = stages.add_parser("audition", parents=[run, to], help="Hear the same lines in every voice engine")
    stage.add_argument("--engines", nargs="+", choices=list(voices.ENGINES), default=list(voices.ENGINES))
    stage.set_defaults(handler=audition)

    stage = stages.add_parser("choose", parents=[run, to], help="Choose the engine and voices")
    stage.add_argument("--engine", required=True, choices=list(voices.ENGINES))
    stage.add_argument("--voice", action="append", default=[], metavar="SPEAKER=VOICE",
                       help="A certain voice for a speaker; the others are chosen automatically")
    stage.set_defaults(handler=choose)

    stage = stages.add_parser("voice", parents=[run, to, wording], help="Voice every line and fit it to its time")
    stage.add_argument("--engine", action="append", choices=list(voices.ENGINES),
                       help="Only this engine (default: every engine chosen for the language)")
    stage.add_argument("--no-check", action="store_true",
                       help="Do not listen to new recordings with Whisper, to hear the film sooner")
    stage.set_defaults(handler=voice)

    stage = stages.add_parser("render", parents=[run, to], help="Mix the voiced lines with the film's sound")
    stage.add_argument("--engine", action="append", choices=list(voices.ENGINES), help="Only this engine (default: all)")
    stage.add_argument("--keep-voice", action="store_true",
                       help="Keep the original voice quietly under the dub instead of removing it")
    stage.set_defaults(handler=render_stage)

    stages.add_parser("report", parents=[run], help="Measure every finished dub").set_defaults(handler=report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv()
    try:
        require_ffmpeg()
        summary = args.handler(args)
    except (ValueError, OSError, RuntimeError, LookupError, OpenAIError) as error:
        print(f"ERROR: {error}\nFinished work is kept. Run the same command again to continue.", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
