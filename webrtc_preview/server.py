#!/usr/bin/env python3
"""Local WebRTC bridge for gpt-realtime-translate.

The browser sends a local MP4's decoded audio to OpenAI over WebRTC, records
translated audio, and uploads the recording here. This server keeps the normal
OpenAI API key out of the browser and muxes translated audio into the MP4.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import requests
from flask import Flask, Response, jsonify, request
from werkzeug.utils import secure_filename

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from freedom_clips.config import MissingKeyError, api_key, load_dotenv  # noqa: E402

OPENAI_TRANSLATION_SECRET_URL = (
    "https://api.openai.com/v1/realtime/translations/client_secrets"
)
SUPPORTED_LANGUAGES = {
    "en": ("English", "eng"),
    "es": ("Spanish", "spa"),
    "de": ("German", "deu"),
    "hi": ("Hindi", "hin"),
}

app = Flask(__name__, static_folder="static", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024


def require_program(name: str) -> str:
    executable = shutil.which(name)
    if not executable:
        raise RuntimeError(f"{name} is not installed or not available in PATH")
    return executable


def run(command: list[str], description: str) -> subprocess.CompletedProcess[bytes]:
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"{description} failed:\n{stderr[-6000:]}")
    return result


def probe_duration(ffprobe: str, video_path: Path) -> float:
    result = run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(video_path),
        ],
        "ffprobe",
    )
    data = json.loads(result.stdout.decode("utf-8"))
    duration = float(data["format"]["duration"])
    if duration <= 0:
        raise RuntimeError("Could not determine a positive video duration")
    return duration


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.post("/api/session")
def create_session():
    try:
        key = api_key("openai")
    except MissingKeyError as exc:
        return jsonify(error=str(exc)), 500

    body = request.get_json(silent=True) or {}
    language = str(body.get("targetLanguage", "en")).lower()
    if language not in SUPPORTED_LANGUAGES:
        return jsonify(error=f"Unsupported target language: {language}"), 400

    # For a prerecorded video, disabling microphone-oriented noise reduction
    # avoids treating music and mixed program audio as room noise.
    payload = {
        "expires_after": {"anchor": "created_at", "seconds": 600},
        "session": {
            "model": "gpt-realtime-translate",
            "audio": {
                "input": {
                    "transcription": {"model": "gpt-realtime-whisper"},
                    "noise_reduction": None,
                },
                "output": {"language": language},
            },
        },
    }

    try:
        response = requests.post(
            OPENAI_TRANSLATION_SECRET_URL,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=45,
        )
    except requests.RequestException as exc:
        return jsonify(error=f"Could not create translation client secret: {exc}"), 502

    try:
        data = response.json()
    except ValueError:
        return jsonify(error=response.text), response.status_code

    if not response.ok:
        return jsonify(data), response.status_code

    # Current API reference names this field `value`. Some examples normalize
    # it to `client_secret`, so accept both and expose one stable local shape.
    client_secret = data.get("value") or data.get("client_secret")
    if not client_secret:
        return jsonify(error="OpenAI returned no client secret", details=data), 502

    return jsonify(client_secret=client_secret, expires_at=data.get("expires_at"))


@app.post("/api/mux")
def mux_result():
    ffmpeg = require_program("ffmpeg")
    ffprobe = require_program("ffprobe")

    source = request.files.get("source")
    translated = request.files.get("translated")
    language = str(request.form.get("language", "en")).lower()
    transcript = str(request.form.get("transcript", ""))
    source_transcript = str(request.form.get("sourceTranscript", ""))

    if source is None or translated is None:
        return jsonify(error="Both source and translated files are required"), 400
    if language not in SUPPORTED_LANGUAGES:
        return jsonify(error=f"Unsupported language: {language}"), 400

    try:
        auto_advance_ms = max(0.0, float(request.form.get("autoAdvanceMs", "0")))
        manual_adjust_ms = float(request.form.get("manualAdjustMs", "0"))
    except ValueError:
        return jsonify(error="Invalid synchronization adjustment"), 400

    # Positive total advance removes leading WebRTC transport latency.
    # Negative values delay the translated track.
    total_advance_ms = auto_advance_ms + manual_adjust_ms

    work_dir = Path(tempfile.mkdtemp(prefix="openai_webrtc_translate_"))
    source_name = secure_filename(source.filename or "source.mp4") or "source.mp4"
    source_path = work_dir / source_name
    translated_path = work_dir / "translated.webm"
    output_stem = Path(source_name).stem
    output_path = work_dir / f"{output_stem}__gpt-realtime-translate__{language}.mp4"
    transcript_path = work_dir / f"{output_stem}__gpt-realtime-translate__{language}.txt"

    try:
        source.save(source_path)
        translated.save(translated_path)
        duration = probe_duration(ffprobe, source_path)

        if total_advance_ms >= 0:
            sync_filter = f"atrim=start={total_advance_ms / 1000.0:.6f},asetpts=PTS-STARTPTS"
        else:
            sync_filter = f"adelay={abs(total_advance_ms):.3f}:all=1"

        audio_filter = (
            f"[1:a]{sync_filter},"
            "aresample=async=1:first_pts=0,"
            f"apad,atrim=duration={duration:.6f}[dub]"
        )
        language_metadata = SUPPORTED_LANGUAGES[language][1]

        command = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source_path),
            "-i",
            str(translated_path),
            "-filter_complex",
            audio_filter,
            "-map",
            "0:v:0",
            "-map",
            "[dub]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-metadata:s:a:0",
            f"language={language_metadata}",
            "-metadata:s:a:0",
            f"title={SUPPORTED_LANGUAGES[language][0]} translation (gpt-realtime-translate WebRTC)",
            "-movflags",
            "+faststart",
            str(output_path),
        ]

        try:
            run(command, "MP4 muxing")
        except RuntimeError:
            # Fall back when the original video codec/container cannot be copied.
            copy_index = command.index("copy")
            command[copy_index] = "libx264"
            command[copy_index + 1:copy_index + 1] = ["-preset", "medium", "-crf", "18"]
            run(command, "MP4 muxing with H.264 re-encode")

        transcript_path.write_text(
            "\n".join(
                [
                    "Model: gpt-realtime-translate (WebRTC)",
                    f"Target language: {SUPPORTED_LANGUAGES[language][0]} ({language})",
                    f"Automatic latency advance: {auto_advance_ms:.0f} ms",
                    f"Manual adjustment: {manual_adjust_ms:.0f} ms",
                    "",
                    "SOURCE TRANSCRIPT",
                    "-----------------",
                    source_transcript.strip(),
                    "",
                    "TRANSLATED TRANSCRIPT",
                    "---------------------",
                    transcript.strip(),
                    "",
                ]
            ),
            encoding="utf-8",
        )

    except Exception as exc:
        shutil.rmtree(work_dir, ignore_errors=True)
        return jsonify(error=str(exc)), 500

    def pieces():
        """Sent from disk, because a long video does not fit in memory. The folder goes once it is sent."""
        try:
            with output_path.open("rb") as file:
                while piece := file.read(1024 * 1024):
                    yield piece
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    answer = Response(pieces(), mimetype="video/mp4")
    answer.content_length = output_path.stat().st_size
    answer.headers.set("Content-Disposition", "attachment", filename=output_path.name)
    return answer


if __name__ == "__main__":
    load_dotenv()
    # localhost is treated as a secure browser context for WebRTC APIs.
    app.run(host="127.0.0.1", port=8765, debug=False, threaded=True)
