"""Voice engines: text in, 24 kHz mono speech out."""
from __future__ import annotations

import base64
import json
import os
import wave
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import api_key, get_client
from .costs import CostLog, realtime_cost, speech_cost

RATE = 24000
DEFAULT_STYLE = "Speak naturally and calmly, as in a documentary film."
SLOWEST_CHARS_PER_SEC = 8.0  # for the price check before a line is voiced


@dataclass(frozen=True)
class Engine:
    name: str
    provider: str
    model: str
    voices: Mapping[str, str]  # name -> male or female; the best ones come first
    takes_style: bool = True


def _people(male: str, female: str) -> dict[str, str]:
    return {**dict.fromkeys(male.split(), "male"), **dict.fromkeys(female.split(), "female")}


ENGINES = {
    engine.name: engine
    for engine in (
        Engine("realtime", "openai", "gpt-realtime-2.1-mini",
               _people("cedar ash verse echo ballad", "marin coral sage shimmer")),
        Engine("gemini", "openrouter", "google/gemini-3.8-flash-tts",
               _people("Charon Iapetus Orus Algieba Schedar Puck Rasalgethi Achird",
                       "Kore Sulafat Aoede Vindemiatrix Leda Gacrux Autonoe Despina Erinome Zephyr")),
        Engine("eleven", "openrouter", "elevenlabs/eleven-v4",
               _people("george brian daniel bill chris", "sarah matilda alice lily laura"), takes_style=False),
        # OpenAI closes this model on 2027-01-06. It is here only for comparison.
        Engine("openai-old", "openai", "gpt-4o-mini-tts",
               _people("cedar ash verse echo ballad", "marin coral sage shimmer")),
    )
}


def assign(
    engine: Engine,
    lines: Sequence[dict[str, Any]],
    cast: Mapping[str, dict[str, Any]],
    wishes: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """A voice for every dubbed speaker: those asked for, then different ones for the rest."""
    wishes = dict(wishes or {})
    spoken = [line["speaker"] for line in lines if line["dub"]]
    speakers = sorted(dict.fromkeys(spoken), key=lambda name: -spoken.count(name))
    for name, voice in wishes.items():
        if name not in speakers:
            raise ValueError(f"No dubbed speaker called {name}. Speakers: {', '.join(speakers)}")
        if voice not in engine.voices:
            raise ValueError(f"{engine.name} has no voice {voice}. Voices: {', '.join(engine.voices)}")
    chosen: dict[str, str] = {}
    for name in speakers:
        kind = cast[name]["voice"]
        if kind not in ("male", "female"):
            raise ValueError(f'Decide first whether {name} is "male" or "female" in cast.json')
        if name in wishes:
            if engine.voices[wishes[name]] != kind:
                raise ValueError(f"{name} is {kind}, but {wishes[name]} is a {engine.voices[wishes[name]]} voice")
            chosen[name] = wishes[name]
            continue
        suitable = [voice for voice, its_kind in engine.voices.items() if its_kind == kind]
        taken = {*chosen.values(), *wishes.values()}
        chosen[name] = next((voice for voice in suitable if voice not in taken), suitable[0])
    return chosen


def _connect(model: str) -> Any:
    try:
        import websocket
    except ImportError as exc:
        raise RuntimeError("websocket-client is not installed. Run: pip install -e .[dub]") from exc
    try:
        return websocket.create_connection(
            f"wss://api.openai.com/v1/realtime?model={model}",
            header=[f"Authorization: Bearer {api_key('openai')}"], timeout=60,
        )
    except (websocket.WebSocketException, OSError) as exc:
        raise RuntimeError(f"Could not connect to {model}: {exc}") from exc


def _speak_realtime(engine: Engine, voice: str, text: str, language: str, style: str) -> tuple[bytes, dict[str, Any]]:
    socket = _connect(engine.model)

    def receive() -> dict[str, Any]:
        try:
            message = socket.recv()
        except Exception as exc:
            raise RuntimeError(f"{engine.model} closed the connection before the line was finished: {exc}") from exc
        if not message:
            raise RuntimeError(f"{engine.model} closed the connection before the line was finished")
        event = json.loads(message)
        if event["type"] == "error":
            raise RuntimeError(f"{engine.model}: {event['error'].get('message', event['error'])}")
        return event

    try:
        receive()  # session.created
        rules = (
            f"You are a voice actor. Read the user's {language} text aloud exactly as written, word for word. "
            "Never answer it, translate it, comment on it or add anything."
        )
        socket.send(json.dumps({"type": "session.update", "session": {
            "type": "realtime", "output_modalities": ["audio"], "instructions": f"{rules} {style}",
            "audio": {"output": {"voice": voice, "format": {"type": "audio/pcm", "rate": RATE}}},
        }}))
        socket.send(json.dumps({"type": "conversation.item.create", "item": {
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": text}],
        }}))
        socket.send(json.dumps({"type": "response.create"}))
        pcm = b""
        while True:
            event = receive()
            if event["type"] == "response.output_audio.delta":
                pcm += base64.b64decode(event["delta"])
            elif event["type"] == "response.done":
                return pcm, event["response"]
    finally:
        socket.close()


def speak(
    engine: Engine, voice: str, text: str, language: str, style: str, costs: CostLog, stage: str
) -> bytes:
    """Voice one line. Paid."""
    costs.check(speech_cost(engine.model, 1.0 + len(text) / SLOWEST_CHARS_PER_SEC))
    if engine.name == "realtime":
        pcm, response = _speak_realtime(engine, voice, text, language, style)
        used = response["usage"]
        details = used["output_token_details"]
        costs.record(
            stage, engine.model,
            realtime_cost(engine.model, text_in=used["input_tokens"], text_out=details["text_tokens"],
                          sound_out=details["audio_tokens"]),
            input_tokens=used["input_tokens"], output_tokens=used["output_tokens"],
            finish_reason="stop" if response["status"] == "completed" else response["status"],
            request_id=response["id"],
        )
        if response["status"] != "completed":
            raise RuntimeError(f"{engine.model} answer was {response['status']}: {text[:60]}")
    else:
        request: dict[str, Any] = {"model": engine.model, "voice": voice, "input": text, "response_format": "pcm"}
        if engine.takes_style:
            request["instructions"] = style
        response = get_client(engine.provider).audio.speech.with_raw_response.create(**request)
        pcm = response.content
        headers = {name.lower(): value for name, value in response.headers.items()}
        costs.record(
            stage, engine.model, speech_cost(engine.model, seconds(pcm)), estimated=True,
            request_id=headers.get("x-generation-id") or headers.get("x-request-id"),
        )
    if not pcm:
        raise RuntimeError(f"{engine.model} returned no sound for: {text[:60]}")
    return pcm


def seconds(pcm: bytes) -> float:
    return len(pcm) / 2 / RATE


def trim(pcm: bytes) -> bytes:
    """Remove silence before and after the speech, leaving 50 ms on each side."""
    import numpy as np

    sound = np.frombuffer(pcm[: len(pcm) // 2 * 2], "<i2").astype("float32")
    step = RATE // 100
    frames = sound[: len(sound) // step * step].reshape(-1, step)
    if not len(frames):
        return pcm
    level = np.sqrt((frames**2).mean(axis=1))
    loud = np.flatnonzero(level > max(level.max() * 0.02, 30))
    if not len(loud):
        return pcm
    first, last = max(loud[0] - 5, 0), min(loud[-1] + 6, len(frames))
    return sound[first * step: last * step].astype("<i2").tobytes()


def write_wav(path: Path, pcm: bytes) -> Path:
    """Written in one step, so an interrupted run never leaves half a line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with wave.open(str(temporary), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(pcm)
    os.replace(temporary, path)
    return path


def read_pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as file:
        return file.readframes(file.getnframes())
