"""What a run has spent, and the limits that stop it."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

DEFAULT_LIMIT_USD = 5.0
MAX_CUT_RESPONSES = 3

# USD per million tokens (input, output), from https://developers.openai.com/api/docs/pricing on 2026-12-19.
TOKEN_PRICES: dict[str, tuple[float, float]] = {
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.2-sol": (2.00, 10.00),
}

# USD per million tokens of a voice that answers in both: text in, text out, sound out. Same source.
REALTIME_PRICES: dict[str, tuple[float, float, float]] = {
    "gpt-realtime-2.1-mini": (0.60, 2.40, 20.00),
}

# USD per minute of speech, rounded up, for services that return audio without usage data.
SPEECH_PRICES: dict[str, float] = {
    "gpt-4o-mini-tts": 0.02,
    "gpt-realtime-2.1-mini": 0.03,
    # Measured on 2026-12-19 from the cost that OpenRouter reported for two lines each.
    "google/gemini-3.8-flash-tts": 0.015,
    "elevenlabs/eleven-v4": 0.08,
}

# USD per minute of sound, rounded up from a measured call: 190 s cost $0.0116 on 2026-12-19.
TRANSCRIPTION_PRICES: dict[str, float] = {
    "elevenlabs/scribe-v2": 0.004,
}


class SpendingLimitReached(RuntimeError):
    pass


class TokenLimitStop(RuntimeError):
    pass


def token_cost(model: str, *, input_tokens: int, output_tokens: int) -> float:
    if model not in TOKEN_PRICES:
        raise KeyError(f"No price known for {model}. Add it to TOKEN_PRICES before using it.")
    price_in, price_out = TOKEN_PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def realtime_cost(model: str, *, text_in: int, text_out: int, sound_out: int) -> float:
    price_in, price_text, price_sound = REALTIME_PRICES[model]
    return (text_in * price_in + text_out * price_text + sound_out * price_sound) / 1_000_000


def speech_cost(model: str, seconds: float) -> float:
    if model not in SPEECH_PRICES:
        raise KeyError(f"No price known for {model}. Add it to SPEECH_PRICES before using it.")
    return SPEECH_PRICES[model] * seconds / 60.0


def transcription_cost(model: str, seconds: float) -> float:
    if model not in TRANSCRIPTION_PRICES:
        raise KeyError(f"No price known for {model}. Add it to TRANSCRIPTION_PRICES before using it.")
    return TRANSCRIPTION_PRICES[model] * seconds / 60.0


class CostLog:
    """One JSON line per paid call. The total covers the whole run folder, so restarting does not reset it."""

    def __init__(self, path: Path, limit_usd: float = DEFAULT_LIMIT_USD):
        self.path = path
        self.limit_usd = limit_usd
        self.total_usd = 0.0
        self._cut_responses = 0
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.total_usd += json.loads(line)["cost_usd"]

    def check(self, expected_usd: float) -> None:
        """Call before every paid request."""
        if self.total_usd + expected_usd > self.limit_usd + 1e-9:
            raise SpendingLimitReached(
                f"Spent ${self.total_usd:.4f} of ${self.limit_usd:.2f}; "
                f"the next call (about ${expected_usd:.4f}) would pass the limit. Finished work is kept."
            )

    def record(
        self,
        stage: str,
        model: str,
        cost_usd: float,
        *,
        estimated: bool = False,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        finish_reason: str | None = None,
        request_id: str | None = None,
    ) -> None:
        """Call after every paid request, before using its result."""
        row = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "stage": stage,
            "model": model,
            "cost_usd": round(cost_usd, 8),
            "cost_source": "estimated" if estimated else "reported",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "finish_reason": finish_reason,
            "request_id": request_id,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.total_usd += row["cost_usd"]
        if finish_reason == "length":
            self._cut_responses += 1
            if self._cut_responses >= MAX_CUT_RESPONSES:
                raise TokenLimitStop(
                    f"{self._cut_responses} responses were cut by the token limit. "
                    "Raise the output limit or send fewer lines per request. Finished work is kept."
                )


class TokenMeter:
    """Puts every text request made through ``call_structured_json`` under the spending limit."""

    def __init__(self, costs: CostLog, stage: str, model: str):
        self._costs = costs
        self._stage = stage
        self._model = model

    def before(self, request: dict[str, Any]) -> None:
        # The dearest this request can be: a token per character in, the whole allowance out.
        size = len(request["instructions"]) + len(request["input"])
        self._costs.check(
            token_cost(self._model, input_tokens=size, output_tokens=request["max_output_tokens"])
        )

    def after(self, response: Any) -> None:
        details = getattr(response, "incomplete_details", None)
        cut = getattr(details, "reason", None) == "max_output_tokens"
        used = response.usage
        self._costs.record(
            self._stage, self._model,
            token_cost(self._model, input_tokens=used.input_tokens, output_tokens=used.output_tokens),
            input_tokens=used.input_tokens, output_tokens=used.output_tokens,
            finish_reason="length" if cut else "stop", request_id=response.id,
        )
