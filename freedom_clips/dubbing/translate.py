"""Translation that can be spoken in the time available."""
from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from typing import Any

from ..llm import call_structured_json
from ..plan_cache import make_plan_cache_key
from ..prompts.dubbing import PROMPT_VERSION, lines_schema, shorten_instructions, translate_instructions
from .costs import CostLog, TokenMeter
from .transcript import normalize

DEFAULT_MODEL = "gpt-6.2-sol"
BATCH = 30
GAP_SEC = 0.1  # silence left before the next line

# Languages that OpenAI's speech guide lists as supported.
LANGUAGES = {
    "af": "Afrikaans", "ar": "Arabic", "hy": "Armenian", "az": "Azerbaijani", "be": "Belarusian", "bs": "Bosnian",
    "bg": "Bulgarian", "ca": "Catalan", "zh": "Chinese", "hr": "Croatian", "cs": "Czech", "da": "Danish",
    "nl": "Dutch", "en": "English", "et": "Estonian", "fi": "Finnish", "fr": "French", "gl": "Galician",
    "de": "German", "el": "Greek", "he": "Hebrew", "hi": "Hindi", "hu": "Hungarian", "is": "Icelandic",
    "id": "Indonesian", "it": "Italian", "ja": "Japanese", "kn": "Kannada", "kk": "Kazakh", "ko": "Korean",
    "lv": "Latvian", "lt": "Lithuanian", "mk": "Macedonian", "ms": "Malay", "mr": "Marathi", "mi": "Maori",
    "ne": "Nepali", "no": "Norwegian", "fa": "Persian", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian",
    "ru": "Russian", "sr": "Serbian", "sk": "Slovak", "sl": "Slovenian", "es": "Spanish", "sw": "Swahili",
    "sv": "Swedish", "tl": "Tagalog", "ta": "Tamil", "th": "Thai", "tr": "Turkish", "uk": "Ukrainian",
    "ur": "Urdu", "vi": "Vietnamese", "cy": "Welsh",
}

# Characters per second of calm speech, used until the audition measures the real rate.
SPEAKING_RATE = {"de": 14.0, "en": 15.0, "hi": 12.0}
DEFAULT_RATE = 13.0


def language_name(code: str) -> str:
    if code not in LANGUAGES:
        raise ValueError(f"Unknown language code {code!r}. Use one of: {', '.join(sorted(LANGUAGES))}")
    return LANGUAGES[code]


def time_for(lines: Sequence[dict[str, Any]], duration: float) -> dict[int, float]:
    """Seconds each dubbed line may take: until the next line begins, pause included."""
    result = {}
    for line, following in zip(lines, [*lines[1:], None]):
        end = duration if following is None else following["start"] - GAP_SEC
        if line["dub"]:
            result[line["id"]] = round(max(end - line["start"], 0.1), 2)
    return result


def _letters_of(text: str) -> set[str]:
    """Scripts used, e.g. {"CYRILLIC"}."""
    return {unicodedata.name(ch, "?").split()[0] for ch in text if ch.isalpha()}


def problems(source: str, text: str) -> list[str]:
    if normalize(source) == normalize(text):
        return ["not translated"]
    # Latin letters are normal in any language; the source's own script in another one is not.
    left = (_letters_of(source) & _letters_of(text)) - {"LATIN"}
    return ["contains untranslated words"] if left and len(_letters_of(text)) > 1 else []


def _has_term(text: str, term: str) -> bool:
    """A term matches the beginning of a word. Names keep their capital: Вера is a person, вера is faith."""
    ignore = 0 if term[:1].isupper() else re.IGNORECASE
    return re.search(rf"(?<!\w){re.escape(term)}", text, ignore) is not None


def _ask(
    client: Any, model: str, instructions: str, payload: dict[str, Any], count: int, costs: CostLog, stage: str
) -> dict[int, str]:
    reply = call_structured_json(
        client=client,
        model=model,
        instructions=instructions,
        user_input=json.dumps(payload, ensure_ascii=False),
        schema=lines_schema(),
        schema_name="dub_lines",
        max_output_tokens=2000 + 300 * count,
        meter=TokenMeter(costs, stage, model),
    )
    return {row["id"]: row["text"].strip() for row in reply["lines"] if row["text"].strip()}


def _ask_for_all(
    client: Any, model: str, instructions: str, shared: dict, rows: list[dict], costs: CostLog, stage: str
) -> dict[int, str]:
    """Every row gets an answer: rows that the model skipped are asked for once more."""
    answers: dict[int, str] = {}
    for _ in range(2):
        missing = [row for row in rows if row["id"] not in answers]
        if missing:
            answers |= _ask(client, model, instructions, {**shared, "lines": missing}, len(missing), costs, stage)
    missing_ids = [str(row["id"]) for row in rows if row["id"] not in answers]
    if missing_ids:
        raise RuntimeError(f"{model} did not return line {', '.join(missing_ids)}")
    return answers


def translate(
    client: Any,
    model: str,
    lines: Sequence[dict[str, Any]],
    cast: dict[str, dict[str, Any]],
    source: str,
    target: str,
    duration: float,
    glossary: dict[str, str],
    saved: Sequence[dict[str, Any]],
    costs: CostLog,
) -> list[dict[str, Any]]:
    """One row per dubbed line. Saved rows are kept, hand edits included, unless what they were made from changed."""
    seconds = time_for(lines, duration)
    rate = SPEAKING_RATE.get(target, DEFAULT_RATE)
    old = {row["id"]: row for row in saved}
    rows: dict[int, dict[str, Any]] = {}
    wanted: list[dict[str, Any]] = []
    keys: dict[int, str] = {}
    for line in lines:
        if not line["dub"]:
            continue
        number, voice = line["id"], cast[line["speaker"]]["voice"]
        terms = {term: word for term, word in glossary.items() if _has_term(line["text"], term)}
        keys[number] = make_plan_cache_key(
            {"text": line["text"], "voice": voice, "terms": terms, "target": target, "model": model,
             "prompt": PROMPT_VERSION}
        )
        if number in old and old[number]["key"] == keys[number]:
            rows[number] = old[number]
            continue
        wanted.append({
            "id": number, "source": line["text"], "speaker_voice": voice, "seconds": seconds[number],
            "max_characters": round(seconds[number] * rate), "terms": terms,
        })

    instructions = translate_instructions(language_name(source), language_name(target))
    for first in range(0, len(wanted), BATCH):
        batch = wanted[first:first + BATCH]
        near = range(batch[0]["id"] - 5, batch[-1]["id"] + 6)
        shared = {"all_text_in_order": [line["text"] for line in lines if line["id"] in near]}
        answers = _ask_for_all(client, model, instructions, shared, batch, costs, "translate")
        for row in batch:
            text = answers[row["id"]]
            rows[row["id"]] = {
                "id": row["id"], "source": row["source"], "text": text,
                "review": problems(row["source"], text), "key": keys[row["id"]],
            }
    return [rows[number] for number in sorted(rows)]


def shorten(
    client: Any, model: str, rows: Sequence[tuple[dict[str, Any], int]], target: str, costs: CostLog
) -> dict[int, str]:
    """Shorter wording for each (row, largest number of characters)."""
    wanted = [
        {"id": row["id"], "source": row["source"], "current": row["text"], "max_characters": limit}
        for row, limit in rows
    ]
    return _ask_for_all(client, model, shorten_instructions(language_name(target)), {}, wanted, costs, "voice")
