"""Prompts for dubbing. Neutral on purpose: film-specific terms come from the project's glossary."""
from __future__ import annotations

from typing import Any

PROMPT_VERSION = 1


def translate_instructions(source: str, target: str) -> str:
    return f"""You translate a film's spoken lines from {source} into {target} for voice actors.

- Write what a person would naturally say aloud in {target}. Keep the meaning, tone and period of the original.
- Never add facts, explanations or comments, and never leave a thought out.
- Every line must be speakable in its "seconds". Stay within "max_characters" where the meaning allows it, and prefer a shorter natural wording.
- "speaker_voice" says whether the speaker is male or female. Use the matching grammatical forms wherever {target} has them, including first-person verbs.
- Use "terms" exactly as given. Write other names as they are usually written in {target}.
- "all_text_in_order" is context. Lines that continue one letter or speech must fit together.
- Leave out hesitation sounds. Correct obvious slips of the tongue and speech-recognition mistakes when the context makes the intended word clear.
- Write numbers as words. Do not use brackets, quotation marks or notes, because everything will be read aloud.
- Return every requested id exactly once."""


def shorten_instructions(target: str) -> str:
    return f"""You shorten lines of a {target} dub that take too long to say.

- Rewrite "current" so that it fits "max_characters" and keeps the meaning of "source". Drop repetition and filler first, never the point.
- Keep the tone, the names and the grammatical gender. The result must sound natural when spoken in {target}.
- Do not add anything. Do not use brackets, quotation marks or notes.
- Return every requested id exactly once."""


def lines_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["lines"],
        "properties": {
            "lines": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "text"],
                    "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
                },
            }
        },
    }
