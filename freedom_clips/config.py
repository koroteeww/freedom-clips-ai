"""Keys and model settings: from the environment, or from a git-ignored ``.env``."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
FALLBACK_MODEL = "gpt-5.6-luna"

# provider -> (key variable, base URL; None is the SDK's default)
PROVIDERS: dict[str, tuple[str, str | None]] = {
    "openai": ("OPENAI_API_KEY", None),
    "openrouter": ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1"),
}


class MissingKeyError(RuntimeError):
    pass


def load_dotenv() -> None:
    """Load ``.env`` from the current folder, then from the repository.

    A value that is already set is never replaced. An empty value counts as not set,
    so the blank lines of a fresh ``.env`` do no harm.
    """
    for path in (Path(".env"), REPO_ROOT / ".env"):
        if not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and value and not os.environ.get(key):
                os.environ[key] = value


def api_key(provider: str) -> str:
    variable, _ = PROVIDERS[provider]
    value = os.environ.get(variable)
    if not value:
        raise MissingKeyError(
            f"{variable} is not set. Add it to {REPO_ROOT / '.env'} or set it in the environment."
        )
    return value


def get_client(provider: str = "openai") -> Any:
    """OpenAI SDK client. OpenRouter accepts the same SDK at its own address."""
    key = api_key(provider)
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("OpenAI SDK is not installed. Run: pip install -r requirements.txt") from exc
    return OpenAI(api_key=key, base_url=PROVIDERS[provider][1])


def default_model() -> str:
    """Read when needed, not at import, so a value from ``.env`` is seen."""
    return os.environ.get("OPENAI_MODEL") or FALLBACK_MODEL
