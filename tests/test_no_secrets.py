"""Stop an API key before it is committed: scans tracked files and new, non-ignored ones."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY_PATTERN = re.compile(
    rb"sk-[A-Za-z0-9_-]{20,}"      # OpenAI, OpenRouter, Anthropic
    rb"|AIza[A-Za-z0-9_-]{30,}"    # Google
    rb"|gh[pousr]_[A-Za-z0-9]{30,}"  # GitHub
    rb"|hf_[A-Za-z0-9]{30,}"       # Hugging Face
)


def find_keys(root: Path) -> list[str]:
    """Return ``file:line`` for every key-like string. Never returns the string itself."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root, check=True, stdout=subprocess.PIPE,
    ).stdout.decode("utf-8")
    hits = []
    for name in filter(None, listed.split("\0")):
        path = root / name
        if not path.is_file():
            continue
        for number, line in enumerate(path.read_bytes().splitlines(), 1):
            if KEY_PATTERN.search(line):
                hits.append(f"{name}:{number}")
    return hits


def test_repository_contains_no_keys():
    assert find_keys(ROOT) == []


def test_new_uncommitted_file_is_caught_without_showing_the_key(tmp_path: Path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    fake = "sk-" + "a1B2" * 10
    (tmp_path / ".gitignore").write_text(".env\n", encoding="utf-8")
    (tmp_path / ".env").write_text(f"OPENAI_API_KEY={fake}\n", encoding="utf-8")
    (tmp_path / "server.py").write_text(f'# new file\nkey = "{fake}"\n', encoding="utf-8")
    hits = find_keys(tmp_path)
    assert hits == ["server.py:2"]
    assert fake not in "".join(hits)


def test_example_placeholder_is_not_reported(tmp_path: Path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".env.example").write_bytes((ROOT / ".env.example").read_bytes())
    assert find_keys(tmp_path) == []
