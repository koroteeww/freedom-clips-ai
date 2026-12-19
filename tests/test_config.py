from __future__ import annotations

from pathlib import Path

import pytest

import ai_opusclip
import ai_viral_montage_clips
from freedom_clips import config

KEYS = ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "OPENAI_MODEL")


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    for key in KEYS:
        monkeypatch.setenv(key, "")  # registers the key, so values set by load_dotenv are undone
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path / "no-repo")


def test_environment_wins_over_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    (tmp_path / ".env").write_text("OPENAI_API_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "from-environment")
    config.load_dotenv()
    assert config.api_key("openai") == "from-environment"


def test_quotes_comments_and_byte_order_mark(tmp_path: Path):
    (tmp_path / ".env").write_text(
        'OPENAI_API_KEY="quoted value"\n# OPENAI_MODEL=commented\nOPENROUTER_API_KEY=\'single\'\n',
        encoding="utf-8-sig",
    )
    config.load_dotenv()
    assert config.api_key("openai") == "quoted value"
    assert config.api_key("openrouter") == "single"
    assert config.default_model() == config.FALLBACK_MODEL


@pytest.mark.parametrize("provider, variable", [("openai", "OPENAI_API_KEY"), ("openrouter", "OPENROUTER_API_KEY")])
def test_missing_key_names_variable_and_file(provider: str, variable: str):
    with pytest.raises(config.MissingKeyError) as error:
        config.get_client(provider)
    assert variable in str(error.value)
    assert ".env" in str(error.value)


def test_repository_dotenv_is_used_from_another_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".env").write_text("OPENROUTER_API_KEY=repo-key\n", encoding="utf-8")
    monkeypatch.setattr(config, "REPO_ROOT", repo)
    config.load_dotenv()
    assert config.api_key("openrouter") == "repo-key"


def test_openrouter_client_uses_its_own_address_and_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-key")
    client = config.get_client("openrouter")
    assert client.base_url.host == "openrouter.ai"
    assert client.api_key == "router-key"


@pytest.mark.parametrize("script", [ai_opusclip, ai_viral_montage_clips])
def test_model_set_only_in_dotenv_reaches_the_clip_scripts(script, tmp_path: Path):
    (tmp_path / ".env").write_text("OPENAI_MODEL=model-from-file\n", encoding="utf-8")
    config.load_dotenv()
    args = script.build_parser().parse_args(["--video", "v.mp4", "--srt", "s.srt"])
    assert args.model == "model-from-file"
