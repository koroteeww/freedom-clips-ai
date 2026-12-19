from __future__ import annotations

import json
from pathlib import Path

import pytest

from freedom_clips.dubbing.costs import CostLog, SpendingLimitReached, TokenLimitStop, speech_cost, token_cost


def test_call_that_would_pass_the_limit_is_refused(tmp_path: Path):
    log = CostLog(tmp_path / "costs.jsonl", limit_usd=0.10)
    log.record("translate", "m", 0.09)
    log.check(0.01)
    with pytest.raises(SpendingLimitReached, match="0.09"):
        log.check(0.02)


def test_spending_is_remembered_by_the_next_start(tmp_path: Path):
    path = tmp_path / "costs.jsonl"
    CostLog(path, limit_usd=1.0).record("voice", "m", 0.75)
    resumed = CostLog(path, limit_usd=1.0)
    assert resumed.total_usd == pytest.approx(0.75)
    with pytest.raises(SpendingLimitReached):
        resumed.check(0.30)


def test_estimated_cost_counts_and_is_marked(tmp_path: Path):
    path = tmp_path / "costs.jsonl"
    log = CostLog(path, limit_usd=1.0)
    log.record("voice", "gpt-4o-mini-tts", speech_cost("gpt-4o-mini-tts", 60.0), estimated=True, request_id="gen-1")
    row = json.loads(path.read_text(encoding="utf-8"))
    assert row["cost_source"] == "estimated"
    assert row["finish_reason"] is None
    assert row["request_id"] == "gen-1"
    assert log.total_usd == pytest.approx(row["cost_usd"]) and log.total_usd > 0


def test_third_response_cut_by_the_token_limit_stops_and_keeps_the_record(tmp_path: Path):
    path = tmp_path / "costs.jsonl"
    log = CostLog(path, limit_usd=1.0)
    log.record("translate", "m", 0.01, finish_reason="length")
    log.record("translate", "m", 0.01, finish_reason="stop")
    log.record("translate", "m", 0.01, finish_reason="length")
    log.check(0.01)
    with pytest.raises(TokenLimitStop):
        log.record("translate", "m", 0.01, finish_reason="length")
    assert len(path.read_text(encoding="utf-8").splitlines()) == 4


def test_token_cost_uses_separate_input_and_output_prices():
    assert token_cost("gpt-6-luna", input_tokens=1_000_000, output_tokens=1_000_000) == pytest.approx(0.60)


def test_model_without_a_known_price_is_an_error_not_free():
    with pytest.raises(KeyError, match="mystery"):
        token_cost("mystery", input_tokens=1, output_tokens=1)
    with pytest.raises(KeyError, match="mystery"):
        speech_cost("mystery", 1.0)
