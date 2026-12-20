from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from freedom_clips.dubbing import translate as t
from freedom_clips.dubbing.costs import CostLog, SpendingLimitReached, TokenLimitStop
from freedom_clips.llm import TruncatedResponse

MODEL = "gpt-6.2-sol"
CAST = {"he": {"voice": "male"}, "she": {"voice": "female"}}


def line(number: int, start: float, end: float, speaker: str, text: str, dub: bool = True) -> dict:
    return {"id": number, "start": start, "end": end, "speaker": speaker, "text": text, "dub": dub, "review": []}


LINES = [
    line(1, 0.0, 0.5, "he", "хвост фразы.", dub=False),
    line(2, 1.0, 3.0, "he", "Я писал тебе, Вера."),
    line(3, 4.0, 6.0, "she", "Я ждала письма."),
    line(4, 8.0, 9.0, "he", "Прощай."),
]


class FakeModel:
    """Answers the Responses API. ``answers`` maps a line id to a translation."""

    def __init__(self, answers: dict[int, str] | list[dict[int, str]], status: str = "completed"):
        self.rounds = answers if isinstance(answers, list) else None
        self.answers = answers
        self.status = status
        self.requests: list[dict] = []
        self.responses = self

    def create(self, **request):
        payload = json.loads(request["input"])
        self.requests.append({"payload": payload, **request})
        answers = self.rounds[min(len(self.requests), len(self.rounds)) - 1] if self.rounds else self.answers
        rows = [{"id": row["id"], "text": answers[row["id"]]} for row in payload["lines"] if row["id"] in answers]
        text = json.dumps({"lines": rows}, ensure_ascii=False)
        return SimpleNamespace(
            id="resp", output_text=text if self.status == "completed" else text[:10], status=self.status,
            incomplete_details=None if self.status == "completed" else SimpleNamespace(reason="max_output_tokens"),
            usage=SimpleNamespace(input_tokens=1000, output_tokens=100),
        )


GERMAN = {2: "Ich schrieb dir, Vera.", 3: "Ich wartete auf den Brief.", 4: "Leb wohl."}


def translate(model: FakeModel, costs: CostLog, saved=None, glossary=None, lines=LINES) -> list[dict]:
    return t.translate(model, MODEL, lines, CAST, "ru", "de", 10.0, glossary or {}, saved or [], costs)


@pytest.fixture()
def costs(tmp_path: Path) -> CostLog:
    return CostLog(tmp_path / "costs.jsonl")


def test_time_runs_to_the_next_line_so_a_pause_can_be_used():
    assert t.time_for(LINES, 10.0) == {2: pytest.approx(2.9), 3: pytest.approx(3.9), 4: pytest.approx(2.0)}


def test_request_carries_voice_time_and_neighbours(costs: CostLog):
    model = FakeModel(GERMAN)
    rows = translate(model, costs)
    assert [(r["id"], r["text"], r["source"]) for r in rows] == [(i, GERMAN[i], LINES[i - 1]["text"]) for i in GERMAN]
    sent = model.requests[0]["payload"]
    assert [(r["id"], r["speaker_voice"]) for r in sent["lines"]] == [(2, "male"), (3, "female"), (4, "male")]
    assert sent["lines"][0]["seconds"] == 2.9
    assert sent["lines"][0]["max_characters"] == round(2.9 * t.SPEAKING_RATE["de"])
    assert sent["all_text_in_order"][0] == "хвост фразы."
    assert "German" in model.requests[0]["instructions"]
    assert costs.total_usd == pytest.approx(1000 * 2e-6 + 100 * 10e-6)


def test_only_a_missing_line_is_asked_again(costs: CostLog):
    model = FakeModel([{2: "a", 4: "c"}, {3: "b"}])
    rows = translate(model, costs)
    assert [r["text"] for r in rows] == ["a", "b", "c"]
    assert [r["id"] for r in model.requests[1]["payload"]["lines"]] == [3]


def test_line_that_stays_missing_stops_with_its_number(costs: CostLog):
    model = FakeModel({2: "a", 4: "c"})
    with pytest.raises(RuntimeError, match="3"):
        translate(model, costs)
    assert len(model.requests) == 2


def test_untranslated_answer_is_marked(costs: CostLog):
    rows = translate(FakeModel({**GERMAN, 3: "Я ждала письма.", 4: "Leb wohl, мой друг."}), costs)
    assert [bool(r["review"]) for r in rows] == [False, True, True]


def test_second_run_is_free_and_keeps_hand_edits(costs: CostLog):
    saved = translate(FakeModel(GERMAN), costs)
    saved[0]["text"] = "Ich habe dir geschrieben, Vera."
    model = FakeModel({})
    assert translate(model, costs, saved) == saved
    assert model.requests == []


@pytest.mark.parametrize("text, term, found", [
    ("Дочь Вера.", "Вера", True), ("Глубокая вера.", "Вера", False), ("Доверие.", "вер", False),
    ("В Галерею.", "галере", True), ("Картина Ге.", "Картина Ге", True),
])
def test_glossary_tells_names_from_ordinary_words(text: str, term: str, found: bool):
    assert t._has_term(text, term) is found


def test_changed_glossary_term_affects_only_lines_that_use_it(costs: CostLog):
    saved = translate(FakeModel(GERMAN), costs, glossary={"Вера": "Vera"})
    model = FakeModel({2: "Ich schrieb dir, Wera."})
    rows = translate(model, costs, saved, glossary={"Вера": "Wera"})
    assert [r["id"] for r in model.requests[0]["payload"]["lines"]] == [2]
    assert model.requests[0]["payload"]["lines"][0]["terms"] == {"Вера": "Wera"}
    assert [r["text"] for r in rows] == ["Ich schrieb dir, Wera.", GERMAN[3], GERMAN[4]]


def test_corrected_source_line_is_translated_again(costs: CostLog):
    saved = translate(FakeModel(GERMAN), costs)
    fixed = [dict(item) for item in LINES]
    fixed[2]["text"] = "Я ждала твоего письма."
    model = FakeModel({3: "Ich wartete auf deinen Brief."})
    assert translate(model, costs, saved, lines=fixed)[1]["text"] == "Ich wartete auf deinen Brief."
    assert len(model.requests[0]["payload"]["lines"]) == 1


def test_cut_answer_is_not_paid_for_twice(costs: CostLog):
    model = FakeModel(GERMAN, status="incomplete")
    with pytest.raises(TruncatedResponse):
        translate(model, costs)
    assert len(model.requests) == 1
    row = json.loads(costs.path.read_text(encoding="utf-8"))
    assert row["finish_reason"] == "length" and row["cost_usd"] > 0


def test_third_cut_answer_stops_the_run(costs: CostLog):
    for error in (TruncatedResponse, TruncatedResponse, TokenLimitStop):
        with pytest.raises(error):
            translate(FakeModel(GERMAN, status="incomplete"), costs)


def test_limit_is_checked_before_the_request(tmp_path: Path):
    model = FakeModel(GERMAN)
    with pytest.raises(SpendingLimitReached):
        translate(model, CostLog(tmp_path / "c.jsonl", limit_usd=0.0001))
    assert model.requests == []


def test_shorter_wording_is_asked_with_the_current_text_and_a_target(costs: CostLog):
    model = FakeModel({3: "Ich wartete."})
    rows = translate(FakeModel(GERMAN), costs)
    shorter = t.shorten(model, MODEL, [(rows[1], 12)], "de", costs)
    assert shorter == {3: "Ich wartete."}
    (sent,) = model.requests[0]["payload"]["lines"]
    assert (sent["current"], sent["source"], sent["max_characters"]) == (GERMAN[3], "Я ждала письма.", 12)


def test_any_language_code_is_accepted_but_not_nonsense():
    assert t.language_name("fr") == "French"
    with pytest.raises(ValueError, match="xx"):
        t.language_name("xx")
