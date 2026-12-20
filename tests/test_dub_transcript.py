from __future__ import annotations

import pytest

from freedom_clips.dubbing.transcript import (
    Word, build_lines, is_subtitle_credit, listen_again, match_times, split_words,
)


def heard(*items: tuple[str, float, float]) -> list[Word]:
    return [Word(text, start, end) for text, start, end in items]


def test_line_after_a_pause_starts_when_the_person_speaks():
    words = heard(("Она", 0.0, 0.4), ("ушла.", 0.5, 1.0), ("Потом", 6.0, 6.4), ("вернулась.", 6.5, 7.0))
    lines = build_lines(words, duration=10.0)
    assert [(line["start"], line["end"], line["text"]) for line in lines] == [
        (0.0, 1.0, "Она ушла."),
        (6.0, 7.0, "Потом вернулась."),
    ]


def test_long_silence_inside_a_sentence_also_ends_a_line():
    words = heard(("И", 0.0, 0.2), ("вот", 0.3, 0.6), ("письмо", 4.0, 4.5), ("пришло.", 4.6, 5.0))
    assert [line["text"] for line in build_lines(words, duration=10.0)] == ["И вот", "письмо пришло."]


def test_closing_quote_after_a_full_stop_still_ends_the_sentence():
    words = heard(('"Добрый', 0.0, 0.5), ('муж!"', 0.6, 1.0), ("Он", 1.1, 1.2), ("ответил.", 1.3, 1.8))
    assert [line["text"] for line in build_lines(words, duration=5.0)] == ["Добрый муж!", "Он ответил."]


def test_sentence_cut_by_an_edge_is_kept_but_not_dubbed():
    words = heard(
        ("касались", -1.0, -0.5), ("с", -0.4, 0.5), ("ней.", 0.6, 2.0),
        ("Вся", 3.0, 3.5), ("фраза.", 3.6, 4.0),
        ("Конец", 9.0, 9.5), ("обрезан.", 9.6, 10.9),
        ("Уже", 12.0, 12.3), ("снаружи.", 12.4, 12.9),
    )
    lines = build_lines(words, duration=10.0)
    assert [(line["text"], line["dub"]) for line in lines] == [
        ("касались с ней.", False), ("Вся фраза.", True), ("Конец обрезан.", False),
    ]
    assert "edge" in lines[0]["review"][0]


def test_corrected_name_keeps_the_measured_time():
    words = heard(("Дивляюсь", 1.0, 1.6), ("жителям.", 1.7, 2.3))
    fixed = match_times(split_words("Являюсь жителем."), words)
    assert [(w.text, w.start, w.end) for w in fixed] == [("Являюсь", 1.0, 1.6), ("жителем.", 1.7, 2.3)]


def test_word_nobody_heard_takes_time_from_its_neighbours_and_marks_the_line():
    words = heard(("прошли", 2.0, 2.4), ("годы.", 2.5, 3.0), ("Пришла", 5.0, 5.4), ("старость.", 5.5, 6.0))
    fixed = match_times(split_words("И прошли годы. Пришла ведь старость."), words)
    first, second = build_lines(fixed, duration=10.0)
    assert first["text"] == "И прошли годы." and first["start"] == pytest.approx(2.0)
    assert any("time" in note for note in first["review"])
    assert (second["start"], second["end"], second["review"]) == (5.0, 6.0, [])


def test_dash_standing_alone_stays_in_the_text():
    words = heard(("дороже", 1.0, 1.5), ("галерея.", 1.8, 2.3))
    (line,) = build_lines(match_times(split_words("дороже - галерея."), words), duration=5.0)
    assert (line["text"], line["start"], line["end"]) == ("дороже - галерея.", 1.0, 2.3)


@pytest.mark.parametrize("text", ["Субтитры сделал DimaTorzok", "Редактор субтитров А.Семкин", "Расшифровка субтитров"])
def test_subtitle_credits_are_recognised(text: str):
    assert is_subtitle_credit(text)


@pytest.mark.parametrize(
    "text",
    ["Расшифровка старых писем заняла у неё несколько лет.", "Редактор журнала был другом Третьякова."],
)
def test_real_sentences_are_not_taken_for_credits(text: str):
    assert not is_subtitle_credit(text)


def test_no_speech_gives_no_lines():
    assert build_lines([], duration=10.0) == []


def test_place_that_was_skipped_is_heard_again():
    def row(number: int, start: float, end: float, text: str) -> dict:
        return {"id": number, "start": start, "end": end, "text": text, "speaker": "a", "dub": True, "review": []}

    lines = [row(1, 10.0, 12.0, "Он много работал."), row(2, 30.0, 30.0, "Потом родилась вторая дочка."),
             row(3, 30.0, 30.1, "Ждали конечно мальчика."), row(4, 30.2, 32.0, "И мальчик родился.")]
    spoken = "Он много работал. Потом родилась вторая дочка. Ждали конечно мальчика. И мальчик родился.".split()
    asked = []

    def listen(start: float, end: float) -> list[Word]:
        asked.append((start, end))
        at = [0.5, 1, 1.5, 6, 6.5, 7, 7.5, 12, 12.5, 13, 20.7, 21, 21.5]
        return [Word(text, t, t + 0.5) for text, t in zip(spoken, at)]

    assert listen_again(lines, listen) == [2, 3]
    assert asked == [(9.5, 32.5)]
    assert [(line["start"], line["end"]) for line in lines] == [(10.0, 12.0), (15.5, 17.5), (21.5, 23.0), (30.2, 32.0)]
    assert all(line["review"] == [] for line in lines)


def test_place_that_stays_unclear_is_marked():
    lines = [{"id": 1, "start": 5.0, "end": 5.0, "text": "Потом родилась вторая дочка.", "speaker": "a", "dub": True,
              "review": []}]
    assert listen_again(lines, lambda start, end: []) == []
    assert "too fast" in lines[0]["review"][0]
