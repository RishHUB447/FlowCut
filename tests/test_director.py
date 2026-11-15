"""Parsing and validating whatever the LLM sends back."""
import pytest

from flowcut.config import Settings
from flowcut.director import (LLMError, build_brief, heuristic_cuts, parse_json,
                              system_prompt, validate)


def sentences(count: int = 10):
    return [
        {"id": i, "start": i * 4.0, "end": i * 4.0 + 3.5, "text": f"sentence {i}",
         "n_words": 9, "first_word": 0}
        for i in range(count)
    ]


def per_second(count: int):
    return [
        {"t": t, "excitement": 0.5, "audio": 0.5, "face": 0.2, "talk": 0.4,
         "speech": 0.9, "reaction": 0.2, "laughter": 0.05, "gasp": 0.02,
         "mood_hint": "chill"}
        for t in range(count)
    ]


def test_parse_plain_json():
    assert parse_json('{"cuts": []}') == {"cuts": []}


def test_parse_fenced_json():
    text = '```json\n{"cuts": [{"start_sentence": 1}]}\n```'
    assert parse_json(text)["cuts"][0]["start_sentence"] == 1


def test_parse_json_with_prose_and_trailing_comma():
    text = 'Sure! Here is the cut list:\n{"cuts": [{"start_sentence": 1,},]}\nEnjoy.'
    assert parse_json(text)["cuts"][0]["start_sentence"] == 1


def test_parse_rejects_non_json():
    with pytest.raises(LLMError):
        parse_json("I cannot help with that.")


def test_validate_drops_bad_sentence_ids():
    raw = [
        {"start_sentence": 1, "end_sentence": 2, "role": "hook"},
        {"start_sentence": 99, "end_sentence": 100},
        {"start_sentence": "no", "end_sentence": 3},
        {"end_sentence": 4},
    ]
    clean = validate({"cuts": raw}, sentences())
    assert len(clean) == 1
    assert clean[0]["start_sentence"] == 1


def test_validate_swaps_reversed_ranges():
    clean = validate({"cuts": [{"start_sentence": 5, "end_sentence": 2}]}, sentences())
    assert clean[0]["start_sentence"] == 2 and clean[0]["end_sentence"] == 5


def test_heuristic_respects_max_cuts_and_has_a_hook():
    settings = Settings(max_cuts=3)
    transcript = {"sentences": sentences(12)}
    signals = {"per_second": per_second(48), "windows": [], "summary": {}}
    cuts = heuristic_cuts(transcript, signals, settings)
    assert len(cuts) <= 3
    assert any(c["role"] == "hook" for c in cuts)


def test_the_prompt_budget_follows_the_requested_length():
    system = system_prompt(90, max_cuts=6, min_cut=4, max_cut=10)
    assert "67-112 second" in system
    assert "30-55" not in system
    assert "4-6 cuts" in system and "4-10 seconds" in system


def test_the_prompt_says_which_frame_it_is_cutting():
    assert "vertical" in system_prompt(45, vertical=True)
    assert "horizontal" in system_prompt(45, vertical=False)


def test_brief_carries_sentence_ids_and_constraints():
    settings = Settings(target_seconds=45)
    transcript = {"sentences": sentences(30)}
    signals = {"per_second": per_second(120),
               "windows": [{"start": 10, "end": 30, "score": 0.8, "peak": 20}],
               "summary": {"seconds": 120, "talking_pct": 90, "face_pct": 80,
                           "peak_excitement": 0.8}}
    video = {"path": "clip.mp4", "duration": 120, "width": 1920, "height": 1080}
    system, user, meta = build_brief(video, transcript, signals, settings)
    assert "professional short-form video editor" in system
    assert "[0]" in user and "start_sentence" in system
    assert "CONSTRAINTS" in user
    assert meta["sentences_in_brief"] > 0
