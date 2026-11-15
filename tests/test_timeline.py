"""The director never owns a timestamp: ids in, exact sentence spans out."""
from flowcut.config import Settings
from flowcut.timeline import resolve, snap_time, span_of


def sentences(count: int = 12, step: float = 5.0, length: float = 4.5):
    return [
        {"id": i, "start": i * step, "end": i * step + length,
         "text": f"sentence {i}", "n_words": 10, "first_word": i * 10}
        for i in range(count)
    ]


def settings(**kw):
    base = dict(target_seconds=20, max_cuts=4, min_cut=3.0, max_cut=12.0)
    base.update(kw)
    return Settings(**base)


def test_sentence_ids_become_exact_timestamps():
    ss = sentences()
    cuts = resolve([{"start_sentence": 2, "end_sentence": 3, "role": "hook",
                     "mood": "hype", "why": "x"}], ss, settings(target_seconds=10))
    assert len(cuts) == 1
    assert cuts[0]["start"] == span_of(ss, 2, 3)[0]
    assert cuts[0]["end"] == span_of(ss, 2, 3)[1]
    assert cuts[0]["duration"] == round(ss[3]["end"] - ss[2]["start"], 3)


def test_timestamps_are_snapped_when_the_model_ignores_ids():
    ss = sentences()
    cuts = resolve([{"start": 11.0, "end": 16.4, "mood": "funny"}], ss, settings())
    assert cuts[0]["start_sentence"] == snap_time(ss, 11.0) == 2
    assert cuts[0]["end_sentence"] == snap_time(ss, 16.4) == 3


def test_hook_is_first_and_rest_is_chronological():
    ss = sentences()
    cuts = resolve([
        {"start_sentence": 8, "end_sentence": 8, "role": "build"},
        {"start_sentence": 5, "end_sentence": 5, "role": "build"},
        {"start_sentence": 1, "end_sentence": 2, "role": "hook"},
    ], ss, settings(max_cuts=5, target_seconds=30))
    assert cuts[0]["role"] == "hook"
    assert cuts[0]["start_sentence"] == 1
    starts = [c["start"] for c in cuts[1:]]
    assert starts == sorted(starts)


def test_cuts_never_overlap():
    ss = sentences()
    cuts = resolve([
        {"start_sentence": 0, "end_sentence": 3, "role": "hook"},
        {"start_sentence": 2, "end_sentence": 4, "role": "build", "why": "overlaps"},
    ], ss, settings(max_cuts=5, target_seconds=40))
    for a, b in zip(cuts, cuts[1:]):
        assert a["end"] <= b["start"] + 0.001


def test_budget_never_starves_a_cut_below_a_frame():
    ss = sentences(10, step=9.0, length=4.0)
    cuts = resolve([
        {"start_sentence": 1, "end_sentence": 1, "role": "hook", "score": 0.9},
        {"start_sentence": 6, "end_sentence": 6, "role": "build", "score": 0.5},
    ], ss, settings(target_seconds=60, min_cut=2.0, max_cut=12.0, max_cuts=6))
    assert cuts
    assert all(c["duration"] >= 1.0 for c in cuts)
    assert all(c["end"] > c["start"] for c in cuts)


def test_a_short_director_list_is_topped_up_to_the_request():
    # one 4.5 s beat for a 20 s request: the rest of the material fills the gap
    ss = sentences(12)
    cuts = resolve([{"start_sentence": 2, "end_sentence": 2, "role": "hook"}],
                   ss, settings(target_seconds=20, max_cuts=8))
    total = sum(c["duration"] for c in cuts)
    assert len(cuts) > 1
    assert 20 * 0.8 <= total <= 20 * 1.2
    chrono = sorted(cuts, key=lambda c: c["start"])
    for a, b in zip(chrono, chrono[1:]):
        assert a["end"] <= b["start"] + 0.001
    assert cuts[0]["role"] == "hook"


def test_empty_raw_list_is_safe():
    assert resolve([], sentences(), settings()) == []


def test_a_cut_never_opens_on_a_dangling_conjunction():
    ss = sentences(6)
    ss[2]["text"] = "And that is why the whole thing broke."
    cuts = resolve([{"start_sentence": 2, "end_sentence": 3, "role": "hook"}],
                   ss, settings(max_cuts=3, target_seconds=30))
    assert cuts[0]["start_sentence"] == 1  # walked back to the setup sentence
    assert cuts[0]["start"] == ss[1]["start"]


def test_the_strongest_flagged_hook_opens_the_short():
    ss = sentences(8)
    cuts = resolve([
        {"start_sentence": 1, "end_sentence": 1, "role": "hook", "score": 0.2},
        {"start_sentence": 5, "end_sentence": 5, "role": "hook", "score": 0.9},
        {"start_sentence": 3, "end_sentence": 3, "role": "build", "score": 0.5},
    ], ss, settings(max_cuts=5, target_seconds=30))
    assert cuts[0]["role"] == "hook" and cuts[0]["start_sentence"] == 5
    assert [c["start"] for c in cuts[1:]] == sorted(c["start"] for c in cuts[1:])


def test_padding_a_short_cut_never_eats_the_next_one():
    ss = [
        {"id": 0, "start": 0.0, "end": 2.0, "text": "one", "n_words": 5, "first_word": 0},
        {"id": 1, "start": 2.2, "end": 4.0, "text": "two", "n_words": 5, "first_word": 5},
        {"id": 2, "start": 4.2, "end": 6.0, "text": "three", "n_words": 5, "first_word": 10},
    ]
    cuts = resolve([
        {"start_sentence": 0, "end_sentence": 0, "role": "hook"},
        {"start_sentence": 1, "end_sentence": 1, "role": "build", "score": 0.4},
    ], ss, settings(min_cut=3.0, max_cut=6.0, max_cuts=2, target_seconds=10))
    assert len(cuts) == 2
    assert cuts[0]["end"] <= cuts[1]["start"] + 0.001


def test_a_cut_does_not_start_on_a_pause_split_tail():
    ss = sentences(6)
    ss[3]["soft_start"] = True  # "...the result, and then..." continues sentence 2
    cuts = resolve([{"start_sentence": 3, "end_sentence": 4, "role": "hook"}],
                   ss, settings(max_cuts=3, target_seconds=30))
    assert cuts[0]["start_sentence"] == 2


def test_out_of_range_ids_are_clamped():
    ss = sentences(6)
    cuts = resolve([{"start_sentence": 4, "end_sentence": 99, "role": "hook"}], ss, settings())
    assert cuts and cuts[0]["end_sentence"] == 5
