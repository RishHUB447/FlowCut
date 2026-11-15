"""The audit must catch a cut that lands mid-word, mid-sentence or outside budget."""
from flowcut.verify import audit

WORDS = [
    {"word": "one", "start": 1.0, "end": 2.0},
    {"word": "two", "start": 2.0, "end": 3.0},
    {"word": "three", "start": 3.5, "end": 5.0},
    {"word": "four", "start": 5.0, "end": 6.0},
]
SENTENCES = [
    {"id": 0, "start": 1.0, "end": 3.0, "text": "one two", "n_words": 2},
    {"id": 1, "start": 3.5, "end": 6.0, "text": "three four", "n_words": 2},
]


def transcript():
    return {"words": WORDS, "sentences": SENTENCES}


def cut(index, start, end, start_id, end_id, role="build", text=""):
    return {"index": index, "start": start, "end": end, "duration": round(end - start, 3),
            "start_sentence": start_id, "end_sentence": end_id, "role": role, "text": text}


def test_a_clean_cut_list_passes():
    report = audit([cut(0, 1.0, 3.0, 0, 0, "hook"), cut(1, 3.5, 6.0, 1, 1)],
                   transcript(), target=4.5, vertical=False,
                   render_report={"resolution": "854x480", "drift": 0.01, "music": True,
                                  "captions": "/tmp/c.ass"})
    assert report["ok"], report["violations"]
    assert report["cuts"] == 2
    assert report["overlaps"] == []


def test_a_cut_starting_inside_a_word_is_flagged():
    report = audit([cut(0, 1.5, 3.0, 0, 0, "hook")], transcript())
    assert not report["ok"]
    assert any("starts inside word" in v for v in report["violations"])
    assert report["cuts_rows"][0]["starts_mid_word"] == ["one"]


def test_a_cut_ending_inside_a_word_is_flagged():
    report = audit([cut(0, 1.0, 2.5, 0, 0, "hook")], transcript())
    assert any("ends inside word" in v for v in report["violations"])


def test_a_cut_off_a_sentence_boundary_is_flagged():
    report = audit([cut(0, 1.2, 5.9, 0, 1, "hook")], transcript())
    assert any("off any sentence" in v for v in report["violations"])


def test_overlapping_cuts_are_flagged():
    report = audit([cut(0, 1.0, 5.0, 0, 1, "hook"), cut(1, 3.5, 6.0, 1, 1)], transcript())
    assert report["overlaps"] and not report["ok"]


def test_budget_and_framing_are_checked():
    report = audit([cut(0, 1.0, 3.0, 0, 0, "hook")], transcript(), target=45, vertical=True,
                   render_report={"resolution": "1920x1080", "drift": 0.4, "music": False})
    joined = " ".join(report["violations"])
    assert "outside the" in joined and "budget" in joined
    assert "framing 1920x1080" in joined
    assert "drift" in joined


def test_hook_must_be_the_strongest_flagged_moment():
    cuts = [cut(0, 3.5, 6.0, 1, 1, "hook"), cut(1, 1.0, 3.0, 0, 0)]
    director = {"raw_cuts": [
        {"start_sentence": 1, "end_sentence": 1, "role": "hook", "score": 0.2},
        {"start_sentence": 0, "end_sentence": 0, "role": "hook", "score": 0.9},
    ]}
    report = audit(cuts, transcript(), director=director)
    assert not report["hook"]["chosen_is_strongest_flagged"]
    assert any("strongest flagged" in v for v in report["violations"])


def test_hook_report_marks_whether_it_is_merely_the_earliest():
    cuts = [cut(0, 1.0, 3.0, 0, 0, "hook"), cut(1, 3.5, 6.0, 1, 1)]
    report = audit(cuts, transcript(), signals={"per_second": [
        {"excitement": 0.1}] * 3 + [{"excitement": 0.9}] * 3})
    assert report["hook"]["is_earliest_cut"] is True
    assert report["hook"]["excitement"] == 0.1
