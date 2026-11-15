"""Captions must cover words that straddle a cut boundary, not drop them."""
import pysubs2

from flowcut.render import build_captions


def test_a_word_ending_after_the_cut_is_clamped_not_dropped(tmp_path):
    transcript = {"words": [
        {"word": "hello", "start": 0.5, "end": 1.0},
        {"word": "boundary", "start": 1.6, "end": 2.2},  # ends 0.2s past the cut
    ]}
    cuts = [{"start": 0.0, "end": 2.0, "duration": 2.0}]
    path = build_captions(cuts, transcript, tmp_path / "captions.ass", 1080, 1920)
    text = path.read_text(encoding="utf-8")
    assert "BOUNDARY" in text
    subs = pysubs2.SSAFile.from_string(text)
    assert subs[-1].end <= 2000 + 150


def test_captions_are_shifted_onto_the_joined_timeline(tmp_path):
    transcript = {"words": [
        {"word": "first", "start": 4.0, "end": 4.4},
        {"word": "second", "start": 10.0, "end": 10.4},
    ]}
    cuts = [{"start": 3.5, "end": 5.0, "duration": 1.5},
            {"start": 9.5, "end": 11.0, "duration": 1.5}]
    path = build_captions(cuts, transcript, tmp_path / "captions.ass", 1920, 1080)
    subs = pysubs2.SSAFile.from_string(path.read_text(encoding="utf-8"))
    starts = [ev.start / 1000 for ev in subs]
    # 4.0 in the source is 0.5 into the short; 10.0 is 1.5 + 0.5 = 2.0
    assert starts[0] < 1.0
    assert 1.9 < starts[-1] < 2.2


def test_no_caption_events_means_no_events(tmp_path):
    path = build_captions([{"start": 0.0, "end": 2.0, "duration": 2.0}],
                          {"words": []}, tmp_path / "captions.ass", 1080, 1920)
    assert "Dialogue:" not in path.read_text(encoding="utf-8")
