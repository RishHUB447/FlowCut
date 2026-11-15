"""Word timestamps -> sentences. Cuts start at sentence.start, so that must not move."""
from flowcut.transcribe import build_sentences


def word(text: str, start: float, end: float) -> dict:
    return {"word": text, "start": start, "end": end}


def test_punctuation_and_pauses_split_sentences():
    words = [word("One.", 0.0, 0.5), word("Two", 0.6, 0.9), word("three.", 0.9, 1.3)]
    sentences = build_sentences(words)
    assert [s["text"] for s in sentences] == ["One.", "Two three."]
    assert all("id" not in s for s in sentences)  # ids are assigned by the caller


def test_a_tight_pair_never_moves_the_next_sentence_start():
    # whisper can report the next word starting before the last one ends; padding the
    # previous sentence used to push this start later, clipping the word on the cut
    words = [word("Stop.", 0.0, 2.0), word("Listen", 1.98, 2.4), word("now.", 2.4, 2.7)]
    sentences = build_sentences(words)
    assert sentences[1]["start"] == 1.93
    assert sentences[0]["end"] <= sentences[1]["start"]


def test_sentences_never_overlap():
    words = [word("A.", 0.0, 1.0), word("B.", 1.02, 2.0), word("C.", 2.02, 3.0)]
    sentences = build_sentences(words)
    for a, b in zip(sentences, sentences[1:]):
        assert a["end"] <= b["start"]


def test_sentences_keep_a_trailing_breath_when_there_is_room():
    words = [word("A.", 0.0, 1.0), word("B.", 1.6, 2.0), word("C.", 2.6, 3.0)]
    sentences = build_sentences(words)
    assert sentences[0]["end"] > 1.0
    assert sentences[0]["end"] <= sentences[1]["start"]


def test_a_pause_split_sentence_is_marked_soft():
    # no full stop: the speaker just paused, so this is the middle of one thought
    words = [word("the", 0.0, 0.2), word("result", 0.2, 0.6),
             word("and", 1.8, 2.0), word("then", 2.0, 2.3), word("nothing.", 2.3, 2.7)]
    sentences = build_sentences(words, gap_split=0.9)
    assert len(sentences) == 2
    assert sentences[0]["soft_start"] is False
    assert sentences[1]["soft_start"] is True
    assert sentences[0]["text"] == "the result"


def test_a_full_stop_is_not_a_soft_start():
    words = [word("Done.", 0.0, 0.5), word("Next", 1.9, 2.2), word("topic.", 2.2, 2.6)]
    sentences = build_sentences(words, gap_split=0.9)
    assert [s["soft_start"] for s in sentences] == [False, False]


def test_n_words_matches_the_words_it_covers():
    words = [word("hello", 0.0, 0.3), word("there", 0.3, 0.6), word("friend.", 0.6, 1.0)]
    sentences = build_sentences(words)
    assert sentences[0]["n_words"] == 3
    assert sentences[0]["first_word"] == 0
