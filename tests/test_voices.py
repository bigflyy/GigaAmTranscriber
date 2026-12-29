"""Phrases to know a speaker's voice by (gigaam_app/voices.py)."""

from gigaam_app.asr import Word
from gigaam_app.engine import Segment
from gigaam_app.voices import LONGEST, phrases


def talk(speaker, start, count, confidence=0.95, step=0.5):
    return [Word(start + i * step, start + i * step + 0.4, f"s{speaker}t{start:.0f}w{i}", confidence, None, speaker)
            for i in range(count)]


def in_one(*parts):
    words = [word for part in parts for word in part]
    return [Segment(words[0].start, words[-1].end, " ".join(w.text for w in words), words)]


def test_a_long_clear_phrase_comes_before_a_short_or_doubtful_one():
    segments = in_one(talk(0, 1, 1), talk(1, 5, 8), talk(0, 20, 8, 0.3), talk(1, 30, 2), talk(0, 60, 9), talk(1, 90, 8))
    start, end, text = phrases(segments, 0)[0]
    assert text.startswith("s0t60w0") and 59.8 <= start <= 60 and end <= 66.2
    assert all("s1" not in text for _, _, text in phrases(segments, 0))


def test_phrases_come_from_different_parts_and_are_not_too_long():
    segments = in_one(*(talk(i % 2, 20 * i, 30) for i in range(20)))
    found = phrases(segments, 0)
    assert 4 <= len(found) <= 6
    assert all(end - start <= LONGEST + 0.31 for start, end, _ in found)
    assert len({int(start // 60) for start, _, _ in found}) == len(found)


def test_the_margin_never_reaches_another_speakers_word():
    segments = in_one(talk(1, 1, 4), talk(0, 3, 8), talk(1, 7, 4))   # words 0.1 s apart
    [(start, end, _)] = phrases(segments, 0)
    assert start >= 2.9 - 1e-9 and end <= 7.0


def test_a_speaker_with_one_word_and_one_without_words():
    segments = in_one(talk(0, 1, 5), talk(1, 5, 1))
    assert [text for _, _, text in phrases(segments, 1)] == ["s1t5w0"]
    assert phrases(segments, 2) == []


def test_a_stretched_word_is_mostly_silence():
    segments = in_one([Word(1.0, 8.5, "да", 1.0, None, 0)], talk(1, 20, 3), talk(0, 22, 7, 0.9), talk(1, 40, 3))
    found = phrases(segments, 0)
    assert found[0][2].startswith("s0t22w0") and all(end - start <= LONGEST + 0.31 for start, end, _ in found)
