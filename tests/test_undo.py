"""Undo and redo of the changes to a transcript (gigaam_app/undo.py, Controller.undo)."""

import copy
import json
import random
import threading

import pytest

from gigaam_app import catalog, controller, fix
from gigaam_app.asr import Word
from gigaam_app.engine import Segment
from tests.test_controller import app, finish, last, media, speaker_jobs  # noqa: F401  (fixtures)

TURNS = [(0.0, 3.0, 0), (3.0, 6.0, 1), (6.0, 99.0, 2)]


def line(start, count):
    words = [Word(start=start + i * 0.5, end=start + i * 0.5 + 0.4, text=f"w{start:.0f}_{i}", confidence=1.0)
             for i in range(count)]
    return Segment(start=start, end=words[-1].end, text=" ".join(word.text for word in words), words=words)


@pytest.fixture(autouse=True)
def speaker_models(app, monkeypatch, tmp_path):  # noqa: F811
    """The speaker models count as downloaded."""
    monkeypatch.setattr(catalog, "installed_folder", lambda info: tmp_path)


@pytest.fixture
def item(app, media):  # noqa: F811
    """A finished file: three lines, three speakers."""
    app.set_settings({"outputs": ["txt", "json", "llm"]})
    app.add_files([str(media[0])])
    finish(app, media[0], [line(1.0, 6), line(5.0, 5), line(9.0, 4)], formats=("txt", "json", "llm"))
    found = app.files[0]
    search(app, found)
    return found


def search(app, item, turns=TURNS):  # noqa: F811
    app.find_speakers(item.id)
    app.handle(("diarize_result", speaker_jobs(app)[-1][1], turns, None))


def state(item):
    """Everything an undo must put back."""
    return copy.deepcopy(([(s.text, [vars(w) for w in s.words]) for s in item.segments],
                          item.result.speakers, item.result.speakers_found))


def files(item):
    return {name: path.read_text(encoding="utf-8") for name, path in item.written.items()}


def offer(item, position, count, text="x"):
    fix.add_suggestion(item.segments, position, count, [Word(1.0, 1.2, text, 0.9)], "Whisper")


def test_a_merge_is_undone_in_the_text_the_files_and_the_window(app, item):  # noqa: F811
    before, saved = state(item), files(item)
    assert set(saved) == {"txt", "json", "llm"} and "Говорящий 1" in saved["txt"]
    app.merge_speakers(item.id, 0, 1)
    after = state(item)
    assert after != before and app._file_view(item)["undo"] == "объединение говорящих"
    assert app.undo(item.id) == "объединение говорящих"
    assert state(item) == before and files(item) == saved
    assert last(app.sent, "file")["undo"] is None and last(app.sent, "file")["redo"] == "объединение говорящих"
    assert app.redo(item.id) and state(item) == after
    assert app.redo(item.id) is None


def test_the_first_speaker_search_is_not_undone_but_a_later_one_is(app, item):  # noqa: F811
    assert app.undo(item.id) is None
    app.set_words_speaker(item.id, [0, 0], [0, 2], 2)
    corrected = state(item)
    search(app, item, [(0.0, 99.0, 0)])
    assert item.result.speakers == ["Говорящий 1"]
    assert app.undo(item.id) == "новое определение говорящих" and state(item) == corrected


@pytest.mark.parametrize("first, last", [([0, 1], [0, 3]), ([0, 4], [1, 2]), ([0, 5], [1, 4])])
def test_a_text_fix_made_before_the_speakers_were_found(app, media, first, last):  # noqa: F811
    lines = [line(1.0, 6), line(5.0, 5), line(9.0, 4)]
    app.add_files([str(media[0]), str(media[1])])
    finish(app, media[0], lines)
    finish(app, media[1], lines)
    fixed, plain = app.files[:2]
    app.apply_fix(fixed.id, first, last, "новое")
    search(app, fixed)
    search(app, plain)
    found = state(fixed)
    app.undo(fixed.id)
    assert state(fixed) == state(plain)   # as if the fix had never been made
    app.redo(fixed.id)
    assert state(fixed) == found


def test_a_fix_that_replaced_every_word_of_a_speaker(app, media):  # noqa: F811
    # The search numbers only speakers with words in the text, so one whose words were all
    # replaced before it has no number: the words come back under the nearest speaker.
    app.add_files([str(media[0])])
    finish(app, media[0], [line(1.0, 6), line(5.0, 5), line(9.0, 4)])
    item = app.files[0]
    before = [segment.text for segment in item.segments]
    app.apply_fix(item.id, [0, 0], [1, 4], "новое")
    search(app, item)
    app.undo(item.id)
    assert [segment.text for segment in item.segments] == before
    assert all(w.speaker in range(len(item.result.speakers)) for s in item.segments for w in s.words)


def test_a_fix_taken_back_before_the_speakers_were_found(app, media):  # noqa: F811
    app.add_files([str(media[0])])
    finish(app, media[0], [line(1.0, 6)])
    item = app.files[0]
    app.apply_fix(item.id, [0, 4], [0, 5], "новое")
    app.undo(item.id)
    search(app, item)
    app.redo(item.id)
    assert [w.speaker for w in item.segments[0].words] == [0, 0, 0, 0, 1]


def test_an_offer_left_and_found_again_is_not_there_twice(app, item):  # noqa: F811
    offer(item, (0, 1), 1, "same")
    app.leave_suggestion(item.id, [0, 1], 0)
    fix.add_suggestion(item.segments, (0, 1), 1, [Word(1.0, 1.2, "Same", 0.9)], "CTC")
    app.undo(item.id)
    [only] = item.segments[0].words[1].suggestions
    assert only["models"] == ["Whisper", "CTC"]


def test_an_offer_found_between_two_left_by_one_click_stays(app, item):  # noqa: F811
    offer(item, (0, 1), 1, "a"), offer(item, (0, 1), 1, "b")
    app.leave_suggestion(item.id, [0, 1], 1)
    offer(item, (0, 1), 1, "c")
    app.leave_suggestion(item.id, [0, 1], 0, True)
    app.undo(item.id)
    assert [o["words"][0][2] for o in item.segments[0].words[1].suggestions] == ["a", "b", "c"]


def test_an_undo_during_the_writing_of_a_new_file_reaches_it(app, item, monkeypatch):  # noqa: F811
    app.rename_speaker(item.id, 0, "Анна")
    real, undone = controller.write_outputs, []

    def slow(result, formats, **options):
        paths = real(result, formats, **options)
        if formats == ["md"] and not undone:
            undone.append(threading.Thread(target=app.undo, args=(item.id,)))
            undone[0].start()
            undone[0].join(0.3)   # without the lock the undo would end here
        return paths
    monkeypatch.setattr(controller, "write_outputs", slow)
    assert app.create_output(item.id, "md")
    undone[0].join(5)
    assert item.result.speakers[0] == "Говорящий 1" and "Анна" not in files(item)["md"]


def test_one_undo_for_all_offers_left_by_one_click(app, item):  # noqa: F811
    offer(item, (0, 1), 1), offer(item, (0, 1), 1, "y"), offer(item, (0, 0), 2)
    before = state(item)
    app.leave_suggestion(item.id, [0, 1], 1)
    app.leave_suggestion(item.id, [0, 1], 0, True)
    app.leave_suggestion(item.id, [0, 0], 0, True)
    after = state(item)
    assert app.undo(item.id) == "отказ от вариантов" and state(item) == before
    assert app.undo(item.id) is None
    assert app.redo(item.id) and state(item) == after


def test_offers_found_after_a_change_stay_when_they_still_fit(app, item):  # noqa: F811
    offer(item, (0, 2), 3, "reaches")
    app.apply_fix(item.id, [0, 3], [0, 3], "a b")   # drops the offer that reached into it
    assert item.segments[0].words[2].suggestions is None
    offer(item, (0, 2), 2, "stale"), offer(item, (0, 2), 1, "fits"), offer(item, (1, 0), 1, "far")
    app.undo(item.id)
    texts = [[w[2] for w in o["words"]] for o in item.segments[0].words[2].suggestions]
    assert texts == [["reaches"], ["fits"]]
    assert item.segments[1].words[0].suggestions


def test_a_change_that_fails_leaves_the_text_alone(app, item, monkeypatch):  # noqa: F811
    before = state(item)

    def broken(segments, first, last, words):
        segments[0].words.pop()
        segments[0].words[0].speaker = 7
        raise RuntimeError("stop")
    monkeypatch.setattr(fix, "replace_words", broken)
    with pytest.raises(RuntimeError):
        app.apply_fix(item.id, [0, 0], [0, 0], "x")
    assert state(item) == before and app.undo(item.id) is None


def test_recognising_again_forgets_the_changes(app, item):  # noqa: F811
    app.rename_speaker(item.id, 0, "Анна")
    app.retry(item.id)
    assert app.undo(item.id) is None


def random_change(rng, app, item):  # noqa: F811
    """One change as the window makes it; False when it did not apply to this text."""
    line_index = rng.randrange(3)
    words = item.segments[line_index].words
    if not words:
        return False
    a = rng.randrange(len(words))
    b = rng.randrange(a, len(words))
    names = item.result.speakers
    kind = rng.randrange(7)
    try:
        if kind == 0:
            return app.apply_fix(item.id, [line_index, a], [line_index, b], " ".join("ab"[: rng.randint(1, 2)]))
        if kind == 1 and line_index < 2 and item.segments[line_index + 1].words:
            return app.apply_fix(item.id, [line_index, a], [line_index + 1, 0], "через строку")
        if kind == 2:
            return app.merge_speakers(item.id, rng.randrange(len(names)), rng.randrange(len(names)))
        if kind == 3:
            return app.set_words_speaker(item.id, [line_index, a], [line_index, b],
                                         rng.choice([None, *range(len(names))]))
        if kind == 4:
            return app.rename_speaker(item.id, rng.randrange(len(names)), f"Имя {rng.random():.6f}")
        if kind == 5 and words[a].suggestions:
            return rng.choice([app.take_suggestion, app.leave_suggestion])(item.id, [line_index, a], 0)
        if kind == 6 and rng.random() < 0.3:
            cut = rng.uniform(1, 9)
            search(app, item, [(0.0, cut, 0), (cut, 99.0, 1)])
            return True
    except ValueError:
        pass
    return False


@pytest.mark.parametrize("seed", range(25))
def test_any_changes_are_undone_and_made_again_exactly(app, item, seed):  # noqa: F811
    rng = random.Random(seed)
    for _ in range(8):
        index = rng.randrange(3)
        offer(item, (index, rng.randrange(len(item.segments[index].words))), rng.randint(1, 3), f"o{rng.random():.4f}")
    states = [state(item)]
    for _ in range(60):
        depth = len(item.changes.made)
        random_change(rng, app, item)
        if len(item.changes.made) > depth:
            states.append(state(item))
        assert state(item) == states[-1]
        if rng.random() < 0.2:   # some back and forth on the way
            steps = rng.randint(1, 4)
            done = sum(app.undo(item.id) is not None for _ in range(steps))
            assert state(item) == states[-1 - done]
            again = rng.randint(0, done)
            for _ in range(again):
                assert app.redo(item.id)
            del states[len(states) - (done - again):]
            if done != again:
                item.changes.taken_back.clear()
            assert state(item) == states[-1]
    assert len(states) > 8
    for expected in reversed(states[:-1]):
        assert app.undo(item.id) and state(item) == expected
    assert app.undo(item.id) is None
    for expected in states[1:]:
        assert app.redo(item.id) and state(item) == expected
    saved = json.loads(item.written["json"].read_text(encoding="utf-8"))
    assert [w["speaker"] for s in saved["segments"] for w in s["words"]] == [
        w.speaker for s in item.segments for w in s.words]
