"""A finished recording as one .transcript file (gigaam_app/share.py) and renaming in the window."""

import json
import os
import shutil
import subprocess
import threading
import time
import zipfile

import pytest

from gigaam_app import audio, share
from gigaam_app.asr import Word
from gigaam_app.engine import Segment, Transcript
from gigaam_app.history import History
from tests.test_controller import app, finish, last, media  # noqa: F401  (fixtures)


OGG = b"OggS" + bytes(22) + b"\x01\x13OpusHead" + bytes(100)


def transcript(source="/home/sender/secret/talk.m4a"):
    offers = [{"models": ["Whisper"], "count": 1, "words": [[1.0, 1.4, "Hi", 0.9]]}]
    words = [Word(1.0, 1.4, "Привет", 0.5, offers, 0), Word(1.5, 2.0, "всем.", None, None, 1)]
    return Transcript(source=source, model="v4-RNNT", device="CPU", audio_seconds=3.0, speech_seconds=1.0,
                      segments=[Segment(1.0, 2.0, "Привет всем.", words)], speakers=["Анна", "Борис"],
                      speakers_found=2)


def shared(path, sound=None, change=None):
    data = json.loads(share.text_data("Встреча", "done", 3.0, transcript()))
    if change:
        change(data)
    share.write(path, json.dumps(data).encode(), sound)
    return path


def test_the_text_comes_back_whole_without_the_senders_folders(tmp_path):
    path = shared(tmp_path / "a.transcript")
    with zipfile.ZipFile(path) as archive:
        assert b"secret" not in archive.read(share.TEXT)
    found = share.read(path)
    assert (found.name, found.state, found.duration, found.sound) == ("Встреча", "done", 3.0, None)
    assert found.transcript == transcript(source="")


def word(data):
    return data["transcript"]["segments"][0]["words"][0]


@pytest.mark.parametrize("change", [
    lambda d: word(d).update(start=float("nan")),
    lambda d: word(d).update(end=-1),
    lambda d: word(d).update(speaker=7),
    lambda d: word(d).update(text=["x"]),
    lambda d: word(d).update(text="\ud800"),
    lambda d: word(d).update(confidence=5),
    lambda d: d["transcript"].update(segments=[]),
    lambda d: d.update(state="running"),
    lambda d: d.update(version=99),
    lambda d: d.update(format="other"),
    lambda d: d.pop("transcript"),
])
def test_a_file_with_wrong_values_is_refused(tmp_path, change):
    with pytest.raises(share.ShareError):
        share.read(shared(tmp_path / "a.transcript", change=change))


def test_what_is_not_an_archive_is_refused(tmp_path):
    path = tmp_path / "a.transcript"
    for content in (b"", b"PK\x03\x04 cut", b"text"):
        path.write_bytes(content)
        with pytest.raises(share.ShareError):
            share.read(path)


@pytest.mark.parametrize("content", [
    b"#EXTM3U\nfile:///etc/passwd\n",
    b"ID3\x04\0\0\0\0\0\0ffconcat version 1.0\nfile other.m4a\n",   # ffmpeg skips an empty tag
])
def test_a_playlist_in_place_of_the_sound_is_refused(tmp_path, content):
    fake = tmp_path / "x.opus"
    fake.write_bytes(content)
    path = shared(tmp_path / "a.transcript", fake)
    with pytest.raises(share.ShareError):
        share.unpack_sound(path, "sound.opus", tmp_path / "out" / "s.opus")
    assert not list((tmp_path / "out").iterdir())


def test_the_file_dialogs_accept_the_filters():
    """pywebview raises for anything but letters and spaces before the bracket."""
    from webview.util import parse_file_type
    from gigaam_app.controller import FILE_DIALOG_TYPES
    assert "*.transcript" in parse_file_type(FILE_DIALOG_TYPES[0])[1]
    assert parse_file_type(f"Запись с текстом (*{share.SUFFIX})")[1] == "*.transcript"


def test_an_existing_file_is_never_replaced(tmp_path):
    path = tmp_path / "Встреча 12.12.transcript"
    assert share.free_path(path) == path
    path.write_bytes(b"x")
    assert share.free_path(path).name == "Встреча 12.12 (2).transcript"


def test_file_names_work_on_windows():
    assert share.file_name('a/b: "c"?') == "a_b_ _c__.transcript"
    assert share.file_name("CON") == "_CON.transcript"
    assert share.file_name(" .. ") == "recording.transcript"
    assert len(share.file_name("я" * 300).encode()) < 255


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_recording_goes_out_and_comes_in_with_its_sound(app, tmp_path):  # noqa: F811
    app.history = History(tmp_path / "history")
    source = tmp_path / "talk.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=3", str(source)], check=True)
    app.add_files([str(source)])
    item = app.files[0]
    finish(app, source, transcript().segments)
    item.result.speakers = ["Анна", "Борис"]
    target = tmp_path / "out.transcript"
    app.share_file(item.id, target, "Встреча", True)
    end = time.time() + 20
    while app.sharing is not None and time.time() < end:
        time.sleep(0.02)
    assert target.is_file()

    assert app.add_files([str(target)]) == 1
    got = app.files[-1]
    assert got is not item and got.name == "Встреча" and got.sound.is_file()
    assert got.segments == item.segments and got.result.speakers == ["Анна", "Борис"]
    app.add_files([str(target)])                 # the same file again: the one in the list
    assert len(app.files) == 2
    kept = next(entry for entry in app.history.load() if entry.received)
    assert (kept.title, kept.sound) == ("Встреча", got.sound)
    app.remove(got.id)
    assert not got.sound.exists()


def test_a_recording_without_sound_offers_nothing_that_listens(app, tmp_path):  # noqa: F811
    path = shared(tmp_path / "a.transcript")
    assert app.add_files([str(path)]) == 1
    item = app.files[0]
    view = app._file_view(item)
    assert not view["sound"] and not view["can_retry"] and not view["suggest"]["can_find"]
    assert not view["speakers"]["can_find"] and app.audio(item.id) is None
    for call in (lambda: app.voice(item.id, 0), lambda: app.find_speakers(item.id),
                 lambda: app.reread(item.id, (0, 0), (0, 1))):
        with pytest.raises(ValueError):
            call()
    app.rename_speaker(item.id, 0, "Аня")
    assert item.result.speakers[0] == "Аня" and app.undo(item.id)
    app.create_output(item.id, "txt")
    assert (tmp_path / "a (получено)-transcript.txt").is_file()


def test_the_users_own_transcript_is_never_replaced(app, tmp_path):  # noqa: F811
    own = [tmp_path / "talk-transcript.txt", tmp_path / "talk (получено)-transcript.txt"]
    for path in own:
        path.write_text("mine", encoding="utf-8")
    app.add_files([str(shared(tmp_path / "talk.transcript"))])
    item = app.files[0]
    app.create_output(item.id, "txt")
    app.rename_speaker(item.id, 0, "Аня")
    assert [path.read_text(encoding="utf-8") for path in own] == ["mine", "mine"]
    assert "Аня" in (tmp_path / "talk (получено 2)-transcript.txt").read_text(encoding="utf-8")
    late = tmp_path / "talk (получено 2)-transcript.srt"
    late.write_text("mine", encoding="utf-8")
    assert not app.create_output(item.id, "srt") and late.read_text(encoding="utf-8") == "mine"


def test_more_text_than_any_recording_has_is_refused(tmp_path, monkeypatch):
    path = shared(tmp_path / "a.transcript")      # 1 line, 2 words, 1 offer of 1 word: 5 pieces
    monkeypatch.setattr(share, "MAX_PIECES", 5)
    assert share.read(path)
    monkeypatch.setattr(share, "MAX_PIECES", 4)
    with pytest.raises(share.ShareError):
        share.read(path)


def test_ffmpeg_reads_a_received_sound_only_as_ogg(tmp_path, monkeypatch):
    monkeypatch.setenv("GIGAAM_HISTORY", str(tmp_path))
    assert audio.input_arguments(tmp_path / "a.opus")[:2] == ["-format_whitelist", "ogg"]
    assert audio.input_arguments("/elsewhere/a.opus") == ["-i", "/elsewhere/a.opus"]


def test_a_file_the_app_was_started_with_opens_as_a_recording(app, tmp_path):  # noqa: F811
    app.ready_called, app.initial_files = False, [str(shared(tmp_path / "a.transcript"))]
    app.ready()
    end = time.time() + 5
    while not app.files and time.time() < end:
        time.sleep(0.02)
    assert app.files[0].state == "done" and app.running is None


def test_stopping_while_the_file_is_written_leaves_nothing(tmp_path):
    sound = tmp_path / "x.opus"
    sound.write_bytes(OGG + bytes(3 * 1024 ** 2))
    asked = []
    with pytest.raises(share.Stopped):
        share.write(tmp_path / "out.transcript", b"{}", sound, stop=lambda: asked.append(1) or len(asked) > 1)
    assert [path.name for path in tmp_path.iterdir()] == ["x.opus"]


def test_a_second_window_leaves_a_fresh_sound_alone(tmp_path):
    history = History(tmp_path)
    fresh, old = history.sound_path("a" * 32), history.sound_path("b" * 32)
    for path in (fresh, old, tmp_path / "mine.opus"):
        path.write_bytes(OGG)
        os.utime(path, (time.time() - 90_000,) * 2)
    os.utime(fresh)
    history.load()
    assert fresh.exists() and not old.exists() and (tmp_path / "mine.opus").exists()


def test_a_file_dropped_twice_at_once_comes_in_once(app, tmp_path, monkeypatch):  # noqa: F811
    app.history = History(tmp_path / "history")
    sound = tmp_path / "x.opus"
    sound.write_bytes(OGG)
    path = shared(tmp_path / "a.transcript", sound)
    both, unpack = threading.Barrier(2), share.unpack_sound
    monkeypatch.setattr(share, "unpack_sound", lambda *args: (both.wait(5), unpack(*args)))
    drops = [threading.Thread(target=app.add_files, args=([str(path)],)) for _ in range(2)]
    for drop in drops:
        drop.start()
    for drop in drops:
        drop.join(10)
    assert len(app.files) == 1 and app.files[0].sound.is_file()
    assert len(list((tmp_path / "history").glob("*.opus"))) == 1


def test_the_same_text_with_sound_completes_the_one_without(app, tmp_path):  # noqa: F811
    app.history = History(tmp_path / "history")
    sound = tmp_path / "x.opus"
    sound.write_bytes(OGG)
    app.add_files([str(shared(tmp_path / "text.transcript"))])
    app.add_files([str(shared(tmp_path / "both.transcript", sound))])
    assert len(app.files) == 1 and app.files[0].sound.is_file()


def test_a_failed_import_leaves_nothing_behind(app, tmp_path):  # noqa: F811
    app.history = History(tmp_path / "history")
    fake = tmp_path / "x.opus"
    fake.write_bytes(b"#EXTM3U")
    app.add_files([str(shared(tmp_path / "a.transcript", fake))])
    assert not app.files and "a.transcript" in last(app.sent, "notice")["text"]
    assert not list((tmp_path / "history").glob("*"))


def test_a_rename_changes_the_window_only(app, media):  # noqa: F811
    app.add_files([str(media[0])])
    item = app.files[0]
    app.rename_file(item.id, "  Моя\nвстреча ")
    assert item.name == "Моя встреча" and media[0].is_file()
    app.rename_file(item.id, "")
    assert item.name == media[0].name
