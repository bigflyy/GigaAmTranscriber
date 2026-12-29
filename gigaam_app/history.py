"""The window's list of transcribed files, kept between sessions.

Each finished file is one JSON file in the history folder (paths.history_dir()):
where the audio was, how it ended, which transcript files were written, and the
whole transcript with word times, so the text shows and more formats can be
written after a restart without recognising the file again. Removing a file from
the list deletes its entry here, never the transcript files beside the audio. The sound of
a recording received as a .transcript file (share.py) lies here too, as KEY.opus.

Files are read once at start-up. A damaged entry is skipped, not fatal.
"""

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import tempfile
import time
import uuid

from .engine import Segment, Transcript, Word
from .paths import replace_file

VERSION = 1
SOUND_SUFFIX = ".opus"
LOST_AFTER = 24 * 3600  # seconds: a younger sound without an entry may be another window's import
KEY = re.compile(r"[0-9a-f]{32}")


@dataclass
class Entry:
    """One remembered file. key is the entry's file name without .json."""
    key: str
    path: Path
    state: str                    # "done" or "cancelled"
    transcript: Transcript
    written: dict = field(default_factory=dict)   # format -> Path
    duration: float = None
    elapsed: float = 0.0
    speech_seconds: float = None
    saved_at: float = 0.0         # time.time() of the last save; orders the list
    title: str = ""               # the name the user gave it in the window; empty: the file's name
    received: str = ""            # share.Shared.digest of a recording received as a file, else empty
    sound: Path = None            # the unpacked sound of a received recording


def new_key():
    return uuid.uuid4().hex


def _transcript_from(data):
    segments = [Segment(start=s["start"], end=s["end"], text=s["text"],
                        words=[Word(**word) for word in s.get("words", [])])
                for s in data.get("segments", [])]
    return Transcript(**{**data, "segments": segments})


class History:
    def __init__(self, folder):
        self.folder = Path(folder)

    def load(self):
        """All readable entries, oldest first."""
        entries = []
        if not self.folder.is_dir():
            return entries
        for path in self.folder.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("version") != VERSION:
                    continue
                entries.append(Entry(
                    key=path.stem, path=Path(data["path"]), state=data["state"],
                    transcript=_transcript_from(data["transcript"]),
                    written={fmt: Path(value) for fmt, value in data.get("written", {}).items()},
                    duration=data.get("duration"), elapsed=data.get("elapsed", 0.0),
                    speech_seconds=data.get("speech_seconds"), saved_at=data.get("saved_at", 0.0),
                    title=data.get("title", ""), received=data.get("received", ""),
                    sound=self.folder / Path(data["sound"]).name if data.get("sound") else None))
            except (OSError, ValueError, KeyError, TypeError):
                continue  # a damaged or foreign file: leave it, show the rest
        self._delete_lost_sounds()
        entries.sort(key=lambda entry: entry.saved_at)
        return entries

    def save(self, entry):
        """Write one entry atomically. Raises OSError if the folder cannot be written."""
        if not entry.saved_at:
            entry.saved_at = time.time()
        data = {
            "version": VERSION, "path": str(entry.path), "state": entry.state,
            "written": {fmt: str(path) for fmt, path in entry.written.items()},
            "duration": entry.duration, "elapsed": entry.elapsed, "speech_seconds": entry.speech_seconds,
            "saved_at": entry.saved_at, "title": entry.title, "received": entry.received,
            "sound": entry.sound.name if entry.sound else None, "transcript": asdict(entry.transcript),
        }
        self.folder.mkdir(parents=True, exist_ok=True)
        target = self.folder / f"{entry.key}.json"
        handle, temporary = tempfile.mkstemp(dir=self.folder, prefix=target.name + ".", suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(data, stream, ensure_ascii=False)
            replace_file(temporary, target)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def delete(self, key):
        (self.folder / f"{key}.json").unlink(missing_ok=True)
        self._delete_sound(key)

    def sound_path(self, key):
        """Where the sound of a received recording goes."""
        return self.folder / f"{key}{SOUND_SUFFIX}"

    def _delete_sound(self, key):
        try:
            self.sound_path(key).unlink(missing_ok=True)
        except OSError:
            pass  # Windows: still open in the player; a later start deletes it

    def _delete_lost_sounds(self):
        """Sounds whose entry is gone: deleted while they were playing, or a crash while importing."""
        for path in self.folder.glob("*" + SOUND_SUFFIX):
            try:
                lost = KEY.fullmatch(path.stem) and not (self.folder / f"{path.stem}.json").exists() \
                    and time.time() - path.stat().st_mtime > LOST_AFTER
            except OSError:
                continue
            if lost:
                self._delete_sound(path.stem)
