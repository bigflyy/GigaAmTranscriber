"""One file to give a finished recording to somebody else (owner 2026-12-28): NAME.transcript.

It is a ZIP archive with recording.json (the text with its corrections, word times, doubts,
offers and speaker names) and, if wanted, the sound as sound.opus. It holds no folder names of the sender and no voice prints.

A file from somebody else is not trusted. read() takes only these two members, up to a size
limit, never by a name from the archive; checks every value of the text and how much there is;
and accepts only Ogg Opus as the sound, because ffmpeg looks at the content, not at the name, and
would follow a playlist to other files (audio.py also tells ffmpeg to read such a sound only as
Ogg). MP3 is not taken: a playlist can hide behind its tag.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

from . import catalog
from .asr import Word
from .engine import Segment, Transcript
from .paths import replace_file

# Not the name of a model or of this app: Whisper makes the text too, and other apps may open it (owner 2026-12-29).
SUFFIX = ".transcript"
VERSION = 1
TEXT = "recording.json"
SOUND = "sound.opus"
NAME_LENGTH = 200
MAX_TEXT = 40 * 1024 ** 2        # a 2 h recording is 1.7 MB
MAX_PIECES = 300_000             # lines, words and offered words together; 2 h: 15 000
MAX_SOUND = 4 * 1024 ** 3        # 32 kbps: 1 GB is 70 hours
MAX_SPEAKERS = 1000
KEEP_FREE = 200 * 1024 ** 2      # on the disk, after the sound is unpacked


class ShareError(ValueError):
    """The file cannot be opened; the text says why, for the user."""


@dataclass
class Shared:
    """What a shared file holds. digest tells the same recording from an edited one."""
    name: str
    state: str
    duration: float
    transcript: Transcript
    digest: str
    sound: str = None            # the archive's member with the sound, or None


def clean_name(text):
    """A recording's name on one line, without control characters."""
    return re.sub(r"\s+", " ", "".join(ch if ch.isprintable() else " " for ch in str(text))).strip()[:NAME_LENGTH]


def file_name(name):
    """The name offered for the file: characters that Windows or Linux refuse become "_"."""
    safe = re.sub(r'[<>:"/\\|?*]', "_", clean_name(name)).strip(" .")
    if re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", safe):
        safe = "_" + safe
    while len(safe.encode("utf-8")) > 200:  # 255 bytes is the limit of Linux file systems
        safe = safe[:-1].rstrip(" .")
    return (safe or "recording") + SUFFIX


def free_path(path):
    """path, or "NAME (2).transcript" and so on when such a file is there already."""
    path = Path(path)
    number, free = 1, path
    while free.exists():
        number += 1
        free = path.with_name(f"{path.stem} ({number}){path.suffix}")
    return free


# ---------------------------------------------------------------------- writing

def text_data(name, state, duration, transcript):
    """recording.json as bytes."""
    content = asdict(transcript)
    content["source"] = ""       # the sender's folders are nobody's business
    return json.dumps({"format": "transcript-recording", "version": VERSION, "name": clean_name(name),
                       "state": state, "duration": duration, "transcript": content},
                      ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class Stopped(Exception):
    """The user stopped the writing."""


def write(target, text, sound=None, stop=lambda: False):
    """Write the file in one go: until it is complete there is only a temporary one beside it.
    stop is asked between the pieces of the sound; Stopped when it says yes."""
    if len(text) > MAX_TEXT:
        raise ValueError("запись слишком длинная")
    target = Path(target)
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=".transcript-", suffix=".tmp")
    os.close(handle)
    try:
        with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
            archive.writestr(TEXT, text, zipfile.ZIP_DEFLATED)
            if sound is not None:
                with open(sound, "rb") as source, archive.open(SOUND, "w", force_zip64=True) as copy:
                    while piece := source.read(1024 * 1024):
                        if stop():
                            raise Stopped
                        copy.write(piece)
        if stop():
            raise Stopped
        if os.name != "nt":
            mask = os.umask(0)
            os.umask(mask)
            os.chmod(temporary, 0o666 & ~mask)  # mkstemp's 0600 would hide it from other users
        replace_file(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------- reading

def _number(value, low=0.0, high=1e8):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not low <= value <= high:
        raise ValueError("number")
    return float(value)


def _whole(value, low, high):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError("whole number")
    return value


def _text(value, limit=100_000):
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError("text")
    value.encode("utf-8")        # half of a surrogate pair could not be saved later
    return value


def _confidence(value):
    return None if value is None else _number(value, 0.0, 1.0)


def _count_pieces(segments):
    """ValueError when there is more text than any recording has: it would fill the memory and
    make the window hang at every start."""
    left = MAX_PIECES
    for item in segments:
        words = item.get("words") or []
        left -= 1 + len(words)
        if left < 0:
            break
        left -= sum(len(offer["words"]) + 1 for word in words for offer in word.get("suggestions") or ())
    if left < 0:
        raise ValueError("too long")


def _offer(data):
    words = [[_number(start), _number(end), _text(text, 1000), _confidence(sure)]
             for start, end, text, sure in data["words"]]
    models = [_text(model, 100) for model in data["models"]]
    if not models or not words:
        raise ValueError("offer")
    return {"models": models, "count": _whole(data["count"], 1, 1000), "words": words}


def _word(data, speakers):
    start, end = _number(data["start"]), _number(data["end"])
    if end < start:
        raise ValueError("word times")
    speaker = data.get("speaker")
    offers = [_offer(offer) for offer in data.get("suggestions") or []]
    return Word(start, end, _text(data["text"], 1000), _confidence(data.get("confidence")), offers or None,
                None if speaker is None else _whole(speaker, 0, speakers - 1))


def _transcript(data, cancelled):
    names = data.get("speakers")
    if names is not None:
        if not isinstance(names, list) or len(names) > MAX_SPEAKERS:
            raise ValueError("speakers")
        names = [clean_name(_text(name, 1000)) or f"Говорящий {index + 1}" for index, name in enumerate(names)]
    segments = []
    _count_pieces(data["segments"])
    for item in data["segments"]:
        start, end = _number(item["start"]), _number(item["end"])
        if end < start:
            raise ValueError("line times")
        segments.append(Segment(start, end, _text(item["text"]),
                                [_word(word, len(names or ())) for word in item.get("words") or []]))
    for segment in segments:     # an offer never reaches past its line
        for index, word in enumerate(segment.words):
            word.suggestions = [offer for offer in word.suggestions or []
                                if index + offer["count"] <= len(segment.words)] or None
    model = _text(data["model"], 100)
    found = data.get("speakers_found")
    return Transcript(source="", model=model if model in catalog.BY_KEY else "", device=_text(data["device"], 100),
                      audio_seconds=_number(data["audio_seconds"]), speech_seconds=_number(data["speech_seconds"]),
                      recognised_seconds=_number(data.get("recognised_seconds", 0.0)), segments=segments,
                      cancelled=cancelled, suggestions_searched=data.get("suggestions_searched") is True,
                      speakers=names, speakers_found=None if found is None else _whole(found, 0, MAX_SPEAKERS))


def read(path):
    """The recording in a shared file, without its sound (see unpack_sound); ShareError when it is
    damaged, of a newer version or not such a file at all."""
    try:
        with zipfile.ZipFile(path) as archive:
            members = {info.filename: info for info in archive.infolist()}
            if TEXT not in members or members[TEXT].file_size > MAX_TEXT:
                raise ShareError("это не файл .transcript")
            with archive.open(members[TEXT]) as stream:
                raw = stream.read(MAX_TEXT + 1)
        if len(raw) > MAX_TEXT:
            raise ShareError("это не файл .transcript")
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict) or data.get("format") != "transcript-recording":
            raise ShareError("это не файл .transcript")
        if _whole(data["version"], 1, 10 ** 6) > VERSION:
            raise ShareError("он сохранён в более новой версии программы, обновите её")
        state = data["state"]
        if state not in ("done", "cancelled"):
            raise ValueError("state")
        transcript = _transcript(data["transcript"], state == "cancelled")
        if not transcript.segments:
            raise ValueError("no text")
        duration = _number(data["duration"]) if data.get("duration") is not None else transcript.audio_seconds
        return Shared(clean_name(_text(data["name"], 10_000)) or Path(path).stem, state, duration, transcript,
                      hashlib.sha256(raw).hexdigest(), SOUND if SOUND in members else None)
    except ShareError:
        raise
    except OSError as error:
        raise ShareError(f"файл не читается ({error.strerror or error})") from error
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError, NotImplementedError, RuntimeError,
            EOFError, zipfile.BadZipFile, zipfile.LargeZipFile) as error:
        raise ShareError("файл повреждён") from error
    except Exception as error:   # zlib.error and other decoders' own types
        raise ShareError("файл повреждён") from error


def sound_start(first):
    """True when the first bytes are Ogg Opus: a page with one packet, the Opus header."""
    return first[:5] == b"OggS\0" and first[26:36] == b"\x01\x13OpusHead"


def unpack_sound(path, member, target):
    """Write the sound of a shared file to target; ShareError (and no file) when it cannot be."""
    target = Path(target)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo(member)
            if info.file_size > MAX_SOUND:
                raise ShareError("звук слишком большой")
            if info.file_size + KEEP_FREE > shutil.disk_usage(target.parent).free:
                raise ShareError("на диске мало места для звука")
            with archive.open(info) as source, open(target, "wb") as copy:
                first = source.read(256 * 1024)
                if not sound_start(first):
                    raise ShareError("звук в файле неизвестного вида")
                size = 0
                while first:
                    size += len(first)
                    if size > MAX_SOUND:
                        raise ShareError("звук слишком большой")
                    copy.write(first)
                    first = source.read(1024 * 1024)
    except ShareError:
        target.unlink(missing_ok=True)
        raise
    except Exception as error:   # damaged archive (its own check sum too), full disk
        target.unlink(missing_ok=True)
        detail = f"звук не сохранён ({error.strerror or error})" if isinstance(error, OSError) else "файл повреждён"
        raise ShareError(detail) from error
