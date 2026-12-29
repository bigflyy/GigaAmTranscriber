"""Helpers of the pywebview window (gigaam_app/window.py) that run without opening it."""

import json
import re
import sys
import time

import pytest

from gigaam_app import window


def test_page_is_self_contained():
    html = window.page_html()
    assert "<style>" in html and "<script>" in html
    assert 'href="app.css"' not in html and 'src="app.js"' not in html
    # No network: nothing is loaded from outside the page.
    assert not re.search(r"""(src|href)=["']?(https?:)?//""", html)
    assert "@import" not in html


def test_forced_theme_reaches_page_and_background(monkeypatch):
    monkeypatch.setenv("GIGAAM_THEME", "dark")
    assert window.system_theme() == "dark"
    assert '<html lang="ru" data-theme="dark">' in window.page_html()
    monkeypatch.setenv("GIGAAM_THEME", "light")
    assert window.system_theme() == "light"


def test_background_colours_match_the_css():
    css = (window.WEB_DIR / "app.css").read_text(encoding="utf-8")
    light = re.search(r":root \{[^}]*--bg: (#[0-9a-f]{6})", css).group(1)
    dark = re.search(r':root\[data-theme="dark"\] \{[^}]*--bg: (#[0-9a-f]{6})', css).group(1)
    assert window.BACKGROUND == {"light": light, "dark": dark}


def test_missing_runtime_message(monkeypatch):
    monkeypatch.setenv("GIGAAM_PRETEND_NO_WEBVIEW", "1")
    text, link = window.missing_runtime()
    if sys.platform == "win32":
        assert "WebView2" in text and link == window.WEBVIEW2_URL
    else:
        assert "WebKitGTK" in text and "gir1.2-webkit2-4.1" in text and link is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows registry")
def test_webview2_is_found_on_this_machine():
    # The development and test machines have WebView2; a missing one is covered above.
    assert window.webview2_version()
    assert window.missing_runtime() is None


def test_pushed_messages_are_ascii():
    """pywebview on GTK cuts non-ASCII scripts short, so the sender must escape them."""
    sent = []

    class FakeWindow:
        def evaluate_js(self, script):
            sent.append(script)

    import queue
    outbox = queue.Queue()
    sender = window.Sender(FakeWindow(), outbox)
    outbox.put({"seq": 1, "kind": "notice", "data": {"text": "Текст скопирован"}})
    outbox.put(None)
    sender.run()
    assert sent and sent[0].isascii()
    payload = sent[0][sent[0].index("receive(") + len("receive("):-1]
    assert json.loads(payload)["data"]["text"] == "Текст скопирован"


def test_api_exposes_only_page_methods():
    """pywebview exposes every public attribute of js_api to the page."""
    public = {name for name in dir(window.Api) if not name.startswith("_")}
    assert public == {"ready", "pick_files", "add_files", "remove", "cancel", "retry", "segments", "copy_text",
                      "open_output", "create_output", "set_subtitles_without_punctuation", "show_folder", "set_settings", "reset_settings",
                      "download", "decline_download", "cancel_download", "close_anyway", "clip", "audio", "reread", "apply_fix",
                      "find_suggestions", "take_suggestion", "leave_suggestion", "cancel_suggestions",
                      "find_speakers", "cancel_speakers", "rename_speaker", "set_words_speaker", "merge_speakers",
                      "undo", "redo", "voice", "rename_file", "share_info", "share_file", "cancel_share",
                      "show_shared"}
    api = window.Api(controller=object())
    assert all(name.startswith("_") for name in vars(api))


def test_page_calls_only_existing_api_methods():
    script = (window.WEB_DIR / "app.js").read_text(encoding="utf-8")
    called = set(re.findall(r"call\('(\w+)'", script))
    assert called and called <= {name for name in dir(window.Api) if not name.startswith("_")}


def test_window_icon_files():
    """The icon the window loads exists, and the .ico holds every size Windows asks for
    (tools/make_icon.py writes them; the 16-32 px ones are hand-drawn)."""
    import struct

    assert window.ICON.is_file()
    icons = window.ICON.parent
    assert (icons / "gigaam.png").is_file() and (icons / "gigaam.svg").is_file()
    data = (icons / "gigaam.ico").read_bytes()
    reserved, kind, count = struct.unpack_from("<HHH", data, 0)
    assert (reserved, kind) == (0, 1)
    # Each directory entry starts with width and height bytes; 0 means 256.
    sizes = sorted((data[6 + 16 * i] or 256) for i in range(count))
    assert sizes == [16, 20, 24, 32, 40, 48, 64, 128, 256]


@pytest.mark.skipif(sys.platform != "win32", reason="NTFS streams are Windows only")
def test_download_marks_are_removed_from_dotnet_libraries(tmp_path):
    """A zip extracted by Explorer marks every file; .NET then refuses pythonnet (v0.8.0 bug)."""
    marked = [tmp_path / "pythonnet" / "runtime" / "Python.Runtime.dll",
              tmp_path / "clr_loader" / "ffi" / "dlls" / "amd64" / "ClrLoader.dll",
              tmp_path / "webview" / "lib" / "Microsoft.Web.WebView2.Core.dll"]
    other = tmp_path / "numpy" / "other.dll"  # outside the .NET folders: left alone
    for library in marked + [other]:
        library.parent.mkdir(parents=True, exist_ok=True)
        library.write_bytes(b"MZ")
        with open(str(library) + ":Zone.Identifier", "w") as stream:
            stream.write("[ZoneTransfer]\nZoneId=3\n")
    unmarked = tmp_path / "webview" / "lib" / "Microsoft.Web.WebView2.WinForms.dll"
    unmarked.write_bytes(b"MZ")

    assert window.clear_download_marks(tmp_path) == []
    for library in marked + [unmarked]:
        assert library.exists() and not (tmp_path / (str(library) + ":Zone.Identifier")).exists()
    assert (tmp_path / (str(other) + ":Zone.Identifier")).exists()


def test_download_marks_skipped_outside_the_frozen_build():
    assert window.clear_download_marks() == []


def fake_library(root):
    library = root / "pythonnet" / "runtime" / "Python.Runtime.dll"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"MZ")
    return library


def test_mark_removed_by_someone_else_counts_as_removed(tmp_path, monkeypatch):
    """v0.9.1: the mark was there when checked and gone when removed -> false "blocked" message."""
    fake_library(tmp_path)
    monkeypatch.setattr(window.os.path, "exists", lambda path: path.endswith(window.DOWNLOAD_MARK))

    def gone(path):
        raise FileNotFoundError(2, "The system cannot find the file specified", path)
    monkeypatch.setattr(window.os, "remove", gone)
    assert window.clear_download_marks(tmp_path) == []
    assert window.MARKS_SEEN == {"found": 1, "gone_meanwhile": 1}


def test_mark_held_for_a_moment_is_tried_again(tmp_path, monkeypatch):
    fake_library(tmp_path)
    monkeypatch.setattr(window.os.path, "exists", lambda path: path.endswith(window.DOWNLOAD_MARK))
    monkeypatch.setattr(window.time, "sleep", lambda seconds: None)
    calls = []

    def busy_twice(path):
        calls.append(path)
        if len(calls) <= 2:
            raise PermissionError(32, "The process cannot access the file", path)
    monkeypatch.setattr(window.os, "remove", busy_twice)
    assert window.clear_download_marks(tmp_path) == []
    assert len(calls) == 3


def test_marks_that_stay_are_reported_within_one_time_limit(tmp_path, monkeypatch):
    """A folder blocked for good (read-only, Program Files) delays the start by at most
    MARK_RETRY_SECONDS in all, not per library."""
    library = fake_library(tmp_path)
    other = tmp_path / "clr_loader" / "ClrLoader.dll"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"MZ")
    monkeypatch.setattr(window, "MARK_RETRY_SECONDS", 0.3)
    monkeypatch.setattr(window, "MARK_RETRY_STEP", 0.05)
    monkeypatch.setattr(window.os.path, "exists", lambda path: path.endswith(window.DOWNLOAD_MARK))
    calls = []

    def denied(path):
        calls.append(path)
        raise PermissionError(5, "Access is denied", path)
    monkeypatch.setattr(window.os, "remove", denied)
    started = time.monotonic()
    blocked = window.clear_download_marks(tmp_path)
    assert time.monotonic() - started < 0.55
    assert [path for path, _ in blocked] == [library, other]
    assert all(error.startswith("PermissionError") and "Access is denied" in error for _, error in blocked)
    assert len(calls) > 2  # tried again before giving up
    assert "Python.Runtime.dll" in window.blocked_files_message(blocked)[0]


@pytest.mark.skipif(sys.platform != "win32", reason=".NET libraries load on Windows only")
def test_dotnet_probe_loads_the_real_libraries():
    """The probe runs for real (its own process, so .NET stays out of the test process):
    it must say None on a healthy install, or every start with a stuck mark shows the box."""
    import subprocess
    from pathlib import Path
    repository = str(Path(window.__file__).resolve().parents[1])
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "from gigaam_app.window import dotnet_load_error; print(dotnet_load_error())")
    result = subprocess.run([sys.executable, "-I", "-c", code, repository],
                            capture_output=True, text=True, timeout=120)
    assert result.stdout.strip() == "None", result.stdout + result.stderr


class Started(Exception):
    """Raised by the fake worker: main() got past the start checks."""


def start_main(tmp_path, monkeypatch, load_error):
    """Run main() with one mark that stayed; returns (exit code or "started", messages shown)."""
    monkeypatch.setenv("GIGAAM_DOWNLOADS", str(tmp_path / "models"))
    monkeypatch.setattr(window, "missing_runtime", lambda: None)
    monkeypatch.setattr(window, "clear_download_marks",
                        lambda: [(tmp_path / "ClrLoader.dll", "PermissionError: Access is denied")])
    monkeypatch.setattr(window, "dotnet_load_error", lambda: load_error)
    monkeypatch.setattr(window, "MARKS_SEEN", {"found": 3, "gone_meanwhile": 0})
    shown = []
    monkeypatch.setattr(window, "show_native_message", lambda text, link: shown.append(text))

    def worker(events):
        raise Started
    monkeypatch.setattr(window, "WorkerProcess", worker)
    try:
        return window.main([]), shown
    except Started:
        return "started", shown


def test_window_still_starts_when_dotnet_loads_despite_a_mark(tmp_path, monkeypatch):
    result, shown = start_main(tmp_path, monkeypatch, load_error=None)
    assert result == "started" and shown == []
    log = (tmp_path / "startup.log").read_text(encoding="utf-8")
    assert "mark stayed on ClrLoader.dll: PermissionError" in log and "loaded anyway" in log
    assert "download marks on 3 .NET libraries, 0 gone while removing, 1 stayed" in log


def test_blocked_message_when_dotnet_refuses_the_libraries(tmp_path, monkeypatch):
    result, shown = start_main(tmp_path, monkeypatch, load_error="FileLoadException: 0x80131515")
    assert result == 1 and len(shown) == 1 and "ClrLoader.dll" in shown[0]
    assert "FileLoadException" in (tmp_path / "startup.log").read_text(encoding="utf-8")


RACE_CHILD = r'''
import os, sys
sys.path.insert(0, sys.argv[3])
from gigaam_app.window import clear_download_marks
print("ready", flush=True)  # imported: the parent releases both copies together
while not os.path.exists(sys.argv[2]):
    pass
print(len(clear_download_marks(sys.argv[1])), flush=True)
'''


@pytest.mark.skipif(sys.platform != "win32", reason="NTFS streams are Windows only")
def test_two_copies_starting_together_both_clear_the_marks(tmp_path):
    """Two copies started at once on a freshly unpacked folder: before the fix, in 15 of 20
    tries at least one of them reported blocked files and quit."""
    import subprocess
    from pathlib import Path
    root = tmp_path / "internal"
    libraries = [root / folder / f"lib{index}.dll" for folder in window.DOTNET_DIRS for index in range(4)]
    for library in libraries:
        library.parent.mkdir(parents=True, exist_ok=True)
        library.write_bytes(b"MZ")
    repository = str(Path(window.__file__).resolve().parents[1])
    for trial in range(5):
        for library in libraries:
            with open(str(library) + window.DOWNLOAD_MARK, "w") as stream:
                stream.write("[ZoneTransfer]\nZoneId=3\n")
        go = tmp_path / f"go{trial}"
        copies = [subprocess.Popen([sys.executable, "-I", "-c", RACE_CHILD, str(root), str(go), repository],
                                   stdout=subprocess.PIPE, text=True) for _ in range(2)]
        assert [copy.stdout.readline().strip() for copy in copies] == ["ready", "ready"]
        go.touch()
        assert [copy.communicate(timeout=60)[0].strip() for copy in copies] == ["0", "0"]
        assert not any(Path(str(library) + window.DOWNLOAD_MARK).exists() for library in libraries)
