"""A file dragged onto the window is added (Linux, a real drag with the mouse).

The app's own window and a small window that offers a file, like a file manager, share a
private Xvfb display; xdotool moves that display's mouse. A made-up "drop" event cannot
replace this: WebKitGTK describes real dragged files differently from other browsers.
"""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import wave

import pytest

from gigaam_app import window

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("xvfb-run") or not shutil.which("xdotool")
    or not importlib.util.find_spec("webview") or not window.webkitgtk_available(),
    reason="needs Linux, Xvfb, xdotool, pywebview and WebKitGTK")

SOURCE = """\
import sys, gi
gi.require_version("Gdk", "3.0")
gi.require_version("Gtk", "3.0")
from gi.repository import Gdk, Gio, Gtk
address = sys.argv[1] if "://" in sys.argv[1] else Gio.File.new_for_path(sys.argv[1]).get_uri()
window = Gtk.Window(type=Gtk.WindowType.POPUP)
window.set_default_size(100, 100)
box = Gtk.EventBox()
box.drag_source_set(Gdk.ModifierType.BUTTON1_MASK, [Gtk.TargetEntry.new("text/uri-list", 0, 0)], Gdk.DragAction.COPY)
box.connect("drag-data-get", lambda widget, context, data, info, when: data.set_uris([address]))
window.add(box)
window.show_all()
window.move(1160, 780)
print("ready", flush=True)
Gtk.main()
"""

SCRIPT = """\
import os, subprocess, sys, time
from gigaam_app import window as app

def mouse(*words):
    subprocess.run(["xdotool", *map(str, words)], check=True)

def scenario(window, controller):
    added = []
    controller.add_files = lambda paths: added.append(list(paths))
    try:
        for _ in range(100):
            if window.evaluate_js("typeof hasFiles") == "function":
                break
            time.sleep(0.1)
        time.sleep(1)  # Python's drop handler is attached right after the page has loaded
        source = subprocess.Popen([sys.executable, sys.argv[1], sys.argv[2]], stdout=subprocess.PIPE, text=True)
        if source.stdout.readline().strip() != "ready":
            raise RuntimeError("the window that offers the file did not open")
        time.sleep(0.5)
        mouse("mousemove", 1210, 830)
        time.sleep(0.3)  # the window under the mouse has to notice it first
        mouse("mousedown", 1)
        time.sleep(0.1)
        for step in range(1, 21):
            mouse("mousemove", 1210 - 30 * step, 830 - 20 * step)
            time.sleep(0.02)
        time.sleep(0.3)
        shown = window.evaluate_js("!document.getElementById('drop-overlay').hidden")
        mouse("mouseup", 1)
        time.sleep(1.5)
        source.kill()
        print("ANSWER", shown, added, window.evaluate_js("typeof hasFiles"), flush=True)
    finally:
        os._exit(0)

if __name__ == "__main__":
    app.main([], scenario=scenario)
"""


def drag(tmp_path, what):
    (tmp_path / "source.py").write_text(SOURCE, "utf-8")
    (tmp_path / "app.py").write_text(SCRIPT, "utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
           "GDK_BACKEND": "x11", "GIGAAM_CONFIG": str(tmp_path / "settings.json"),
           "GIGAAM_HISTORY": str(tmp_path / "history"), "GIGAAM_DOWNLOADS": str(tmp_path / "models"),
           "PULSE_SERVER": "unix:/nonexistent"}
    env.pop("WAYLAND_DISPLAY", None)
    done = subprocess.run(["xvfb-run", "-a", "-s", "-screen 0 1280x900x24", sys.executable, str(tmp_path / "app.py"),
                           str(tmp_path / "source.py"), what], env=env, capture_output=True, text=True, timeout=60)
    answers = [line for line in done.stdout.splitlines() if line.startswith("ANSWER")]
    assert answers, done.stderr[-2000:]
    return answers[0]


def test_a_dragged_file_is_added(tmp_path):
    audio = tmp_path / "Запись 100%.wav"
    with wave.open(str(audio), "wb") as sound:
        sound.setparams((1, 2, 16000, 0, "NONE", ""))
        sound.writeframes(bytes(32000))
    # The drop area showed, the path arrived whole, and the app's page is still there.
    assert drag(tmp_path, str(audio)) == f"ANSWER True {[[str(audio)]]} function"


def test_a_dragged_link_adds_nothing_and_does_not_replace_the_window(tmp_path):
    assert drag(tmp_path, "http://127.0.0.1:9/page.html") == "ANSWER True [[]] function"
