"""The window plays sound when the system has a proxy (a VPN program), Linux only.

Opens a real pywebview window on a private Xvfb display, with private GNOME proxy settings
that point to a port where nothing listens. The computer's own settings are not touched.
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
    sys.platform == "win32" or not shutil.which("xvfb-run") or not importlib.util.find_spec("webview")
    or not window.webkitgtk_available(), reason="needs Linux, Xvfb, pywebview and WebKitGTK")

# FlClash's skip list: GNOME does not understand "127.*".
PROXY = """\
[system/proxy]
mode='manual'
ignore-hosts=['localhost', '127.*']
[system/proxy/http]
host='127.0.0.1'
port=9
[system/proxy/https]
host='127.0.0.1'
port=9
[system/proxy/socks]
host='127.0.0.1'
port=9
"""

SCRIPT = """\
import sys, time
import webview
from gigaam_app import window as app
from gigaam_app.audio_server import AudioServer

server = AudioServer()
url = server.register(sys.argv[1])
page = webview.create_window("proxy test", html="<p>test</p>")
if sys.argv[2] == "fixed":
    app.ignore_system_proxy(page)

def play():
    page.events.loaded.wait(20)
    page.evaluate_js("window.answer = ''; window.sound = new Audio(); sound.muted = true;"
                     "sound.addEventListener('timeupdate', () => { if (sound.currentTime > 0.2) answer = 'played'; });"
                     "sound.addEventListener('error', () => { answer = 'error ' + sound.error.code; });"
                     "sound.src = '%s'; sound.play().catch(() => {}); 0" % url)
    answer = ""
    for _ in range(100):
        answer = page.evaluate_js("window.answer")
        if answer:
            break
        time.sleep(0.1)
    print("answer:", answer, flush=True)
    page.destroy()

webview.start(play, gui="gtk", private_mode=True)
"""


def play_behind_proxy(folder, mode):
    """'played' or 'error N' from a window behind a dead system proxy."""
    settings = folder / "config" / "glib-2.0" / "settings"
    settings.mkdir(parents=True)
    (settings / "keyfile").write_text(PROXY, encoding="utf-8")
    with wave.open(str(folder / "sound.wav"), "wb") as sound:
        sound.setnchannels(1)
        sound.setsampwidth(2)
        sound.setframerate(16000)
        sound.writeframes(bytes(2 * 16000 * 3))
    env = {key: value for key, value in os.environ.items()
           if key != "WAYLAND_DISPLAY" and not key.lower().endswith("_proxy")}
    env.update(XDG_CONFIG_HOME=str(folder / "config"), GSETTINGS_BACKEND="keyfile", GDK_BACKEND="x11",
               XDG_CURRENT_DESKTOP="GNOME",
               PYTHONPATH=os.pathsep.join([str(ROOT), *filter(None, [env.get("PYTHONPATH")])]))
    run = subprocess.run(["xvfb-run", "-a", sys.executable, "-c", SCRIPT, str(folder / "sound.wav"), mode],
                         env=env, capture_output=True, text=True, timeout=60)
    answers = [line for line in run.stdout.splitlines() if line.startswith("answer: ")]
    assert answers, run.stdout + run.stderr
    return answers[0].removeprefix("answer: ")


def test_sound_plays_behind_a_system_proxy(tmp_path):
    assert play_behind_proxy(tmp_path, "fixed") == "played"


def test_the_proxy_really_blocks_a_plain_window(tmp_path):
    # Without this the test above could pass because the settings were not read.
    assert play_behind_proxy(tmp_path, "plain").startswith("error")
