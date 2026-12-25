#!/bin/bash
# Install the .deb on a clean system in Docker, as a user would, and use it as an ordinary user:
#     tools/check_deb.sh APP.deb SPEECH.wav [IMAGE]
# Checks that the package brings FFmpeg and WebKitGTK, that the command line and the window
# transcribe SPEECH, and that removing it leaves nothing.
set -euo pipefail
deb=$(realpath "$1"); speech=$(realpath "$2"); image=${3:-ubuntu:24.04}
docker run --rm -i -v "$deb:/in/app.deb:ro" -v "$speech:/in/speech.wav:ro" "$image" bash -euo pipefail -s <<'INSIDE'
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null
apt-get install -y --no-install-recommends /in/app.deb >/tmp/apt.log 2>&1 || { tail -20 /tmp/apt.log; exit 1; }
echo "check_deb: installed on $(. /etc/os-release; echo "$PRETTY_NAME")"
# Only the test needs these; the app was installed without them.
apt-get install -y --no-install-recommends xvfb x11-utils desktop-file-utils >/dev/null 2>&1
desktop-file-validate /usr/share/applications/GigaAmTranscriber.desktop
useradd -m tester
cat >/tmp/use.sh <<'USE'
set -euo pipefail
cd ~
cp /in/speech.wav cli.wav; cp /in/speech.wav window.wav
gigaam-cli cli.wav --device cpu
test -s cli-transcript.txt
Xvfb :97 -screen 0 1280x800x24 -nolisten tcp >/dev/null 2>&1 & screen=$!
export DISPLAY=:97 GDK_BACKEND=x11 LC_ALL=C.UTF-8  # xwininfo prints the Russian title only in UTF-8
sleep 1
/opt/GigaAmTranscriber/GigaAmTranscriber window.wav >window.log 2>&1 & app=$!
for _ in $(seq 240); do [ -s window-transcript.txt ] && break; kill -0 $app || break; sleep 0.5; done
[ -s window-transcript.txt ] || { echo "check_deb: the window wrote no text"; tail -30 window.log; exit 1; }
xwininfo -root -tree | grep '"GigaAM - .*"GigaAmTranscriber"' || { echo "check_deb: no window"; xwininfo -root -tree; exit 1; }
kill $app; wait $app || true; kill $screen
cmp cli-transcript.txt window-transcript.txt
echo "check_deb: command line and window wrote the same $(wc -w <cli-transcript.txt) words"
USE
su tester -c "bash /tmp/use.sh"
apt-get remove -y gigaam-transcriber >/dev/null 2>&1
test ! -e /opt/GigaAmTranscriber
echo "check_deb: removed cleanly"
INSIDE
