# Storage

Written 2026-12-19. What this project can delete to free space; see ~/.claude/rules/storage-leftovers.md.

## Free

- `/home/bigfly/Applications/GigaAmTranscriber-v0.9.2-cpu` (Linux): the released processor-only app, kept as a fallback until the owner is happy with the video card build. Back: GitHub release v0.9.2, 530 MB.

## Rebuild

- `/home/bigfly/.venvs/gigaam-build` (Linux): build and test environment, system Python 3.14. Back: `uv venv --python /usr/bin/python3` and `uv pip install -r requirements-build.txt`, about 2 min.

## Redownload

- `models/v4_ctc`: GigaAM v4 CTC, exported ONNX (same bytes as the models-2 release; the app downloads it when picked). Download about 470 MB from GitHub release models-2, same bytes. Back: `cd models && mkdir v4_ctc && gh release download models-2 -p 'v4_ctc.*' -D v4_ctc && (cd v4_ctc && for f in v4_ctc.*; do mv "$f" "${f#v4_ctc.}"; done)`, about 2 min.
- `models/v4_rnnt`: GigaAM v4 RNNT, the default and only bundled model (app does not run without it; the Linux build checks it). Not on models-2: download about 470 MB inside the v0.9.2 Linux tar.gz, same files. Back: `gh release download v0.9.2 -p '*linux-x64.tar.gz'` and copy `models/v4_rnnt` out of the archive, about 5 min; or re-export with `python3 tools/export_models.py v4_rnnt --out models` in a venv from requirements-export.txt (about 15-30 min with the venv setup, heavy work: agg-queue).
- `models/v3_e2e_rnnt`: GigaAM v3 RNNT, the old v0.8 export (only tests and experiments use it; superseded by the 2026-11-29 re-export on models-2, same words, no GPU padding leak). Download about 430 MB from models-2, but a NEWER re-export, not these exact files. Back: the same command with `v3_e2e_rnnt`, about 2 min (gets the re-export; the exact old files are in the v0.8.1 Linux tar.gz).
- `models/v3_e2e_ctc`: GigaAM v3 CTC, old v0.8 export, as above. Download about 425 MB from models-2, a newer re-export, not these exact files. Back: the same command with `v3_e2e_ctc`, about 2 min.
- `/home/bigfly/.local/share/gigaam-transcriber/models/whisper_large_v3_turbo_q5_0` (Linux): Whisper for the doubtful-word check. Download 547 MB from GitHub release models-1, same bytes. Back: `gigaam-cli --download Whisper`, about 2 min.

## Costly

- `third_party/whisper.cpp`: patched whisper.cpp 1.9.5 libraries (linux-x64, windows-x64) plus the pinned source tarball; the release builds refuse to run without them. Back: `python3 tools/build_whisper_cpp.py` on Linux (about 10-15 min; needs cmake, ninja-build, g++, libvulkan-dev, spirv-headers, glslc), windows-x64 only from Windows (MSVC + Vulkan SDK, a reboot). (Costly because the windows-x64 part needs a reboot into Windows; the Linux part alone is a 10-15 min Rebuild; the v0.9.2 release archives may hold the same libraries)

## Keep

- `/home/bigfly/Applications/GigaAmTranscriber` (Linux): the owner's installed app, video card build of 2026-12-25 (not a release).
