# Handoff: state and findings

Last updated 2026-12-03 (session 39): v0.9.2 (false "files blocked" message at start, below).
Plan 10 Stage A measured (A1-A3, session 38), review page built, waiting for the owner's marks
(A4); findings in docs/plans/10-gigaam-vad.md. Session 37: v0.9.0 published (GigaAM v4 RNNT the default and only
bundled model; v4 CTC and v3 download from models-2); plan 09 finished; v0.9.1 published the same
day (drag and drop freeze, subtitles checkbox as in the mock-up, faster-whisper without a video
card). Next: plan 10 (GigaAM VAD against Silero), then CI as plan 11 (docs/IDEAS.md, Releases and
updates). Session 35: plan 09 Stage B: v4 exported to ONNX, same words as upstream
PyTorch on DirectML and the CPU. Session 34: Stage A, owner's marks, subtitles
without punctuation. Session 33: v0.8.1 (fix: window blocked when the zip was unpacked by Explorer).
As of session 30 (2026-11-12): Plan 08 (faster suggestion search on the CPU): Stage A,
C1, C2 (faster-whisper int8 as a CPU option for the search), C4 (measured), C5 (faster-whisper
for the main text, one-pass "auto", repeatable sampling), C6 (whisper.cpp one-pass patch) and
C3 done with C3f (DirectML crash fix); v0.7.0 published 2026-11-12. Next: B1.
Plan 07 (speakers) finished up to its Stage E: v0.6.0
published; only Stage F (voice library) is left, for later.
Plan 06 finished (suggested fixes, models in their own process, release v0.5.0 published as its
Stage D). Plan 03 (fix a part):
A and B2 done; B1 and C left. Plan 05 (player) done (C3 in v0.5.0).
Plan 04 (Whisper) done: v0.4.0. Plan 02 (window) has D for later; plan 01 still
holds B9, F (Parakeet, Qwen3-ASR, F5 for suggestions) (its E moved to plan 07).
Owner's ideas: [docs/IDEAS.md](docs/IDEAS.md).

## Linux on the video card (2026-12-25, not released)

- GigaAM on Linux runs on a separate video card through ONNX Runtime's WebGPU plugin (onnxruntime 1.32.0 +
  onnxruntime-ep-webgpu 0.6.0, Vulkan); Windows stays on onnxruntime-directml 1.23.0. Code: asr.webgpu_devices,
  gpu_providers, create_session; tests/test_webgpu.py. Installed for the owner in ~/Applications/GigaAmTranscriber
  (built on 26.04, so it needs glibc 2.43: a release must be built on 24.04). The version still says 0.9.2.
- Measured (RTX 4070 laptop, v4 RNNT): 87 min lecture 28.5 s, 9489 words identical to the CPU; in the window with the
  Whisper check after it 117 s in all, 243 offers, peak 4.9 GB of video memory. 300 s: RTX 1.7 s, CPU 6-7.5 s, Radeon 780M 8.5 s,
  so "Auto" ignores integrated cards.
- Speaker models stay on the CPU there (out of memory at batch 32; at batch 8 no faster).
- Card memory full: "Auto" goes on with the CPU, also in the middle of a file (checked with the card really full).
- The plugin picks the card by powerPreference, not by the device passed to add_provider_for_devices.
- storageBufferCacheMode=lazyRelease keeps 1.5 GB instead of 3.8 GB but takes 4.7 s instead of 1.7 s: not used.
- Test trap: the app resolves symlinks, so a linked media file gets its transcripts beside the real one. Copy instead.

## Waiting for the next release

Owner 2026-11-12: "maybe we pile up fixes for next release, because releasing would be slow
now" - fixes go to main and wait; no release for each one. In main since v0.7.0:

- The download dialog can be hidden ("Скрыть", or Esc while it downloads); the status line then
  shows "Скачивание модели X: N%" and a click on it shows the dialog again (owner 2026-11-12:
  "we cant hide the download window, we should be able").
- The suggestion search reads the lines with a wavy word (below doubt_strong) first, then the
  other doubtful lines, each part in text order (plan 08 B1, owner's choice 2026-11-12).
- Running subtitles, format `srt_words` (name-transcript-words.srt, "Бегущие субтитры"): one
  word per cue for Adobe Premiere Pro 2024 (owner 2026-11-27, look A of three: one word at a
  time). A word stays until the next starts when the gap is under 1 s, else at least 0.3 s; a
  word under 80 ms (two frames) joins the next; no speaker names. Written with a UTF-8 BOM and
  CRLF (Adobe forum reports: Premiere garbles Cyrillic .srt without a BOM; overlaps and line
  endings cause "generic error"). Checked without Premiere (not installed here): 13 saved
  transcripts, no overlaps, ffmpeg 8.0.1 reads every file back with the same cues and text; a
  60 s burned-in preview of nlp-lab05.mp4 looked right. Owner imported it into Premiere Pro 2024
  (24.3) on 2026-11-27: Russian text and timing correct (commit 5a81049). The usual `srt` is
  unchanged (no BOM, LF). Owner chose to release it as v0.8.0 with the fixes above.
- Guide (owner asked, Russian PDF): from install to TikTok-style styling in Premiere. Premiere
  steps were driven with real clicks on the owner's PC (owner agreed, ~28 min): workspace
  Captions and Graphics, select all, size 90, bold, all caps, stroke 6, Track Style "TikTok
  белый" saved in the owner's Untitled project (not saved to disk), menu names checked
  (Upgrade Caption to Graphic, Auto Reframe Sequence, Export > Captions > Burn Captions Into
  Video). Posted window messages (PostMessage) also click Premiere without the mouse. Premiere
  sits on the owner's left monitor (other scaling): tools need per-monitor DPI awareness.
  Done: `C:\MyProjects\GigaAmTranscriber\build\guide\running-subtitles-guide.pdf` (13 pages,
  source guide.html + img/ beside it, rendered with Edge headless). App shots show 0.7.0 in the
  title (taken before the version bump); the guide says v0.8.0.
- v0.8.0 published 2026-11-27 (session 32, below).
- Subtitles without punctuation (commit 339a240, owner 2026-11-28 chose one
  checkbox for both SRT files, mock-up option 1): Настройки -> under the format row
  "В субтитрах без знаков препинания", key subtitles_without_punctuation (default false), CLI
  --subtitles-without-punctuation. Capitals, hyphens inside words, 2,5 / 10:30, % # & @ / * stay;
  cue breaks stay at sentence ends; speaker "Name: " stays. Tests only (632 pass); not tried in
  Premiere. Released in v0.9.0.
- v0.9.0 published 2026-11-29 (session 37). Nothing waits for a release now; main is pushed.

## Session 39 (2026-12-03): v0.9.2, false "Windows заблокировал файлы программы" at start

- Owner got the box twice (2026-12-02 19:24 and 2026-12-03 about 9:42) after ONE click on the taskbar
  pin to build/v0.9.1 (the pin was moved there by session "Pin exe to taskbar" on 2026-12-02).
  Both times 8 of the 10 .NET libraries were marked, and minutes later no file in the folder was.
  What puts marks on a locally built folder and removes them again is still unknown: not the
  app's model process (freeze_support runs before main), no Defender/SmartScreen/AppLocker event,
  no unblock command in the PowerShell history. A running copy holding a DLL does not stop its
  mark from being removed (tested).
- Old code: a mark that vanished between exists() and remove() (FileNotFoundError) counted as
  blocked, and any blocked mark showed the box and quit. Two copies started at once on a marked
  unpack: in 15 of 20 tries at least one showed the box, sometimes both.
- Fix deda1f5 (gigaam_app/window.py): FileNotFoundError counts as removed; other errors are tried
  again for 1 s in all; if marks stay, dotnet_load_error() loads pythonnet and the two WebView2
  assemblies, and the box comes only if that fails (checked from source: a marked copy of
  Python.Runtime.dll gives the v0.8.0 "Failed to resolve Python.Runtime.Loader.Initialize", a clean
  one None). Every start that finds marks writes a line to
  %LOCALAPPDATA%\GigaAmTranscriber\startup.log ("download marks on N .NET libraries, K gone while
  removing, M stayed", then the errors): if the owner's folder gets marks again, that log says when.
  Tests: 7 new in tests/test_window.py (race test with a ready/go barrier fails on the old code);
  full suite 666 passed, 4 skipped. Opus review (Codex quota held for Mon-Wed): race test timing,
  8 s worst-case retry, log robustness, real probe test: all fixed; log location nit rejected.
  The failure path (marks stay and .NET refuses) is not run in the built app: it would show a
  MessageBox on the owner's screen.
- Builds `C:\MyProjects\GigaAmTranscriber\build\v0.9.2` (zip 597.4 MiB) and WSL ~/gigaam-build-092
  (tar.gz 529.5 MiB): all smoke tests; sha256sum -c OK. Built app on an unpacked release zip with
  all 245 files marked, two copies started together off screen: both windows opened, no library
  left marked (that run did not overlap: one copy removed all 10 marks). Window took 25 s on the
  marked unpack against 1.5 s normally (first start after unpack, likely file scanning); not looked into.
- Owner chose "Fix now and release v0.9.2". Published: main and annotated tag v0.9.2 pushed
  (644abdc), release https://github.com/bigflyy/GigaAmTranscriber/releases/tag/v0.9.2 (Latest) with
  the five files; GitHub's digests equal SHA256SUMS.txt. (GitHub was unreachable for a while after
  the push; the release was created after a session restart.) The taskbar pin
  (%APPDATA%\Microsoft\Internet Explorer\Quick Launch\User Pinned\TaskBar\GigaAmTranscriber.lnk)
  now opens build/v0.9.2/app (owner's choice).
- Deleted on the owner's yes ("delete what we wont need"): build/v0.9.1 (2.1 GB), WSL
  ~/gigaam-build-091 (806 MB, frees C: after the WSL disk compaction), build/v0.9.2/release
  (1.2 GB, all five files on GitHub with equal digests), build/cpu-asr-test/models/fw-turbo-int8
  (781 MB, byte-identical to the app's downloaded faster_whisper_large_v3_turbo_int8; the
  defaults of tools/build_windows.py --fast-whisper-model and experiments/cpu_asr/main_text.py
  --fw-folder now point at the app's download folder). C: 23.5 -> 27.5 GB free.
  Kept: build/cpu-asr-test/{interview,audiozapis,call2023,lecture} .npy pieces (690 MB, inputs
  of plan 08 experiments, regenerable with dump_pieces.py but plan 08 is not closed);
  ~/.cache/gigaam checkpoints (2.2 GB, shared: other tools may transcribe with GigaAM);
  WSL ~/.cache/pip (473 MB, shared).
- Gotcha: from Git Bash, `wsl.exe ... --exec rm -rf /home/...` gets its Linux path rewritten
  into a Windows one and silently deletes nothing; use MSYS_NO_PATHCONV=1.

## Session 38 (2026-11-29): plan 10 Stage A (GigaAM VAD against Silero)

- Scripts experiments/gigaam_vad (export_vad.py: gigaam-v4 venv; cut_and_read.py: app venv
  ~/.venvs/gigaam-app; vad_review.py: any Python). Data build/gigaam-vad-test (35 MB): model/
  (vad_windows.onnx, upstream vad.onnx, export.json), NAME/CUT.json, probs.npz, summary.json,
  review.html (owner's recordings: local only, never publish). Numbers in plan 10.
- GigaAM VAD checkpoint (5.2 MB) downloaded into ~/.cache/gigaam/vad.ckpt.
- AsrModel.words can give confidence None (cut_and_read stores it as null).
- Queue: the hook wrapped `python -I experiments/gigaam_vad/vad_review.py` (stdlib only) as an
  8 GB gpu job because the line says gigaam; wrap such lines yourself with --kind tests --ram-gb 1.
- C: 14.9 GB free at the end of the session (below 20 GB; nothing large written here).

## Session 37 (2026-11-29): v0.9.0 published (plan 09 C1, C3)

- Owner chose v0.9.0 (AskUserQuestion). C: was 18.4 GB free; on the owner's yes deleted
  build/v0.8.1 (3.2 GB) and WSL ~/gigaam-build-081 (1.2 GB): 21.6 GB free before the builds.
- Version commit 3134ff1 (RELEASE_NOTES.md rewritten for v0.9.0, README sizes,
  tools/wsl_build.sh example). Full suite 647 passed, 4 skipped.
- Windows build `C:\MyProjects\GigaAmTranscriber\build\v0.9.0` (agg-queue priority 1, same command
  as v0.8.0 below with --out build/v0.9.0): app 920 MiB, zip 597.4 MiB; smoke tests CPU, DirectML
  (GigaAM v4 RNNT), Whisper Vulkan 2.3 s / CPU 10.7 s, faster-whisper 7.4 s, speakers, window.
  Linux WSL ~/gigaam-build-090: 881 MiB, tar.gz 529.5 MiB; CLI, Whisper CPU 18.2 s,
  faster-whisper 11.3 s, speakers, missing-WebKit message, window. sha256sum -c OK.
- Release tests (scratchpad, built app): window (gui_smoke_test --audio) on the 19 min lecture,
  transcript after 14.4 s ("готово за 12 с", 92x), DirectML, underlines and the suggestion search
  start; CLI on the lecture DirectML and CPU and the window's text byte-identical (2061 words);
  settings {"version":2,"model":"RNNT"}, CTC, and an unversioned RNNT file all load GigaAM v4
  RNNT; a version-3 file with RNNT and --model v4-CTC without downloads say "not downloaded yet
  ... gigaam-cli --download X" (exit 2); --list-models shows v4-RNNT bundled, the rest downloads.
- Queue gotcha: a gpu job without a size waits for 8 GB of commit headroom (keeps 8 GB free);
  the window test waited 11 min for it. Give --ram-gb 4 --gpu-gb 3 for app-sized tests.
- Owner said yes to publish. models-2 created (`--latest=false`, notes in build/v0.9.0/models-2-notes.md)
  with the 10 files; GitHub digests equal catalog SHA-256. The built CLI downloaded v3 RNNT from it
  into an empty GIGAAM_DOWNLOADS and read the lab clip on DirectML. Then main pushed
  (a951c21..3134ff1), annotated tag v0.9.0, release
  https://github.com/bigflyy/GigaAmTranscriber/releases/tag/v0.9.0 (Latest) with the five assets;
  digests equal SHA256SUMS.txt, the published SHA256SUMS.txt is byte-equal to the local one.
- Not done: the Docker images (publish-containers.yml is manual, workflow_dispatch; its version
  input still defaults to v0.2.0). The owner did not try the build by hand before the release.
- v0.9.1 (same session, after the owner's trial of v0.9.0):
  - The no-punctuation checkbox departed from the owner's mock-up (it sat under the whole format
    row, greyed out). Now formats are one column, the checkbox is indented under the two SRT
    lines, greyed while neither is saved (owner's choice), and it is also a checkbox line in the
    Файлы menu that rewrites that file's saved SRT files (controller.set_subtitles_without_punctuation).
  - faster-whisper for Whisper without a video card (owner's choice "Default on PCs without a
    GPU"): worker job whisper_gpu (whisper.cpp's Vulkan cards, asked at start only while neither
    Whisper model is on disk); controller._whisper_on_processor / _download_key / _model_ready.
    whisper.cpp picked by hand in Настройки this session still downloads whisper.cpp
    (whisper_cpp_chosen, session only).
  - Drag and drop froze the window with a long file list (owner's 925 MB video stayed on
    "Отпустите..."; it was added in the end): pywebview serializes every forwarded event with its
    currentTarget node by node; on the document that was 0.6-0.8 s and 10.8 MB per event, and the
    Python dragover handler fired that on every dragover. Now Python listens on #drop-overlay
    (takes pointer events while shown) and the dialogs, no Python dragover; mouse moves, clicks and
    Esc hide a stuck overlay. Measured 2 ms per event (scratchpad drop_cost.py on a copy of the
    owner's history). A real drag is untested (needs the mouse): the owner tries the build.
  - Opus review (Codex quota said NO): 7 findings, all checked and fixed (drops on modal dialogs,
    stuck overlay, startup with saved Whisper missing, whisper.cpp never downloadable, stale
    options, choosing the missing model again, Linux with a Vulkan card).
  - Tests 659 passed, 4 skipped; window_check --whisper --fast-whisper 163/163 (without --whisper
    the suggestion step waits forever: Whisper is needed for the search since v4 replaced v3).
  - Builds `C:\MyProjects\GigaAmTranscriber\build\v0.9.1` (zip 597.4 MiB) and WSL
    ~/gigaam-build-091 (tar.gz 529.5 MiB), all smoke tests; release tests as for v0.9.0, same 2061
    words. The owner dragged the 925 MB video into the build: worked; said "go". Published:
    main pushed, annotated tag v0.9.1, release
    https://github.com/bigflyy/GigaAmTranscriber/releases/tag/v0.9.1 (Latest), digests equal
    SHA256SUMS.txt. The drop slowness was there since the first window (c0fa5ac, 2026-11-06) and
    grew with the list and the transcripts; no test could see it (unit tests have no page,
    window_check cannot make an OS file drag and runs on a short list).
  - Deleted on the owner's yes: build/v0.9.0, build/v4-export/v3new/models, build/models-2-assets,
    WSL ~/gigaam-build-090 (C: 16.4 -> 20.2 GB).
  - Queue answers given: VAD not compared (owner chose a plan: docs/plans/10-gigaam-vad.md, after
    v0.9.1); Habr article read, ideas in docs/IDEAS.md. CI becomes plan 11.

## Session 36 (2026-11-29): v4 speed, v4 as the default in the code (plan 09 B4, C1-C2 started)

- Speed measured on an idle PC (BENCHMARK.md "GigaAM v4 against v3"): v4 nowhere slower, CPU
  about 20 % faster; CTC no faster than RNNT on either device; threads: keep 8.
  Gotcha: editing gigaam_app/ while a queued experiment runs breaks every later Python start of
  that run (each one imports the code fresh): the second speed pass was lost that way. Edit only
  tests/docs while app-importing jobs run, or work in a worktree.
- Owner's choice 2026-11-29: only v4 RNNT goes into the release zip (about 580 MiB); v4 CTC,
  v3 RNNT and v3 CTC download from a new models-2 release (catalog.MODELS_2_URL).
- Code: keys "v4-RNNT" (default, engine.DEFAULT_MODEL)
  and "v4-CTC"; "RNNT" and "CTC" keep meaning v3, so saved transcripts keep their model names.
  The window shows catalog.model_label ("GigaAM v4 RNNT"), also in its status lines, the download
  window and the suggestion cards. Settings version 3: older files (and files without a version)
  that chose RNNT or CTC load with v4 RNNT (v3 is no longer bundled; no download is asked).
  Re-reading a part offers v4 RNNT, v4 CTC, v3 RNNT, v3 CTC, Whisper (the downloaded ones).
  Whisper's text is checked by v4 RNNT. Docker image exports v4_rnnt and v4_ctc.
- Doubt thresholds (C2): asr.CONFIDENCE_SCALES puts v4's word confidence on v3's scale, as
  WHISPER_SCALE does for Whisper: v4 RNNT 0.906 -> 0.97, 0.73 -> 0.80 (CTC 0.797, 0.619), matched
  on the three Russian recordings (experiments/gigaam_v4/doubt_thresholds.py --match lecture
  call2023 interview). Then v4 underlines like v3 there (lecture 6.1 % vs 6.2 %, call 14.2 vs 13.0,
  interview 9.6 vs 9.9); all 7 Cyrillic-spelt English terms stay underlined; 3 of the 25 marked
  places where v4 was wrong lose their underline. Matching on all four files was skewed by
  Аудиозапись (half English, v3 gibberish with low confidence, half of all words).
- v3 re-export check (owner chose the re-export for models-2, 2026-11-29): on DirectML the
  re-exported v3 RNNT and CTC read every piece of the four recordings exactly as the CPU does
  (842 of 842); the files shipped up to v0.8 differ in 1-10 % of pieces (CTC interview 28 of
  286), the GPU batch padding leak. Files: build/v4-export/v3new/models (export), readings and
  compare.py beside them.
- Release assets staged as hard links in build/models-2-assets (v4_ctc, v3_e2e_rnnt, v3_e2e_ctc;
  tools/stage_model_assets.py --link), catalog entries filled. NOT uploaded: the models-2 release
  does not exist yet; create it and upload (gh release upload models-2 build/models-2-assets/*)
  with the v4 app release (owner 2026-11-29: "D2 with v4 release"). models/v3_e2e_* are still the old shipped
  files (only tests and experiments use them now; the build bundles v4_rnnt only).
- Codex review (gpt-6.2-astra high, saved in C:\Users\User\.claude\tools\codex-review\data\reviews\20261129-073303-GigaAmTranscriber.md):
  fixed: a Stop on a download still waiting behind a running file cancelled the file instead
  (now held until the download starts; errors meanwhile go to the file); a stopped or failed
  download left waiting files stuck and a stale "не скачана" when another installed model was
  chosen meanwhile; after "Не сейчас" a click on the chosen model asks again; bare keys in the
  suggestion status, close question, load-failed line and the CLI; Docker docs for downloads
  (GIGAAM_DOWNLOADS in the mounted folder); staging tool's upload example; tests that assumed
  bundled v3. Left: "--download RNNT file" transcribes with --model or the settings (documented
  as two steps); the container workflow's version input still defaults to v0.2.0 (enter the
  real version when publishing).

## Session 35 (2026-11-29): GigaAM-v4 on ONNX Runtime (plan 09 B1-B3, B4 parity)

- Details and numbers in docs/plans/09-gigaam-v4.md (B1-B4). Short: vendored gigaam/ = upstream
  e9bbf2e + our atomic download; export tool takes v4 (e2e head); models/v4_rnnt (472 MiB) and
  models/v4_ctc (466 MiB) exported (not in git, like all of models/); the app's decoders read them
  unchanged; every piece of four recordings gives the same words as upstream PyTorch.
- Found: the shipped v3 encoder.onnx (models-1 release) lets GPU batch padding leak into the other
  pieces (encoder output off by up to 0.29); a re-export with the new package has no leak. Whether
  it changes v3 words on DirectML is not measured yet; re-exporting v3 into the next models release
  would fix it (C1).
- v4 underlines 1.5-1.8x more words than v3 at the same doubt thresholds on Russian recordings (C2).
- Owner 2026-11-29: no speed measurements while other jobs load the CPU ("dont benchmark yet if we
  dont have free cpu"). The CPU times of this session's runs are not used. Threads: the app uses 8
  (one per physical core); a 4/8/12/16 sweep is ready (experiments/gigaam_v4/threads_sweep.py).
- Queue: a line that mentions gigaam (even a JSON-only script) is queued as an 8 GB gpu job and can
  wait 20 min behind other sessions; `bash script.sh` with a path without "gigaam" in it was NOT
  queued (ran outside the queue once, stopped and rerun through agg-queue run). Wrap such scripts
  yourself: agg-queue run --kind gpu ... -- "$(cygpath -w "$BASH")" -c '...'.
- experiments/onnx_runtime/profile_old.py and profile_split.py used the old vendored vad_utils and
  no longer run (kept as history).

## Session 34 (2026-11-28): GigaAM-v4 tried, subtitles without punctuation

- GigaAM-v4 came out 2026-11-27 (upstream e9bbf2e, MIT). Plan: docs/plans/09-gigaam-v4.md, with
  the facts and the Stage A findings (A1, A2 done; A3 = owner listens).
- Test setup: upstream clone build/gigaam-v4-src at e9bbf2e, venv ~/.venvs/gigaam-v4 (Python 3.12,
  torch 2.15.0+cpu, upstream installed editable). v4 checkpoints in ~/.cache/gigaam (v4_rnnt
  464 MB, v4_ctc). Data and page: build/gigaam-v4-test (v3/ = app transcripts, v4/ = readings,
  run_all.sh, review.html 10 MB with clips of the owner's recordings: local only, never publish).
- Old checkpoints deleted on the owner's yes (multilingual_large_ctc, multilingual_ctc, emo,
  v3_ssl: 4.15 GB): C: 20.6 -> 24.4 GB free.
- Gotchas: the queue hook wraps any command line that mentions gigaam or pytest as a gpu job
  (8 GB) and runs the whole line inside it, heredoc edits included (a stopped wait lost test
  edits once): keep edits and test runs in separate calls, use the Edit tool for edits.
  agg-queue run with plain `bash` starts WSL's bash: give Git Bash's Windows path. Backslashes
  in heredoc Python get mangled (\n became a real line break): use the Edit tool.
- Ideas written: live captions (docs/IDEAS.md "Live speech"; the phone part also in
  C:\MyProjects\Notify\docs\IDEAS.md, a new file there, not committed).
- Owner's marks (160 places): v4 right 88, v3 29, both 28, neither 15; v3's wins in the call are
  mostly English abbreviations v4 spells in Cyrillic (details in plan 09 A3). Owner's decision:
  v4 becomes the default, v3 RNNT and CTC stay selectable.
- Next: Stage B (ONNX export of the Zapformer encoder and the e2e RNNT head, app decoding, GPU
  speed); check v4's confidence on the Cyrillic-spelt terms.

## Session 33 (2026-11-28): v0.8.1, the blocked-download fix

- A user's PC (owner's screenshot): v0.8.0's window failed at start with "Failed to resolve
  Python.Runtime.Loader.Initialize" (pywebview -> pythonnet -> clr_loader). Cause: Explorer's
  "Extract all" copies the zip's Zone.Identifier stream (Mark of the Web) onto every file, and
  .NET Framework refuses marked assemblies. Reproduced with marked copies of the venv's
  pythonnet: only Python.Runtime.dll matters for that error, but next the WebView2 libraries
  fail (FileLoadException 0x80131515). A loadFromRemoteSources config via
  pythonnet.load("netfx", config_file=...) did NOT help. Our own tests never saw it: local and
  scp-copied builds carry no mark.
- Fix (43791d4): window.clear_download_marks() removes the streams from *.dll under
  _internal/pythonnet, clr_loader and webview/lib before `import webview` (frozen Windows only);
  if any stay (read-only folder), a MessageBox gives the Unblock-File command. Checked on
  marked real libraries: fails before, loads all after. Workaround for v0.8.0: Unblock-File or
  Properties -> Unblock on the zip.
- Windows build build/v0.8.1 (same command as v0.8.0 below, agg-queue priority 1): all smoke
  tests passed (CPU, DirectML, Whisper Vulkan 3.9 s / CPU 18.7 s, faster-whisper 13.8 s,
  speakers, window). Then all 248 files of the app folder were given a Zone.Identifier
  (ZoneId=3) and tools/gui_smoke_test.py ran the real EXE: window after 1.8 s, closed cleanly;
  afterwards the 4 .NET dlls were unmarked and python312.dll still marked, as intended.
- Linux build in WSL ~/gigaam-build-081 (tools/wsl_build.sh, priority 1): CLI, Whisper CPU
  32.2 s, faster-whisper 24.6 s, speakers, missing-WebKit message, window wrote the file.
  Assets in `C:\MyProjects\GigaAmTranscriber\build\v0.8.1\release`: Windows zip 956.2 MiB,
  Linux tar.gz 888.2 MiB, THIRD_PARTY_LICENSES.zip, FFmpeg source, SHA256SUMS (`sha256sum -c` OK).
- Version 0.8.1 (c77e370). Owner said yes to release it. Leftovers deleted on the owner's yes
  to make room (C: 19.1 -> 25.2 GB): build/v0.8.0, build/cpu-asr-test/models/{fw-turbo,
  parakeet-int8, parakeet-lingoflip}, WSL ~/gigaam-build-080 and ~/gigaam-unpacked.
- Another session (GigaAM v4, plan 09) works in this repo at the same time; agreed by message:
  it edits no tracked files and commits only after v0.8.1 is pushed and tagged.

## Session 32 (2026-11-27): v0.8.0 builds

- Version 0.8.0, RELEASE_NOTES.md (running subtitles, hidden download window, wavy lines read
  first), README file names (95c8ced). The WSL build script is now in the repo:
  tools/wsl_build.sh (b6b750a); its smoke tests use the models in
  %LOCALAPPDATA%\GigaAmTranscriber\models.
- build/whisper-test was deleted in the last cleanup, so the build defaults (--whisper-model,
  --whisper-audio) point at nothing. New clip: build/release-test/lab-clip.mp3 (gitignored; 15 s
  of C:\UniProjects\nlp-uni\lab5\nlp-lab05.mp4 from 7 s, mono 16 kHz). Windows command used:
  tools/build_windows.py --out build/v0.8.0 --whisper-audio build/release-test/lab-clip.mp3
  --whisper-model <models>/whisper_large_v3_turbo_q5_0 --fast-whisper-model
  <models>/faster_whisper_large_v3_turbo_int8 (agg-queue build).
- Owner: the release is top priority, as the guide was ("make this top priority as i said");
  queue its steps with --priority 1. The builds first waited ~30 min on commit memory (79.7 of
  91.3 GB committed: Windows kernel paged pool 12.7 GB + nonpaged 5.3 GB, likely a driver leak;
  25 claude processes 11.9 GB; Premiere 4.75 GB). Told the owner; a restart is theirs to time.
- Assets in `C:\MyProjects\GigaAmTranscriber\build\v0.8.0\release`: Windows zip 956.2 MiB, Linux
  tar.gz 888.2 MiB, THIRD_PARTY_LICENSES.zip (windows/ 62 + linux/ 50 entries), FFmpeg source,
  SHA256SUMS (`sha256sum -c` OK). Windows app build/v0.8.0/app/GigaAmTranscriber (1303 MiB): CPU
  and DirectML, Whisper Vulkan 3.0 s and CPU 22.7 s, faster-whisper 9.8 s, speakers DirectML and
  CPU, window. Linux ~/gigaam-build-080 in WSL (1265 MiB): CLI, Whisper CPU 24.7 s,
  faster-whisper 16.2 s, speakers, missing-WebKit message, window wrote the file.
- Owner checked the guide could be shared (no personal details in its 15 pages; its download
  step needs the published release) and said "go" without a hand trial of the builds. Pushed main
  (4433e33..1047617), annotated tag v0.8.0, release
  https://github.com/bigflyy/GigaAmTranscriber/releases/tag/v0.8.0 (Latest, not draft) with the
  five assets and RELEASE_NOTES.md as notes; GitHub's digests equal SHA256SUMS.txt, the published
  SHA256SUMS.txt is byte-equal to the local one. The guide PDF is not attached (owner not asked
  to decide yet).
- Leftovers deleted on the owner's yes: build/v0.7.0 (1.9 GB) and the WSL builds ~/gigaam-build,
  -050, -060, -070, -whisper (5.5 GB, freed on C: only after the WSL disk is compacted). C: 48.2 ->
  50.1 GB free. Kept: build/v0.8.0, ~/gigaam-build-080.

## Session 31 (2026-11-12): plan 08 B1 measured

- Old build/v0.7.0 deleted, build/v0.7.0-c3f renamed to build/v0.7.0 (owner agreed).
- B1 (experiments/cpu_asr/fewer_pieces.py, no model runs: a kept line's reading is the saved
  one): reading only lines with a wavy word (below doubt_strong 0.80) keeps 56-83% of the time
  but loses right offers (lecture: BIM-моделей, UML-промптинга of the 9 terms; the owner's
  files 7-9 offers per 40 pieces). Long runs only is worse. Numbers in plan 08 B1.
- Owner's choice (AskUserQuestion, my recommendation): keep reading every doubtful line, the
  lines with wavy words first (controller._suggest_pieces sorts them, stable; test
  test_lines_with_wavy_words_are_read_first). Full suite 600 passed, 4 skipped.
- Next: plan 08 B2.

## Session 30 (2026-11-12): v0.7.0 publishing stopped by a DirectML crash, fix C3f

- Owner tried v0.7.0 and said go; main (to 4068d42) and the annotated tag v0.7.0 were pushed,
  `gh release create` started. Then the owner's trial crashed the model process during the
  suggestion search ("код 3221225477", audio_2026-11-10_19-20-22.ogg, Whisper, device Авто,
  suggest gpu, speakers on). The upload was stopped: release v0.7.0 is a DRAFT with only
  THIRD_PARTY_LICENSES.zip, FFmpeg source and SHA256SUMS.txt (the old ones) uploaded.
- Dump %LOCALAPPDATA%\CrashDumps\GigaAmTranscriber.exe.91808.dmp, read with the Windows Kits
  cdb (MS symbol server has ORT's pdb): Dml::BucketizedBufferAllocator::Alloc with this = null,
  from DmlCommandRecorder::ExecuteOperator in a convolution.
- Rule found (scratchpad crash/release.py, speaker models only, ORT 1.23.0 DirectML): two
  DirectML sessions, free the NEWER one, run the older one -> access violation. Freeing the
  older one is safe; opening another DirectML session after the free makes it safe again.
  Worker-level (crash/worker_seq.py): speakers on, model Whisper -> RNNT -> Whisper (RNNT's
  main session, the newest, freed; Whisper has no ONNX session), next diarize crashed. Present
  since v0.6.0 (speaker model + spares); not new in 0.7.0.
- Fix b174d42: Worker._free_directml frees the main model, spares and speaker models that use
  DirectML, all together, whenever one of them would be freed (_drop_engine in _ensure, stale
  spares in _engine_for, speaker reload in _diarize). A dropped main model reloads at the next
  file (the window's loaded_key is not told). worker_seq sequences pass after the fix.
  tests/test_worker_directml.py (6). df372d0: test_version read "0.6.0" (failed since the
  version bump). Full suite before the fix: 598 passed, 4 skipped, 1 failed (that one).
  Not covered: asr.create_session discarding a DirectML session whose first provider is not
  DirectML (frees it at once; rare).
- Notes: RELEASE_NOTES.md "Fixed" section (062eb72).
- Rebuilt: Windows in `C:\MyProjects\GigaAmTranscriber\build\v0.7.0-c3f` (build_windows.py
  default --out is build/, so it first wrote build/app and build/release; moved). The old
  build/v0.7.0 stays: the owner's two GigaAmTranscriber.exe from it were still running.
  Linux: scratchpad wsl/build.sh, --out ~/gigaam-build-070, --release build/v0.7.0-c3f/release.
- Owner's choice (AskUserQuestion): fix, rebuild, keep the version v0.7.0 and move the tag to
  the fix commit (it was public under an hour, no release published).
- Published: draft deleted, tag v0.7.0 force-moved 0c13d41 -> 487d1a4 (commit dff9dca), release
  https://github.com/bigflyy/GigaAmTranscriber/releases/tag/v0.7.0 is Latest with the five
  assets from build/v0.7.0-c3f/release; GitHub's digests equal SHA256SUMS.txt.
- Session 31 (owner agreed): the superseded build/v0.7.0 (3.1 GB) was deleted and
  build/v0.7.0-c3f renamed to `C:\MyProjects\GigaAmTranscriber\build\v0.7.0` (the published
  assets are in its release/).
- Next: plan 08 B1.

## Session 29 (2026-11-12): plan 08 C3, faster-whisper packaged, v0.7.0 builds

- C3a (d60eb25): gigaam-cli follows Settings.whisper_cpu like the window (cli.reading_model:
  Whisper + "faster-whisper" + downloaded + device not gpu -> key "faster-whisper"); first line
  "Whisper on CPU (faster-whisper)". The CLI's --download still offers only catalog keys.
- C3b (03b1b72): specs exclude ctranslate2.converters and huggingface_hub; the Windows spec drops
  cudnn64_9.dll (the wheel is built WITH_CUDNN=OFF; dumpbin: ctranslate2.dll imports only
  libiomp5md.dll and the MSVC runtime; CUDA via nvcuda only on a card). Licences:
  packaging/licenses/ctranslate2 (README lists what is built into the library: oneMKL static,
  libiomp5md, oneDNN 3.1.1, spdlog+fmt, cpu_features, CCCL, CUTLASS, CUDA runtime static; texts
  fetched from GitHub at the v4.8.5 submodule commits; Intel ISSL from the conda mkl 2025.3.1
  package), tokenizers-LICENSE.txt, both packages' sboms, faster-whisper's LICENSE. Linux also
  libgomp (Ubuntu's gcc-14 copyright + GPL-3). build_windows.check_faster_whisper_files and a
  faster-whisper smoke test (settings file with whisper_cpu, model linked in as
  faster_whisper_large_v3_turbo_int8, --fast-whisper-model default build/cpu-asr-test/models/
  fw-turbo-int8). Trial: Windows lecture-4 faster-whisper 12.5 s, whisper.cpp CPU 18.2 s; app
  folder 1303 MiB (+69, program 190 MiB). Linux: 12.0 s against 19.7 s; _internal 135 -> 293 MiB
  (ctranslate2 _ext 66 MiB + libctranslate2 80 MiB). WSL build venv got ctranslate2/tokenizers.
- Running agg-queue from Git Bash with a /mnt/c argument for wsl.exe: set MSYS_NO_PATHCONV=1, or
  Git Bash rewrites it to C:/MyProgramms/Git/mnt/c/... (exit 127).
- C3d (95e0bf4): window_check fast_main_text_steps (with --whisper and --fast-whisper): device
  CPU + faster-whisper card, status "Whisper - процессор, faster-whisper", the short file read in
  6-7 s, file line. 150/150. Screens: this session's scratchpad wcheck/b/shots 08c, 08d.
- Owner's choice (2026-11-12, AskUserQuestion): a text read by faster-whisper names its model,
  "Whisper large-v3-turbo (faster-whisper int8)", in the file line (also while it runs,
  controller.loaded_device), the Markdown header and the llm text; catalog.transcript_title
  (99d2c2d). Offers found by faster-whisper keep the label "Whisper" (C2 decision).
- Example settings got whisper_cpu, suggest, speakers, show_speakers (816e91c).
- window_check: the known race "Otmenit stops the search" (the short clip's search can end before
  the click) failed once more while the builds ran; the check now accepts it (f1e1098).
  Last full run before that fix: 149/150, the faster-whisper label check passed.
- C3e: version 0.7.0, RELEASE_NOTES.md, README. Assets in
  `C:\MyProjects\GigaAmTranscriber\build\v0.7.0\release` (Windows zip 956.2 MiB, Linux tar.gz
  888.2 MiB, THIRD_PARTY_LICENSES.zip with windows/ and linux/, FFmpeg source, SHA256SUMS;
  `sha256sum -c` OK). Windows app build/v0.7.0/app/GigaAmTranscriber (1303 MiB): Whisper Vulkan
  2.2 s, CPU 13.0 s, faster-whisper CPU OK, speakers, window. Linux ~/gigaam-build-070 in WSL
  (1265 MiB): Whisper CPU 17.7 s, faster-whisper 10.4 s, speakers, missing-WebKit message, window
  wrote the file; screens in this session's scratchpad release/shots-linux. WSL build script:
  scratchpad wsl/build.sh (MSYS_NO_PATHCONV=1 when run from Git Bash).
- Next: the owner tries the builds; on their go-ahead push main and publish v0.7.0 as v0.6.0 was
  (tag, release with the five assets, RELEASE_NOTES.md as notes); tick C3. Then plan 08 B1.

- Build: tools/build_whisper_cpp.py (pinned 1.9.5 tarball, MSVC + Ninja, Vulkan toolchain
  `--vulkan-sdk C:/Users/User/.venvs/vulkan-build/Library`; Linux in WSL with
  ~/.local/vulkan-tools/root, venv ~/.venvs/gigaam-build, work ~/whisper-cpp-build/linux-x64;
  wrapper scratchpad c6/wsl-build.sh, run as `wsl.exe -d Ubuntu --exec bash <script>`) now applies
  PATCHES (exact replacements, each must match once) and writes "patches" into build-info.json.
  build_windows.py check_whisper_cpp (also used by build_linux.py) refuses a build without them.
  THIRD_PARTY_NOTICES.md says the libraries carry one small change.
- Patch one-encoder-pass-auto-language (d5829f6): whisper_full skips the main loop's encoder call
  for the window at offset 0 when the detection just encoded it with the same exp_n_audio_ctx.
  Safe because the decoder reads only kv_cross (persistent buffer), and the detection's single
  decoder step only touches kv_self, which the main loop resets anyway.
- Measured (main_text.py, auto, base = old libraries, patched = new, build/cpu-asr-test/c6/):
  output identical in every run, including word times and confidences. CPU 8 threads, lecture
  619 -> 318 s and 618 -> 327 s (1.9x, the estimate was 1.7x; PC busy, C4's base was 500 s).
  Vulkan RTX 4070: lecture 15.0 -> 12.6 s, call 38.5 -> 29.6 s (1.2-1.3x).
- faster-whisper against the patched whisper.cpp, back to back: lecture 209.7 s against 299.6 s
  (1.4x, not 2.8x). Card note and download question now say "в 1,4 раза" (4f5bfae); the search's
  1,6-2 stays (measured with C1's language hint, never encoded twice).
- third_party/whisper.cpp/windows-x64 and linux-x64 now hold the patched builds (gitignored); the
  old ones are in build/whisper-cpp-c6/*-unpatched. Linux: 18 libraries, loads (CPU only in WSL);
  no Linux transcription run yet (the C3 frozen smoke test does one).
- Tests: 584 passed, 4 skipped (2 new: patches match the pinned source once; a stale patch stops
  the build). Not run: window_check, app builds (C3).
- After the session (2026-11-12): owner asked if the 1.4x was the PC's load. No: both ran back to
  back, load slowed both by about 15%; quiet-PC estimate 263 / 175 s = 1.5x. Owner: card stays
  "1,4", no new measurement. Disk: owner approved deleting build/v0.4.0, v0.5.0, next, try,
  whisper-frozen, whisper-test/ort-model and src, whisper-cpp-c6, whisper-cpp; C: then 27.3 GB
  free. Kept: whisper-test app-models, clips, audio (C3 smoke test, plan 08 test set),
  cpu-asr-test, diar-data, v0.6.0.

## Session 27 (2026-11-11): plan 08 C5, faster-whisper reads the main text on the CPU

- Routing: controller._whisper_engine() gives "faster-whisper" when Settings.whisper_cpu chooses
  it, it is downloaded and the device is not "Видеокарта"; _engine_key uses it for Whisper, so
  choosing the engine reloads. engine.Transcriber("faster-whisper"): model_label "Whisper" (the
  search then asks RNNT, as for Whisper's text); with "auto" it tries whisper.cpp on a Vulkan
  card first (engine.whisper_cpp_on_gpu: None without the ggml file, without a card, or when
  only skipped devices are found). "Распознать снова": the job gets faster-whisper, the page
  and apply_fix keep the key "Whisper" (_reread_event maps it back); Whisper is offered there
  also when only faster-whisper is downloaded. A file read on a card with "Авто" keeps
  "Whisper" for the reread (else a second whisper.cpp copy would load on the card under the
  other key). Status: "Загрузка модели Whisper
  (faster-whisper)...", "Whisper - процессор, faster-whisper" (device_label
  "CPU (faster-whisper)"; it has no "GPU" prefix, so _on_gpu stays False).
- "auto" (main text, search pieces, read_many): language "en" + multilingual=True. Vendored
  patch: Segment.language (README lists it), so encode() reports the detected language.
- Seed finding (scratchpad seed_test.py / seed_test2.py / seed_check_off.py): CTranslate2 seeds
  its random generator once per worker thread, at the first sampling, from the global seed.
  set_random_seed(7) twice before two calls gave different texts; unload_model / load_model
  does not reset it; a new ctranslate2.models.Whisper after the seed does (equal across
  processes). So FasterWhisperModel sets SEED 0 before loading and, after a chunk whose
  segments have temperature > 0, loads a new CTranslate2 model (old one dropped first, about
  1 s) before the next chunk. The batched pipeline is greedy only, never samples.
- Checks: lecture through the app's Transcriber, auto, 8 threads: 173 s (C4 fwm 180 s,
  whisper.cpp 500 s), 935 words equal to C4's fwm, every chunk now reports "ru". Real-model
  repeat test: clean lecture speech repeats even without the reload (useless), so the test adds
  noise as loud as the speech (seed 0); control without reload gave 3 different texts, with it
  3 equal. 586 tests (582 passed, 4 skipped); real-model tests 2/2 (GIGAAM_FW_MODEL =
  build/cpu-asr-test/models/fw-turbo-int8, GIGAAM_PARITY_AUDIO = the lecture wav, 2.5 min).
- Texts: the faster-whisper card note and download question now say "текст в 2,8 раза, поиск
  вариантов в 1,6-2 раза"; the hint under the block says it also reads the whole text when
  Whisper is the model. Owner: the cards go to the "Модель" block ("i guess it makes sense at
  model block"): moved there with their own hint; the search block's hint points to it. Not
  seen in a window yet. Not run: window_check (a C5 step is listed under C3), builds.

## Session 26 (2026-11-11): plan 08 C4, faster-whisper for the main text measured

- Scripts: experiments/cpu_asr/main_text.py (whole transcript as the app makes it: engines wcpp
  = whisper.cpp CPU, wcppg = whisper.cpp Vulkan, fw = faster-whisper int8, fwm = the same with
  multilingual=True, rnnt; time, RAM via K32GetProcessMemoryInfo, language per chunk) and
  main_compare.py (pairs, terms, loops, runs GigaAM did not hear / left out, word times,
  WHISPER_SCALE bands). Transcripts in build/cpu-asr-test/main/ENGINE/NAME.json. Results page
  (local, quotes the owner's recordings, not published):
  `C:\MyProjects\GigaAmTranscriber\build\cpu-asr-test\main-results.html`; my conclusions in
  build/cpu-asr-test/main-notes.html (put at the top of the page with --notes).
- Found: with language "auto" faster-whisper, like whisper.cpp, encodes every chunk twice
  (transcribe() detects first, transcribe.py:473, then generate_segments encodes again).
  multilingual=True with a placeholder language detects per segment from the same encoder
  output (transcribe.py:1195): lecture text word for word the same, 304 -> 180 s.
- Numbers (CPU, 8 threads, auto): lecture whisper.cpp 500 s / fwm 180 s; call 1569 / 556 s;
  interview fwm 1888 s, Аудиозапись fwm 2860 s (whisper.cpp ran on the GPU there, text only:
  0.89x real time would be about 93 and 138 min). RAM loaded 733 / 889 MB, peak lecture 890 /
  1196, call 1004 / 1324 MB. whisper.cpp CPU and GPU: same lecture text, 4.4% of the call differs.
- Quality a draw, read by hand (details on the page). faster-whisper dropped speech in 2 of 421
  Аудиозапись chunks (2:00:45), whisper.cpp in 1; one real loop each there. Word times clearly
  better with faster-whisper. WHISPER_SCALE: keep (bands ordered the same way, fewer marks).
- Two faster-whisper runs differ in noisy places: CTranslate2's temperature fallback sampling is
  not seeded (whisper.cpp's is). C5 should call ctranslate2.set_random_seed.
- Tooling: TaskStop on a background `sh script | grep` left the sh loop running (it went on
  queueing jobs); end such chains by killing the sh.exe processes (Get-CimInstance on the
  command line), not only the task. The edit tools turn \u escapes in new text into characters;
  write escapes with a script (chr(92)).
- Owner's decision (2026-11-11): C5 yes, the one-pass detection also for the search's "auto"
  pieces yes, the whisper.cpp patch as its own task C6 "ok"; faster-whisper on the GPU "not yet"
  (an idea in docs/IDEAS.md: NVIDIA's cuBLAS 527 MB + cuDNN 664 MB on top of the 818 MB model).
  C: had 13.9 GB free that day, below the owner's 20 GB floor.

## Session 25 (2026-11-11): plan 08 C2, faster-whisper for the search on the CPU

- Owner: C2 still wanted at 1.6-2x on top of C1 ("yes"). Mock-up
  https://claude.ai/artifact/BWNUwoCShj5L21Gmpqe2Zv (A checkbox, my recommendation; B two cards):
  owner chose B. Scope: "search and main text but check first the quality and etc" -> new
  plan tasks C4 (measure the main text) and C5 (build it if good); decisions in the plan.
- C2a: Zoont/faster-whisper-large-v3-turbo-int8-ct2 at commit 846f747 (MIT) downloaded to
  build/cpu-asr-test/models/fw-turbo-int8 (model.json written there for tests and
  window_check). SHA-256 as published. Same speed as A3, RAM one at a time 1185 MB (A3 1879),
  offers equal A3's in 82% (one) / 86% (batch) of groups, the rest noise in both directions
  (numbers in the plan). Script: this session's scratchpad fwq_diff.py.
- C2b (91c55ca): faster-whisper 1.2.1 vendored in gigaam_app/faster_whisper (README lists the
  patches): pip's package would install onnxruntime (CPU) over onnxruntime-directml. New
  requirements ctranslate2 4.8.5, tokenizers 0.23.3 (tokenizers pulls huggingface_hub; never
  imported). Dev venv got them with uv (it has no pip).
- C2b-d (d3db213): catalog.FAST_WHISPER_MODEL (key "faster-whisper", folder
  faster_whisper_large_v3_turbo_int8, 5 files, 780 MB; release first, HF mirror; find() knows
  it, not in CATALOG); faster_whisper_model.py; Settings.whisper_cpu; controller._fast_search
  (chosen, downloaded, device CPU or Auto with the file recognised on the CPU);
  _next_part / "held" batching (up to 8 lines of one known language; "auto" lines alone);
  worker._suggest (job gets "more" pieces, suggest_result gets the piece index). Offers keep
  the label "Whisper". faster-whisper downloads restore the status line (engine_before).
  572 tests (569 passed, 3 skipped); real-model test passed (GIGAAM_FW_MODEL).
- C2e: Настройки cards in the "Варианты для сомнительных слов" block (#whisper-cpu, options
  whisper_cpu from controller._whisper_cpu_options). window_check.py --fast-whisper FOLDER
  (links the model in as faster_whisper_large_v3_turbo_int8, chooses it, device CPU, real
  search on the short clip: 7.5 s, "fine tuning" offered). Runs: --whisper 146/146 (download
  question, "Не сейчас" back to whisper.cpp); --whisper --fast-whisper 147/147. One earlier
  run failed "Otmenit stops the search" once: a race on the short clip (the search can end
  before the cancel click; window_check.py:591 accepts either), passed on the rerun.
  Screens: this session's scratchpad wcheck/c/shots (05b-whisper-cpu), wcheck/a/shots
  (05b-whisper-cpu-ask).
- Size note: the mock-up said 776 МБ (model.bin only); the app says 780 МБ (all five files).
- Not done: our release models-1 has no faster-whisper assets yet (the HF mirror serves them;
  uploading is outward-facing, ask at C3). Spare engines: whisper.cpp and faster-whisper may
  both stay loaded in the model process after switching (about 1-2 GB).
- Disk: C: had about 20 GB free after the download.

## Session 24 (2026-11-10): plan 08 Stage A, CPU runtimes compared

- Owner asked why faster-whisper and other runtimes were never checked; plan 04 had ruled
  faster-whisper out for the GPU only (CUDA only). Published numbers first (IDEAS.md, Started),
  then measured on the owner's files ("1. yes"). Plan docs/plans/08-whisper-cpu.md; scripts
  experiments/cpu_asr/ (README there); data, models and readings in build/cpu-asr-test/ (about
  3.1 GB, gitignored); venv ~/.venvs/cpu-asr-exp (faster-whisper 1.2.1, ctranslate2 4.8.5,
  sherpa-onnx 2.0.1). Results page (local, quotes the owner's recordings, not published):
  `C:\MyProjects\GigaAmTranscriber\build\cpu-asr-test\results.html`.
- Pieces: cut as the app cuts them (dump_pieces.py): lecture 18, call2023 63, interview 260,
  Аудиозапись 362 (703 in all, below 0.97). Every runtime read the same sample: all 18 lecture
  pieces and 40 evenly spread from each other file (138).
- whisper.cpp 1.9.5 with language "auto" runs the encoder twice per piece: once to detect the
  language (src/whisper.cpp:4177, whisper_lang_auto_detect_internal) and again to transcribe
  (:7215). faster-whisper's detect_language also encodes separately.
- Clean timing (lecture, 16 cores reserved, 8 threads), s per piece: whisper.cpp q5_0 auto 19.2
  (today), ru 9.9; faster-whisper large-v3-turbo int8 one 6.3 (1879 MB peak), batch 8 5.0
  (2754 MB); Parakeet TDT 0.6B v3 int8 1.25 (1195 MB). With other jobs on the PC: auto 22-26,
  ru 10.4-11.3, fw one 6.1-6.5, fw batch 5.0-5.4, Parakeet 1.1-1.8.
- whisper.cpp ru gives the same offers as auto on lecture, call2023 and interview (every group).
  Аудиозапись has real English speech (Nigerian speaker): auto took 17 of 40 pieces as en; a fixed
  "ru" makes Whisper translate English into Russian. So the language comes from GigaAM's text per
  piece (common.hint_language: under 15% Latin letters -> "ru", else Whisper detects): 122 of 138
  pieces got ru, Whisper's own detection agreed on 121; offers equal auto's on 106 of 110 groups
  of Аудиозапись.
- Lecture: both Whisper runtimes give all nine terms of plan 06 A5 (faster-whisper splits words at
  hyphens, fixed in read_fw.py and compare.joined_rows). faster-whisper also skips "стандартные
  идеи". Owner's files: whisper.cpp and faster-whisper differ in about 30-40% of groups, neither
  clearly better (fw: ARP, задержек; wcpp: ARPA, sociable); both noisy on the calls.
- Parakeet: terms in Cyrillic (файн тюнинг, бим-модели), LM агентов, many wrong endings (сотнями,
  специальной, принятию, положен); LingoFlip build worse (тулсколлинг, Индорсофт). Not a
  replacement for Whisper as the second reader.
- Stricter threshold (B1, not measured for quality yet): below 0.80 keeps 10 of 18, 41 of 63,
  199 of 260, 299 of 362 pieces.
- Tooling: sherpa-onnx gives NeMo tokens with a plain space as the word mark (not U+2581). The
  dev venv has no psutil, so whisper.cpp RAM is not in the tables. The network gave about
  0.4-1 MB/s from Hugging Face this session.
- Owner (A6, 2026-11-11): the language hint "is weird but ok", only when Settings.language is
  auto; faster-whisper "should be an option if it is that faster", from a ready-made upload,
  downloaded only when chosen. Note for C2: on top of C1 faster-whisper is 1.6x (one piece at a
  time, 6.3 vs 9.9 s) to 2.0x (batch 8, 5.0 s, +0.9 GB RAM), not the 3-3.9x measured against today.
- C1 (866d145): fix.language_hint(words) ("ru" under 15% Latin letters, else None) and
  controller._suggest_language: Settings.language other than auto is used as it is; Whisper's own
  text (read by RNNT) is passed on unchanged. 548 tests pass. Not yet seen in a window_check run
  or a build (C3).
- C2 candidate upload: Zoont/faster-whisper-large-v3-turbo-int8-ct2 (MIT, model.bin 814054531
  bytes, lfs sha256 7482f978f9493b93...; voxta/faster-whisper-large-v3-turbo-int8 has the same
  file). Not downloaded or checked yet.

## Session 23 (2026-11-10): v0.6.0 published

- Owner: "Publish now"; the "Новый текст" button keeps today's behaviour (stays after the file
  finishes while unread text is below), no change.
- Ticked H2 (done in session 22, box was missed; 93fe020). Pushed main (sessions 18-23), annotated
  tag v0.6.0, release https://github.com/bigflyy/GigaAmTranscriber/releases/tag/v0.6.0 (not draft,
  not prerelease) with the five assets from build/v0.6.0/release and RELEASE_NOTES.md as notes.
  GitHub's digests equal SHA256SUMS.txt for all four files; the published SHA256SUMS.txt is
  byte-equal to the local one. E1 ticked; the speaker ideas moved to Finished in IDEAS.md.

## Session 22 (2026-11-09/10): plan 07 Stage H, v0.6.0 builds

- Owner: speakers on the CPU keep the 2 s step ("ok keep"; recorded at plan 07 A4).
- H1 (6c36975): app.js followText / onTextScroll / goToNewText; #new-text over the bottom of
  the text. A text shorter than the window counts as "at the end", so following starts only at
  the end of a text longer than the window (scrollHeight > clientHeight + 40). showLines and a
  new run of the shown file stop following. The button stays after the file finishes while
  unread text is below (my choice; it hides at the end of the text or on another file).
- H2 (6c36975): controller.SPEECH_LIMITS (vad_min_silence_ms 100-10000, vad_threshold
  0.05-0.95, max_duration 5-25; out of range is pulled in, no error); max_duration also sets
  vad_max_speech_s; options speech_defaults / speech_limits; reset_settings now resets these
  three (other speech keys stay). Page: details#advanced at the bottom of Настройки, SPEECH_FIELDS
  in app.js (seconds and percent on the page), "вернуть по умолчанию (2 с)" link or a
  "по умолчанию" note. Note: a shorter pause does not make lines shorter by itself; regions are
  still packed into lines up to max_duration (vad.ChunkFinder._group), it only gives more places
  where a line may end (the hint says so).
- window_check: follow_steps (40 made-up lines through onSegment), speech_steps; the hover check
  now reads only the first line of the title (the suggestion search may already have added
  "Другие модели слышат"). --whisper 137/137; 545 tests.
- Builds: build_windows.py / build_linux.py got a speaker smoke test (CLI --speakers 2 on
  lecture-4.mp3, --speaker-model default downloads_dir()/speakers_community1, linked like
  Whisper; --no-speaker-test). Version 0.6.0 (5889a11), notes and README (f13bffe).
- E1 (not ticked: publishing waits): assets in `C:\MyProjects\GigaAmTranscriber\build\v0.6.0\release`
  (Windows zip 933.6 MiB, Linux tar.gz 843.1 MiB, licences zip with windows/ and linux/, FFmpeg
  source, SHA256SUMS; `sha256sum -c` OK). Windows app build/v0.6.0/app/GigaAmTranscriber
  (1234 MiB): CLI CPU and DirectML, Whisper Vulkan 2.2 s and CPU 11.5 s, speakers DirectML 6.2 s
  (first load) and CPU 0.3 s, window; gui_smoke_test --audio on the 455 s lecture: window 1.5 s,
  transcript after 10 s, no process left. Linux ~/gigaam-build-060 in WSL (1026 MiB): CLI,
  Whisper CPU 16.5 s, speakers CPU, missing-WebKit message, window wrote the file. WSL script:
  this session's scratchpad wsl/build.sh. Screens for the owner: scratchpad release/screens.
- H3 (owner 2026-11-10, chose (a) and "now, in v0.6.0"; 61034f1): controller.add_files emits
  "added" {id of the first added file}; app.js onAdded shows it at once (also a waiting file,
  also from Настройки) and sets followRunning; state.touched (pointerdown / wheel / touchmove /
  keydown captured on #view-file, or the player starting; cleared when another file is shown);
  onStarted moves to the starting file only when followRunning and not touched.
- Fix dialog bug (owner 2026-11-10: selecting text in Исправить... and letting go outside closed
  it; 12797be): the backdrop click closes only when the pointerdown also started on the
  backdrop (fixPressOutside). Release notes mention both.
- window_check: add_steps (copies added-*.mp3 / added-long.mp4 in a temp folder; second_session
  filters names starting "added-"), the selection-outside step in fix_steps; --whisper 141/141;
  546 tests. Both apps rebuilt after these (Windows zip 933.6 MiB, Linux 843.1 MiB, all smoke
  tests pass, `sha256sum -c` OK at 00:37 on 2026-11-10). New screen release/screens/02d-added-stays.
- Tooling: the heavy-work hook queues "python -I <scratchpad script>" as GPU work (it waited for
  GPU memory with nothing running); use the Edit tool for small file edits instead.
- Next: on the owner's go-ahead, push main (sessions 18-22) and publish v0.6.0 as v0.5.0 was
  (annotated tag, release with the five assets, notes from RELEASE_NOTES.md, check GitHub's
  digests against SHA256SUMS), then tick E1. After that: the Whisper CPU speed-up (IDEAS, Models).

## Session 21 (2026-11-09): plan 07 G6 (layout D) and G7 (play from here)

- G6 window (app.js): drawLines -> appendParagraphs. Each paragraph is a row div.para: a
  time (time.playable, data-seg / data-w of its first word; a click plays from that word) in
  a left column (CSS grid, --time-col 3.6em, 5.2em past an hour; only with Таймкоды) and a
  p with the text. Words sit in span.seg[data-seg] (one per line or line piece), so
  span.parentNode.dataset.seg still maps a word; every "p[data-seg]" selector became
  ".seg[data-seg]". With speakers the name is a div.turn-head line (no colon) above the turn,
  lined up with the text; a piece joins the paragraph before when that one does not end with
  . ? ! ... (endsSentence, closing quotes / brackets allowed); a turn starting inside a line
  shows its first word's time; empty lines are skipped. Without speakers: the same rows, a
  paragraph per line, no joining (my choice; asked the owner). turnRange finds the turn's
  first word in the row after the name. onSegment redraws when turns are shown.
- G6 files (outputs.py): ends_sentence, part_text, paragraphs(); turn_lines writes a line per
  paragraph, so txt and the AI text join; md starts no section in the middle of a sentence
  (unless the section reached 3 min). srt, timestamps, json unchanged. Without speakers no
  change. 7 new tests (541 pass, 2 skipped).
- G7: #sel-from "▶ Отсюда" on the selection bar plays from the selection's first word on
  (playFrom without stopAt). README updated (name line, joining, time column, Отсюда).
- window_check --whisper 122/122: names without colon, layout D checks (name rows, the turn
  inside a line has its word's time, page paragraphs = outputs.paragraphs, text and names in
  one column), the join rule run by the page on made-up lines (the clip has one line), Отсюда
  plays past the selection's end. The run started about when the empty-line skip was added,
  so it may not include that line (the clip has no empty lines). Screens in this session's
  scratchpad wcheck/shots1 (04a, 04k-two-speakers-times).
- Owner after G6 / G7 (2026-11-09): "yep i like it". Joining also without speakers (owner):
  outputs.paragraphs joins for every transcript (a new turn still starts a paragraph);
  app.js appendParagraphs joins always, appendLine joins live lines during recognition,
  redrawLine redraws an offer's line pieces in place (full redraw only when they do not
  match). Commit 4b6d7a2.
- Cancel for the suggestion search (owner: before v0.6.0), commit 0b31ff2:
  controller.cancel_suggestions (drops the lines not yet read; the line on the worker ends
  and its offers stay; suggestions_searched stays False; a queued file is taken out),
  _suggest_view can_cancel, "Останавливаю поиск вариантов..."; task line has #task-suggest and
  #task-speakers, each with its Отменить. window_check --whisper 124/124 (screen
  04g2-search-cancel in wcheck/shots2); 543 tests pass. The app.js part of the joining went
  into the cancel commit (same file).
- Whisper on the CPU (owner asked why so slow): the build is optimized (Release, CPU variants,
  as fast as a native build); the model is large and every read pads to a 30 s window.
  Padding measured on the owner's three files (scratchpad padding.py): 87-91% of lines have a
  doubtful word (below 0.97), 14-17 s on average; padding 43-53%; packing would need only
  1.2-1.5x fewer windows. audio_ctx research and the options are in IDEAS.md (Models). Owner
  asked about packing and context; answered: packed lines share decoder context (cannot be
  dropped inside one window), gain is small; better levers are fewer lines and a shorter window.
- Owner: the Whisper speed-up waits until after v0.6.0. New idea (IDEAS.md, Window): the text
  should not jump down while a file is recognised; my proposal (no following by itself, a
  "Новый текст" button, following once the reader scrolls to the end; no setting): owner "ok",
  in v0.6.0. Speech search settings in a folded "Дополнительно" part of Настройки (2-3 plain
  ones): owner "ok", in v0.6.0. Both are plan 07 Stage H (H1, H2), before E1.
  Speakers CPU vs GPU quality (owner asked): CPU 2 s step AMI DER 20.9 vs GPU 1 s 19.9
  (about 1 point worse on hard meetings), Russian set the same (0.3% words wrong, all counts
  right); the CPU at the GPU's 1 s step would be about 2x slower (~7 min per hour, estimated:
  voice prints are ~90% of the time and scale with the windows); not measured. Owner asked whether speakers run on the CPU or the GPU: they follow
  Settings -> device like recognition (Авто: DirectML when there is a GPU, else the CPU with
  a 2 s step).
- Tooling: in this shell, heredocs fed to python turned "\\n" and "\\u2026" escapes into the
  characters; write patch scripts with the Write tool and run "python -I script.py".

## Session 20 (2026-11-09): plan 07 Stage G, the tidy window, speakers switch and fixes

- G1/G2: mock-ups at https://claude.ai/artifact/DeRDh7s7NayNWyu8M1K2PG (current screen, Recorder /
  Otter / MacWhisper, layouts A-C, round 2 A1-A3, the fix menus). Owner chose A, then A2 (answers in
  the plan's Stage G). Files always carry the names; all three fixes; session 19 choices kept; the
  model's own count as a hint. Hideable side panels went to IDEAS (Window).
- G4 (3221ad0): controller.set_words_speaker (None = new; a number left without words is used
  again), merge_speakers (the source number stays unused), speakers view "list" with share of
  speech time, "found" (Transcript.speakers_found: with a given count the VBx count from the
  worker's "diarize_found" event, else the speakers found; not in the JSON file), "error";
  Settings.show_speakers (also in set_settings / reset / view); copy_text(..., with_speakers).
- G3/G5 page: head = name + one meta line (status · model), buttons Копировать (+ arrow: для ИИ),
  Файлы (saved formats, + creates, Показать в папке), "..." (Найти варианты with its status as
  hint, Определить говорящих..., Распознать снова, Убрать из списка); "Распознать снова" stays in
  sight only for a file without text. Switches Таймкоды / Сомнения / Говорящие (on a file without
  speakers it opens the count dialog #speaker-search with "модель насчитала" hint). Speaker chips
  line (#speaker-line: name, share %, menu: rename, next turn, merge; "Заново..."; hint "модель
  насчитала N" when it differs). #task-line only while a search runs (with Отменить) or after a
  speaker search failed. One popup #menu (app.js openMenu: arrows, Esc, click outside). A name in
  the text opens: rename, "Эту реплику сказал" (whole turn) other / new, merge. Selection bar gets
  "Говорящий". No undo (text edits have none either). README updated for the new head.
- window_check: menu helpers open_menu / menu_texts / choose; speaker steps cover the switch,
  dialog, chips, give turn, merge, selected words, hide / show; screens 04i-04n and 04-files-menu.
  First run 116/118 (set_settings ignored show_speakers: fixed); second run --whisper 117/117;
  526 tests pass.
- Owner tried it: menu headings now "Эту реплику сказал(а)" / "Эти слова сказал(а)". Owner saw a line
  cut mid-sentence ("...действительно могут" / 00:55 "Решить большинство проблем.") stand as its own
  paragraph without a name and asked if it was a bug: no, the words are Anna's (session 19 kept each
  line of a turn as a paragraph). Owner chose B: plan 07 G6 (join a line to the paragraph before it
  when that one ends without . ? !, its time a small grey mark inside; a turn starting mid-line gets
  its first word's time). Mock-up: round 3 on the artifact page; owner asked for it before the build,
  so G6 waits for the owner's look at it. Round 4 (D and E, name first): owner chose D (name above,
  time column), then confirmed D after hearing how B joins. Lines are cut mid-sentence because the
  VAD caps a line at 25 s and cuts at the longest short pause (a breath) when no 2 s pause comes.
  Owner: saved txt, md and AI text join such lines too ("yes"); srt and timestamps keep their timing.
  G7: "▶ Отсюда" on the selection bar (owner: yes). Then E1.
- Bug (owner): the suggestion card closed whenever the search added an offer (with speakers every
  line event redraws the whole text, and drawLines closes the card). Fixed: onLine reopens the card
  on the same word (reopenCard); window_check step for it; window_check --whisper 118/118.

## Session 19 (2026-11-09): plan 07 B4, C, D done (speakers in the window, files, CLI)

- B4 controller (c0354ac): Settings.speakers (off) queues a search after each DONE file;
  find_speakers(file, count) for the button; the speaker models (catalog.SPEAKER_MODEL, 31 MiB)
  download by themselves the first time through the worker's "download" job (no question: the
  user asked for speakers). One search at a time; it holds the next file (a whole-file job on
  the worker; a waiting file says "...когда закончится определение говорящих") and goes before
  suggestion searches. diarize_result -> assign_speakers (turns come as tuples, made Turns
  again), history, files rewritten. cancel_speakers, rename_speaker (empty name = number back),
  close question names a running search. fix.replace_words: new words take the speaker of the
  first word they replace.
- C window (a9bf314): #file-speakers line (status, "Говорящих: авто / 1-20", button "Определить
  говорящих" / "Определить заново", "Отменить"); Settings fieldset "Говорящие". With speakers a
  change of speaker (also inside a line) starts a paragraph with a coloured name (--spk-0..7 per
  theme); the lines of one long turn stay their own paragraphs (my choice: a lecture would
  otherwise be one paragraph). A click on the name opens a rename dialog. Page words carry
  word[5] = speaker. window_check speaker_steps: --whisper 103/103 (screens 04i-04k in this
  session's scratchpad wcheck/shots; the lecture clip has one voice, so a second speaker is set
  by the check to see a split line).
- D files and CLI (748a27c): outputs.line_parts; txt and the AI text "Имя: " at each turn after
  a blank line (the AI note says speakers are automatic and may be wrong); timestamps name the
  speaker on every line; srt cues never mix speakers, the first cue of a turn has the name; md
  "**Имя:**" per turn; copying uses the same texts. CLI --speakers [auto|N|off] (default from
  the settings file), --download Speakers, --list-models lists them. 517 tests pass, 2 skipped.
- CPU speed of the port (PORT_DEVICE=cpu, 2 s step, run_port_sets.sh port-cpu, results in
  build/diar-data/out/port-cpu.txt): 14-18x realtime, about 17x overall (an hour in ~3.5 min;
  voice prints ~90% of the time). Same quality as the GPU at 2 s: AMI DER 20.9 (excl 26.8),
  kremlin 0.3% words wrong, all counts right except TS3003a (2 of 4, as always). Another
  session's light test jobs may have run alongside.
- Owner saw it (2026-11-09): "the gui is very cluttered now", no on / off switch for speakers, no way to fix speaker results, buttons styled inconsistently; asked whether to do it now or next session (next: design with mock-ups first). Added as plan 07 Stage G and to docs/IDEAS.md (Window).
  Plan 07 left: E1 (v0.6.0 builds, smoke tests, notes, README; publishing waits for the owner).

## Session 18 (2026-11-08): speaker labels, questions first

- Decision (owner, "leave them"): the 17 older commits on GitHub that carry a Claude co-author
  line stay as they are. No history rewrite, no force push; tags v0.3.0, v0.4.0, models-1 keep
  their ids. New commits carry no co-author or attribution lines.
- Speaker labels got their own plan, docs/plans/07-speaker-labels.md (plan 01 Stage E moved there).
  Owner's answers are at its top: public labelled set (Russian if any) plus three own unlabelled
  files; Settings checkbox (off) + "Определить говорящих" button; turns with a coloured, renamable
  "Говорящий N:"; voice library later. Owner then asked: "research the options for speaker
  labeling and segmentations. test them and check them out. including newer and better ones".
  Owner also: prefer test sets the models were unlikely to be trained on; the app takes the
  number of speakers when the user knows it (already B2 / C3); asked for GPU, not only CPU.
- Research (web, 2026-11-08). Shippable: pyannote community-1 = segmentation-3.0 (MIT, 6 MB ONNX
  from sherpa-onnx) + WeSpeaker ResNet34-LM (26.5 MB ONNX) + community-1 PLDA (CC-BY-4.0, mirrored
  ungated in FinDIT-Studio/dia-models) with VBx clustering; Rust ports `dia` and `speakrs` reach
  pyannote parity without torch. Nemotron-3-Diarization (NVIDIA, 2026-09, OpenMDW, max 8
  speakers, 199 MB .nemo; ONNX exports in onnx-community need own mel + speaker-cache code; NeMo
  2.7.2 in env newrag cannot load it: "TransformerEncoder" missing). Not shippable: DiariZen
  (weights CC BY-NC), Rev reverb v1/v2 (Non-Production licence). Sortformer v2/v2.1: 4 speakers.
  No free Russian labelled diarization set found.
- Test sets in build/diar-data (gitignored; scripts in experiments/diarization, README there):
  AMI test ES2004a, IS1009a, TS3003a, EN2002a (Mix-Headset, only_words RTTM + UEM; pyannote
  trains on other AMI meetings, so a setup check only). Unseen Russian set from kremlin.ru
  (CC BY 4.0): 5 events, 3.9 h, 2-16 speakers (81185 government meeting, 80874 party leaders,
  80929 teachers, 80788 gas ceremony with video links, 81071 interview); labels from the
  transcript's bold speaker names lined up (difflib) with GigaAM RNNT word times: 99.2-100% of
  words labelled, text match 92-95%. An official's first turn is a linked name with a photo
  tooltip; the first parser missed those (81185 had 10 speakers instead of 16, whole reports
  given to Putin, 63% "wrong" for every system); fixed in ae84be5. Audio kept as 16 kHz FLAC only (disk below 20 GB free);
  review page build/diar-data/kremlin/review.html plays the video from kremlin.ru.
- AMI results (DER %, collar 0, overlap scored; 4 meetings, 92 min):
  | system | DER | confusion part |
  | --- | --- | --- |
  | community-1 (torch, auto count) | 19.9 | 3-5 |
  | community-1, true count | 19.8 | |
  | pyannote 3.1, auto | 21.3 | (TS3003a: 2 speakers of 4) |
  | sherpa-onnx seg-3.0 + ResNet34, true count | 29.0 | 5-29 |
  | sherpa-onnx + CAM++ zh_en, true count | 32.4 | |
  | sherpa-onnx + ERes2NetV2, true count (2 files) | 46.8 | |
  Same segmentation, so the gap is the clustering: VBx + PLDA vs sherpa's complete-linkage AHC.
  Exclusive (one speaker at a time) versions score ~26 (overlap counted as missed) but have
  lower confusion: that is the one for labelling words. Speeds: pyannote torch GPU 20-35x
  realtime (batch 1); sherpa-onnx CPU 6-8x.
- ONNX speed probe (speed_probe.py, random input, batch 32), per hour of audio, 1 s step:
  DirectML: segmentation 10 s, ResNet34 embeddings once per window 21 s (x3 per local speaker
  62 s); CPU 8 threads: 36 s, 6 min (x3 18 min). Plan for B1: run the ResNet trunk once per
  window and pool per speaker (pyannote's forward_frames / forward_embedding split), on DirectML.
- Russian results on the fixed labels (build/diar-data/out/rescore.txt), words with the wrong
  speaker (all words, exclusive version) and DER (collar 0.25, from the labels' loose edges):
  | system | words wrong | DER | speakers found (true 14, 7, 7, 2, 16) |
  | --- | --- | --- | --- |
  | community-1, auto count | 0.3% | 10.5 | all exact |
  | community-1, 2 s step | 0.3% | 10.3 | all exact |
  | community-1, true count | 0.3% | 10.5 | |
  | pyannote 3.1, auto | 0.1% | 10.3 | all exact |
  | sherpa-onnx + CAM++ zh_en, true count | 17.7% | 24.6 | 11, 6, 5, 2, 14 |
  | sherpa-onnx + ResNet34, true count | 29.4% | 36.2 | 11, 6, 5, 2, 13 |
  Official events are easy (clean microphones, long turns); AMI and the owner's files are the hard
  cases. AMI with the 2 s step: DER 20.6 (1 s: 19.9; TS3003a 2 of 4 speakers). So 2 s is a fair
  CPU setting, 1 s stays for the GPU.
- int8 (dynamic, unsigned weights; signed fails: no ConvInteger on the CPU) ResNet34: 6.7 MB,
  cosine 0.99 to float, but 4.7x slower on the CPU (1496 s per hour vs 320 s). Dead end; the
  faster CPU path is OpenVINO (IDEAS) or less work (2 s step, skip silent windows).
- Owner's files (GigaAM transcripts in build/diar-data/owner/asr), speakers found: community-1
  auto 4 / 5 / 7 (Аудиозапись, 20260401_110502, 2023 06 10 10 34 50), pyannote 3.1 10 / 5 / 7,
  sherpa t0.5 37 / 17 / 17. Owner review page: build/diar-data/owner/review.html (local audio,
  words coloured by community-1 exclusive speakers). File ids with spaces broke the RTTM columns
  (09ae450).
- Owner checked the review pages ("seems fine i guess", "ok") and decided (A4): "ok lets try this
  approach in v1 and try others in future". So community-1 on ONNX Runtime for v0.6.0; other
  engines are an idea for later (IDEAS.md).
- Plan 07 Stage B, engine (commits 8451810, 797e65b, fa81053):
  - export_speaker_models.py (cuda-torch2) writes build/diar-data/export: segmentation.onnx
    (5.9 MB, seg-3.0, waveform (B,1,160000) -> powerset log-probs (B,589,7)), embedding.onnx
    (26.5 MB, ResNet34 trunk + pyannote's weighted StatsPool + seg_1 inside: centred fbank
    (B,998,80) + weights (B,3,125) -> (B,3,256)), speakers.npz (powerset table, PLDA with the
    eigh done offline, so no scipy), speakers.json (frame grid 0 / 0.0619375 / 0.016875,
    VBx 0.6 / 0.07 / 0.8). ONNX vs torch: 2e-5 and 1.4e-7.
  - gigaam_app/diarize.py: numpy port of every step (chunking, powerset, speaker count,
    Kaldi fbank once per batch span, centroid-linkage AHC with Lance-Williams (stops at the
    first pair above 0.6, same as fcluster), VBx, k-means for a fixed count, constrained
    assignment by trying every assignment, reconstruct, frame-middle turns). Speakers are
    numbered by first appearance. Step 1 s on a GPU, 2 s on the CPU. exclude_overlap off
    (as measured; community-1's own config may have it on, untested).
  - Check (run_port.py, run_port_sets.sh): segmentation 1e-6 of frames differ, count exact,
    fbank 5e-4; scores equal torch: AMI DER 19.9 (excl 26.0), kremlin 0.3% words wrong, all
    counts right. DirectML ~50x realtime (an hour in ~70 s: segmentation ~25 s, voice prints
    ~45 s; numpy pooling was 3x slower before it moved into the ONNX model). CPU speed not
    yet measured with the port.
  - Word.speaker, Transcript.speakers (names), diarize.assign_speakers; JSON output keeps
    them when known. Worker job "diarize" (events in worker.py's docstring). 486 tests pass.
  - catalog.SPEAKER_MODEL points at models-1 assets speakers_community1.<file>. Owner: "yes";
    uploaded 2026-11-08, GitHub digests equal the catalog; download.install from the release
    works. Licences: packaging/licenses/speaker-models-LICENSE.txt (bundled by both builds as
    licenses/speaker-models/LICENSE.txt) and THIRD_PARTY_NOTICES.md.
  - Next: B4 controller part, then Stage C (window), D (files, CLI).

## Session 17 (2026-11-08): plan 06 Stage C, models in their own process

- Owner chose option 1 (Worker in a separate process, before v0.5.0): "1 yes". Built (d892e59):
  worker.WorkerProcess runs the Worker in a spawned process (never fork) behind the same jobs /
  cancel / engine_key / start / stop, so the controller is unchanged. The process sends
  internal events "_job" (which job runs, or None between jobs), "_engine_key" (before
  "loaded") and "_exit"; a forwarder thread passes the rest on. A process that dies is
  reported (a reread / suggest gets *_failed + *_done; a load gets load_failed; then "error",
  which fails a running file) and a new process takes the waiting jobs. The process ends when
  the window's process is gone (parent_process().join()). A download job carries the
  ModelInfo, so window_check's test model (registered only in the window's process) still
  downloads. launchers/gui_main.py calls multiprocessing.freeze_support(); the frozen builds
  are not yet tried (D1 smoke tests). Tests 463 passed, 2 skipped; window_check --whisper 88/88.
- Probe (scratchpad load_probe.py, through agg-queue): with WorkerProcess the window's main
  thread stops for at most 0.12 s during an RNNT load (was 3.8 s); start to "loaded" 3.3 s
  (load itself 2.8 s, DirectML: the dev venv and the Windows build use onnxruntime-directml).
- Owner asked whether the load itself can be shortened. RNNT encoder (445 MB) open, seconds:
  | setting | DirectML | CPU |
  | --- | --- | --- |
  | optimisation ALL (the app) | 2.2 (3.5 cold) | 2.2-2.9 |
  | BASIC | 2.1 | 1.8 |
  | none (lower bound) | 1.4 | 0.8 |
  | optimised copy saved, opened with none | fails to open (DirectML: "invalid unordered_map key") | 1.1-1.4 |
  DirectML's own start is 0.4 s (1.8 s cold). The saved DirectML copy is 885 MB (twice the
  model). So a cache could save ~1-1.5 s on the CPU only, at the cost of a per-device copy
  on disk that must be redone for each ONNX Runtime version; on the GPU at most ~0.7 s
  (lower optimisation level, slower recognition untested). Not built; recommended to leave it.
- Owner asked whether "Копировать для ИИ" shows the other model's version (it did not): now
  outputs.llm_text gives {main model: words with [?NN%] | other model(s): their words} for each
  place with offers, plus a note and "Мест с разными версиями: N"; a shorter offer keeps the
  rest of the span so all versions cover the same words. The -llm.txt file is written again
  when a search ends and when an offer is left (take rewrites all files already). Found on
  the way: with the model process the finished result is a copy of the lines shown, so
  offers found after it missed the history; _finish now sets item.segments = result.segments
  (tests' finish() now passes deep copies, as the process does). 484e803; tests 465 passed.
- Owner: the note for an AI also says unmarked words may be wrong (d74b4cd). New idea (IDEAS,
  plan 01 F5): try Parakeet, Qwen3-ASR and similar, also as readers for suggested fixes.
- v0.5.0 builds (owner: "it can"; publishing still needs a separate go-ahead). Version 3c3f604,
  notes and README 4559129. Assets in `C:\MyProjects\GigaAmTranscriber\build\v0.5.0\release`
  (Windows zip 933.6 MiB / 978,910,985 bytes, Linux tar.gz 843.0 MiB, licences zip with
  windows/ and linux/, FFmpeg source, SHA256SUMS; `sha256sum -c` OK). Windows app folder
  build/v0.5.0/app/GigaAmTranscriber (1234 MiB): all build smoke tests pass (CLI CPU and
  DirectML, Whisper Vulkan 3.3 s and CPU 18 s, window); gui_smoke_test --audio on the 455 s
  lecture: window 1.9 s, transcript after 11.3 s, no GigaAmTranscriber.exe left after close
  (so the model process works frozen). Linux ~/gigaam-build-050 in WSL (1026 MiB): CLI, Whisper
  CPU 22 s, missing-WebKit message, window wrote the file (the frozen model process works).
  Scripts in this session's scratchpad wsl/ (build.sh, wcheck.sh, gst_probe.py).
- Linux window_check from source (plan 05 C3): first run 76/90. Not app bugs: (1) the WSLg
  PulseAudio bridge never starts playing (GStreamer probe: position None with the default sink,
  real time with fakesink), so time stood still, volume read back 1 and a selection stopped
  early; with PULSE_SERVER=unix:/nonexistent autoaudiosink falls back to a silent sink at real
  time; (2) suggest_steps expected a search by itself, but on the CPU only the button searches
  (B5): window_check now checks that case and clicks the button. Rerun with --whisper: 90/90
  (offers "fine tuning", "prompt инжиниринга" from Whisper on the CPU). Not tried: a real Linux
  desktop with speakers.
- This session's 10 commits first carried "Co-Authored-By: Claude" (the harness reminder, against
  the owner's git rule); rewritten locally before the push (filter-branch on d892e59^..HEAD,
  content unchanged, ids in the notes updated). 17 older commits on GitHub (from 0a2c87f,
  2026-11-06) still carry it. Owner: "force push if no consequences"; not done, because the ids
  of ~80 commits, 46 ids in the notes and the tags v0.3.0, v0.4.0 and models-1 would change
  (no forks or stars). Asked the owner again.
- Released (owner: "publish"): main pushed (29cecf4..b6d7ba8), annotated tag v0.5.0,
  https://github.com/bigflyy/GigaAmTranscriber/releases/tag/v0.5.0 is Latest with the five
  assets; GitHub's digests equal SHA256SUMS. No Docker images (as for v0.3.0 and v0.4.0).
  Plan 06 is finished. Next big work by the owner's ideas: speaker labels (plan 01 Stage E,
  about v0.6.0); also plan 01 F/F5 (other models), plan 03 B1 / C.

## Session 16 (2026-11-08): plan 06, suggested fixes for doubtful words

- Owner tried volume, mute and Space on the seek bar: "works". Chose the recommended next work:
  suggested fixes (the idea of merging GigaAM's and Whisper's strengths). AskUserQuestion answers:
  release v0.5.0 after this work (plan 06 C1); look automatically after each file plus a
  "Найти варианты" button; a word with an offer keeps its dotted / wavy line but in blue.
- Owner's new ideas (in docs/IDEAS.md): speaker labels next after plan 06, "pr-ly 0.6.0"; paste
  a YouTube or other link; summarise with a local Codex / Claude Code; fix doubtful words
  automatically through an LLM.
- Backend (643196d): fix.doubt_groups (doubtful words of one line, at most one sure word between),
  fix.suggestion_from (the differing difflib runs that overlap the group, joined and widened, so
  "Tullz Colling" -> "Tools Calling"; an added or dropped word takes a matching neighbour; a run
  more than 4 words longer than the group is not offered); Word.suggestions = [{models, count,
  words}] on the first word an offer replaces (history yes, outputs no); replace_words drops offers
  reaching into replaced words. Worker job "suggest" = the reread routine with suggest_* events
  (and *_failed when the audio cannot be read). Controller: after a DONE file (Settings.suggest),
  one group at a time, only while no file waits; other installed models than the transcript's own,
  Whisper with Settings.terms; "line" message per offer; take_suggestion / leave_suggestion;
  Transcript.suggestions_searched; the file view's "suggest" {text, can_find, busy, searched}.
- Window (33b74db): .w.sg blue underline (accent colour, dotted / wavy kept), hover "Другие модели
  слышат: ...", a click opens #sg-card (each offer with its models and "Взять", "▶ Слушать",
  "Оставить как есть"; Esc, a click away or scrolling closes / moves it); #file-suggest status line
  with "Найти варианты" / "Искать заново"; Settings checkbox #suggest. Unit tests pass (209); NOT yet
  seen in a real window.
- First queued runs never started (6 h 47 min behind another session's emulator, then stopped
  for low memory); owner: "you can always queue it" (stopped heavy runs go back to the queue).
  A quick CPU model check run outside the queue was part of the load that froze the PC once
  (global heavy-work rule now: anything that loads a model goes through agg-queue).
- window_check with suggest_steps: 84/84 (the card screenshot is 04g-suggestion-card.png, was 04f).
  Later runs found a player bug: loadAudio compared the file object, which every status update
  of a search replaces, so play did nothing during a search (fixed 9bbcb99, compares ids). Taken
  offers: GigaAM's time span of the replaced words, confidence None (no doubt mark). Owner asked
  for "Исправить..." in the card (B4, 1e7a44c: the fix dialog filled with the offer).
  window_check 88/88 (04h-edit-from-card.png). Plan 06 left: C1, the v0.5.0 release.
- Owner: "on cpu it should be off by default and there should be a button" (B5, 44d767c):
  Settings.suggest gpu (default) / always / off; old true / false load as gpu / off. Not yet seen
  in a window_check run (the next one covers it). 216 light tests pass.
- Owner: the window cannot be moved while the model loads. Measured (scratchpad gil_probe.py,
  through agg-queue): ONNX Runtime holds the GIL while it creates GigaAM's sessions, and
  pywebview runs Python on every window move (winforms.py on_move / on_resize), so the window
  freezes: RNNT GPU load 4.1 s / longest main-thread gap 3.8 s; RNNT CPU 3.6 / 3.3 s; Whisper
  (ctypes, releases the GIL) 2.2 / 0.13 s. Options given: (1, recommended) run the Worker in a
  separate process (it already talks through the jobs and events queues; Transcript and Word
  are picklable), (2) cache the optimized model to shorten the load, (3) leave it. Waiting for
  the owner's choice, and for the go-ahead to start the v0.5.0 builds.
- Hook note: a hook now queues every Python script in agg-queue as GPU work, even small
  text-patch scripts; edit files with the Edit tool, and wrap light pytest runs yourself with
  agg-queue run --kind tests --ram-gb 1 --cores 2.
- Plan 06 A5, experiments/suggest/suggest_check.py on the 455 s lecture, RNNT text, no terms,
  29 doubtful groups (outputs build/suggest-test/lecture-words.* and lecture-chunk.*):
  | context | readings | search | offers | Whisper right | CTC right |
  | --- | --- | --- | --- | --- | --- |
  | 1.5 s / 6 words per group | 29 | 25.5 s | 34 | ~9 of 20 | ~1-2 of 16 |
  | whole line (VAD chunk) | 18 | 22.5 s | 27 | ~9 of 17 | ~1 of 11 |
  Whisper right: LLM-агентов, fine tuning, промпт-инжиниринга, BIM-моделей, промпта, UML-промптинга,
  принятие (also from CTC), Prompt Engineering; whole lines also "Tools Calling" (short context
  gave "Tool Scrolling"); short context also Lean (once). Whisper wrong: стандартные идеи,
  объяснение, LIND-4 / LIN-4, Lin, найдены (dropped "и"), Baylor Plate (short only), пронамерение
  (short only). CTC: half-Latin words ("Lнt 4.", "иngnринга") and wrong endings. Two models
  agreed only 1-2 times (one right), so agreement is not required.
  | about 25 s centred on the group (A6) | 29 | 31.5 s | 31 | ~9-10 of 18 | ~1 of 14 |
  Centred vs whole line: also "reasoning" alone (line: "reasoning для обычной") and no offer for
  "найдены"; but "Бейлер Плейта" and "lin"/"LIN" offered where the line offered nothing or the
  same; Lean wrong in both. Same quality at 1.4x the time, so whole lines stay. It also showed a
  lone dash read as a word ("prompt engineering –"): edge words of pure punctuation are dropped.
  Decisions: whole lines; GigaAM text checked by Whisper only (Whisper text by RNNT); offers keep
  the text's punctuation (Whisper put "?" and "«»" in). Commits 6cc2e57, 2be2351. With the
  user's terms Whisper gets most of the remaining terms right (session 14: Lean, DeepSeek,
  boilerplate).

## Session 15 (2026-11-08): plan 03 B2, word confidence in the window

- Owner picked B2: "i guess we can add coloring by confidence of the model". Mock-ups of three
  styles (underline, highlighter, coloured letters): https://claude.ai/artifact/QWAEb2PS8uAaKGatDYFRtL.
  Owner chose the underline with two levels, on by default with a switch, plus "a mode in
  settings ... that actually just colors all the letters ... green - orange - red".
- experiments/confidence/word_confidence.py (455 s lecture, no reference text: "disputed" =
  another model reads it differently). Raw RNNT token probabilities put 20 % of words near
  0.5 (the model splits between "emit now" and blank, and between case / punctuation
  variants of a token): useless. With blank left out and same-letter tokens summed, 3.3 % of
  words are below 0.97 and about 60 % of those are disputed by Whisper with terms (above
  0.97: 2 %). Flagged real errors: файндтюнинг, пром-инжиниринга, Tullz, DepS,
  Umail-промтинга, ризанинга, Линт-4, Promet-Inginiring, "принятии" (missing "в"); false
  alarms: сотней, Подключим, детекции; missed: Colling (0.99). CTC's confidence is a bit
  stronger still (5.8 % flagged).
- experiments/confidence/whisper_confidence.py: Whisper's raw token p puts 21 % of words below
  0.97 (short words "а", "и", "это" too), its errors lowest (Baylor 0.26, DeepSync 0.25,
  LIND-4 0.33). whisper_model.WHISPER_SCALE maps 0.5 -> 0.80 and 0.7 -> 0.97, so one pair of
  thresholds serves every model. Only one file measured.
- Built (a558176 backend, f5c47d2 window): Word.confidence (asr.letter_groups,
  token_confidence; decode returns (token, frame, confidence)); in history and the JSON output
  (left out when unknown); costs 0.2 s of decoding on the lecture (4.9 s total). Window:
  dotted amber underline 0.80-0.97, wavy orange below 0.80, hover shows "Уверенность модели:
  N %"; "Сомнения" switch (Settings.doubt_marks); Settings "Сомнительные слова": Подчёркивать
  / Цвет всех слов (doubt_style; 5 steps green -> red, each at least 4.5:1 contrast). A
  reading taken in the fix dialog keeps its confidence; text typed by hand has none; files
  from before this have no marks until recognised again.
- Tests 415 passed, 2 skipped; window_check.py --whisper 58/58 (long file: the 455 s lecture,
  short: clips/lecture-4.mp3). Screens 04d-doubts, 04e-doubt-colours in this session's
  scratchpad wcheck/shots.
- Owner: thresholds "fine but should be configurable in settings"; "i meant colors to be
  gradient. slowly like changing between colors with confidence score"; asked which mark is
  more critical (answered: wavy). Built: Settings.doubt_light / doubt_strong (percent fields
  under "Сомнительные слова", wavy below dotted enforced); colour style mixes the two nearest
  steps per word (color-mix in oklab, steps at 0.98 / 0.92 / 0.85 / 0.75 / 0.60, the step
  classes stay as fallback); hover says "Возможно ошибка" / "Скорее ошибка". window_check
  reads settings.json with retries (hit the replace race once): 61/61. Tests 419 passed.
- Owner asked whether confidence is exported, "to feed to llm maybe": only in the JSON output
  (per word). Kept as an idea in docs/IDEAS.md (Exports).
- Owner tried the gradient and thresholds: "yes works". Asked for confidence for an LLM, "both"
  (cb570ae): format "llm" (name-transcript-llm.txt, chip "Для ИИ") and "Копировать для ИИ": a
  note on the marks, then the text with words below the dotted threshold as слово[?66%].
- Owner: "maybe there should be a play/pause button. and how much time passed" -> chose a
  whole-file player (AskUserQuestion). Plan [docs/plans/05-audio-player.md](docs/plans/05-audio-player.md),
  A and B and C1-C2 done: gigaam_app/audio_server.py (127.0.0.1, random token, Range;
  spike: WAV, MP3, 45 min Ogg Opus play and seek in WebView2 from a page loaded with html=);
  controller.audio(file_id, convert) serves the file as it is (PLAYABLE_SUFFIXES) or makes a
  temporary Ogg Opus / MP3 copy ("audio_ready"; 45 min WAV -> Opus took 36 s), deleted at
  close. Page: bar under the text (play/pause, time / total, seek, speed, Space), the spoken
  word highlighted (.w.now) and followed unless the reader scrolled in the last 4 s; timecode
  plays from its line and keeps going, Alt+click from a word; selection "Слушать" stops at its
  end; the fix dialog keeps its WAV clip. Commits 83d3b76, ba928eb, b0859eb, bcaf815.
  Tests 434 passed, 2 skipped; window_check.py --whisper 72/72. Left: C3 (Linux WebKitGTK).
- Owner asked whether beam search / temperature / other re-recognition is planned or tried:
  answered (Whisper beam 5 tried on whole files in session 14, no gain; terms and the
  three-model re-read built; RNNT N-best is plan 03 B1, not tried; Whisper temperature
  sampling on a part not tried; other models plan 03 C1 / plan 01 F).
- Owner tried the player: Space did not work with the seek bar focused (now it does; the bar's
  buttons and speed list give the focus back after a mouse click), and "there should be volume
  too": speaker button (mute) and a volume slider, the level kept as Settings.player_volume.
  window_check 75/75. LLM copy: "it is fine i guess". Owner asked which ideas are worth it:
  answered in chat (recommendation: suggestions for doubtful words from Whisper and CTC).
- Next: owner tries the player and the LLM copy from source; then plan 03 B1 (RNNT N-best,
  maybe Whisper beam / temperature on the selected part only) or other work.

## Session 14 (2026-11-07/08): Whisper beam 5 and terms measured; plan 03 Stage A built

- Owner: "beam search we can try. a list of terms i dk, you may test it a bit. maybe it will
  even transfer to 03 stage A". experiments/whisper/variants.py runs the app's Transcriber
  (Whisper q5_0, Vulkan on the 4070, language auto, the app's VAD chunks) with other
  whisper_full parameters; outputs in build/whisper-test/results/variants/ (gitignored).
  whisper.cpp clears the carried text (no_context) before it adds initial_prompt, so the prompt
  sits in front of every chunk.
- Term lists (picked after seeing the greedy errors, so a best case): lecture "LLM, fine tuning,
  prompt engineering, boilerplate, DeepSeek, Lean 4, ИИ-агент, ТРИЗ, BIM, STEP, UML, Tools
  Calling, reasoning"; call "Ethernet, Wi-Fi, CSMA/CD, CSMA/CA, коллизия, слотовое время, кадр,
  распределение Пуассона". "Wrong terms" = the other file's list.

  | Run | Lecture s | Lecture differ % | Call s | Call differ % |
  | --- | --- | --- | --- | --- |
  | greedy (app today) | 17.5 | 3.61 | 63.9 | 30.5 |
  | beam 5 | 31.0 | 3.83 | 90.7 | 28.9 |
  | greedy + terms | 21.1 | 4.57 | 63.8 | 28.5 |
  | beam 5 + terms | 27.1 | 4.25 | 96.5 | 29.5 |
  | greedy + wrong terms | 14.0 | 4.46 | 76.9 | 28.4 |

  (differ % = words differing from GigaAM RNNT, not an error rate; times vary with GPU load:
  an emulator ran beside it.) No loops in any run; the call's one "is" chunk stays.
- Beam 5: 1.4-1.8x slower, no clear gain (lecture: "бейлер-плейта", "DeepSeq", "Интерсофт";
  call: Ethernet 3 misspellings -> 0, Poisson still wrong). Not worth it for whole files.
- Terms: every listed term came out right. Lecture: Lean 0/5 -> 5/5 (was "LIND-4", "ЛИН"),
  boilerplate (was "Baylor Plate'а"), DeepSeek (was "DeepSync"), ИИ-агента (was "ЕАгента"),
  prompt engineering; also "построй мне каркас" (greedy "построим не каркас"). Call: Пуассон
  0/6 -> 6/6 (was "паосона", "по ассо-классу", "полосонодискретное"), CSMA 1 -> 6.
  Costs: neighbouring Russian forms of English words turn Latin ("промпта" -> "promptа",
  "промптинга" -> "prompting", "пруф" -> "proof"), which is why differ % vs GigaAM goes up;
  one wrong insertion on the call ("и к маме" -> "CSMA" where the talk was about extrema).
  A list from another subject inserted none of its words (0 in both files), but nudged Latin
  spellings too ("LIN", "EA-агента"). No time cost.
- For plan 03: GigaAM (RNNT, CTC) takes no text hint, so a term list only helps when Whisper
  gives one of the readings (now possible: Whisper ships since v0.4.0, plan 03 C1).
- Owner's answers (2026-11-08, AskUserQuestion; in plan 03): readings RNNT, CTC and Whisper
  (when downloaded); a "Термины" field in the fix dialog only (Whisper's prompt for that part,
  saved as Settings.terms); actions in a small bar above the selection.
- Plan 03 Stage A built (2e4371e backend, fa45c59 window; A1-A5 ticked):
  gigaam_app/fix.py (context, cuts, trim_reading, replace_words, spread_words); worker job
  "reread" (decodes only the range with ffmpeg -ss/-t, keeps other models loaded in
  Worker.spare; _ensure reuses a spare); controller clip / reread / apply_fix, "reading" and
  "lines_changed" messages; segments now carry words; options say which models are installed.
  Page: words are spans (p[data-seg], span.w[data-w]); bar above the selection (below it on the
  first line); the timecode plays its line; the fix dialog shows "Сейчас" and each model's reading
  with changed words marked, "Взять" saves at once, the text field + "Сохранить" for hand edits.
- First version cut tightly at the selection: models heard the ends of neighbouring words
  ("Маш" for "наш", "Пай-плайн на") and wrote the part as a sentence (capital, final period).
  Now the piece holds up to 1.5 s / 6 words of context per side and each reading is lined up
  with the current text (difflib) to keep only the selected words; times decide only where that
  fails. experiments/whisper/reread_check.py on the lecture: Whisper with terms gives "DeepSeek",
  "Lean 4. Lean", "boilerplate", "Tools Calling" (but "тактики LIN"); RNNT/CTC readings differ
  little. About 1.3 s for three readings once loaded; the first time loads CTC and Whisper (~8 s).
- Limit: 25 s selection (Whisper's 30 s window with context). Tests 400 passed, 2 skipped;
  window_check.py with --whisper: 47/47 (Windows, off screen; the clip is played muted).
  Screens in this session's scratchpad wcheck/shots (04a-04c).
- Owner tried it from source (dev venv, `-m gigaam_app`): "it does work"; asked how it works and why
  readings differ (answered: another cut of the audio, CTC another decoder, Whisper another model).
  Owner: "i cant click away from the selected part. i kinda want to?" Read as the fix dialog: a click
  on its backdrop now closes it unless the text field was edited (window_check 49/49). Owner
  confirmed: "i highlight text. and i couldnt click away. i needed to press esc. now it works i guess." Not built into a frozen app (no release asked).
- Next: owner tries it from source or a build; then plan 03 Stage B (RNNT beam N-best, doubtful
  words marked) or other work the owner picks.

## Session 13 (2026-11-07): builds with Whisper (C1), release v0.4.0 (C2), plan 04 done

- C1 (05f67ae): build_windows.py and build_linux.py transcribe a short Russian file with
  Whisper through the built CLI: a downloaded model folder is linked (hard link, else symlink,
  else copy) into a temporary GIGAAM_DOWNLOADS; --whisper-model / --whisper-audio default to
  build/whisper-test (app-models/whisper_large_v3_turbo_q5_0, clips/lecture-4.mp3);
  --no-whisper-test skips. window_check.py reuses the helper (WSL: symlink, no 574 MB copy).
- Windows build `C:\MyProjects\GigaAmTranscriber\build\whisper-frozen\app\GigaAmTranscriber`
  (--no-zip, 1234 MiB): Whisper Vulkan 23 words in 31.4 s (first run, shaders), CPU 26.7 s,
  "Требуется ли нам fine tuning ..."; GUI smoke test passed. Linux ~/gigaam-build-whisper
  (1026 MiB, --no-tar): Whisper CPU 19.8 s, same text; window under Xvfb wrote the file.
  window_check.py --whisper under Xvfb in WSL (gigaam-spike venv, from source): 36/36.
- Owner's decisions: version v0.4.0; create models-1 now so the owner's test download comes
  from our release. Created https://github.com/bigflyy/GigaAmTranscriber/releases/tag/models-1
  (target main = 77323f7 on GitHub, not latest; v0.3.0 stays Latest) and uploaded the asset
  (GitHub's digest = our SHA-256). Download test with the HF mirror removed (download.install,
  dev venv): installed from models-1, model.json identical, but 781 s: the first ~10 min
  trickled at about 30 KB/s (under the 30 s read timeout, so no retry), then 2-4 MB/s. HF took
  3.5 min in session 12. Watch the speed when the owner tries it; if GitHub stays slow, an
  idea is to switch address when a download runs far below the other's speed.
- Owner tried build/whisper-frozen: Whisper download from models-1 "like 5 mins", "it
  worked"; release notes "fine".
- Owner's request: "the ui must show with that model the transcript was made" (605c902):
  "Модель: <title>" line under the file status (running, done, cancelled) and the key in the
  list line ("0:09 - готово, Whisper"); kept from the transcript, so right after a settings
  change and for history files. window_check.py: 38 checks.
- window_check once failed "language saved" with "[WinError 5] Access is denied" on replacing
  settings.json (the check reads the file every 0.1 s); rerun passed. Fix (5e77302):
  paths.replace_file retries PermissionError 10 x 0.1 s for settings, history and transcripts.
- Owner asked whether Whisper gains from longer fragments or beam search: answered (30 s fixed
  window; long-form carries the previous text and loops; beam only tried on whole files). Offered,
  not asked for yet: measure beam 5 on our fragments, and a user term list as prompt.
- Old local release copies build/release (v0.3.0) and build/release-linux deleted (owner OK'd).
- Version 0.4.0 (d41aa27). Release assets in `C:\MyProjects\GigaAmTranscriber\build\v0.4.0\release`
  (the owner's app ran from build/whisper-frozen): Windows zip 933.5 MiB (978,793,324 bytes),
  Linux tar.gz 842.9 MiB, licences zip (windows/ + linux/), FFmpeg source, SHA256SUMS
  (`sha256sum -c` OK; archive file counts match the folders). All smoke tests passed, including
  Whisper (Windows Vulkan 2.6 s and CPU 17.9 s; Linux CPU 19.4 s). Sizes filled in
  RELEASE_NOTES.md and README.
- Released (owner: "Publish now"): main pushed (77323f7..2ee04ed, no attribution lines), tag
  v0.4.0, https://github.com/bigflyy/GigaAmTranscriber/releases/tag/v0.4.0 is Latest; GitHub's
  digests of the five assets equal SHA256SUMS. No Docker images (as for v0.3.0; DOCKER.md keeps
  the v0.2.0 tags). Plan 04 finished; the Whisper idea moved to Finished in IDEAS.md.
- Next: plan 03 Stage A (owner's order after Whisper; its questions were not asked yet). The
  owner's app may still run from build/whisper-frozen or build/try: build elsewhere.

## Session 12 (2026-11-07): Whisper download, Settings, CLI, checks, docs (B2-B5)

- Owner's decisions: the model file is hosted on our own models-1 release first, with Hugging Face
  as the backup download ("let it be ours first, but maybe an option for backup download from
  hf"); push the commits when Whisper is released ("push when we release the whisper").
- B2 (e09536b): catalog entry "Whisper" (folder whisper_large_v3_turbo_q5_0, title "Whisper
  large-v3-turbo (q5_0)"). RemoteFile got mirrors (full URLs tried after the release) and role;
  ModelInfo got model_type: download.py writes model.json from catalog.manifest() for it. HF URL
  pinned to commit 5359861c739e955e79d9a303bcbc70fb988958b1 (its X-Linked-ETag is our SHA-256).
  Each address gets 3 tries for network errors; wrong bytes or HTTP errors move to the next one,
  keeping the partial file (resume across addresses); a cancel never tries the mirror.
- Real download (models-1 does not exist yet, so GitHub 404 then HF): 547 MB in 3.5 min,
  model.json identical to the hand-made one in build/whisper-test/app-models.
- B3 (58fa986): Settings.language ("auto" or a 2-3 letter code), passed with each transcribe job
  (Transcriber.set_language, no reload). Settings page: "Язык речи" select only for Whisper
  (21 languages in controller.LANGUAGES; a code from the file outside the list is still shown).
  CLI --language; unknown code exits 2; a note when given with a GigaAM model.
  DEVICE_NAMES got "GPU (Vulkan)". CLI lecture 455 s with Whisper on the 4070: 11.5 s.
- B4 (c017f42): window_check.py --whisper FOLDER (hard-links the model into its temp downloads,
  transcribes a copy of SHORT with language ru): 36/36 on Windows. Not run under Xvfb in WSL yet.
  test_whisper.py real-model test passes with GIGAAM_WHISPER_MODEL_ROOT=build/whisper-test/app-models
  and GIGAAM_PARITY_AUDIO=build/whisper-test/clips/lecture-4.mp3. Full suite: 380 passed, 2 skipped.
- B5 (7567b50): README (intro, settings, CLI, how it works, build, tests), THIRD_PARTY_NOTICES
  (Whisper weights MIT, OpenAI), packaging/licenses/whisper-LICENSE.txt copied by both builds to
  licenses/whisper-model.
- Before release (plan C2): create the models-1 release and upload the q5_0 file as asset
  whisper_large_v3_turbo_q5_0.ggml-large-v3-turbo-q5_0.bin; until then every download falls back
  to HF after one 404. Commits since 77323f7 are not pushed (owner: push at the Whisper release).

## Session 11 (2026-11-07): whisper.cpp shipping build (B0) and the Whisper engine (B1)

- B1 committed (d349913): gigaam_app/whisper_cpp.py (ctypes, no binding package; ggml functions
  live in ggml-base.dll or ggml.dll, looked up in either; backends loaded with
  ggml_backend_load_all_from_path(library folder), since whisper.cpp itself never loads them;
  check_layout() compares whisper_full_default_params with 1.9.5's source defaults),
  gigaam_app/whisper_model.py (model.json type "whisper", chunks one by one, greedy, no_context,
  suppress_nst, token_timestamps; words joined as bytes because tokens split Cyrillic letters;
  chunks capped at 30 s; cancel through abort_callback; device "auto" picks a discrete Vulkan GPU
  before an integrated one, falls back to CPU). engine.Transcriber(language=...) dispatches on
  model.json; AsrModel got joins_chunks and encode(should_cancel=). tests/test_whisper.py.
- Lecture 455 s through the app pipeline on the RTX 4070: 14.7 s (GigaAM 5.8 s), same text as the
  whisper-cli test (3.61% words differ). First run after a new ggml-vulkan.dll: 37 s (shader compile).
- Word times vs GigaAM (experiments/whisper/word_times.py): token times (flash attention on) median
  0.2 s early, 90% within 0.43 s, 4% over 0.5 s, some zero-length words. DTW (aheads LARGE_V3_TURBO,
  needs flash attention off) 90% within 0.26 s, none over 0.5 s, but 16.2 s instead of 10.8 s.
  Kept token times: words only feed the SRT/VTT cues (1 s pause breaks). DTW is the option if
  word timing ever matters more.
- B0: tools/build_whisper_cpp.py (pinned v1.9.5 tarball, SHA-256 in the script, copy in
  third_party/whisper.cpp/; GGML_NATIVE off, BACKEND_DL + CPU_ALL_VARIANTS, Vulkan, OpenMP off,
  WHISPER_BUILD_IS_DEV off) -> third_party/whisper.cpp/windows-x64 (13 DLLs, 53.6 MB; Vulkan 45 MB,
  9 CPU variants about 1 MB each; MSVC builds no zen4/AMX variants) with build-info.json.
  build_windows.py and build_linux.py copy them to _internal/whisper_cpp, check build-info.json,
  add licenses/whisper.cpp, smoke test `gigaam-cli --devices` (new: lists ONNX providers and
  whisper.cpp devices).
- CPU speed: the shipping build is not slower than the OpenMP + native test build (4 lecture chunks,
  8 threads: 53.9 s vs 61.7 s, both about 0.8x real time on a busy machine). The 699 s full-lecture
  CPU run (Stage A: 228 s) ran beside an emulator and builds.
- Linux in WSL without sudo: glslc, libshaderc1 and spirv-headers fetched with `apt download` and
  unpacked into ~/.local/vulkan-tools/root (libvulkan-dev was installed already); the build needs
  CMAKE_PREFIX_PATH, PATH and LD_LIBRARY_PATH pointed there (script docstring); work folder
  ~/whisper-cpp-build/linux-x64. Test model folder: build/whisper-test/app-models (silero copy and
  whisper_large_v3_turbo_q5_0 with model.json, the .bin a hard link).
- Linux build: third_party/whisper.cpp/linux-x64, 18 libraries, 53.3 MB (gcc also builds the zen4,
  cooperlake and sapphirerapids variants). It also needed CPLUS_INCLUDE_PATH to the SPIR-V headers
  (ggml-vulkan finds the package but adds no include folder). Run it from Git Bash with
  MSYS_NO_PATHCONV=1 and `wsl.exe -d Ubuntu --exec bash -lc '...'` (`wsl --` expands $ early).
- Frozen checks passed (B0 done): Windows build/whisper-frozen (1234 MiB folder, program 121 MiB;
  `gigaam-cli --devices` lists Vulkan, both GPUs, CPU; all old smoke tests pass) and Linux
  ~/gigaam-build-whisper in WSL (ldd check includes the whisper libs; no Vulkan GPU in WSL, so
  CPU; CLI and window smoke tests pass). The Windows smoke test has no Whisper transcription yet:
  no catalog entry until B2.
- Next: B2 needs the owner's choice of hosting for ggml-large-v3-turbo-q5_0.bin (574,041,195 bytes,
  SHA-256 394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2): a release asset like
  the models-1 release, or Hugging Face (ggerganov/whisper.cpp). The download needs model.json in
  the folder too (WhisperModel and catalog.installed_folder read it). Then B3 (Settings model and
  language, CLI --model and --language), B4 (window_check steps; most unit tests exist), B5 (Whisper
  weights MIT in the notices; whisper.cpp is in THIRD_PARTY_NOTICES.md already).
- Owner's ideas this session (IDEAS.md): merge GigaAM and Whisper for English terms; a link
  (YouTube) to transcript and an automatic summary (add-on, service or in the app).
- Owner asked for the app icon in Herdr: set with `~/.agent-aggregator/bin/project-icons.ps1 set
  -Project GigaAmTranscriber -File gigaam_app/icons/gigaam.png`.
- A commit got a Claude co-author line and was amended before pushing: no attribution lines here.

## Session 10 (2026-11-07): plan 04 written, Whisper runtimes tested

- Plan docs/plans/04-whisper.md takes over plan 01 F for Whisper; plan 03 C1 now waits on plan 04
  Stage B. Scripts: experiments/whisper/ (README there). Test area (gitignored, about 3.6 GB):
  `C:\MyProjects\GigaAmTranscriber\build\whisper-test\` (audio copies, chunk WAVs, ort-model/,
  ggml-model/, whisper.cpp 1.9.5 source and Vulkan build in src/whisper.cpp-1.9.5/b/bin, results/).
  Results page for the owner (local, has call audio clips, not published):
  `C:\MyProjects\GigaAmTranscriber\build\whisper-test\results\whisper-test.html`.
- RTX 4070, seconds for lecture 455 s / call 45 min: GigaAM DML 5.8 / 19.2; whisper.cpp Vulkan q5_0
  on the app's VAD chunks, greedy 10.6 / 38.4; whisper.cpp whole file 12.2 / 60.7 (call: invented
  text) and beam 5 21.9 / 119 (call: a phrase repeated 184 times); ORT DML fp16 on chunks, batch 4,
  32.4 / 92.5 (q4f16 no faster). whisper.cpp on the Radeon 780M: 37 s lecture; ORT fp16 on the 780M
  crashed ("GPU device instance has been suspended", a TDR). whisper.cpp CPU 8 threads: 228 s lecture.
- Words differing from GigaAM (digits apart): lecture 3.2-4.1% (Whisper writes English terms right:
  LLM, Tools Calling, Prompt Engineering, fine tuning); call 27% (chunks) to 54% (whole file), with
  invented phrases. So: VAD chunks always, GigaAM stays the Russian default.
- ORT findings: the onnx-community fp16 graphs fail with ORT_ENABLE_ALL on the CPU provider
  (SimplifiedLayerNormFusion bug; fall back to EXTENDED). Decoder steps on DirectML cost about
  17 ms per chunk; the merged decoder's If node costs more, decoder_with_past is a bit better;
  KV cache kept on the GPU with IOBinding ("dml" OrtValues). Mel filters match whisper.cpp's to 4e-9.
- whisper.cpp findings: no Windows Vulkan binary is published; built with conda-forge glslc and
  Vulkan headers (README). The first run after a build or driver change spent about 35 s compiling
  shaders (later runs 12 s); ggml-vulkan.dll is 45 MB. Auto language: 128 of 129 call chunks ru,
  one "is". whisper.cpp 1.9.5 also ships Parakeet support (plan 01 F).
- Owner's decision (2026-11-07): whisper.cpp + Vulkan; q5_0 the default download, "configurable (to
  download) in the future" (IDEAS.md). Next: plan 04 Stage B (B0 shipping build of whisper.cpp,
  B1 ctypes engine on the app's VAD chunks). Owner's order after Whisper: plan 03 Stage A.
- Incident: the first queued build ran `cmd.exe /c` from Git Bash without MSYS_NO_PATHCONV, so /c
  became C:/ and an idle cmd.exe held a queue slot; stopped (own process).
- The owner's app was open from build/try during this session: do not build there either while it runs.

## Session 9 (2026-11-06): app icon and Markdown export done; Whisper is next

- Icon: mockups at https://claude.ai/artifact/W1UuSDLLfjZPy1rRvonVm5 (A-E); owner picked A
  (wave into lines), no color named, so blue (app accent). tools/make_icon.py (needs Pillow,
  not an app dependency) writes gigaam_app/icons/gigaam.ico (16-256; 16, 20, 24, 32 px drawn on
  the pixel grid), .png (GTK window) and .svg. Both specs set it; window.py passes
  `icon=` to webview.start (WinForms loads the .ico, otherwise it takes sys.executable's icon).
  Checked: the off-screen dev window carries it (WM_GETICON small and big), both built EXEs
  carry it at 16-256 (PrivateExtractIcons), build smoke tests pass. Linux: wired, not built yet.
- Incident: a build with `--out build/next` ran while the owner had the app open from there;
  rmtree deleted build/next/app models/ and licenses/ before a locked DLL stopped it. Restored
  all 54 files from the v0.3.0 zip (model SHA-256 checked). build_windows.py now renames the old
  folder first and stops if it is in use. Never build into build/next without asking.
- Dev venv: `C:\Users\User\.venvs\gigaam-app` (requirements-build.txt + Pillow), outside Temp
  on purpose: venvs in the Temp scratchpads keep losing python.exe and pythonw.exe (and some
  files) within hours, other .exe files stay; not Defender, cause unknown. Tests: 346 passed,
  1 skipped; window_check 30/30 (with `PYTHONPATH=.` for launchers/cli_main.py from source).
- Markdown format `md` done (824c975): owner chose "title + timed sections":
  `# name.mp3`, `*date · M:SS · GigaAM v3 RNNT*`, then `## MM:SS` sections of about a minute
  (a new one at the first segment 60 s after the section start, or at a 5 s pause after 15 s;
  H:MM:SS in every heading for files of an hour or more). Settings checkbox, MD chip, CLI
  `--formats md`. catalog.ModelInfo got `title` (model_title()). The 45 min phone call gives
  48 sections and needed no escapes. window_check: MD chip check, plus two fixes (the second
  session hard-coded research-2026.mp4; the cancelled-text step read the page too early).
- Owner's order (2026-11-06): Markdown (done), then Whisper, then plan 03 Stage A. Whisper is
  "one of the most important tasks probably" (IDEAS.md, Models). Next: write
  docs/plans/04-whisper.md. It takes over plan 01 Stage F for Whisper (Parakeet and Qwen3-ASR
  stay in Stage F) and feeds plan 03 C1. First step proposed to the owner: a short test of
  large-v3-turbo through ONNX Runtime DirectML (the app's engine) and through whisper.cpp with
  Vulkan (any GPU, quantized), on the 455 s lecture and the 45 min call: speed, accuracy
  against GigaAM, download size. faster-whisper (CTranslate2) is out: NVIDIA only, about 1 GB
  more DLLs. Then a catalog download with a switch in settings. Told the owner that on Russian
  GigaAM is usually more accurate than Whisper; Whisper's gain is other languages and a second
  reading.
- Pushed 2026-11-07 (owner OK'd). Owner saw no icon and no .md: they were running the old
  v0.3.0 build in build/next (16:23, before both commits; PyInstaller's default icon). Fresh
  build made into build/try instead (app open from build/next): smoke tests pass, EXE icon
  checked. Owner tried build/try: icon and md work. Owner's decision (2026-11-07): md stays
  off by default (txt + timestamps), on only when ticked in Settings.

## Session 8 (2026-11-06): release v0.3.0 prepared (plan 02 Stage E), plan 03 drafted

- Owner tried the build in build/next ("they kinda work"), OK'd pushing session 7's commits
  (pushed, fd26e6d) and deleting build/app (deleted). Owner's order: release v0.3.0, then the
  "fix a part of the text" idea (draft plan docs/plans/03-fix-a-part.md, questions not asked yet).
- E1, owner's choice: files without sound are not added; one toast names them
  ("Не добавлено, в файле нет звука: ..."). `controller.has_sound()` asks ffmpeg for an Audio
  stream (photos and silent videos have only Video), so the extension does not matter; folders
  still filter by extension and get a note when nothing matched. Toasts stay 60 ms per character.
- window_check.py (29 checks, Windows and WSL): three steps waited for the controller and then
  read the page too early; failed twice while the GPU was shared. They now wait for the page.
- Licences: THIRD_PARTY_LICENSES.zip has `windows/` (build_windows.py) and `linux/`
  (build_linux.py adds it to the zip in its --release folder and updates SHA256SUMS). Build
  Windows first: it rewrites SHA256SUMS and the zip. This session's WSL scripts (build.sh,
  merge.sh = re-add the Linux line and licences without rebuilding, unpack.sh, wcheck.sh) are in
  `C:\Users\User\AppData\Local\Temp\claude\b3b5ded84d394c69\59f921e3-888c-4266-ac6e-17cc5cc8fa41\scratchpad\wsl`.
- The first Windows release build failed its GUI smoke test ("did not close after WM_CLOSE"):
  another session's GigaAM job held the GPU, the model load ran past the test's 12 s, and closing
  waits for the load. Rerun alone: passes; closing during a normal load takes about 4 s.
  gui_smoke_test.py now gives the app a temporary GIGAAM_CONFIG and GIGAAM_HISTORY (it used the
  owner's).
- Release assets ready in `C:\MyProjects\GigaAmTranscriber\build\release` (Windows zip 916 MiB,
  Linux tar.gz 825 MiB, licences zip, FFmpeg source, SHA256SUMS; `sha256sum -c` passes). Both
  unpacked fresh: 455 s lecture text identical (Windows CLI 20 s on DirectML; Linux 50 s on a busy
  CPU); the unpacked Windows window transcribed the 60 s file. RELEASE_NOTES.md holds the v0.3.0
  notes (draft file removed). Owner OK'd publishing: main pushed, tag v0.3.0 pushed, GitHub
  release created from RELEASE_NOTES.md. Owner chose no Docker images for v0.3.0
  (recognition unchanged; DOCKER.md keeps the v0.2.0 tags).
- Plan 03 decisions (owner): readings shown side by side to pick, no automatic replacement;
  playback of the selection in Stage A. New idea: the app icon (mockups, then fix it), in IDEAS.md.

## Session 7 (2026-11-06): Linux build (C2), docs (C3), owner's requests (B9)

- Owner tried the C1 build ("kinda worked"); auto-start on adding files is fine. Owner asked for
  (1) a question before closing while a file runs and (2) the transcribed files kept between
  sessions. Both done (plan 02 B9). Six commits pushed on the owner's OK; this session's commits
  are not pushed yet. Ideas from the owner went to docs/IDEAS.md.
- Close question: `controller.ask_close()` sends `confirm_close` to the page and the closing event
  returns False; the page's "Закрыть" calls `Api.close_anyway()`. On close the window now calls
  `worker.stop()` (cancel, let the job end and write its partial text, drop waiting jobs) and
  `controller.stop()` (handle the last events, so the cancelled file is remembered). Before this,
  closing mid-file aborted the process on Linux ("terminate called without an active exception")
  and the partial text was not sure to be written.
- History: `gigaam_app/history.py`, one JSON per remembered file (whole transcript with word
  times) in `paths.history_dir()` = `%LOCALAPPDATA%\GigaAmTranscriber\history` or
  `~/.local/share/gigaam-transcriber/history`; `GIGAAM_HISTORY` overrides. Kept: done files and
  cancelled files with text. Controller without `history=` remembers nothing (tests). Restored files
  come first; the page selects the newest at start. Retry keeps the entry's place; a failed retry
  keeps the old result on disk.
- Owner chose: settings save automatically (every change goes to gigaam-config.json), and a
  "Сбросить настройки" button replaced "Сохранить как настройки по умолчанию"; the reset keeps the
  speech search values, which only the file sets. `GIGAAM_CONFIG` names another settings file
  (window_check.py uses a temporary one; 28 checks).
- Windows build with all of this: `C:\MyProjects\GigaAmTranscriber\build\next\app\GigaAmTranscriber\`
  (the old `build\app` was locked by the owner's running window and is partly deleted). The Linux
  tarball in build/release-linux predates the settings change; rebuild it for a release.
- C2, how the frozen Linux app gets PyGObject and WebKitGTK (fits the plan's "system WebKitGTK",
  so not asked): GTK, WebKitGTK, libgirepository, typelibs and FFmpeg come from the system;
  PyGObject is copied in as plain files from Ubuntu's `python3-gi` 3.48.2 (`GIGAAM_GI_DIR`, gi is
  excluded from analysis because PyInstaller's gi hooks would bundle WebKitGTK and set
  GI_TYPELIB_PATH inside the app); libraries in the ldd closure of the system's WebKitGTK, GTK and
  girepository (plus libstdc++, libgcc_s) are dropped from the bundle; `readline` is excluded
  (GPL-3, unused). `paths.restore_child_environment()` (called by both launchers) gives started
  processes the user's LD_LIBRARY_PATH back. Checked: WebKitNetworkProcess and WebKitWebProcess map
  no app libraries, no library name is loaded twice in the window process.
- Build: `tools/build_linux.py` with WSL venv `~/.venvs/gigaam-build` (system Python 3.12.3, no
  system site packages, requirements-build.txt). Run through agg-queue, for example
  `agg-queue.exe run --kind build --what "..." -- wsl.exe -d Ubuntu -- bash <script>` (Git Bash needs
  `MSYS_NO_PATHCONV=1`). Wrapper scripts of this session: scratchpad `wsl/` (build.sh, verify.sh,
  wcheck.sh, unpack.sh) under
  `C:\Users\User\AppData\Local\Temp\claude\b3b5ded84d394c69\5297a77e-1f2f-44cc-b6de-976f4752fc6a\scratchpad`.
  Output: `~/gigaam-build/app/GigaAmTranscriber` (973 MiB, program 115 MiB) and
  `C:\MyProjects\GigaAmTranscriber\build\release-linux\GigaAmTranscriber-v0.2.0-linux-x64.tar.gz`
  (825 MiB, version not bumped yet). Smoke tests pass: CLI 60 s file in 4-9 s, missing WebKitGTK
  message (names only gir1.2-webkit2-4.1), window under a private Xvfb `:97` in 0.7-1.3 s and
  transcribing. Unpacked tarball: permissions 0755 only for the two programs; 455 s lecture on the
  CPU in 34 s, 1.5 GB RAM, text byte-identical to the Windows build.
- Tests: 325 passed, 1 skipped on Windows (dev venv: this session's scratchpad `venv-app`); WSL
  from source with `~/.venvs/gigaam-spike`. New `pytest.ini` (testpaths = tests: on Linux pytest
  collected tools/gui_smoke_test.py). `tools/window_check.py`: 26 checks, both answers of the close
  question, a second window session that must show the remembered files; passes on Windows and
  in WSL under Xvfb; it uses a temporary history folder.
- C3: README (Linux download and build, the list and its folder, close question), THIRD_PARTY_NOTICES
  (PyGObject LGPL with source link, Debian copyrights, no FFmpeg on Linux), draft release notes in
  `docs/RELEASE_NOTES_NEXT.md` (v0.3.0 proposed).
- Open before a release: the Windows build is from C1 (no close question, no history): rebuild;
  `THIRD_PARTY_LICENSES.zip` is built from the Windows licences only, so merge in the Linux ones
  (pygobject, debian); bump the version. Not checked: a real Linux desktop (only WSL + Xvfb), and on
  Linux by hand the file dialog, drop, copy and opening files. ONNX Runtime prints a "GPU device
  discovery failed ... /sys/class/drm/card0" warning in WSL (no DRM device there); harmless.

## Session 6 (2026-11-06): the new window built, Stage B done

- Code: `gigaam_app/web/` (index.html, app.css, app.js; inlined by window.py, no server, no CDN),
  `gigaam_app/controller.py` (queue, settings, status texts; no GUI toolkit), `gigaam_app/window.py`
  (theme, WebView2/WebKitGTK check, `Api` bridge, `Sender`, `main`), `gigaam_app/worker.py` (the
  old Tk `Worker`, moved; now emits `loading` / `load_failed`). `gigaam_app/gui.py` (Tk) is deleted;
  `python -m gigaam_app` and `launchers/gui_main.py` open the new window.
- Behaviour choices made without asking (owner may change them): files start as soon as they are
  added (no "Распознать" button; the mockup had none); settings apply at once, to the next file;
  closing the window while a file runs cancels it (no confirm); a dropped folder adds the media
  files directly inside it; saved-file chips also offer to create a missing format from the text.
- **pywebview bug on GTK:** `evaluate_js` passes the script length in characters where WebKit
  wants bytes, so any script with Cyrillic is cut short ("Unexpected end of script"). The sender
  uses `json.dumps(ensure_ascii=True)`; scripts in tools stay ASCII.
- The model load holds the GIL for about 2 s; the worker sleeps 0.1 s after `loading` so the page
  can show it first. Bridge calls wait during the load.
- Tests: `tests/test_controller.py` (fake worker), `tests/test_window.py`; 313 passed, 1 skipped.
  `tools/window_check.py LONG SHORT --out DIR` drives the real window (19 checks: queue, cancel
  midway, timecodes, create SRT, retry, remove, device change, download dialog against a local
  test model, load error banner): passes on Windows in both themes and in WSL Ubuntu under Xvfb
  (WSL venv `~/.venvs/gigaam-spike` now has requirements.txt installed). Not testable without a
  real mouse: the file dialog, drop, copy to clipboard, opening files and the folder.
- Missing engine: `GIGAAM_PRETEND_NO_WEBVIEW=1` shows the message (MessageBox checked on a hidden
  desktop; on Linux stderr plus zenity/kdialog/xmessage). `GIGAAM_THEME=light|dark` forces a theme.
- `tools/gui_smoke_test.py` now runs the EXE off screen (`GIGAAM_WINDOW_OFFSCREEN=1`) on the
  normal desktop, because WebView2 does not run on a hidden desktop.
- C1 build (`python tools/build_windows.py --no-zip`, through agg-queue): spec drops Tk, adds
  `gigaam_app/web` as data, excludes other pywebview backends and cffi's compiler modules (they
  import distutils, which broke the analysis). Licences added: pywebview, pythonnet, clr_loader,
  cffi, pycparser, bottle, typing_extensions from their metadata; `packaging/licenses/`
  WebView2-SDK-LICENSE/NOTICE (from the 1.0.3856.49 NuGet package) and proxy_tools-LICENSE (MIT
  text; the package has no licence file). Results: program 121 MiB, folder 1180 MiB; CLI smoke
  CPU and DirectML pass; GUI window after 1.8-2.0 s; the 455 s lecture written after 10.5 s
  (`build/app/GigaAmTranscriber/`). No release zip was made.
- Next: C2 (Linux build). Open question there: a frozen app cannot import the system's PyGObject
  (gi is ABI-tied to the system Python); options are PyInstaller's gi hooks (bundle GTK/WebKit,
  large) or building with the system Python 3.12 and adding the system dist-packages path
  (works only on matching distros). Linux FFmpeg: planned to use the system package (the app
  already finds ffmpeg on PATH). Then C3 (README parts done this session; Linux and release notes left).
- Sample audio copies for checks: scratchpad of this session, `audio/` (research-2026.mp4 and a
  60 s cut). Screenshots: its `shots/` folder.

## Session 5 (2026-11-06): new window on pywebview, Stage A done

- C5 (sv-ttk restyle) was built but the owner found it too close to the old window.
  Not committed; the whole diff is kept outside the repo at
  `C:\Users\User\AppData\Local\Temp\claude\b3b5ded84d394c69\3f818aad-2f5d-47ea-8f62-788af417f8b8\scratchpad\c5-backup\c5-sv-ttk.patch`.
  Two side fixes from it were committed: the smoke test reads the title with
  GetWindowTextW (11edf89), and the first model load waits for the window to draw (101b70c).
- Mockups: https://claude.ai/artifact/32pVRs6kmWRDDUiss5sYby. **Owner chose design B**
  (file list on the left: done, running, waiting; selected file's progress and live text on the right).
- **Owner decisions:** build it in HTML/CSS with pywebview; Linux too, using the system
  WebKitGTK (the app names the package if it is missing); Linux recognition on the CPU
  first, NVIDIA later; ONNX Runtime WebGPU (Vulkan) as a later experiment for a light
  Linux GPU option. Owner accepted the webview start time (dark frame about 1.2 s, content
  about 1.75 s, against 0.85 s for Tk) on 2026-11-06; no PyInstaller splash.
- Spike results (`experiments/webview_spike/`, pywebview 6.2.1): bridge both ways, pushed
  lines and theme detection work on Windows (WebView2 156) and WSL Ubuntu 24.04 (WebKitGTK 2.52).
  Frozen on Windows: +2 MB; window frame at 1.3-1.6 s, page at 2.5-2.7 s (Tk: 0.85 s).
  Rechecked warm (5 runs each, from process start, frozen): frame 1.2 s, page 1.75 s.
  Where it goes: Python + pywebview import 0.45 s, pythonnet/.NET + WinForms 0.7 s,
  WebView2 start and page 0.5 s. A kept profile (`private_mode=False`) does not help;
  `background_color` does not change timing but removes the white flash (frame shows
  in the app's dark colour). Bench (bench.py, bench_frozen.py, a frozen build):
  `C:\Users\User\AppData\Local\Temp\claude\b3b5ded84d394c69\6a3c0658-6d34-4248-a107-e790afcad1b6\scratchpad\speed`.
  Without WebView2 pywebview falls back to the IE engine silently, so the app must check (B6).
  Drop and the file dialog were not tested (need a real mouse).
- Testing: WebView2 does not paint on a hidden desktop; use an off-screen window
  (x, y = -6000, `focus=False`) and PrintWindow. In WSL, unset `WAYLAND_DISPLAY` and set
  `GDK_BACKEND=x11` under Xvfb; once this session forgot it and a spike window showed on
  the owner's screen through WSLg for a few seconds.
- Dev venv for this session: `C:\Users\User\AppData\Local\Temp\claude\b3b5ded84d394c69\3f818aad-2f5d-47ea-8f62-788af417f8b8\scratchpad\venv-app`
  (requirements-build.txt + pywebview); the session 3 venv lost its python.exe.
  Tests: 280 passed, 1 skipped. WSL venv: `~/.venvs/gigaam-spike` (system site packages for gi).

## Decisions (approved by the owner on 2026-11-04)

- Drop PyTorch from the shipped app. Run GigaAM on ONNX Runtime with the
  DirectML provider (any DX12 GPU) and CPU fallback, in one onedir build.
  PyTorch stays only as a developer tool for exporting checkpoints to ONNX.
- Release v0.2.0: one Windows zip (GUI + console CLI, RNNT and CTC bundled),
  updated Docker images. Speaker diarization is NOT part of it (owner: not now).
- Old builds in `dist/` may be deleted once the new build is verified.
- Commit and publish the release only after the owner has seen the new build work
  (owner confirmed in session 3).

## Session 4 (2026-11-05): B2 done (not adopted), B6 built, multilingual dropped

Commits from 0d7dd4a on main, pushed. Tests: 280 passed, 1 skipped
(parity), with the session 3 venv
`C:\Users\User\AppData\Local\Temp\claude\b3b5ded84d394c69\740fa774-5b91-4234-b11a-c5b322975530\scratchpad\venv-app`.

**B2, fp16 compute on DirectML: not adopted.** `experiments/onnx_runtime/fp16_encoder.py`
converts the encoder explicitly: fp16 everywhere except the mel front-end (log of
1e-9 powers) and the frame-length arithmetic (fp16 is exact only to 2048). The
onnxconverter-common converter failed (left the graph's Cast(to=float) nodes,
type errors, then all-NaN output). RNNT, 7 files / 2 h of audio, encoder time:

| GPU | fp32 | fp16 | Text vs fp32 |
| --- | ---: | ---: | --- |
| RTX 4070 Laptop (DML device 0) | 42.6 s | 40.8 s | lecture identical; `2023 06 10 12 08 59.mp3` loses 10 of 2863 words ("Так, вторая группа.", dialogue dashes) |
| Radeon 780M iGPU (DML device 1) | 175 s | 107 s | same kind of differences |

Keeping Softmax and LayerNorm in fp32 did not help (still differs, and adds a diff
on the lecture). Only the iGPU would gain, and the text changes, so the app stays
fp32. Side finding: DML device 0 is the RTX on this laptop; the app does not pick
an adapter (DirectML's default).

**B6, downloads of extra models (code done; no model uses it yet).**
- Models: `multilingual_ctc` (220M, 845 MB) and `multilingual_large_ctc` (600M,
  2.2 GB), the two v0.1 offered. Char-level CTC (Latin, Cyrillic, Kazakh letters),
  lowercase, no punctuation. Checkpoints are float32 and NOT fp16-exact; lossy fp16
  storage changed 8 tokens on a Russian file, so they ship fp32. The 600M weights
  exceed the 2 GB protobuf and 2 GiB GitHub asset limits: `export_models.py` now puts
  weights above 1.8 GiB into `encoder.data1` / `encoder.data2` (external data, at most
  1.5 GiB each). v3_e2e_ctc re-exports byte for byte. Max |onnx - torch|: 2.5e-4 and 8.8e-4.
- Speed on DML (RTX): 220M like v3 (lecture 4.6 s); 600M 1.7x slower, load 9 s cold.
  On English audio both write Cyrillic transliteration (that file is out of domain).
- App: `gigaam_app/catalog.py` (keys RNNT, CTC; Multilingual entries were removed, see below;
  sizes and SHA-256 of each file in code; v0.1 names as aliases),
  `gigaam_app/download.py` (staging `<folder>.partial`, SHA-256 per file, HTTP Range
  resume, 3 attempts, cancel, disk space check, rename when all pass),
  `paths.downloads_dir()` (`%LOCALAPPDATA%\GigaAmTranscriber\models`, `GIGAAM_DOWNLOADS`).
  CLI `--list-models`, `--download MODEL`; GUI asks before downloading, progress and
  cancel. Bug fixed on the way: v0.2.0 rejected v0.1 settings naming a multilingual model.
- Tested: `tests/test_download.py` (17 tests, local HTTP server: damaged, cut,
  resumed, cancelled, Range ignored, 404, too long, no space). GUI end to end in
  process with the Tk root withdrawn (never shown): large model cancelled at 312 MB,
  resumed with `Range: bytes=327155712-`, loaded; small model downloaded from
  "Распознать", transcribed a file. Docker `--download` is documented but not run.
- **Owner decision: multilingual GigaAM dropped.** Ignoring case and punctuation,
  its Russian text differs from RNNT by 5% (lecture), 10% (phone call) and 26%
  (multi-speaker class), and English comes out transliterated. Removed from the
  catalog, GUI and docs; v0.1 settings that chose it load with RNNT. The downloader,
  the external-data export and `tools/stage_model_assets.py` stay for future models
  (Stage F, B9, diarization models). Release tag `models-1` is not created.
- Owner: for English and other languages only Whisper-class models make sense.
  Plan Stage F (before E) compares Parakeet TDT 0.6B v3, Whisper large-v3-turbo and
  Qwen3-ASR on labelled Russian and English audio. B9: int8 encoder for CPU-only
  machines as an optional download (owner suggested q8/q4).
- Owner tried the app from source: it works. Owner wants a nicer window design: plan C5.
- No release date. v0.2.1/v0.3.0 has little visible change so far (v0.1 settings fix);
  a release makes sense with B9 or Stage F.

## Release v0.2.0 (session 3, 2026-11-04): published

- Dev venv recreated (scratchpad `venv-app` of session 3); 261 passed, 1 skipped
  (the parity test, which needs `GIGAAM_PARITY_AUDIO` / `GIGAAM_PARITY_REFERENCE`).
- Rewrite committed in 9 commits (8c4135e..eba7650) and pushed to main.
- GitHub release v0.2.0 at eba7650, marked Latest:
  https://github.com/bigflyy/GigaAmTranscriber/releases/tag/v0.2.0
  Four assets uploaded; GitHub's SHA-256 digests match SHA256SUMS.txt, and a fresh
  download of all assets passed `sha256sum -c` (the first `gh release download` of the
  zip broke off with an HTTP/2 stream error; `curl -C -` resumed it).
- Workflow "Publish CPU and CUDA containers" run 41867784548 with v0.2.0: both jobs
  passed. Pushed `ghcr.io/bigflyy/gigaamtranscriber:v0.2.0-cpu` / `:cpu`
  (sha256:73cf43eb...) and `:v0.2.0-cuda` / `:cuda` (sha256:c615b94f...).
  The workflow smoke test runs `--version` and transcribes a 2 s silent file offline
  with RNNT and CTC: it proves the image starts and loads both models without network,
  but the encoder does not run on speech there. Real speech was checked only on the
  locally built CPU image (session 2). The CUDA image is still not GPU-tested.
- Remaining work: plan items B2 (fp16 on DirectML), B6 (downloads of extra models),
  and Stage E (speaker diarization, owner: not now).

## State of the rewrite (session 2, 2026-11-04)

Done and verified in session 2:

- Tests: `tests/test_decoders.py`, `test_outputs.py`, `test_config.py`, `test_cli.py`,
  `test_engine.py` (pipeline with fakes), `test_models.py` (real models, optional parity
  via `GIGAAM_PARITY_AUDIO` / `GIGAAM_PARITY_REFERENCE`). 261 passed; parity passes on
  DirectML and CPU.
- Windows build: `packaging/GigaAmTranscriber.spec` (two EXEs, one `_internal`),
  `packaging/README.txt`, `packaging/licenses/` (Silero, DirectML texts),
  `tools/build_windows.py` (checks, build, payload, licences, smoke tests, zip, SHA256SUMS),
  `tools/gui_smoke_test.py` (GUI EXE on a hidden desktop, PrintWindow capture, WM_CLOSE).
  Output: `build/app/GigaAmTranscriber/` and `build/release/`.
- Fixes found by testing the frozen build: PyInstaller took `tcl86t.dll` from
  `C:\ProgramData\miniconda3\Library\bin` on PATH (window crashed); the build now runs
  PyInstaller with a clean PATH and checks every DLL. The CLI failed on file names outside
  the console code page when output was redirected; fixed (`safe_console`). The first
  model load delayed the window to 3-5 s; now it starts 150 ms after the window (about 1 s).
- CLI expands wildcards itself (cmd.exe does not).
- `asr.py` calls `onnxruntime.preload_dlls()` before CUDA sessions (Docker CUDA image).
- Removed torch-era files: transcribe.py, gui.py, gui_help.py, app_config.py, model_catalog.py,
  build_release.py, prepare_release.py, benchmark.py, giga.py, release/, tests/test_desktop.py,
  requirements-cpu.txt, setup.py (upstream packaging that read requirements.txt),
  README_TRANSCRIBER.md (folded into README.md), debug files. `gigaam/` stays: the export
  tools and experiments use it.
- New requirements: `requirements.txt` (app), `requirements-build.txt`, `requirements-export.txt`.
- Docs rewritten: README.md, DOCKER.md, RELEASE_NOTES.md, BENCHMARK.md, RELEASE_TESTS.md,
  THIRD_PARTY_NOTICES.md, gigaam-config.example.json (version 2).
- Dockerfile: two stages, export with CPU torch in stage 1, final image has no torch;
  `ORT_VARIANT=cpu|cuda`. Workflow builds both and smoke-tests offline.
- `third_party/` (gitignored) holds `ffmpeg/FFmpeg-8.0.1-source.zip` and
  `v0.1.0/THIRD_PARTY_LICENSES.zip`, copied out of `dist/` with matching checksums.

- Final build verified (end of session 2): `build/release/` holds
  `GigaAmTranscriber-v0.2.0-windows-x64.zip` (917 MiB, SHA-256 b790348e...),
  `THIRD_PARTY_LICENSES.zip`, `FFmpeg-8.0.1-source.zip`, `SHA256SUMS.txt`. The zip was
  unpacked to a fresh folder and tested there: GUI on a hidden desktop transcribed the
  455 s lecture (window 1.6 s, text identical to v0.1), CLI on CPU and DirectML.
- Docker CPU image built locally (`gigaam-transcriber:cpu`, 2.81 GB): offline RNNT and CTC
  work, RNNT text identical to v0.1. The CUDA image is not built or GPU-tested locally.
  Docker Desktop pulled from PyPI at ~60 kB/s while the host got 1.9 MB/s; its only proxy
  is the built-in `http.docker.internal:3128` in "system" mode (Windows proxy is off). The
  owner chose to leave Docker Desktop settings as they are.
- `dist/` deleted (owner approved; v0.1.0 assets are all on the GitHub release).
Dev venv: scratchpad `venv-app` of session 3 (may be gone); recreate with
`uv venv venv-app --python C:\Users\User\.conda\envs\cuda-torch2\python.exe` and
`uv pip install -r requirements-build.txt`. Run the build with that venv's python.


## Measurements (2026-11-04, Ryzen 7 7840HS, RTX 4070 Laptop 8 GB)

Sample: `C:\Users\User\Downloads\research-2026.mp4`, 455 s, one speaker, 26 chunks.
"First file" = first transcription in a fresh process, including CUDA warm-up.

| Pipeline | Startup to ready | First file | Second file | Text vs reference |
| --- | ---: | ---: | ---: | --- |
| Old, torch CUDA (source, warm disk) | 14.5 s | 37.7 s | 21.6 s | reference uses CPU fp32 |
| Old, torch CPU 8 threads | 10.8 s | 40.4 s | - | reference |
| Old, onefile EXE CUDA / CPU (BENCHMARK.md) | 129 s / 26 s before the window appears | | | |
| ORT CUDA EP fp32 | 3.1 s | 4.0 s | 3.8 s | identical (932/932 words) |
| ORT DirectML fp32 | 2.0 s | 6.9 s | 5.0 s | identical |
| ORT CPU fp32, 8 threads | 2.0 s | 25 s | 25 s | identical |
| ORT CPU int8 (MatMul only), 8 threads | 1.1 s | 14.4 s | 17.4 s | 9 small diffs in 932 words (punctuation, hyphens) |

Where the old pipeline loses time, for the same file on CUDA:

- `import torch` 4-9 s; torch CUDA libraries are 3.9 GB, which forces the 3.7 GB EXE.
- Onefile EXE unpacks everything to %TEMP% on every launch: the 129 s / 26 s above.
- MD5 of the 449 MB checkpoint on every load (~1 s), then a pickle `torch.load`
  with `weights_only=False` (runs arbitrary code from a downloaded file).
- The GUI loads the model again for every file.
- Audio is decoded by ffmpeg twice (`vad_utils.segment_audio_file`).
- Silero VAD in torch, one thread, about 14,000 sequential calls: 8-10 s.
  ORT with the audio cut into parallel rows: 1.3 s, same boundaries except one 0.1 s shift.
- RNNT greedy decoding: 13.5 s on GPU, slower than the encoder. It runs the
  prediction LSTM on every frame although its output only changes after an
  emitted token, recomputes the encoder projection per frame, and syncs the GPU
  with `.item()` per step. A numpy version with both fixes: 0.9 s.
- No batching; the first CUDA run spends ~11 s warming kernels for new shapes.

## Diarization findings (sherpa-onnx 2.0.1, CPU, 8 threads)

- Pipeline: pyannote segmentation-3.0 ONNX (6 MB) + speaker embedding ONNX + clustering.
- Speed about 10x realtime on CPU (23 min file in ~145 s). This is slower than ASR on GPU.
- Single-speaker lecture: 1 speaker found (correct).
- 23 min multi-speaker file `2023 06 10 10 34 50.mp3`, WeSpeaker ResNet34:
  threshold 0.5 gives 19 speakers, 0.8 gives 4. True count unknown.
- 3D-Speaker ERes2Net base: 88 speakers at 0.8, unusable as configured.
- Conclusion: works, but the clustering threshold needs tuning on a labelled
  recording, and a "number of speakers" option is needed for when the user knows it.

## Files and storage

- Prototype code: `experiments/onnx_runtime/` (see its README).
- Session 1 scratchpad (reference JSON `ref_torch_cpu.json`, `short.m4a`):
  `C:\Users\User\AppData\Local\Temp\claude\b3b5ded84d394c69\1b972041-92b6-47ff-9690-27ace02d4adf\scratchpad`.
  Session 2 copies are in its scratchpad `ref/`.
- Storage rule from the owner: up to ~3 GB of new files without asking. `dist/` is deleted;
  the FFmpeg source and the old licence zip are in `third_party/` (gitignored).

## Linux migration

Written 2026-12-13 by the linux-move session (C:\MyProjects\linux-move\docs\plans\01-move-to-ubuntu.md), from
reading the code. Target: Ubuntu 26.04 LTS on this PC, dual boot, Wayland only; Windows stays for Windows-only
work. The move copies the folder whole, so untracked and ignored files travel with it.

- Windows release (tools/build_windows.py, packaging/GigaAmTranscriber.spec, launchers/*.py -> gigaam-cli.exe and
  GigaAmTranscriber.exe, bundled ffmpeg.exe, windows-x64 zip): stays Windows-only; build it after booting
  Windows, or later on a CI Windows runner (docs/IDEAS.md) - medium
- tools/gui_smoke_test.py (hidden desktop, PrintWindow, WM_CLOSE on the EXE): Windows-only; Linux already has the
  Xvfb smoke test in tools/build_linux.py and tools/window_check.py - easy (nothing to port)
- tools/wsl_build.sh (wsl.exe + agg-queue.exe wrapper, models default /mnt/c/Users/User/AppData/Local/
  GigaAmTranscriber/models): run tools/build_linux.py natively; models from ~/.local/share/gigaam-transcriber/
  models (copy them over from the Windows partition) - easy
- Linux build venv ~/.venvs/gigaam-build was made in WSL Ubuntu 24.04 (Python 3.12, glibc 2.39). 26.04 has a
  newer Python, so the pinned wheels (numpy, onnxruntime 1.23.0, ctranslate2, pyinstaller) must exist for it
  (to check). A release built on 26.04 needs its newer glibc, so build releases in an Ubuntu 24.04 container
  (distrobox/docker) to keep 24.04 users - medium
- (Done 2026-12-25 with WebGPU instead of CUDA, see "Linux on the video card".) onnxruntime-directml (requirements.txt, win32 marker; DmlExecutionProvider in gigaam_app/asr.py, worker.py):
  Linux gets the CPU onnxruntime. For the RTX 4070 install onnxruntime-gpu[cuda,cudnn]==1.23.0 as the Dockerfile
  cuda variant does (asr.py already handles the CUDA provider) - easy for dev, hard to ship in the tar.gz
- gigaam-config.json (untracked dev settings) has "device": "GPU"; with the CPU onnxruntime GigaAM stops with
  "No GPU provider in this build"; use "Auto" or install onnxruntime-gpu - easy
- gigaam_app/window.py: Edge WebView2 via pythonnet, winreg checks, MessageBoxW. The GTK/WebKitGTK branch exists
  (apt python3-gi gir1.2-webkit2-4.1; a source venv needs --system-site-packages) but was only tested under WSL +
  Xvfb: check drag and drop, the file dialog and the dark theme on GNOME Wayland, and that gir1.2-webkit2-4.1 is
  still packaged in 26.04 - medium
- third_party/whisper.cpp/windows-x64/*.dll (Vulkan SDK from C:/Users/User/.venvs/vulkan-build): linux-x64/*.so is
  already built with Vulkan; needs libvulkan1 and the NVIDIA driver. Rebuild with tools/build_whisper_cpp.py after
  apt install cmake ninja-build g++ libvulkan-dev spirv-headers glslc - easy
- Bundled ffmpeg.exe (gigaam_app/paths.py ffmpeg_executable): Linux uses the system ffmpeg (apt install ffmpeg),
  as the Linux build already does - easy
- Dev envs C:\Users\User\.venvs\gigaam-app and the WSL ~/.venvs (gigaam-v4, cpu-asr-exp, diar-exp): recreate in
  ~/.venvs on Ubuntu (pytorch.org Linux CUDA wheels for requirements-export.txt); drop Git Bash, MSYS_NO_PATHCONV,
  cygpath, agg-queue.exe and C:\ paths from the workflow notes here - easy
- Docker (Dockerfile, DOCKER.md), so far built with Docker Desktop on WSL2: native Docker Engine; the cuda image
  needs nvidia-container-toolkit - easy
- Works on Linux unchanged: gigaam/, gigaam_app/ (XDG data paths, xdg-open, .so loading), the CLI, tests/,
  tools/build_linux.py, packaging/GigaAmTranscriber-linux.spec, .github/workflows/publish-containers.yml
