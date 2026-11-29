# GigaAM VAD against Silero VAD

Owner 2026-11-29: "did we test silerovad vs gigaam vad? or was it built in or what?" Answer: not tested;
the app has cut audio with Silero VAD since v0.1 (ONNX port in v0.2). Owner chose "Plan the Silero vs
GigaAM VAD test", to run after v0.9.1.

Facts (Habr article on GigaAM-v4, 2026-11-27; vendored gigaam/vad_utils.py at upstream e9bbf2e):

- GigaAM VAD: a 5-block Conformer, hidden size 128, 1.33M parameters, 16 kHz, 10 s windows;
  `GigaAMVAD.to_onnx` exists in gigaam/vad_utils.py.
- Upstream long-form test (2544 recordings, 89.41 h, v4 RNNT raw head): WER 10.1 % cut by GigaAM
  VAD against 10.8 % cut by pyannote. Silero VAD 6.3 only in a ROC-AUC chart, no WER.
- Upstream settings: speech starts at 0.5, the pause counter starts below 0.35, pauses up to 700 ms
  are merged, 200 ms padding at each edge, pieces up to 30 s (longer ones cut at the longest pause
  or the lowest speech probability away from the edges).
- Ours (Silero): threshold 0.5, min silence 2000 ms, padding 250 ms, pieces up to 25 s
  (Settings.vad, gigaam_app/vad.py ChunkFinder).

Questions for the test: does GigaAM VAD give better words with v4 RNNT on our recordings, does it
lose or invent speech, how fast is it on the CPU (it runs over the whole file before recognition),
and do 30 s pieces help either VAD.

### Stage A: measure (no app changes)

- [x] **A1** Export GigaAM VAD to ONNX (gigaam-v4 venv), check ONNX against PyTorch on a few files; size and CPU time for the 19 min lecture against Silero's
- [x] **A2** Cut the four Stage A recordings of plan 09 (lecture, call 2023, interview, Аудиозапись) with Silero (app settings) and GigaAM VAD (upstream settings), each also with 30 s pieces; read every cut with the app's v4 RNNT on DirectML
- [x] **A3** Compare: speech found and missed (start and end of each piece, total speech time), words that differ between the cuts, pieces where one cut splits a word; a review page with audio for the places that differ (local only: owner's recordings)
- [ ] **A4** Owner listens and marks; decides whether GigaAM VAD (and 30 s) goes into the app

### Stage A findings (session 38, 2026-11-29)

Scripts in experiments/gigaam_vad (export_vad.py in the gigaam-v4 venv, cut_and_read.py in the
app venv, vad_review.py), data in build/gigaam-vad-test (local only: owner's recordings).

- A1: the checkpoint's front end is not centred (center False), so each 10 s window needs only its
  own samples and the windows are independent. vad_windows.onnx (raw audio window in, probability per
  40 ms out, log-mel inside) is 8.1 MiB (Silero's scan model: 1.2 MiB). Against upstream PyTorch on
  the lecture and the 2023 call: largest probability difference 0.000008, no step crosses 0.5, the
  same pieces; the torch-free copy of upstream's cutting (gigaam_vad_onnx.segment) gives the same
  pieces as upstream segment_audio_file. CPU time on the 19 min lecture (PC busy with other jobs,
  so only the order of size): GigaAM VAD 1.9-3.4 s on 4 threads, 5.5 s on 1; Silero 6.6 s
  on 1 thread (the app's setting). On the 2 h file 21 s against 57 s. GigaAM VAD runs before
  recognition can start for a window; Silero runs alongside it in the app.
- A2 (v4 RNNT on DirectML, words per cut; Silero 25 = the app now, 2061 words on the lecture as in
  the v0.9.1 release test):

  | File | Silero 25 | Silero 30 | GigaAM 30 | GigaAM 25 |
  |---|---|---|---|---|
  | Lecture 19 min: pieces / words | 65 / 2061 | 53 / 2065 | 108 / 2064 | 112 / 2062 |
  | Call 2023, 23 min | 70 / 1546 | 56 / 1541 | 283 / 1545 | 283 / 1545 |
  | Interview 83 min | 286 / 10940 | 242 / 10945 | 350 / 10951 | 387 / 10944 |
  | Аудиозапись 2 h | 421 / 13097 | 354 / 13113 | 627 / 13557 | 687 / 13615 |

  GigaAM's pieces hold 5-25 % less audio (tight 200 ms padding, pauses over 0.7 s left out).
- A3: Silero 25 against GigaAM 30 differ at 35 / 118 / 319 / 572 places (59 / 188 / 524 / 1665
  words). Speech really lost (a word one cut wrote where the other had no piece and wrote no such
  word within 1 s): GigaAM loses 0 / 6 / 10 / 16 words, Silero 0 / 0 / 1 / 19; mostly a word at a
  piece edge. (A plain "word outside the other's pieces" count gave 17 / 82 / 53 / 53 against GigaAM:
  word times of long pieces reach past GigaAM's tight edges while it still reads the word.)
  Аудиозапись's 460 extra words with GigaAM are mostly English: in short pieces v4 writes English
  speech in Latin (6231 Latin words against 5895) that it drops inside long mostly-Russian pieces;
  383 of them at piece edges. Most other places are "context": the same words inside a piece of
  both cuts, read differently because the surrounding audio differs. 25 against 30 s changes little
  for GigaAM (0-145 places) and more for Silero (22-378).
- Review page `C:\MyProjects\GigaAmTranscriber\build\gigaam-vad-test\review.html` (8.4 MB, local
  only): 30 places per file for Silero 25 / GigaAM 30, 8 per file for Silero 25 / 30 and GigaAM 30 / 25,
  lost speech first; each with a clip, both texts, a strip of both cuts' pieces and four buttons.
- Speed of reading not measured cleanly (the same call pieces took 18 s once and 35 s once): measure
  on an idle PC if Stage B goes ahead.

### Stage B: in the app (only if A4 says so)

- [ ] **B1** GigaAM VAD in the app's streaming chunk finder (or beside it, chosen in Настройки -> Дополнительно), its model in the release zip, tests
- [ ] **B2** Speed in BENCHMARK.md, release notes, the next release
