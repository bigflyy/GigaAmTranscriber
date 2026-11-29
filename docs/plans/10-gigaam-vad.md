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

- [ ] **A1** Export GigaAM VAD to ONNX (gigaam-v4 venv), check ONNX against PyTorch on a few files; size and CPU time for the 19 min lecture against Silero's
- [ ] **A2** Cut the four Stage A recordings of plan 09 (lecture, call 2023, interview, Аудиозапись) with Silero (app settings) and GigaAM VAD (upstream settings), each also with 30 s pieces; read every cut with the app's v4 RNNT on DirectML
- [ ] **A3** Compare: speech found and missed (start and end of each piece, total speech time), words that differ between the cuts, pieces where one cut splits a word; a review page with audio for the places that differ (local only: owner's recordings)
- [ ] **A4** Owner listens and marks; decides whether GigaAM VAD (and 30 s) goes into the app

### Stage B: in the app (only if A4 says so)

- [ ] **B1** GigaAM VAD in the app's streaming chunk finder (or beside it, chosen in Настройки -> Дополнительно), its model in the release zip, tests
- [ ] **B2** Speed in BENCHMARK.md, release notes, the next release
