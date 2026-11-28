# GigaAM-v4 in the app

Owner 2026-11-28: "giga am v4 just dropped. can we update and test it already?"

Facts checked 2026-11-28 (upstream salute-developers/GigaAM, commit e9bbf2e of 2026-11-27, PR #102;
Hugging Face ai-sage/GigaAM-v4, MIT):

- Models `v4_rnnt` (238M, model.safetensors 486 MB) and `v4_ctc` (234M, 472 MB): Russian and
  English, a new encoder (Zapformer instead of Conformer), and two text heads in one model:
  `e2e` (punctuation and capitals, what the app shows today with v3_e2e) and `raw`. The RNNT
  repo has two tokenizers (e2e_tokenizer.model, raw_tokenizer.model).
- Upstream WER table (evaluation.md), average of nine Russian sets: v4 RNNT 5.99, v4 CTC 6.33,
  v3 RNNT 9.51, v3 CTC 9.72. "Synth IT Terms" (English terms in Russian speech, the weak spot
  the owner hit on lectures, docs/IDEAS.md 2026-11-07): v4 RNNT 5.07 against v3 RNNT 15.27 and
  Whisper large-v3 9.63. English average: v4 RNNT 7.28, Whisper large-v3 7.70. Their numbers,
  their test sets: ours still need checking (Stage A).
- Also new upstream: streaming (160/320/640 ms), a GigaAM VAD, word timestamps, and their own
  ONNX export. Our app has its own export (tools/export_models.py: log-mel and encoder in one
  graph, RNNT head in numpy) and a vendored copy of the old package in gigaam/, so the new
  encoder and the second head need work on our side.
- GigaAM-Multilingual-v2 (774M, 21 languages) came out with it; not in this plan.

### Stage A: try it next to v3 (no app changes)

- [x] **A1** Export venv `~/.venvs/gigaam-v4` (CPU PyTorch is enough for export and a reference run) with upstream GigaAM at e9bbf2e; download v4_rnnt and v4_ctc
- [x] **A2** Upstream PyTorch v4 RNNT and CTC (e2e head) against the app's v3 RNNT on our files: the 15 s lab clip, the nlp-lab05 lecture (English terms), build/cpu-asr-test interview, call2023, audiozapis; words that differ, the English terms, time on the CPU
  Done 2026-11-28 (experiments/gigaam_v4/read_v4.py on the app's v3 pieces; page build/gigaam-v4-test/review.html by review_page.py, local only: owner's recordings). Words differing from v3 (fillers and punctuation left out): lecture 5.4%, call 18.6%, interview 11.9%, Аудиозапись 59.4% (half English: v3 wrote English as gibberish, v4 as English). v4 drops fillers ("э-э-э", "м-м": v3 wrote 54 in the lecture, v4 none). Not all better: in the 2023 call v4 RNNT spelt network terms in Cyrillic ("типи, ю дипи", "айпиви шесть") where v3 wrote TCP, UDP, NTP (Latin words 38 -> 13), and its sentences run on more (fewer full stops). v4 CTC sometimes starts a piece with mixed-script junk. v4 has no language setting (only Multilingual-v2 has). CPU PyTorch time, 8 threads: RNNT 95 s for the 19 min lecture, about what v3 took in PyTorch in v0.1 (40 s for 7.5 min); CTC about 1.3-1.9x faster than RNNT. Hyphen-only changes ("логит-процессор" / "логит процессор") still count as differences.
- [x] **A3** Review page with the differences side by side, each with its audio, for the owner to listen; owner decides whether v4 goes into the app and as what (new default or an extra choice)
  Owner's marks 2026-11-28 (experiments/gigaam_v4/owner-marks-2026-11-28.json, 160 places, 40 per file, chosen with English words first, then the longest): v4 right 88, v3 right 29, both right 28, both wrong 15. Lecture 20:6, call 16:12, interview 12:11 (10 both wrong: hard audio), Аудиозапись 40:0 (English speech). Where v3 won: in the call 8 of 12 are English abbreviations v4 spelt in Cyrillic (GPT -> "ДжипТ", TCP -> "типи", ARP -> "АРПИ", NTP -> "НДП", IPv6 -> "айпиви шесть"); the raw head does the same (Latin words 12 vs 13); elsewhere v4 left words out or merged them ("до фига бота" -> "дофига", "нехорошо, ка там" -> "не хорошо, катом"), and wrote numbers as digits ("2 млн", "24-го") in places it also lost words. Owner's decision 2026-11-28 (shown these numbers): v4 becomes the default model; v3 RNNT and CTC stay selectable (for calls full of English abbreviations). Open for Stage B: whether v4's confidence is low on those Cyrillic terms, so the Whisper suggestion search would offer the Latin spelling.

### Stage B: v4 on ONNX Runtime

- [ ] **B1** Update the vendored gigaam/ to upstream e9bbf2e, keeping the v3 exports reproducible
- [ ] **B2** tools/export_models.py for v4: Zapformer encoder with the log-mel front end in one graph, the e2e RNNT head (and its vocab) in head.npz; CTC with the e2e head
- [ ] **B3** App decoding for v4 (frame duration, token confidence for the wavy words, word times, the suggestion search)
- [ ] **B4** Parity with upstream PyTorch (same words) on DirectML and the CPU; speed against v3 in BENCHMARK.md

### Stage C: ship it

- [ ] **C1** Model files in a new models-N GitHub release, catalog entries, the download
- [ ] **C2** Default model and the Whisper suggestions after A3 (if v4 writes English terms well, the Whisper check may matter less)
- [ ] **C3** Release tests (RELEASE_TESTS.md), release notes, the next release
