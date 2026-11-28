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

- [x] **B1** Update the vendored gigaam/ to upstream e9bbf2e, keeping the v3 exports reproducible
  Done 2026-11-28: gigaam/ is upstream e9bbf2e plus two local changes kept from before (download into a .partial file renamed when complete, MD5 read in blocks; no ffmpeg console window). The old local additions for the v0.1 PyTorch app (transcribe_longform callbacks, the Silero vad_utils) are gone: nothing in the app used them; experiments/onnx_runtime/profile_old.py and profile_split.py no longer run. requirements-export: torch>=2.6, soundfile. v3_e2e_rnnt re-exported with it (torch 2.15.0+cpu): head.npz, vocab.json and frame_seconds byte-identical, encoder.onnx 14 KB larger but output identical on 16 lecture pieces (max difference 0.0). Found on the way: the shipped v3 encoder lets the zero padding of a GPU batch leak into the other pieces (max 0.29 on the encoder output, batch of 8 against alone); upstream fixed it in June (PR #75) and the re-export has no leak (0.0). Whether it changes words: B4.
- [x] **B2** tools/export_models.py for v4: Zapformer encoder with the log-mel front end in one graph, the e2e RNNT head (and its vocab) in head.npz; CTC with the e2e head
  Done 2026-11-28: text_head() picks heads["e2e"] on two-head models; frame_seconds read from the encoder module (0.04 s, as v3); models with a language input (multilingual v2) are refused; a new batch check compares each row of a padded batch with the piece alone. v4_rnnt: 472 MiB, max |onnx - torch| 3.8e-06, batch 3.1e-06, vocab 1024 pieces + blank. v4_ctc: 466 MiB, 8.1e-05, batch 9.9e-05, 145 characters + blank. Note: upstream's Zapformer swaps Conv2d for unfold + matmul while an ONNX export runs (encoder._zapformer_conv2d); speed is measured in B4.
- [x] **B3** App decoding for v4 (frame duration, token confidence for the wavy words, word times, the suggestion search)
  Done 2026-11-29: the app's decoders (asr.py: numpy RNNT, greedy CTC, letter_groups confidence, word times) take the v4 folders unchanged; frames are 40 ms as in v3. New: model.json "max_chunk_seconds" (v4: 400 s, the size of Zapformer's position table), read by AsrModel, so engine.Transcriber keeps chunks under it as it does for Whisper's 30 s (v3 has none). Confidence at the owner's 160 marked places (experiments/gigaam_v4/confidence_marks.py, the app's ONNX reading): every place where v4 was wrong and has words is underlined (v3 right: 20 wavy + 5 dotted of 25; both wrong: 14 of 15), and so are 7 of the 7 English terms v4 spelt in Cyrillic ("типи, ю дипи" 0.36, "АРПИ" 0.47, "НДП" 0.55, "ДжипТ" 0.60, "Типи" 0.70, "айпиви шесть" 0.78, "дипяти" 0.81), so the Whisper suggestion search reads them. But the marked places are hard spots: 81 of 86 places where v4 was right are underlined as well. Over whole files v4 RNNT underlines more words than v3 at the same thresholds (doubt_light 0.97 / doubt_strong 0.80; any underline): lecture 9.2% vs 6.2%, call 23.1% vs 13.0%, interview 15.6% vs 9.9%, Аудиозапись 24.2% vs 26.3%; v4 CTC 15.8-40.8%. More underlines mean more lines for the suggestion search (slower) and a noisier text: thresholds for v4 belong in C2.
- [ ] **B4** Parity with upstream PyTorch (same words) on DirectML and the CPU; speed against v3 in BENCHMARK.md
  Parity done 2026-11-29 (experiments/gigaam_v4/parity_onnx.py: the app's AsrModel on the Stage A pieces, float32 audio as upstream read it, GPU in the app's batches of up to 8): every piece identical to upstream PyTorch, RNNT and CTC, DirectML and CPU: lecture 65 pieces (2060 words), call 70 (1627), interview 286 (10946), Аудиозапись 421 (13092; CTC 14487). Speed still open: owner 2026-11-29, "dont benchmark yet if we dont have free cpu"; other sessions' builds ran during these runs, so their times are not used. One DirectML look on the lecture (busy PC): encoder 6.7 s v4 RNNT, 5.9 s v4 CTC, 7.0 s v3 RNNT for 1144 s of audio. To do on a free PC: v3 against v4 on DirectML and the CPU, and the CPU with 4, 8, 12, 16 threads (experiments/gigaam_v4/threads_sweep.py; owner asked 2026-11-29 whether all threads are used: the app uses 8, one per physical core).

### Stage C: ship it

- [ ] **C1** Model files in a new models-N GitHub release, catalog entries, the download
- [ ] **C2** Default model and the Whisper suggestions after A3 (if v4 writes English terms well, the Whisper check may matter less)
- [ ] **C3** Release tests (RELEASE_TESTS.md), release notes, the next release
