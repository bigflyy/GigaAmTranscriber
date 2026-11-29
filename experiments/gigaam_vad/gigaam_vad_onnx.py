"""GigaAM VAD on ONNX Runtime, numpy only (plan 10 A1), importable from both venvs.

export_vad.py writes vad_windows.onnx: one 10 s window of raw audio per batch row in,
speech probability for every 40 ms step out (log-mel front-end, Conformer, head and
sigmoid all inside the graph). speech_probs() feeds it the way upstream
gigaam.vad_utils.speech_probabilities does: independent 10 s windows (the STFT is not
centred, so a window's features need only its own samples), the last shorter window
run on its own.

segment() is a copy of upstream gigaam.vad_utils.segment_audio_file after the
probabilities (speech_timestamps, _min_prob_cuts, merging and the 30 s limit),
without torch, so the app venv can cut with it. export_vad.py checks that it gives
the same pieces as the upstream function.
"""

import math

import numpy as np

SAMPLE_RATE = 16000
HOP = 160          # samples per feature frame (preprocessor.hop_length)
N_FFT = 320        # preprocessor.n_fft; checked against the checkpoint by export_vad.py
CENTER = False     # preprocessor.center
SUBSAMPLING = 4    # encoder.subsampling_factor: one probability per 4 frames
WINDOW_SEC = 10.0  # cfg.vad.window_sec
STEP_SEC = SUBSAMPLING * HOP / SAMPLE_RATE  # 0.04 s per probability

# Upstream defaults of gigaam.vad_utils.segment_audio_file.
UPSTREAM = dict(threshold=0.5, neg_threshold=0.35, min_speech_duration=0.1,
                min_silence_duration=0.1, merge_gap=0.7, pad=0.2, strict_limit_duration=30.0)


def window_frames():
    """Feature frames per window: 10 s of 40 ms steps, 4 frames each (1000)."""
    return round(WINDOW_SEC * SAMPLE_RATE / (SUBSAMPLING * HOP)) * SUBSAMPLING


def speech_probs(session, audio, batch_size=32):
    """Speech probability per 40 ms step of a whole file (float32 samples at 16 kHz)."""
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < N_FFT:
        return np.zeros(0, dtype=np.float32)
    # The checkpoint's STFT is not centred: frame f reads audio[f*HOP : f*HOP+N_FFT], and the
    # last samples that do not fill a frame are left out (preprocessor.out_len).
    padded = audio
    frames = (len(audio) - N_FFT) // HOP + 1
    window = window_frames()
    window_samples = (window - 1) * HOP + N_FFT
    complete, tail_frames = divmod(frames, window)
    probs = []
    for begin in range(0, complete, batch_size):
        rows = range(begin, min(complete, begin + batch_size))
        batch = np.stack([padded[w * window * HOP: w * window * HOP + window_samples] for w in rows])
        lengths = np.full(len(batch), window_samples, dtype=np.int64)
        probs.append(session.run(None, {"wav": batch, "wav_len": lengths})[0].reshape(-1))
    if tail_frames:
        start = complete * window * HOP
        tail = padded[start: start + (tail_frames - 1) * HOP + N_FFT][None]
        lengths = np.array([tail.shape[1]], dtype=np.int64)
        probs.append(session.run(None, {"wav": tail, "wav_len": lengths})[0][0])
    return np.concatenate(probs).astype(np.float32)


# ---------------------------------------------------------------- upstream cutting, copied

def speech_timestamps(probs, step_sec, duration, threshold=0.5, neg_threshold=0.35,
                      min_speech_duration=0.1, min_silence_duration=0.1):
    """Speech intervals in seconds (hysteresis), as upstream."""
    min_silence_steps = math.ceil(min_silence_duration / step_sec - 1e-9)
    steps_per_sec = 1 / step_sec
    speeches = []
    triggered, start, temp_end = False, 0, None
    for step, prob in enumerate(np.asarray(probs).tolist()):
        if prob >= threshold:
            temp_end = None
            if not triggered:
                triggered, start = True, step
            continue
        if prob < neg_threshold and triggered:
            if temp_end is None:
                temp_end = step
            if step - temp_end + 1 < min_silence_steps:
                continue
            if (temp_end - start) * step_sec > min_speech_duration:
                speeches.append((start / steps_per_sec, temp_end / steps_per_sec))
            temp_end, triggered = None, False
    if triggered and duration - start / steps_per_sec > min_speech_duration:
        speeches.append((start / steps_per_sec, duration))
    return speeches


def _min_prob_cuts(start, end, probs, steps_per_sec, limit, margin):
    """Split long speech at minimum-probability steps away from the edges, as upstream."""
    if end - start <= limit:
        return []
    parts = math.ceil((end - start) / limit)
    steps = [k for k in range(math.ceil((start + margin) * steps_per_sec - 1e-9),
                              math.ceil((end - margin) * steps_per_sec - 1e-9))
             if math.ceil((k / steps_per_sec - start) / limit)
             + math.ceil((end - k / steps_per_sec) / limit) == parts]
    if not steps:
        return [start + (end - start) * q / parts for q in range(1, parts)]
    cut = min(steps, key=lambda k: probs[k]) / steps_per_sec
    return [*_min_prob_cuts(start, cut, probs, steps_per_sec, limit, margin), cut,
            *_min_prob_cuts(cut, end, probs, steps_per_sec, limit, margin)]


def segment(probs, total, threshold=0.5, neg_threshold=0.35, min_speech_duration=0.1,
            min_silence_duration=0.1, merge_gap=0.7, pad=0.2, strict_limit_duration=30.0,
            step_sec=STEP_SEC):
    """Piece boundaries [(start, end)] in seconds, as upstream segment_audio_file returns them.

    Returns (boundaries, speech): speech = the raw speech intervals before merging and padding.
    """
    speech = speech_timestamps(probs, step_sec, total, threshold, neg_threshold,
                               min_speech_duration, min_silence_duration)
    inner = strict_limit_duration - max(2 * pad, merge_gap) - 1e-3
    margin = 0.1 * strict_limit_duration
    segs = []
    for start, end in speech:
        cuts = _min_prob_cuts(start, end, probs, 1 / step_sec, inner, margin)
        edges = [start, *cuts, end]
        segs += list(zip(edges, edges[1:]))
    groups = []
    for q in range(len(segs)):
        if groups and segs[q][0] - segs[q - 1][1] <= merge_gap + 1e-9:
            groups[-1][1] = q
        else:
            groups.append([q, q])
    boundaries = []
    for i, j in groups:
        start, end = max(0.0, segs[i][0] - pad), min(total, segs[j][1] + pad)
        k = i
        while end - start > strict_limit_duration + 1e-9:
            cands = []
            for m in range(k, j):
                mid = (segs[m][1] + segs[m + 1][0]) / 2
                if mid - start > strict_limit_duration + 1e-9:
                    break
                cands.append((segs[m + 1][0] - segs[m][1], mid, m))
            _, mid, m = max(cands)
            boundaries.append((start, mid))
            start, k = mid, m + 1
        boundaries.append((start, end))
    return boundaries, speech
