"""Cut recordings with Silero VAD and GigaAM VAD, read every cut with v4 RNNT (plan 10 A2).

Run with the app venv (onnxruntime-directml), from the repository root:
    ~/.venvs/gigaam-app/Scripts/python.exe -I experiments/gigaam_vad/cut_and_read.py OUT_DIR \
        --vad-model build/gigaam-vad-test/model/vad_windows.onnx NAME=AUDIO ...

Four cuts per file:
    silero25 - the app as it ships: Silero VAD, ChunkFinder, VadOptions() (threshold 0.5,
               pauses of 2000 ms end a region, 250 ms padding, pieces up to 25 s).
    silero30 - the same with pieces up to 30 s.
    gigaam30 - GigaAM VAD with upstream's segment_audio_file settings (0.5 / 0.35, pauses up
               to 700 ms merged, 200 ms padding, pieces up to 30 s).
    gigaam25 - the same with pieces up to 25 s.

Audio is decoded as the app decodes it (16-bit samples); the pieces are read with the app's
own AsrModel (models/v4_rnnt) in the app's GPU batches. Writes OUT_DIR/NAME/CUT.json (pieces
with their words) and OUT_DIR/NAME/probs.npz (both VADs' probabilities, for the review page).
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "gigaam_v4"))
from gigaam_app.asr import AsrModel, create_session  # noqa: E402
from gigaam_app.audio import SAMPLE_RATE, decode_audio  # noqa: E402
from gigaam_app.vad import ChunkFinder, SileroVad, VadOptions  # noqa: E402
from parity_onnx import batches  # noqa: E402
import gigaam_vad_onnx as gv  # noqa: E402

LONG = dict(max_duration=30.0, strict_limit_duration=30.0, vad_max_speech_s=30.0)


def silero_probs(vad, audio):
    """All Silero window probabilities of a file, as the app's search walks them (1 thread)."""
    return np.concatenate([probabilities for _, probabilities in vad.blocks(audio)])


def silero_cut(probs, n_samples, options):
    """ChunkFinder on stored probabilities -> (pieces in seconds, speech seconds)."""
    finder = ChunkFinder(n_samples, options)
    chunks = []
    for index, probability in enumerate(probs.tolist()):
        chunks += finder.feed(index, probability)
    chunks += finder.finish()
    return [(start / SAMPLE_RATE, end / SAMPLE_RATE) for start, end in chunks], finder.speech_seconds


def gigaam_cut(probs, total, limit):
    """Upstream cutting on GigaAM probabilities -> (pieces, raw speech seconds)."""
    pieces, speech = gv.segment(probs, total, **{**gv.UPSTREAM, "strict_limit_duration": limit})
    return pieces, sum(end - start for start, end in speech)


def read(model, audio, pieces):
    """Words of every piece, read as the app reads them; returns (segments, seconds)."""
    samples = [audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)] for start, end in pieces]
    started = time.perf_counter()
    encoded = [None] * len(samples)
    for group in batches(samples, model.joins_chunks):
        for index, features in zip(group, model.encode([samples[i] for i in group])):
            encoded[index] = features
    segments = []
    for (start, end), features in zip(pieces, encoded):
        words = model.words(model.decode(features), start)
        segments.append({"start": round(start, 3), "end": round(end, 3),
                         "words": [[round(w.start, 3), round(w.end, 3), w.text,
                                    None if w.confidence is None else round(w.confidence, 4)]
                                   for w in words]})
    return segments, time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("files", nargs="+", help="NAME=AUDIO")
    parser.add_argument("--vad-model", required=True, help="vad_windows.onnx from export_vad.py")
    parser.add_argument("--asr", default=str(ROOT / "models" / "v4_rnnt"))
    parser.add_argument("--device", default="gpu", choices=["cpu", "gpu"])
    parser.add_argument("--vad-threads", type=int, default=4)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = Path(args.out)

    silero_session, _ = create_session(ROOT / "models" / "silero_vad_scan.onnx", device="cpu", cpu_threads=1)
    silero = SileroVad(silero_session)
    gigaam_session, _ = create_session(args.vad_model, device="cpu", cpu_threads=args.vad_threads)
    model = AsrModel(args.asr, device=args.device)
    print(f"v4 RNNT on {model.provider}", flush=True)

    for item in args.files:
        name, path = item.split("=", 1)
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        audio = decode_audio(path)
        total = len(audio) / SAMPLE_RATE
        started = time.perf_counter()
        s_probs = silero_probs(silero, audio)
        silero_seconds = time.perf_counter() - started
        started = time.perf_counter()
        g_probs = gv.speech_probs(gigaam_session, audio)
        gigaam_seconds = time.perf_counter() - started
        np.savez_compressed(folder / "probs.npz", silero=s_probs, gigaam=g_probs)
        cuts = {
            "silero25": silero_cut(s_probs, len(audio), VadOptions()),
            "silero30": silero_cut(s_probs, len(audio), replace(VadOptions(), **LONG)),
            "gigaam30": gigaam_cut(g_probs, total, 30.0),
            "gigaam25": gigaam_cut(g_probs, total, 25.0),
        }
        for cut, (pieces, speech_seconds) in cuts.items():
            segments, read_seconds = read(model, audio, pieces)
            result = {"name": name, "audio": path, "cut": cut, "audio_seconds": round(total, 2),
                      "vad_seconds": round(silero_seconds if cut.startswith("silero") else gigaam_seconds, 2),
                      "vad_threads": 1 if cut.startswith("silero") else args.vad_threads,
                      "speech_seconds": round(speech_seconds, 2),
                      "piece_seconds": round(sum(end - start for start, end in pieces), 2),
                      "pieces": len(pieces), "longest_piece": round(max(e - s for s, e in pieces), 2),
                      "read_seconds": round(read_seconds, 2), "provider": model.provider,
                      "words": sum(len(s["words"]) for s in segments), "segments": segments}
            with open(folder / f"{cut}.json", "w", encoding="utf-8") as handle:
                json.dump(result, handle, ensure_ascii=False, indent=1)
            print(f"{name} {cut}: {len(pieces)} pieces, {result['piece_seconds']:.0f} s in pieces of "
                  f"{total:.0f} s, {result['words']} words, vad {result['vad_seconds']} s, "
                  f"read {read_seconds:.1f} s", flush=True)


if __name__ == "__main__":
    main()
