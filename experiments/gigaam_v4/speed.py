"""Whole-file speed of one model on one device, through the app's own pipeline (plan 09 B4).

Loads engine.Transcriber with a model folder from --root (default: models/, which holds
v3_e2e_rnnt, v3_e2e_ctc, v4_rnnt, v4_ctc and silero_vad_scan.onnx), then transcribes the
same file --repeat times in this one process, as BENCHMARK.md measures it: the model load,
the first file (GPU warm-up included) and the later ones. Run each model and device in a
fresh process so that one run's warm caches do not help the next.

    python -I experiments/gigaam_v4/speed.py AUDIO v4_rnnt --device gpu --repeat 3
Prints one JSON line.
"""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gigaam_app.engine import Transcriber  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("model", help="model folder name under --root, e.g. v4_rnnt")
    parser.add_argument("--root", default=str(ROOT / "models"))
    parser.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    parser.add_argument("--threads", type=int, help="CPU threads (default: the app's automatic count)")
    parser.add_argument("--repeat", type=int, default=2)
    args = parser.parse_args()

    transcriber = Transcriber(args.model, device=args.device, cpu_threads=args.threads, model_root=args.root)
    runs, words, audio_seconds = [], 0, 0.0
    for _ in range(args.repeat):
        started = time.perf_counter()
        transcript = transcriber.transcribe(args.audio)
        runs.append(round(time.perf_counter() - started, 2))
        words = sum(len(segment.words) for segment in transcript.segments)
        audio_seconds = transcript.audio_seconds
    print(json.dumps({
        "model": args.model, "device": transcriber.device_label, "threads": args.threads,
        "load_s": round(transcriber.load_seconds, 2), "runs_s": runs,
        "audio_s": round(audio_seconds, 1), "words": words,
        "realtime_best": round(audio_seconds / min(runs), 1),
    }))


if __name__ == "__main__":
    main()
