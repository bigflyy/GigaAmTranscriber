"""Encoder time on the CPU for several thread counts (plan 09 B4).

The app runs the encoder with one thread per physical core by default
(asr.default_cpu_threads: logical count / 2, at most 8). This times the same pieces
with other counts, alternating the counts in rounds so that other load on the PC
hits every count alike. Each session is warmed up on the first piece first.

    python -I experiments/gigaam_v4/threads_sweep.py AUDIO PIECES.json models/v4_rnnt \
        --threads 4 8 12 16 --pieces 12 --rounds 2
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gigaam_app.asr import create_session  # noqa: E402
from gigaam_app.audio import SAMPLE_RATE, decode_audio  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("pieces")
    parser.add_argument("model", nargs="+", help="model folders")
    parser.add_argument("--threads", type=int, nargs="+", default=[4, 8, 12, 16])
    parser.add_argument("--pieces", dest="count", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()

    segments = json.load(open(args.pieces, encoding="utf-8"))["segments"][:args.count]
    audio = decode_audio(args.audio)
    pieces = [audio[int(s["start"] * SAMPLE_RATE):int(s["end"] * SAMPLE_RATE)] for s in segments]
    seconds_of_audio = sum(len(p) for p in pieces) / SAMPLE_RATE

    for folder in args.model:
        sessions = {}
        for threads in args.threads:
            session, _ = create_session(Path(folder) / "encoder.onnx", "cpu", threads)
            sessions[threads] = session
            piece = pieces[0][None, :]
            session.run(None, {"wav": piece, "wav_len": np.array([piece.shape[1]])})  # warm-up
        times = {threads: [] for threads in args.threads}
        for _ in range(args.rounds):
            for threads, session in sessions.items():
                started = time.perf_counter()
                for piece in pieces:
                    session.run(None, {"wav": piece[None, :], "wav_len": np.array([len(piece)])})
                times[threads].append(time.perf_counter() - started)
        print(f"{Path(folder).name}: {len(pieces)} pieces, {seconds_of_audio:.0f} s of audio")
        for threads, values in times.items():
            best = min(values)
            print(f"  {threads:2d} threads: best {best:5.2f} s ({seconds_of_audio / best:5.1f}x real time), "
                  f"all {', '.join(f'{v:.2f}' for v in values)}")


if __name__ == "__main__":
    main()
