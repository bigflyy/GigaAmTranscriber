"""The app's ONNX Runtime reading of GigaAM pieces against upstream PyTorch (plan 09 B4).

read_v4.py wrote what upstream PyTorch reads on the app's v3 pieces of a file
(build/gigaam-v4-test/v4/NAME-MODEL.json, e2e head). This script reads the same pieces
with an exported model folder through the app's own code (gigaam_app.asr.AsrModel:
encoder on ONNX Runtime, greedy decoding in numpy) and counts the pieces whose words
differ. It also times the encoder and the decoder, so the same pieces can be timed
with a v3 folder (give no reference then).

The audio is decoded as float32 by default, as read_v4.py did, so that a difference
comes from the conversion and not from the input. --app-audio decodes it the way
the app does (16-bit samples), to see what that changes.

Run with the app venv (onnxruntime-directml), from the repository root:
    python -I experiments/gigaam_v4/parity_onnx.py AUDIO PIECES.json models/v4_rnnt OUT.json \
        --reference build/gigaam-v4-test/v4/lecture-v4_rnnt.json --device gpu
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gigaam_app.asr import AsrModel  # noqa: E402
from gigaam_app.audio import SAMPLE_RATE, decode_audio as decode_app_audio  # noqa: E402
from gigaam_app.engine import GPU_BATCH_CHUNKS, GPU_BATCH_SECONDS  # noqa: E402


def decode_float_audio(path):
    """Whole file as 16 kHz mono float32, decoded by ffmpeg exactly as read_v4.py does."""
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1",
               "-ar", str(SAMPLE_RATE), "-"]
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def batches(pieces, joined):
    """Groups of piece indexes per encoder call, as the app's Transcriber forms them:
    one piece per call on the CPU; on the GPU up to GPU_BATCH_CHUNKS pieces and
    GPU_BATCH_SECONDS of padded audio."""
    if not joined:
        return [[index] for index in range(len(pieces))]
    groups, current, longest = [], [], 0
    for index, piece in enumerate(pieces):
        grown = max(longest, len(piece))
        if current and (len(current) == GPU_BATCH_CHUNKS
                        or grown * (len(current) + 1) > GPU_BATCH_SECONDS * SAMPLE_RATE):
            groups.append(current)
            current, grown = [], len(piece)
        current.append(index)
        longest = grown
    if current:
        groups.append(current)
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("pieces", help="JSON with 'segments' [{start, end}], e.g. the app's v3 transcript")
    parser.add_argument("model", help="exported model folder, e.g. models/v4_rnnt")
    parser.add_argument("out")
    parser.add_argument("--reference", help="read_v4.py output for the same pieces (upstream PyTorch)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--app-audio", action="store_true", help="decode 16-bit samples like the app")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    segments = json.load(open(args.pieces, encoding="utf-8"))["segments"]
    audio = decode_app_audio(args.audio) if args.app_audio else decode_float_audio(args.audio)
    pieces = [audio[int(s["start"] * SAMPLE_RATE):int(s["end"] * SAMPLE_RATE)] for s in segments]

    started = time.perf_counter()
    model = AsrModel(args.model, device=args.device, cpu_threads=args.threads)
    load_seconds = time.perf_counter() - started

    encoded = [None] * len(pieces)
    groups = batches(pieces, model.joins_chunks)
    started = time.perf_counter()
    first_call = None
    for group in groups:
        call_started = time.perf_counter()
        for index, features in zip(group, model.encode([pieces[i] for i in group])):
            encoded[index] = features
        if first_call is None:
            first_call = time.perf_counter() - call_started
    encode_seconds = time.perf_counter() - started

    started = time.perf_counter()
    readings = []
    for segment, features in zip(segments, encoded):
        words = model.words(model.decode(features), segment["start"])
        readings.append({"start": segment["start"], "end": segment["end"],
                         "words": [[w.start, w.end, w.text, w.confidence] for w in words]})
    decode_seconds = time.perf_counter() - started

    result = {"model": args.model, "provider": model.provider, "device": args.device,
              "threads": args.threads, "app_audio": args.app_audio,
              "audio_seconds": round(len(audio) / SAMPLE_RATE, 1), "pieces": len(pieces),
              "encoder_calls": len(groups), "load_seconds": round(load_seconds, 2),
              "first_call_seconds": round(first_call, 2), "encode_seconds": round(encode_seconds, 2),
              "decode_seconds": round(decode_seconds, 2), "segments": readings}

    if args.reference:
        reference = json.load(open(args.reference, encoding="utf-8"))["segments"]
        if len(reference) != len(readings):
            raise SystemExit(f"reference has {len(reference)} pieces, this run {len(readings)}")
        differing, words_total, words_changed = [], 0, 0
        for index, (ours, theirs) in enumerate(zip(readings, reference)):
            mine = [w[2] for w in ours["words"]]
            upstream = theirs["heads"]["e2e"]["text"].split()
            words_total += len(upstream)
            if mine != upstream:
                changed = sum(a != b for a, b in zip(mine, upstream)) + abs(len(mine) - len(upstream))
                words_changed += changed
                differing.append({"piece": index, "start": ours["start"],
                                  "onnx": " ".join(mine), "torch": " ".join(upstream)})
        result["parity"] = {"pieces_differing": len(differing), "words": words_total,
                            "words_changed_upper_bound": words_changed, "differing": differing}
        print(f"parity: {len(readings) - len(differing)} of {len(readings)} pieces identical, "
              f"<= {words_changed} of {words_total} words differ")
        for item in differing[:5]:
            print(f"  piece {item['piece']} at {item['start']} s\n    onnx:  {item['onnx']}\n    torch: {item['torch']}")

    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=1)
    print(f"{Path(args.model).name} on {model.provider}: load {load_seconds:.1f} s, "
          f"encoder {encode_seconds:.1f} s in {len(groups)} calls (first {first_call:.2f} s), "
          f"decoder {decode_seconds:.1f} s, {len(pieces)} pieces of {len(audio) / SAMPLE_RATE:.0f} s audio")


if __name__ == "__main__":
    main()
