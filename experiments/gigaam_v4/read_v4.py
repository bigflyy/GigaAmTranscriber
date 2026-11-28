"""Read the app's speech pieces with an upstream GigaAM model in PyTorch (plan 09 A2).

The app's own transcript of a file (experiments/cpu_asr/main_text.py, engine rnnt) gives the
pieces Silero found: their start and end. This script cuts the same pieces from the audio and
reads each one with an upstream model, for example v4_rnnt, so that a difference in the text
comes from the model and not from where the pieces were cut.

Run with the gigaam-v4 venv (CPU PyTorch and upstream GigaAM at e9bbf2e, plan 09 A1):
    python -I experiments/gigaam_v4/read_v4.py AUDIO V3.json OUT.json --model v4_rnnt
"""

import argparse
import json
import subprocess
import sys
import time

import numpy as np
import torch

import gigaam

SAMPLE_RATE = 16000


def decode_audio(path):
    """Whole file as 16 kHz mono float32, decoded by ffmpeg the way the app does it."""
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1",
               "-ar", str(SAMPLE_RATE), "-"]
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def read_piece(model, samples, language):
    """Text of one piece from every head of the model: {head: {"text", "words"}}.

    Same steps as the upstream transcribe(), but from samples in memory instead of a file.
    Dual-head models (v4) return a dict of heads; single-head models (v3) one result.
    """
    wav = torch.from_numpy(samples).unsqueeze(0)
    length = torch.full([1], wav.shape[-1])
    if isinstance(model, gigaam.model.GigaAMDualASR):
        encoded, encoded_length = model.forward(wav, length, language)
        decoded = model._decode(encoded, encoded_length, length, True)
        results = {name: items[0] for name, items in decoded.items()}
    else:
        encoded, encoded_length = model.forward(wav, length)
        results = {"e2e": model._decode(encoded, encoded_length, length, True)[0]}
    return {
        name: {"text": text,
               "words": [[round(word.start, 2), round(word.end, 2), word.text] for word in (words or [])]}
        for name, (text, words) in results.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("pieces", help="the app's transcript JSON (main_text.py) with the segments")
    parser.add_argument("out")
    parser.add_argument("--model", default="v4_rnnt")
    parser.add_argument("--language", default=None, help="None = the model's own choice")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.set_num_threads(args.threads)

    segments = json.load(open(args.pieces, encoding="utf-8"))["segments"]
    audio = decode_audio(args.audio)

    started = time.perf_counter()
    model = gigaam.load_model(args.model, device="cpu", fp16_encoder=False)
    model.eval()
    load_seconds = time.perf_counter() - started

    readings = []
    started = time.perf_counter()
    with torch.inference_mode():
        for index, segment in enumerate(segments):
            piece = audio[int(segment["start"] * SAMPLE_RATE):int(segment["end"] * SAMPLE_RATE)]
            heads = read_piece(model, piece, args.language)
            # Word times are relative to the piece; shift them to the file.
            for head in heads.values():
                for word in head["words"]:
                    word[0] = round(word[0] + segment["start"], 2)
                    word[1] = round(word[1] + segment["start"], 2)
            readings.append({"start": segment["start"], "end": segment["end"], "heads": heads})
            if index % 50 == 0:
                print(f"  {args.model}: piece {index + 1} of {len(segments)}", flush=True)
    seconds = time.perf_counter() - started

    result = {"model": args.model, "audio": args.audio, "device": "cpu", "threads": args.threads,
              "torch": torch.__version__, "load_seconds": round(load_seconds, 2),
              "seconds": round(seconds, 1), "audio_seconds": round(len(audio) / SAMPLE_RATE, 1),
              "segments": readings}
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=1)
    print(f"{args.model}: {seconds:.1f} s for {len(audio) / SAMPLE_RATE:.0f} s of audio, "
          f"{len(segments)} pieces -> {args.out}")


if __name__ == "__main__":
    main()
