"""Export GigaAM VAD to ONNX and check it against upstream PyTorch (plan 10 A1).

Runs in the gigaam-v4 venv (torch, torchaudio, onnx, onnxruntime), from the repository root:
    ~/.venvs/gigaam-v4/Scripts/python.exe -I experiments/gigaam_vad/export_vad.py OUT_DIR AUDIO...

Writes to OUT_DIR:
    vad_windows.onnx - raw audio windows in (wav (B, S), wav_len (B)), speech probability
                       per 40 ms step out; log-mel front-end inside (tools/export_models.ConvLogMel,
                       not centred, as the checkpoint's FeatureExtractor).
    vad.onnx, vad.yaml - upstream GigaAMVAD.to_onnx (features in, logits out), for reference.
    export.json      - checkpoint settings, file sizes, the parity numbers and CPU times.

For each AUDIO it compares the speech probabilities of vad_windows.onnx (through
gigaam_vad_onnx.speech_probs) with upstream GigaAMVAD.speech_probs, and the pieces that
gigaam_vad_onnx.segment cuts from them with upstream segment_audio_file.
"""

import argparse
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gigaam  # noqa: E402
from gigaam.preprocess import load_audio  # noqa: E402
from gigaam.vad_utils import segment_audio_file  # noqa: E402
from export_models import ConvLogMel  # noqa: E402
import gigaam_vad_onnx as gv  # noqa: E402


class VadWindows(nn.Module):
    """wav (B, S) window samples, wav_len (B) -> speech probability (B, steps)."""

    def __init__(self, vad):
        super().__init__()
        self.vad = vad
        self.mel = ConvLogMel(vad.preprocessor)
        self.hop = vad.preprocessor.hop_length
        self.n_fft = vad.preprocessor.n_fft

    def forward(self, wav, wav_len):
        features = self.mel(wav)
        feature_len = torch.div(wav_len - self.n_fft, self.hop, rounding_mode="floor") + 1
        return torch.sigmoid(self.vad(features, feature_len))


def session(path, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def timed(function, *args):
    started = time.perf_counter()
    value = function(*args)
    return value, time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("audio", nargs="+")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8],
                        help="CPU thread counts to time vad_windows.onnx with (on the first AUDIO)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)

    vad = gigaam.load_model("vad", device="cpu").float().eval()
    cfg = vad.cfg
    pre = vad.preprocessor
    print("preprocessor:", dict(cfg.preprocessor), "\nvad:", dict(cfg.vad), flush=True)
    checks = {"hop": pre.hop_length == gv.HOP, "n_fft": pre.n_fft == gv.N_FFT,
              "subsampling": cfg.encoder.subsampling_factor == gv.SUBSAMPLING,
              "window_sec": float(cfg.vad.window_sec) == gv.WINDOW_SEC, "center": bool(pre.center) == gv.CENTER}
    if not all(checks.values()):
        raise SystemExit(f"checkpoint settings differ from gigaam_vad_onnx constants: {checks}")
    parameters = sum(p.numel() for p in vad.parameters())

    vad.to_onnx(str(out))  # upstream export, features in
    graph = VadWindows(vad).eval()
    samples = (gv.window_frames() - 1) * gv.HOP + gv.N_FFT
    example = (torch.randn(2, samples), torch.tensor([samples, samples // 2]))
    with vad.encoder.onnx_export_mode(), warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore")
        torch.onnx.export(graph, example, str(out / "vad_windows.onnx"),
                          input_names=["wav", "wav_len"], output_names=["probs"],
                          dynamic_axes={"wav": {0: "batch", 1: "samples"}, "wav_len": {0: "batch"},
                                        "probs": {0: "batch", 1: "steps"}},
                          opset_version=17, dynamo=False)
    report = {"parameters": parameters, "cfg": {"preprocessor": dict(cfg.preprocessor), "vad": dict(cfg.vad)},
              "sizes_bytes": {p.name: p.stat().st_size for p in out.iterdir() if p.suffix in (".onnx", ".yaml")},
              "files": [], "times": {}}
    print(f"parameters {parameters}, vad_windows.onnx {report['sizes_bytes']['vad_windows.onnx'] / 2**20:.2f} MiB",
          flush=True)

    sess = session(out / "vad_windows.onnx", 8)
    for path in args.audio:
        audio = load_audio(path)
        total = audio.shape[0] / gv.SAMPLE_RATE
        torch_probs, torch_seconds = timed(lambda: vad.speech_probs(audio).numpy())
        onnx_probs, onnx_seconds = timed(gv.speech_probs, sess, audio.numpy())
        if len(torch_probs) != len(onnx_probs):
            raise SystemExit(f"{path}: {len(torch_probs)} torch steps, {len(onnx_probs)} onnx steps")
        diff = np.abs(torch_probs - onnx_probs)
        flips = int(np.sum((torch_probs >= 0.5) != (onnx_probs >= 0.5)))
        # Pieces: upstream function (torch probabilities inside) against our copy on both.
        _, upstream_pieces = segment_audio_file(path, gv.SAMPLE_RATE, vad=lambda _audio: torch_probs)
        ours_torch, _ = gv.segment(torch_probs, total)
        ours_onnx, _ = gv.segment(onnx_probs, total)
        same_copy = np.allclose(np.array(upstream_pieces), np.array(ours_torch), atol=1e-9)
        same_onnx = len(ours_onnx) == len(upstream_pieces) and np.allclose(
            np.array(ours_onnx), np.array(upstream_pieces), atol=1e-6)
        moved = None
        if not same_onnx:
            moved = sum(1 for piece in ours_onnx if not any(
                abs(piece[0] - other[0]) < 1e-6 and abs(piece[1] - other[1]) < 1e-6 for other in upstream_pieces))
        item = {"audio": path, "seconds": round(total, 1), "steps": len(onnx_probs),
                "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
                "steps_flipping_0.5": flips, "pieces_upstream": len(upstream_pieces),
                "copy_equals_upstream": bool(same_copy), "onnx_pieces_equal": bool(same_onnx),
                "onnx_pieces_not_in_upstream": moved,
                "torch_seconds_8_threads": round(torch_seconds, 2), "onnx_seconds_8_threads": round(onnx_seconds, 2)}
        report["files"].append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    audio = load_audio(args.audio[0]).numpy()
    for threads in args.threads:
        sess = session(out / "vad_windows.onnx", threads)
        gv.speech_probs(sess, audio[:gv.SAMPLE_RATE * 30])  # warm-up
        runs = [timed(gv.speech_probs, sess, audio)[1] for _ in range(2)]
        report["times"][f"onnx_{threads}_threads"] = round(min(runs), 2)
        print(f"{Path(args.audio[0]).name}: vad_windows.onnx, {threads} threads: {min(runs):.2f} s", flush=True)

    with open(out / "export.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
