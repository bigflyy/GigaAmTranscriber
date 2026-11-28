"""Convert GigaAM PyTorch checkpoints into model folders for the ONNX Runtime app.

This is a developer tool. It needs PyTorch, torchaudio, hydra-core, onnx and
onnxruntime (see requirements-export.txt). The app itself never imports torch.

Each model folder contains:
    encoder.onnx  - raw 16 kHz waveform in; log-mel front-end + encoder (Conformer
                    in v3, Zapformer in v4) inside the graph. CTC models also include
                    the CTC head, so the output is log-probabilities.
    encoder.data1...- only for weights above 1.8 GiB (multilingual_large_ctc):
                    ONNX external data in parts of at most 1.5 GiB.
    head.npz      - RNNT only: prediction LSTM and joint network weights (run in numpy).
    vocab.json    - token pieces; index = token id, blank id = len(vocab).
    model.json    - model type, frame duration and file checksums.

GigaAM v4 models (v4_rnnt, v4_ctc) carry two text heads on one encoder: "e2e"
(punctuation and capitals) and "raw" (lower case, no punctuation). The app shows
e2e text, so only the e2e head is exported (TEXT_HEAD).

Usage (from the repository root):
    python tools/export_models.py v3_e2e_rnnt v3_e2e_ctc --out models
    python tools/export_models.py v4_rnnt v4_ctc --out models
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import tempfile

import onnx
from onnx import external_data_helper, helper, numpy_helper, TensorProto
import onnxruntime as ort
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gigaam  # noqa: E402  (the upstream PyTorch package in this repository)

SAMPLE_RATE = 16000
SINGLE_FILE_LIMIT = 1800 * 1024 ** 2  # weights up to this size stay inside encoder.onnx
DATA_PART_LIMIT = 1536 * 1024 ** 2    # largest external data part (GitHub assets: 2 GiB)
TEXT_HEAD = "e2e"  # the head of a two-head (v4) model that writes punctuation and capitals


def text_head(model):
    """The text head and its decoding (tokenizer) of a model.

    v3 and the multilingual models have one head (model.head, model.decoding);
    v4 models have a dict of heads, of which the app uses TEXT_HEAD.
    """
    if hasattr(model, "heads"):
        return model.heads[TEXT_HEAD], model.decodings[TEXT_HEAD]
    return model.head, model.decoding


class ConvLogMel(nn.Module):
    """Log-mel spectrogram equal to gigaam.preprocess.FeatureExtractor, built from exportable ops.

    torchaudio's STFT produces complex tensors that the ONNX exporter rejects.
    Here the windowed DFT is a fixed Conv1d basis: real and imaginary rows,
    stride = hop length. The power spectrum goes through the same mel matrix.
    """

    def __init__(self, feature_extractor):
        super().__init__()
        mel = feature_extractor.featurizer[0]
        spec = mel.spectrogram
        if spec.power != 2.0 or spec.normalized or spec.win_length != spec.n_fft:
            raise ValueError("Unsupported spectrogram settings for the conv front-end")
        self.center = spec.center
        self.pad = spec.n_fft // 2
        self.hop = spec.hop_length
        self.freqs = spec.n_fft // 2 + 1
        window = spec.window.double()
        samples = torch.arange(spec.n_fft, dtype=torch.float64)
        freqs = torch.arange(self.freqs, dtype=torch.float64)
        angle = 2 * torch.pi * freqs[:, None] * samples[None, :] / spec.n_fft
        basis = torch.cat([torch.cos(angle) * window, -torch.sin(angle) * window]).float()
        self.register_buffer("basis", basis.unsqueeze(1))  # (2 * freqs, 1, n_fft)
        self.register_buffer("mel_matrix", mel.mel_scale.fb.T.contiguous())  # (n_mels, freqs)

    def forward(self, wav):
        x = wav.unsqueeze(1)
        if self.center:
            x = nn.functional.pad(x, (self.pad, self.pad), mode="reflect")
        y = nn.functional.conv1d(x, self.basis, stride=self.hop)
        power = y[:, :self.freqs] ** 2 + y[:, self.freqs:] ** 2
        return torch.log(torch.matmul(self.mel_matrix, power).clamp(1e-9, 1e9))


class EncoderGraph(nn.Module):
    """wav (B, N), wav_len (B) -> encoder output and its lengths (plus CTC head if present)."""

    def __init__(self, model, is_ctc):
        super().__init__()
        self.model = model
        self.is_ctc = is_ctc
        self.head = text_head(model)[0]
        self.mel = ConvLogMel(model.preprocessor)

    def forward(self, wav, wav_len):
        features = self.mel(wav)
        feature_len = self.model.preprocessor.out_len(wav_len)
        # The encoder alone, without GigaAM.forward: that one adds the torch feature
        # extractor (replaced by self.mel) and, for multilingual v2 only, a language input.
        encoded, encoded_len = self.model.encoder(features, feature_len)
        if self.is_ctc:
            return self.head(encoder_output=encoded), encoded_len  # (B, T, C)
        return encoded.transpose(1, 2), encoded_len  # (B, T, D)


def store_weights_as_fp16(model):
    """Keep exactly-representable float32 weights as float16 plus a Cast node.

    GigaAM v3 checkpoints already hold float16 weights, so this halves the file
    without changing any value. ONNX Runtime folds the Cast when the session loads,
    so inference still runs in float32. Tensors that would change are left alone
    (the multilingual checkpoints are float32 throughout, so nothing changes there).
    Works on a loaded ModelProto in place.
    """
    graph = model.graph
    casts, converted, kept = [], 0, 0
    for index, tensor in enumerate(list(graph.initializer)):
        if tensor.data_type != TensorProto.FLOAT:
            continue
        values = numpy_helper.to_array(tensor)
        if values.size < 1024:
            continue
        half = values.astype(np.float16)
        if not np.array_equal(half.astype(np.float32), values):
            kept += 1
            continue
        original = tensor.name  # tensor is a live reference; CopyFrom renames it
        stored = numpy_helper.from_array(half, original + "__fp16")
        graph.initializer[index].CopyFrom(stored)
        casts.append(helper.make_node("Cast", [stored.name], [original], to=TensorProto.FLOAT,
                                      name=original + "__cast"))
        converted += 1
    for node in reversed(casts):
        graph.node.insert(0, node)
    return converted, kept


def weight_bytes(model):
    return sum(len(tensor.raw_data) for tensor in model.graph.initializer)


def save_encoder(model, folder):
    """Write encoder.onnx, with the weights in separate data parts when they are large.

    A protobuf file cannot exceed 2 GB, and a GitHub release asset cannot exceed
    2 GiB, so weights above SINGLE_FILE_LIMIT go into encoder.data1, encoder.data2,
    ... of at most DATA_PART_LIMIT bytes each (ONNX external data; every tensor
    names its own file and offset). Returns the file names, encoder.onnx first.
    """
    for old in [folder / "encoder.onnx", *folder.glob("encoder.data*")]:
        old.unlink(missing_ok=True)
    path = folder / "encoder.onnx"
    if weight_bytes(model) <= SINGLE_FILE_LIMIT:
        onnx.save(model, str(path))
        return ["encoder.onnx"]
    parts, handle, offset = [], None, 0
    try:
        for tensor in model.graph.initializer:
            data = tensor.raw_data
            if len(data) < 1024:
                continue  # tiny tensors stay inside the graph file
            if handle is None or offset + len(data) > DATA_PART_LIMIT:
                if handle is not None:
                    handle.close()
                parts.append(f"encoder.data{len(parts) + 1}")
                handle, offset = open(folder / parts[-1], "wb"), 0
            padding = -offset % 4096  # page-aligned offsets let ONNX Runtime map the file
            handle.write(b"\0" * padding)
            offset += padding
            handle.write(data)
            external_data_helper.set_external_data(tensor, location=parts[-1], offset=offset, length=len(data))
            tensor.data_location = TensorProto.EXTERNAL
            tensor.ClearField("raw_data")
            offset += len(data)
    finally:
        if handle is not None:
            handle.close()
    onnx.save(model, str(path))
    return ["encoder.onnx", *parts]


def sha256(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def vocabulary(model):
    """Token pieces in id order; SentencePiece word starts keep their U+2581 marker."""
    tokenizer = text_head(model)[1].tokenizer
    if tokenizer.charwise:
        return list(tokenizer.vocab)
    sp = tokenizer.model
    return [sp.id_to_piece(i) for i in range(sp.get_piece_size())]


def export(name, out_root, fp16_storage):
    print(f"== {name}", flush=True)
    model = gigaam.load_model(name, device="cpu", fp16_encoder=False).float().eval()
    if getattr(model, "language_embedding", None) is not None:
        # Multilingual v2 takes a language as a second input; the app has no place for it yet.
        raise ValueError(f"{name} needs a language input, which this export does not support")
    is_ctc = "ctc" in name
    folder = Path(out_root) / name
    folder.mkdir(parents=True, exist_ok=True)
    encoder_path = folder / "encoder.onnx"

    graph = EncoderGraph(model, is_ctc).eval()
    example = (torch.randn(2, SAMPLE_RATE * 6), torch.tensor([SAMPLE_RATE * 6, SAMPLE_RATE * 4]))
    out_name = "log_probs" if is_ctc else "encoded"
    # Trace into a scratch folder first: above 2 GB the exporter writes one
    # external data file per tensor, which save_encoder then packs into parts.
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        traced = Path(scratch) / "encoder.onnx"
        with warnings.catch_warnings(), torch.no_grad():
            warnings.simplefilter("ignore")
            torch.onnx.export(
                graph, example, str(traced),
                input_names=["wav", "wav_len"], output_names=[out_name, "encoded_len"],
                dynamic_axes={"wav": {0: "batch", 1: "samples"}, "wav_len": {0: "batch"},
                              out_name: {0: "batch", 1: "frames"}, "encoded_len": {0: "batch"}},
                opset_version=17, dynamo=False)
        encoder = onnx.load(str(traced))  # reads any external data into memory
    if fp16_storage:
        converted, kept = store_weights_as_fp16(encoder)
        print(f"   fp16 storage: {converted} tensors converted, {kept} kept in fp32", flush=True)
    encoder_files = save_encoder(encoder, folder)
    del encoder

    files = {"encoder": "encoder.onnx", "vocab": "vocab.json"}
    for number, part in enumerate(encoder_files[1:], 1):
        files[f"encoder_data{number}"] = part
    vocab = vocabulary(model)
    (folder / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    if not is_ctc:
        head = text_head(model)[0]
        decoder, joint = head.decoder, head.joint
        if decoder.lstm.num_layers != 1:
            raise ValueError("Only a one-layer prediction LSTM is supported")
        np.savez(folder / "head.npz",
                 embed=decoder.embed.weight.detach().numpy(),
                 w_ih=decoder.lstm.weight_ih_l0.detach().numpy(),
                 w_hh=decoder.lstm.weight_hh_l0.detach().numpy(),
                 bias=(decoder.lstm.bias_ih_l0 + decoder.lstm.bias_hh_l0).detach().numpy(),
                 enc_w=joint.enc.weight.detach().numpy(), enc_b=joint.enc.bias.detach().numpy(),
                 pred_w=joint.pred.weight.detach().numpy(), pred_b=joint.pred.bias.detach().numpy(),
                 out_w=joint.joint_net[1].weight.detach().numpy(),
                 out_b=joint.joint_net[1].bias.detach().numpy())
        files["head"] = "head.npz"

    # Numerical check: ONNX Runtime against PyTorch on random audio of a new length.
    wav = torch.randn(1, SAMPLE_RATE * 9) * 0.1
    length = torch.tensor([wav.shape[1]])
    with torch.no_grad():
        expected = graph(wav, length)[0].numpy()
    session = ort.InferenceSession(str(encoder_path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"wav": wav.numpy(), "wav_len": length.numpy()})[0]
    difference = float(np.abs(actual - expected).max())
    print(f"   max |onnx - torch| = {difference:.2e}", flush=True)
    if difference > 1e-2:
        raise RuntimeError(f"Exported encoder for {name} does not match PyTorch")

    # Batch check: on the GPU the app sends several pieces as one zero-padded batch
    # (asr.AsrModel.encode). Each row must match the same piece run alone; padding
    # that leaks into the real frames would change the words.
    short = wav[:, :SAMPLE_RATE * 7 + 1234]
    alone = session.run(None, {"wav": short.numpy(), "wav_len": np.array([short.shape[1]])})[0][0]
    batch = np.zeros((2, wav.shape[1]), dtype=np.float32)
    batch[0], batch[1, :short.shape[1]] = wav.numpy()[0], short.numpy()[0]
    rows, row_lengths = session.run(None, {"wav": batch, "wav_len": np.array([wav.shape[1], short.shape[1]])})
    batch_difference = max(float(np.abs(rows[0] - actual[0]).max()),
                           float(np.abs(rows[1, :row_lengths[1]] - alone[:row_lengths[1]]).max()))
    print(f"   max |batch row - alone| = {batch_difference:.2e}", flush=True)
    if row_lengths[1] != alone.shape[0] or batch_difference > 1e-2:
        raise RuntimeError(f"Exported encoder for {name} gives other output in a padded batch")

    # 10 ms hop times the encoder's subsampling factor (4 in v3 and v4: 40 ms).
    # Read from the module: the v4 config has no subsampling_factor entry.
    frame_seconds = model.preprocessor.hop_length / SAMPLE_RATE * model.encoder.subsampling_factor
    meta = {
        "format": 1,
        "name": name,
        "type": "ctc" if is_ctc else "rnnt",
        "sample_rate": SAMPLE_RATE,
        "frame_seconds": frame_seconds,
        "blank_id": len(vocab),
        "files": {role: {"name": file, "sha256": sha256(folder / file),
                         "size": os.path.getsize(folder / file)} for role, file in files.items()},
    }
    if hasattr(model.encoder, "max_seq_len"):
        # Zapformer (v4) looks positions up in a fixed RoPE table of max_seq_len frames;
        # a longer chunk would fail inside the graph. The app keeps chunks below this.
        meta["max_chunk_seconds"] = round(model.encoder.max_seq_len * frame_seconds, 3)
    (folder / "model.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    size = sum(f["size"] for f in meta["files"].values()) / 1024 ** 2
    print(f"   wrote {folder} ({size:.0f} MiB)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", help="GigaAM model names, e.g. v3_e2e_rnnt v3_e2e_ctc")
    parser.add_argument("--out", type=Path, default=ROOT / "models")
    parser.add_argument("--fp32-storage", action="store_true",
                        help="Do not store exactly-representable weights as float16")
    args = parser.parse_args()
    for name in args.models:
        export(name, args.out, fp16_storage=not args.fp32_storage)


if __name__ == "__main__":
    main()
