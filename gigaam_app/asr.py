"""GigaAM speech recognition on ONNX Runtime: encoder sessions and greedy decoders.

A model folder is produced by tools/export_models.py. The encoder graph takes
raw 16 kHz audio and contains the log-mel front-end. RNNT models also need the
small prediction and joint networks, which run in numpy: they are tiny, and a
per-step call into ONNX Runtime or a GPU would cost more than the arithmetic.
"""

from dataclasses import dataclass
import functools
import json
import os
from pathlib import Path

import numpy as np

import onnxruntime as ort

WORD_START = "▁"  # SentencePiece marks the first piece of every word with this character
# WebGPU (Vulkan on Linux, any make of card) is a plugin from its own package, onnxruntime-ep-webgpu.
WEBGPU = "WebGpuExecutionProvider"
GPU_PROVIDERS = ("CUDAExecutionProvider", "DmlExecutionProvider", WEBGPU)
PROVIDER_NAMES = {"CUDAExecutionProvider": "GPU (CUDA)", "DmlExecutionProvider": "GPU (DirectML)",
                  WEBGPU: "GPU (WebGPU)",                   "CPUExecutionProvider": "CPU"}
# Word confidence of a model on GigaAM v3's scale, so that one pair of doubt thresholds
# (Settings.doubt_light 0.97, doubt_strong 0.80) fits every model, as whisper_model's
# WHISPER_SCALE does for Whisper. Points (model's value, shown value), straight lines between.
# GigaAM v4 is less sure of itself than v3: at v3's thresholds it underlined 1.5-1.8x more
# words. These points give it v3's shares on the three Russian test recordings (lecture,
# call, interview: 9.7 % below 0.97, 4.0 % below 0.80), from
# experiments/gigaam_v4/doubt_thresholds.py (plan 09 C2). Models not listed keep their values.
CONFIDENCE_SCALES = {
    "v4_rnnt": ((0.0, 0.0), (0.73, 0.80), (0.906, 0.97), (1.0, 1.0)),
    "v4_ctc": ((0.0, 0.0), (0.619, 0.80), (0.797, 0.97), (1.0, 1.0)),
}


def scale_confidence(value, points):
    """value (0..1) mapped along points ((model value, shown value), ...), straight between them."""
    value = min(1.0, max(0.0, float(value)))
    for (low, low_value), (high, high_value) in zip(points, points[1:]):
        if value <= high:
            return low_value + (value - low) * (high_value - low_value) / (high - low)
    return 1.0


@dataclass
class Word:
    start: float  # seconds from the start of the file
    end: float
    text: str
    # How sure the model was of the word, 0..1: the lowest probability among its tokens
    # (letter_groups explains how it is counted). None when unknown: text typed by hand,
    # a word of punctuation only, a transcript saved before word confidence existed.
    confidence: float = None
    # Other readings offered for this word and the words after it (plan 06, fix.py): a list
    # of {"models": [model keys], "count": current words replaced, starting with this one,
    # "words": [[start, end, text, confidence], ...]}. None when there are none. Kept in the
    # history, not written to the transcript files.
    suggestions: list = None
    # Who says the word (plan 07): an index into Transcript.speakers, None when speakers
    # were not looked for (or the word was typed by hand and has no neighbour to follow).
    speaker: int = None


def letter_key(piece):
    """A vocabulary piece without punctuation and letter case; the word-start mark stays.
    WORD_START + "Вы" and WORD_START + "вы," give the same key; "." and "," an empty one."""
    letters = "".join(ch for ch in piece.lower().replace("ё", "е") if ch.isalnum())
    return (WORD_START if piece.startswith(WORD_START) else "") + letters


def letter_groups(vocab, blank_id):
    """For every token id: the ids of the tokens that spell the same letters (an int array),
    or None for a token without letters (punctuation, the bare word-start mark).

    Used for word confidence. GigaAM v3 writes case and punctuation itself, so the raw
    probability of a token is shared between "вы" and "Вы", or "идею" and "идею."; it
    often sits near 0.5 on a word that is right. Counting such tokens together measures
    how sure the model is of the letters (measured on a 455 s lecture, plan 03 B2).
    """
    by_key = {}
    for token, piece in enumerate(vocab):
        if token != blank_id:
            by_key.setdefault(letter_key(piece), []).append(token)
    groups = []
    for token, piece in enumerate(vocab):
        key = letter_key(piece)
        groups.append(None if token == blank_id or key in ("", WORD_START) else np.array(by_key[key]))
    return groups


def token_confidence(probabilities, token, groups, blank_id):
    """Probability of the emitted token's letters, with blank left out: in RNNT the blank
    also stands for "say it one frame later", which says nothing about the word.
    probabilities: a distribution over the vocabulary, blank included.
    None for a token without letters."""
    group = groups[token]
    if group is None:
        return None
    rest = 1.0 - float(probabilities[blank_id])
    if rest <= 0.0:
        return None
    return min(1.0, float(probabilities[group].sum()) / rest)


def default_cpu_threads():
    """Physical cores are what matter for the encoder; logical count / 2 approximates them."""
    return max(1, min(8, (os.cpu_count() or 2) // 2))


_cuda_libraries_loaded = False


def _load_cuda_libraries():
    """onnxruntime-gpu installed with its [cuda,cudnn] extras finds the NVIDIA
    libraries from PyPI only after preload_dlls(); a system CUDA works without it."""
    global _cuda_libraries_loaded
    if not _cuda_libraries_loaded and hasattr(ort, "preload_dlls"):
        _cuda_libraries_loaded = True
        try:
            ort.preload_dlls()
        except Exception:  # missing libraries show up as a CPU fallback below
            pass


@functools.lru_cache(maxsize=1)
def webgpu_devices():
    """The video cards ONNX Runtime's WebGPU plugin finds. Empty without the package (Windows
    and Docker do not install it), without a card, or when the plugin does not load."""
    try:
        import onnxruntime_ep_webgpu
        ort.register_execution_provider_library("webgpu", onnxruntime_ep_webgpu.get_library_path())
        return [device for device in ort.get_ep_devices()
                if device.ep_name == WEBGPU and device.device.type == ort.OrtHardwareDeviceType.GPU]
    except Exception:  # no package, an older ONNX Runtime, or no Vulkan loader
        return []


def _has_own_memory(card):
    return dict(card.device.metadata).get("Discrete") == "1"


def gpu_providers(device="gpu"):
    """The GPU providers this installation can try, best first. On "auto" WebGPU counts only
    with a separate card: on an integrated one GigaAM is slower than on the processor
    (Radeon 780M 8.5 s, Ryzen 7840HS about 6 s, RTX 4070 1.7 s for 300 s of speech, 2026-12-25)."""
    available = set(ort.get_available_providers())  # does not list plugins
    cards = webgpu_devices()
    if any(map(_has_own_memory, cards)) or (cards and device == "gpu"):
        available.add(WEBGPU)
    return [name for name in GPU_PROVIDERS if name in available]


def create_session(path, device="auto", cpu_threads=None, webgpu=True):
    """Open an ONNX model on the requested device.

    device: "auto" (GPU when one works, else CPU), "gpu" or "cpu".
    Returns (session, provider name). On "auto" a failing GPU falls back to CPU.
    webgpu=False: a model that gains nothing on WebGPU runs on the CPU where that is the only
    GPU provider, also on "gpu".
    """
    gpu = [] if device == "cpu" else gpu_providers(device)
    if not webgpu and gpu == [WEBGPU]:
        device, gpu = "cpu", []
    if device == "gpu" and not gpu:
        raise RuntimeError("No GPU provider in this build of ONNX Runtime. Choose CPU.")
    attempts = gpu if device in ("auto", "gpu") else []
    if "CUDAExecutionProvider" in attempts:
        _load_cuda_libraries()
    for provider in attempts:
        try:
            options = _gpu_options(_session_options(cpu_threads), provider)
            if provider == WEBGPU:  # a plugin is chosen by its device; the CPU provider is added by itself
                session = ort.InferenceSession(str(path), options)
            else:
                session = ort.InferenceSession(str(path), options,
                                               providers=[_provider_entry(provider), "CPUExecutionProvider"])
        except Exception:
            if device == "gpu":
                raise
            continue
        if session.get_providers()[0] == provider:
            return session, provider
    session = ort.InferenceSession(str(path), _session_options(cpu_threads), providers=["CPUExecutionProvider"])
    return session, "CPUExecutionProvider"


def _session_options(cpu_threads):
    """New for every attempt: a failed GPU attempt must not leave its settings in the CPU one."""
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = cpu_threads or default_cpu_threads()
    options.log_severity_level = 3  # hide the harmless "Memcpy nodes added" warnings
    return options


def _provider_entry(provider):
    if provider == "CUDAExecutionProvider":
        # The default EXHAUSTIVE search benchmarks every convolution again for
        # each new input length: seconds of warm-up per chunk length.
        return (provider, {"cudnn_conv_algo_search": "HEURISTIC"})
    return provider


def _gpu_options(options, provider):
    if provider == "DmlExecutionProvider":
        # Required by the DirectML provider.
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    elif provider == WEBGPU:
        # The plugin takes one device and picks the card itself, by this preference: the
        # separate one before the integrated one.
        options.add_provider_for_devices(webgpu_devices()[:1], {"powerPreference": "high-performance"})
    return options


class RnntHead:
    """Prediction network (one LSTM layer) and joint network for greedy RNNT decoding."""

    def __init__(self, path, blank_id, max_symbols_per_frame=10):
        weights = np.load(path)
        self.embed = weights["embed"]
        self.w_ih = np.ascontiguousarray(weights["w_ih"].T)
        self.w_hh = np.ascontiguousarray(weights["w_hh"].T)
        self.bias = weights["bias"]
        self.enc_w = np.ascontiguousarray(weights["enc_w"].T)
        self.enc_b = weights["enc_b"]
        self.pred_w = np.ascontiguousarray(weights["pred_w"].T)
        self.pred_b = weights["pred_b"]
        self.out_w = np.ascontiguousarray(weights["out_w"].T)
        self.out_b = weights["out_b"]
        self.hidden = self.w_hh.shape[0]
        self.blank_id = blank_id
        self.max_symbols = max_symbols_per_frame

    def _lstm_step(self, x, h, c):
        """One LSTM step. PyTorch packs the gates as input, forget, cell, output."""
        z = x @ self.w_ih + h @ self.w_hh + self.bias
        n = self.hidden
        input_gate = 1.0 / (1.0 + np.exp(-z[:n]))
        forget_gate = 1.0 / (1.0 + np.exp(-z[n:2 * n]))
        cell_input = np.tanh(z[2 * n:3 * n])
        output_gate = 1.0 / (1.0 + np.exp(-z[3 * n:]))
        c = forget_gate * c + input_gate * cell_input
        return output_gate * np.tanh(c), c

    def decode(self, encoded, groups=None):
        """encoded: (frames, dim) for one chunk. Returns [(token id, frame index)], or with
        groups (letter_groups of the vocabulary) [(token id, frame index, confidence)].

        Two things keep this fast. The encoder half of the joint network is
        computed for all frames in one matrix product. The prediction network
        only runs after a token is emitted, because its output does not change
        on blank steps; most frames are blank.
        """
        encoder_part = encoded @ self.enc_w + self.enc_b
        h = np.zeros(self.hidden, np.float32)
        c = np.zeros(self.hidden, np.float32)
        # The first prediction step sees an all-zero input, as in GigaAM.
        h, c = self._lstm_step(np.zeros(self.hidden, np.float32), h, c)
        prediction_part = h @ self.pred_w + self.pred_b
        tokens = []
        for frame in range(encoder_part.shape[0]):
            for _ in range(self.max_symbols):
                logits = np.maximum(encoder_part[frame] + prediction_part, 0.0) @ self.out_w + self.out_b
                token = int(logits.argmax())  # argmax of logits equals argmax of log-softmax
                if token == self.blank_id:
                    break
                if groups is None:
                    tokens.append((token, frame))
                else:
                    # Softmax only for emitted tokens: a few per second of audio, cheap.
                    probabilities = np.exp(logits - logits[token])
                    probabilities /= probabilities.sum()
                    tokens.append((token, frame, token_confidence(probabilities, token, groups, self.blank_id)))
                h, c = self._lstm_step(self.embed[token], h, c)
                prediction_part = h @ self.pred_w + self.pred_b
        return tokens


def ctc_decode(log_probs, blank_id, groups=None):
    """Greedy CTC: best class per frame, merge repeats, drop blanks -> [(token, frame)].
    With groups (letter_groups): [(token, frame, confidence)], the confidence taken at
    the token's first frame."""
    best = log_probs.argmax(axis=-1)
    keep = best != blank_id
    keep[1:] &= best[1:] != best[:-1]
    frames = np.nonzero(keep)[0]
    if groups is None:
        return [(int(best[frame]), int(frame)) for frame in frames]
    return [(int(best[frame]), int(frame),
             token_confidence(np.exp(log_probs[frame]), int(best[frame]), groups, blank_id))
            for frame in frames]


class AsrModel:
    """One exported GigaAM model folder, ready to transcribe chunks of audio."""

    def __init__(self, folder, device="auto", cpu_threads=None):
        folder = Path(folder)
        meta_path = folder / "model.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Model not found: {folder}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.name = self.meta["name"]
        self.kind = self.meta["type"]
        self.frame_seconds = float(self.meta["frame_seconds"])
        self.blank_id = int(self.meta["blank_id"])
        # Longest chunk the encoder can take, when it has a limit (v4: 400 s, its position
        # table); engine.Transcriber keeps chunks inside it. None: no limit (v3).
        limit = self.meta.get("max_chunk_seconds")
        self.max_chunk_seconds = None if limit is None else float(limit)
        for entry in self.meta["files"].values():
            # A cheap size check catches truncated copies. SHA-256 is checked when the
            # release is built (bundled models) or downloaded (download.py).
            path = folder / entry["name"]
            if not path.is_file() or path.stat().st_size != entry["size"]:
                raise RuntimeError(f"Model file is missing or damaged: {path}")
        self.vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
        self.session, self.provider = create_session(folder / "encoder.onnx", device, cpu_threads)
        self._cpu_fallback = None
        if device == "auto" and self.provider in (WEBGPU, "DmlExecutionProvider"):
            self._cpu_fallback = lambda: create_session(folder / "encoder.onnx", "cpu", cpu_threads)
        self.head = RnntHead(folder / "head.npz", self.blank_id) if self.kind == "rnnt" else None
        self.groups = letter_groups(self.vocab, self.blank_id)

    @property
    def on_gpu(self):
        return self.provider in GPU_PROVIDERS

    @property
    def device_label(self):
        return PROVIDER_NAMES.get(self.provider, self.provider)

    @property
    def joins_chunks(self):
        """True if the Transcriber should send waiting chunks to encode() together."""
        return self.on_gpu

    def encode(self, pieces, should_cancel=None):
        """Run the encoder on a list of 1-D sample arrays as one zero-padded batch.

        Returns one (frames, dim) array per piece (CTC: log-probabilities).
        should_cancel is not used: one encoder call takes well under a second.
        On "auto" a card that fails hands over to the CPU for the rest of this model's life:
        its memory is full (a batch needs up to about 5 GB), or it is too weak and Windows resets
        its driver (Radeon R5 M330, DirectML error 887A0006, 2026-12-25).
        """
        longest = max(len(piece) for piece in pieces)
        batch = np.zeros((len(pieces), longest), dtype=np.float32)
        lengths = np.zeros(len(pieces), dtype=np.int64)
        for row, piece in enumerate(pieces):
            batch[row, :len(piece)] = piece
            lengths[row] = len(piece)
        try:
            output, output_lengths = self.session.run(None, {"wav": batch, "wav_len": lengths})
            # A card whose driver was reset can answer with zeros instead of an error: 8 chunks came
            # back as no frames at all, and only the next call failed (Radeon R5 M330, DirectML).
            if self.on_gpu and (np.any(output_lengths[lengths > 0] <= 0) or not np.any(output)):
                raise RuntimeError("the video card returned an empty result (its driver may have been reset)")
        except Exception:
            if self._cpu_fallback is None:
                raise
            self.session = None  # free the card's memory first
            self.session, self.provider = self._cpu_fallback()
            self._cpu_fallback = None
            return [self.encode([piece])[0] for piece in pieces]
        return [np.ascontiguousarray(output[row, :output_lengths[row]], dtype=np.float32)
                for row in range(len(pieces))]

    def decode(self, encoded):
        """Greedy decoding of one encoded chunk -> [(token id, frame index, confidence)]."""
        if self.kind == "rnnt":
            return self.head.decode(encoded, self.groups)
        return ctc_decode(encoded, self.blank_id, self.groups)

    def words(self, tokens, offset_seconds):
        """Turn decoded tokens into words with times.

        A word starts at a piece that begins with the SentencePiece marker, or
        after a space token in character vocabularies. Its time runs from its
        first token's frame to one frame past its last token. tokens are
        (token, frame) or (token, frame, confidence); a word's confidence is the
        lowest among its tokens (None when none has one), on v3's scale (CONFIDENCE_SCALES).
        """
        words, pieces, first, last, lowest = [], [], None, None, None
        scale = CONFIDENCE_SCALES.get(self.name)

        def flush():
            text = "".join(pieces).strip()
            if text:
                confidence = None
                if lowest is not None:
                    confidence = round(scale_confidence(lowest, scale) if scale else lowest, 3)
                words.append(Word(round(offset_seconds + first * self.frame_seconds, 3),
                                  round(offset_seconds + (last + 1) * self.frame_seconds, 3), text, confidence))

        for token, frame, *rest in tokens:
            confidence = rest[0] if rest else None
            piece = self.vocab[token]
            starts_word = piece.startswith(WORD_START) or piece == " "
            if starts_word and pieces:
                flush()
                pieces, lowest = [], None
            piece = piece.replace(WORD_START, " ")
            if not pieces:
                first = frame
            if piece.strip():
                pieces.append(piece)
                last = frame
                if confidence is not None:
                    lowest = confidence if lowest is None else min(lowest, confidence)
            elif not pieces:
                first = None
        if pieces:
            flush()
        return words
