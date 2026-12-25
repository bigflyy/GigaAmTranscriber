"""GigaAM on the video card through ONNX Runtime's WebGPU plugin (plan 02 D2).

Stand-ins for ONNX Runtime: no video card and no plugin package are needed.
"""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gigaam_app import asr

CPU = "CPUExecutionProvider"
GPU_TYPE = asr.ort.OrtHardwareDeviceType.GPU


def card(name, discrete, ep=asr.WEBGPU, kind=GPU_TYPE):
    metadata = {"Discrete": "1"} if discrete else {}
    return SimpleNamespace(ep_name=ep, name=name, device=SimpleNamespace(type=kind, metadata=metadata))


@pytest.fixture
def plugin(monkeypatch):
    """Install a fake plugin that finds the given cards."""
    def install(*cards):
        monkeypatch.setitem(sys.modules, "onnxruntime_ep_webgpu", SimpleNamespace(get_library_path=lambda: "x.so"))
        monkeypatch.setattr(asr.ort, "register_execution_provider_library", lambda name, path: None, raising=False)
        monkeypatch.setattr(asr.ort, "get_ep_devices", lambda: list(cards), raising=False)
        monkeypatch.setattr(asr.ort, "get_available_providers", lambda: [CPU])
        asr.webgpu_devices.cache_clear()
    yield install
    asr.webgpu_devices.cache_clear()


def test_auto_uses_a_card_with_its_own_memory(plugin):
    processor = card("cpu", False, ep=CPU, kind=asr.ort.OrtHardwareDeviceType.CPU)
    plugin(processor, card("integrated", False), card("discrete", True))
    assert [found.name for found in asr.webgpu_devices()] == ["integrated", "discrete"]
    assert asr.gpu_providers("auto") == asr.gpu_providers("gpu") == [asr.WEBGPU]


def test_an_integrated_card_only_when_the_user_asks_for_the_gpu(plugin):
    plugin(card("integrated", False))
    assert asr.gpu_providers("auto") == []
    assert asr.gpu_providers("gpu") == [asr.WEBGPU]


def test_no_card_or_no_package_means_no_gpu(plugin, monkeypatch):
    plugin()
    assert asr.webgpu_devices() == [] and asr.gpu_providers() == []
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_webgpu", None)  # import fails
    asr.webgpu_devices.cache_clear()
    assert asr.webgpu_devices() == []


class FakeOptions:
    def __init__(self):
        self.devices = None

    def add_provider_for_devices(self, devices, options):
        self.devices = devices


def fake_sessions(monkeypatch, webgpu_opens):
    monkeypatch.setattr(asr.ort, "SessionOptions", FakeOptions)

    def session(path, options, providers=None):
        if options.devices and not webgpu_opens:
            raise RuntimeError("no Vulkan")
        used = [asr.WEBGPU, CPU] if options.devices else [CPU]
        return SimpleNamespace(get_providers=lambda: used)
    monkeypatch.setattr(asr.ort, "InferenceSession", session)


def test_create_session_opens_the_card(plugin, monkeypatch):
    plugin(card("discrete", True))
    fake_sessions(monkeypatch, webgpu_opens=True)
    assert asr.create_session("m.onnx", "auto")[1] == asr.WEBGPU
    assert asr.create_session("m.onnx", "gpu")[1] == asr.WEBGPU
    assert asr.create_session("m.onnx", "cpu")[1] == CPU
    for device in ("auto", "gpu"):  # the speaker models
        assert asr.create_session("m.onnx", device, webgpu=False)[1] == CPU


def test_a_card_that_does_not_open_falls_back_only_on_auto(plugin, monkeypatch):
    plugin(card("discrete", True))
    fake_sessions(monkeypatch, webgpu_opens=False)
    session, provider = asr.create_session("m.onnx", "auto")
    assert provider == CPU and session.get_providers() == [CPU]  # nothing left of the GPU attempt
    with pytest.raises(RuntimeError, match="no Vulkan"):
        asr.create_session("m.onnx", "gpu")


class Encoder:
    """Returns each row's length as its only feature; `broken` fails as a full card does."""

    def __init__(self, broken=False):
        self.broken, self.batches = broken, []

    def run(self, outputs, inputs):
        if self.broken:
            raise RuntimeError("out of memory")
        self.batches.append(len(inputs["wav"]))
        return inputs["wav_len"].astype(np.float32)[:, None, None], np.ones(len(inputs["wav"]), dtype=np.int64)


def model(fallback):
    made = asr.AsrModel.__new__(asr.AsrModel)
    made.session, made.provider, made._cpu_fallback = Encoder(broken=True), asr.WEBGPU, fallback
    return made


def test_a_card_that_fails_in_a_file_hands_over_to_the_processor():
    processor = Encoder()
    made = model(lambda: (processor, CPU))
    pieces = [np.zeros(3, np.float32), np.zeros(5, np.float32)]
    assert [float(features[0, 0]) for features in made.encode(pieces)] == [3.0, 5.0]
    assert processor.batches == [1, 1]  # the CPU reads chunks one by one
    assert made.device_label == "CPU" and not made.joins_chunks
    made.encode(pieces[:1])  # stays on the processor
    assert processor.batches == [1, 1, 1]


@pytest.mark.parametrize("device, provider, hands_over", [
    ("auto", asr.WEBGPU, True), ("auto", "DmlExecutionProvider", True), ("gpu", "DmlExecutionProvider", False),
    ("auto", CPU, False)])
def test_only_auto_on_a_card_gets_the_processor_as_a_way_out(monkeypatch, tmp_path, device, provider, hands_over):
    (tmp_path / "vocab.json").write_text("[]")
    (tmp_path / "model.json").write_text(json.dumps(
        {"name": "x", "type": "ctc", "frame_seconds": 0.04, "blank_id": 0, "files": {}}))
    monkeypatch.setattr(asr, "create_session", lambda path, wanted, threads: (wanted, CPU if wanted == "cpu" else provider))
    monkeypatch.setattr(asr, "letter_groups", lambda vocab, blank: None)
    made = asr.AsrModel(tmp_path, device=device)
    assert (made._cpu_fallback is not None) == hands_over
    if hands_over:
        assert made._cpu_fallback() == ("cpu", CPU)


class Empty:
    """A card after a driver reset: no error, no frames."""

    def run(self, _, inputs):
        count = len(inputs["wav"])
        return np.zeros((count, 4, 2), np.float32), np.zeros(count, np.int64)


def test_an_empty_answer_of_the_card_is_read_again_on_the_processor():
    made = model(lambda: (Encoder(), CPU))
    made.session = Empty()
    assert [float(features[0, 0]) for features in made.encode([np.zeros(3, np.float32)])] == [3.0]
    assert made.device_label == "CPU"


def test_an_empty_answer_of_a_card_chosen_by_hand_is_an_error():
    made = model(None)
    made.session = Empty()
    with pytest.raises(RuntimeError, match="empty result"):
        made.encode([np.zeros(3, np.float32)])


def test_a_card_chosen_by_hand_reports_its_error():
    with pytest.raises(RuntimeError, match="out of memory"):
        model(None).encode([np.zeros(3, np.float32)])
