# SPDX-License-Identifier: GPL-3.0-or-later
"""D26.1 filtering belongs only to Silero, never the recognition buffers."""

import struct
from unittest.mock import Mock

import pytest

np = pytest.importorskip("numpy")
from zirmeto.speech_pipeline import SpeechDetector  # noqa: E402


class Session:
    def __init__(self):
        self.inputs = []

    def run(self, _outputs, inputs):
        self.inputs.append(inputs["input"].copy())
        return np.zeros((1, 1), dtype="<f4"), inputs["state"]


def detector():
    value = object.__new__(SpeechDetector)
    value.session = Session()
    value.reset()
    return value


def test_filter_state_is_carried_and_filtered_context_is_used_without_changing_input():
    value = detector()
    frame = np.full(512, -2060 / 32768, dtype="<f4")
    before = frame.tobytes()
    value.probability(frame)
    first = value.session.inputs[-1]
    assert first.shape == (1, 576) and not np.any(first[0, :64])
    assert first[0, 64] == np.float32(0.9726138984998437 * float(frame[0]))
    previous = value.hpf
    value.probability(frame)
    assert value.hpf != previous
    np.testing.assert_array_equal(value.session.inputs[-1][0, :64], first[0, -64:])
    assert frame.tobytes() == before
    value.reset()
    assert value.hpf == (0, 0, 0, 0)
    value.probability(frame)
    np.testing.assert_array_equal(value.session.inputs[-1], first)


def test_denormal_guard_and_stage_version():
    value = detector()
    value.probability(np.full(512, 1e-30, dtype="<f4"))
    assert not np.any(value.session.inputs[-1])
    assert value.input_stage == "silero-input-hpf-butter2-100hz-v1"


def test_native_filter_matches_every_sample_and_state_across_resume(compiled_helper, monkeypatch):
    from zirmeto import spectro_native, speech_pipeline

    native = spectro_native.silero_filter(compiled_helper)
    assert native is not None
    native = Mock(wraps=native)
    a, b = detector(), detector()
    rng = np.random.default_rng(108)
    frames = [
        np.full(512, 1e-30, dtype="<f4"),
        np.full(512, -0.0, dtype="<f4"),
        np.full(512, 16000 / 32768, dtype="<f4"),
        *rng.uniform(-1, 1, (12, 512)).astype("<f4"),
        *np.zeros((7, 512), dtype="<f4"),
        np.full(512, 1e-30, dtype="<f4"),
    ]
    state = None
    for i, frame in enumerate(frames):
        frame.setflags(write=False)
        if i == 7:
            state = a.snapshot()
        elif i == 11:
            a.restore(state)
            b.restore(state)
        original = frame.tobytes()
        monkeypatch.setattr(speech_pipeline, "native_silero_filter", lambda: None)
        a.probability(frame)
        monkeypatch.setattr(speech_pipeline, "native_silero_filter", lambda: native)
        b.probability(frame)
        assert frame.tobytes() == original
        assert a.session.inputs[-1].tobytes() == b.session.inputs[-1].tobytes()
        assert a.context.tobytes() == b.context.tobytes()
        assert struct.pack("=4d", *a.hpf) == struct.pack("=4d", *b.hpf)
    assert native.call_count == len(frames)
    assert not np.any(b.session.inputs[0])
    assert not np.any(b.session.inputs[-1])


def test_native_filter_accepts_only_contiguous_native_float32(monkeypatch):
    from zirmeto import speech_pipeline

    calls = []

    def spy(*args):
        calls.append(True)
        raise AssertionError("Invalid buffer passed to native filter")

    monkeypatch.setattr(speech_pipeline, "native_silero_filter", lambda: spy)
    value = detector()
    for frame in (
        np.arange(1024, dtype="<f4")[::2],
        np.arange(512, dtype=np.float64),
        np.arange(512, dtype=">f4"),
        np.ndarray(512, dtype="<f4", buffer=bytearray(2049), offset=1),
    ):
        value.probability(frame)
    assert not calls


def test_older_native_audio_library_can_still_use_python():
    from zirmeto import spectro_native

    assert spectro_native.silero_filter(None) is None
    assert spectro_native.silero_filter(object()) is None


def test_unloadable_audio_helper_keeps_speech_detection_working(monkeypatch):
    from zirmeto import spectro_native

    def missing():
        raise OSError("old installation")

    monkeypatch.setattr(spectro_native, "helper", missing)
    spectro_native.native_silero_filter.cache_clear()
    try:
        value = detector()
        value.probability(np.ones(512, dtype="<f4"))
        assert value.session.inputs[0][0, 64] == np.float32(0.9726138984998437)
        assert spectro_native.native_silero_filter() is None
    finally:
        spectro_native.native_silero_filter.cache_clear()


def test_malformed_audio_helper_path_is_optional(monkeypatch):
    from zirmeto import spectro_native

    monkeypatch.delenv("ZIRMETO_TEST_BUILD", raising=False)
    monkeypatch.setattr(spectro_native.Path, "read_text", lambda self: '{"spectro": null}')
    assert spectro_native.helper_path() is None
