# SPDX-License-Identifier: GPL-3.0-or-later
"""Match every sample of the D11.2 resampler, including either side of a seek."""

from unittest.mock import Mock

import pytest

np = pytest.importorskip("numpy")
from zirmeto import spectro_native, speech_pipeline  # noqa: E402


@pytest.fixture
def native(compiled_helper, monkeypatch):
    apply = spectro_native.fir_filter(compiled_helper)
    assert apply is not None
    wrapped = Mock(wraps=apply)
    monkeypatch.setattr(speech_pipeline, "native_fir_filter", lambda: wrapped)
    return wrapped


@pytest.mark.parametrize("count", [1, 16, 255, 256, 257, 513, 16_000])
def test_native_matches_each_output_before_and_after_a_block_boundary(native, monkeypatch, count):
    rng = np.random.default_rng(42)
    for center, tail in [(0, 0), (3, 1), (45, 2), (48, 48)]:
        length = center + 3 * (count - 1) + 1 + tail
        samples = rng.uniform(-1, 1, length).astype("<f4")
        frozen = samples.tobytes()
        samples.setflags(write=False)
        # A nonzero file position. Even at this offset only the local slice is in memory.
        start = 1_000_000_000
        args = samples, start * 3 - center, start, start + count
        with monkeypatch.context() as reference:
            reference.setattr(speech_pipeline, "native_fir_filter", lambda: None)
            expected = speech_pipeline.fir_values(*args)
        native.reset_mock()
        result = speech_pipeline.fir_values(*args)
        native.assert_called_once()
        assert result.tobytes() == expected.tobytes()
        assert samples.tobytes() == frozen


def test_incremental_input_and_final_short_block_match_the_seekable_filter(native, monkeypatch):
    rng = np.random.default_rng(87)
    pcm = rng.integers(-32768, 32768, size=96_043, dtype="<i2").astype("<f4") / np.float32(32768)
    with monkeypatch.context() as reference:
        reference.setattr(speech_pipeline, "native_fir_filter", lambda: None)
        expected = speech_pipeline.fir_values(pcm, 0, 0, (len(pcm) + 2) // 3)
    blocks = np.split(pcm, [1, 47, 48, 49, 50, 765, 771, 48_001, 96_001])
    chunks = list(speech_pipeline.resampled_stream(blocks))
    assert native.call_count == len(chunks)
    assert np.concatenate(chunks).tobytes() == expected.tobytes()


def test_unsupported_layouts_and_other_block_sizes_use_the_reference(native):
    pcm = np.arange(600, dtype="<f4")
    unaligned = np.frombuffer(b"x" + pcm.tobytes(), offset=1, dtype="<f4")
    for samples in (pcm[::-1], pcm[::2], pcm.astype(">f4"), pcm.astype("f8"), unaligned):
        result = speech_pipeline.fir_values(samples, 0, 0, 37)
        expected = speech_pipeline.fir_values(samples.astype("f8"), 0, 0, 37)
        assert result.tobytes() == expected.tobytes()
    assert not len(speech_pipeline.fir_values(pcm, 0, 1, 1))
    assert len(speech_pipeline.fir_values(pcm, 0, 0, 16_001)) == 16_001
    assert len(speech_pipeline.fir_values(pcm, 0, 17, 18)) == 1
    native.assert_not_called()


def test_missing_or_older_helper_keeps_the_reference(monkeypatch):
    assert spectro_native.fir_filter(None) is None
    assert spectro_native.fir_filter(object()) is None
    monkeypatch.setattr(spectro_native, "helper", Mock(side_effect=OSError("unavailable")))
    spectro_native.native_fir_filter.cache_clear()
    try:
        assert spectro_native.native_fir_filter() is None
        assert not speech_pipeline.fir_values(np.zeros(1, dtype="<f4"), 0, 0, 1).any()
    finally:
        spectro_native.native_fir_filter.cache_clear()
