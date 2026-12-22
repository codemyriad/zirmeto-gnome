# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline checks for the packaged public-fixture benchmark."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools/cohere-final/benchmark.py"
spec = importlib.util.spec_from_file_location("benchmark", SCRIPT)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)

RESULT = dict(text="private", language="en", words=[dict(word="token", start=0, end=1)])


def test_shared_report():
    model = Mock()
    model.transcribe.return_value = RESULT
    clips = {"a": range(16000), "b": range(32000)}
    with patch.object(benchmark, "elapsed", side_effect=[1000, 100, 50, 90, 800, 200]):
        report = benchmark.measure_clips(model, clips, 3)
    assert model.transcribe.call_count == 8
    model.transcribe.assert_called_with(clips["b"], language=None, word_timestamps=True)
    assert [row["medianMs"] for row in report["clips"]] == [100, 200]
    assert [row["audioMs"] for row in report["clips"]] == [1000, 2000]
    assert report["throughputX"] == 10
    assert "private" not in json.dumps(report)
    assert "token" not in json.dumps(report)


@pytest.mark.parametrize("change", [dict(text="different"), dict(words=[dict(word="token", start=0, end=2)])])
def test_unstable_decode(change):
    model = Mock()
    model.transcribe.side_effect = [RESULT, RESULT, RESULT, RESULT | change]
    with pytest.raises(ValueError, match="Unstable"):
        benchmark.measure_clip(model, "a", range(16), 3)


def test_wrong_fixture(tmp_path):
    name = "jfk.wav"
    (tmp_path / name).write_bytes(b"other")
    with pytest.raises(ValueError, match="Unexpected public fixture"):
        benchmark.public_pcm(tmp_path, name)


def test_cpu_module():
    path = Path("/app/lib/libggml-cpu-x64.so")
    line = f"1-2 r-xp 0 00:01 4 {path}\n"
    assert benchmark.cpu_module(line * 2) == path
    for maps in ("", line + line.replace("x64", "haswell")):
        with pytest.raises(RuntimeError, match="exactly one"):
            benchmark.cpu_module(maps)


def test_shared_requires_confirmed_device_and_rejects_recovered_sessions():
    model = Mock(backend="vulkan", device="Radeon", fallback_status=0)
    benchmark.require_backend(model, "vulkan")
    with pytest.raises(RuntimeError, match="Cannot report cpu"):
        benchmark.require_backend(model, "cpu")
    model.device = ""
    with pytest.raises(RuntimeError, match="Cannot report vulkan"):
        benchmark.require_backend(model, "vulkan")
    model.backend, model.device, model.fallback_status = "cpu", "CPU", 8
    for requested in ("vulkan", "cpu"):
        with pytest.raises(RuntimeError, match="fallback status 8"):
            benchmark.require_backend(model, requested)
    model.fallback_status = 0
    benchmark.require_backend(model, "cpu")
