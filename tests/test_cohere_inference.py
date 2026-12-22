# SPDX-License-Identifier: GPL-3.0-or-later
"""Contract between the isolated GNOME worker and zirmeto-inference."""

import ctypes as C
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from zirmeto import cohere, cohere_abi, transcribe_runtime


def test_inference_snapshot_contains_only_reviewed_sources():
    root = Path(__file__).resolve().parents[1] / "third_party" / "zirmeto-inference"
    listed = set()
    for line in (root / "sources.sha256").read_text().splitlines():
        expected, name = line.split("  ")
        path = root / name
        assert path.resolve().is_relative_to(root) and not path.is_symlink()
        assert path.suffix in {".c", ".cpp", ".h", ".cmake", ".patch", ".txt"}
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        listed.add(name)
    assert {
        "CMakeLists.txt",
        "inference.c",
        "patches/x86_64.patch",
        "patches/ctc.patch",
        "tests/ctc.cpp",
        "tests/x86_64.cpp",
    } <= listed
    if (root.parents[1] / ".git").exists():
        tracked = subprocess.check_output(["git", "ls-files"], cwd=root, text=True)
        assert set(tracked.splitlines()) == listed | {"README.md", "sources.sha256"}


@pytest.fixture
def shared(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "1")
    monkeypatch.setattr(cohere, "cohere_threads", lambda: 4)
    (tmp_path / "libtranscribe.so").write_bytes(b"backend")
    entry = tmp_path / "libzirmeto_inference.so"
    entry.write_bytes(b"shared")

    def open_session(path, threads, out):
        assert path == os.fsencode(tmp_path / "model.gguf")
        assert threads == 4
        out._obj.value = 123
        return 0

    def get_word(session, index, out):
        assert session.value == 123
        word = out._obj
        assert isinstance(word, cohere_abi.InferenceWord)
        word.text, word.start_ms, word.end_ms = [
            ("  世界 ".encode(), -1, 200),
            (b" ", 200, 201),
            (b"!", 211, 210),
        ][index]
        return 0

    api = SimpleNamespace(
        zi_abi_version=Mock(return_value=1),
        zi_backend_version=Mock(return_value=b"0.6.0"),
        zi_backend_commit=Mock(return_value=b"fcdf11ce+zirmeto-cjk1"),
        zi_message=Mock(side_effect=lambda code: f"error-{code}".encode()),
        zi_open_cohere=Mock(side_effect=open_session),
        zi_close=Mock(),
        zi_run_ex=Mock(return_value=0),
        zi_full_text=Mock(return_value=" 世界! ".encode()),
        zi_detected_language=Mock(return_value=b"zh"),
        zi_word_count=Mock(return_value=3),
        zi_get_word=Mock(side_effect=get_word),
    )

    def load(path, mode):
        assert path == str(entry)
        assert mode == C.RTLD_LOCAL
        return api

    monkeypatch.setattr(cohere.C, "CDLL", load)
    return api


def test_shared_inference_session_reuses_pcm_and_respects_style_and_timestamps(tmp_path, shared):
    import numpy as np

    pcm = np.zeros(16000, dtype=np.float32)
    engine = cohere.CohereTranscribe(tmp_path / "model.gguf", tmp_path, verify=False, n_threads=12)
    try:
        assert engine.auto_cjk and engine.version == "0.6.0"
        assert shared.zi_open_cohere.argtypes[-1] == C.POINTER(C.c_void_p)
        assert shared.zi_get_word.argtypes[-1] == C.POINTER(cohere_abi.InferenceWord)
        for status in (0, 18, 19):
            shared.zi_run_ex.return_value = status
            assert engine.transcribe(pcm, language="fi-FI") == {
                "text": "世界!",
                "language": "zh",
                "words": [
                    {"word": "世界", "start": 0.0, "end": 0.2},
                    {"word": "!", "start": 0.211, "end": 0.211},
                ],
            }
        handle, pointer, *options = shared.zi_run_ex.call_args.args
        assert handle.value == 123
        assert C.addressof(pointer.contents) == pcm.ctypes.data
        assert options == [16000, None, False, True]

        engine.transcript_style = "verbatim"
        shared.zi_run_ex.return_value = 0
        shared.zi_detected_language.return_value = None
        assert engine.transcribe(pcm, language="zh-Hans", word_timestamps=False)["words"] == []
        assert shared.zi_run_ex.call_args.args[2:] == (16000, b"zh", True, False)
        assert shared.zi_word_count.call_count == 3
        shared.zi_open_cohere.assert_called_once()
    finally:
        engine.close()
        engine.close()
    shared.zi_close.assert_called_once()
    with pytest.raises(RuntimeError, match="closed"):
        engine.transcribe(pcm)


def test_shared_errors_do_not_read_previous_results(tmp_path, shared):
    import numpy as np

    engine = cohere.CohereTranscribe(tmp_path / "model.gguf", tmp_path, verify=False)
    try:
        pcm = np.zeros(16000, dtype=np.float32)
        shared.zi_run_ex.return_value = 13
        with pytest.raises(RuntimeError, match="error-13"):
            engine.transcribe(pcm)
        shared.zi_full_text.assert_not_called()
        shared.zi_word_count.assert_not_called()
        shared.zi_run_ex.return_value = 0
        shared.zi_get_word.side_effect = lambda *_args: 7
        with pytest.raises(RuntimeError, match="reading word 0: error-7"):
            engine.transcribe(pcm)
    finally:
        engine.close()


def test_shared_abi_incompatibility_is_not_silently_ignored(tmp_path, shared):
    shared.zi_abi_version.return_value = 2
    with pytest.raises(RuntimeError, match="zirmeto-inference ABI mismatch"):
        cohere.CohereTranscribe(tmp_path / "model.gguf", tmp_path, verify=False)
    shared.zi_open_cohere.assert_not_called()
    del shared.zi_run_ex
    with pytest.raises(RuntimeError, match="missing required symbol: zi_run_ex"):
        cohere.CohereTranscribe(tmp_path / "model.gguf", tmp_path, verify=False)


def test_runtime_cache_covers_shim_backend_and_cpu_plugin(tmp_path, monkeypatch):
    backend = tmp_path / "libtranscribe.so"
    (tmp_path / "libggml-old.so").symlink_to("missing.so")
    backend.write_bytes(b"backend")
    monkeypatch.delenv("ZIRMETO_TRANSCRIBE_LIB", raising=False)
    monkeypatch.setenv("ZIRMETO_TRANSCRIBE_BUNDLE", str(tmp_path))
    assert transcribe_runtime.library_path() == backend
    initial = transcribe_runtime.runtime_identity()
    assert initial == hashlib.sha256(b"backend").hexdigest()

    entry = tmp_path / "libzirmeto_inference.so"
    entry.write_bytes(b"shared")
    assert transcribe_runtime.library_path() == entry
    assert transcribe_runtime.available()
    first = transcribe_runtime.runtime_identity()
    entry.write_bytes(b"updated")
    second = transcribe_runtime.runtime_identity()
    backend.write_bytes(b"changed")
    third = transcribe_runtime.runtime_identity()
    (tmp_path / "libggml-cpu-x64.so").write_bytes(b"cpu")
    fourth = transcribe_runtime.runtime_identity()
    assert len({initial, first, second, third, fourth}) == 5

    monkeypatch.setenv("ZIRMETO_TRANSCRIBE_LIB", str(backend))
    assert transcribe_runtime.library_path() == backend
    assert transcribe_runtime.runtime_path() == backend
    assert transcribe_runtime.runtime_identity() != fourth
    assert transcribe_runtime.runtime_identity() == transcribe_runtime.runtime_identity(backend)
    backend.unlink()
    assert not transcribe_runtime.available(tmp_path)


def test_vulkan_selection_and_cpu_recovery(tmp_path, shared, monkeypatch):
    import numpy as np

    (tmp_path / "libggml-vulkan.so").touch()
    monkeypatch.setenv("ZIRMETO_COHERE_BACKEND", "cpu")
    cpu_key = transcribe_runtime.runtime_identity(tmp_path)
    monkeypatch.setenv("ZIRMETO_COHERE_BACKEND", "vulkan")
    assert cpu_key != transcribe_runtime.runtime_identity(tmp_path)
    shared.zi_open_backend = Mock(
        side_effect=lambda path, threads, _, out: shared.zi_open_cohere.side_effect(path, threads, out)
    )
    shared.zi_backend = Mock(side_effect=[b"vulkan", b"cpu"])
    shared.zi_device = Mock(side_effect=[b"Radeon", b"CPU"])
    shared.zi_fallback_status = Mock(side_effect=[0, 8])
    engine = cohere.CohereTranscribe(tmp_path / "model.gguf", tmp_path, verify=False)
    try:
        assert shared.zi_open_backend.call_args.args[2] == b"vulkan"
        shared.zi_open_cohere.assert_not_called()
        assert (engine.backend, engine.device, engine.fallback_status) == ("vulkan", "Radeon", 0)
        assert engine.transcribe(np.zeros(16000))["text"] == "世界!"
        assert (engine.backend, engine.device, engine.fallback_status) == ("cpu", "CPU", 8)
    finally:
        engine.close()


@pytest.mark.parametrize("requested", ["vulkan", "cuda", "rocm", "invalid"])
def test_missing_module_never_probes_driver(tmp_path, shared, requested, monkeypatch):
    monkeypatch.setenv("ZIRMETO_COHERE_BACKEND", requested)
    assert transcribe_runtime.requested_backend(tmp_path) == "cpu"
    engine = cohere.CohereTranscribe(tmp_path / "model.gguf", tmp_path, verify=False)
    engine.close()
    shared.zi_open_cohere.assert_called_once()


@pytest.mark.parametrize("cancel", [False, True])
def test_gpu_startup_timeout_reaps_the_worker_and_respects_user_cancellation(tmp_path, monkeypatch, cancel):
    from zirmeto.cohere_client import CohereClient

    monkeypatch.setenv("ZIRMETO_COHERE_BACKEND", "vulkan")
    (tmp_path / "libzirmeto_inference.so").touch()
    (tmp_path / "libggml-vulkan.so").touch()
    client = CohereClient(tmp_path, tmp_path, tmp_path, timeout=5)
    children = []
    launch = subprocess.Popen

    def start_worker(_argv, **kwargs):
        backend = kwargs["env"]["ZIRMETO_COHERE_BACKEND"]
        if backend == "vulkan":
            # Never send ready. An immediate deadline exercises the real pipe and reaper.
            client.timeout = 0
            script = "import signal; signal.pause()"
        else:
            assert children[0].poll() is not None
            client.timeout = 5
            script = """import json, sys
print(json.dumps(dict(type="ready", backend="cpu")))
sys.stdin.readline()
"""
        child = launch([sys.executable, "-u", "-c", script], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", start_worker)
    if cancel:
        # A concurrent stop after the timeout must still prevent the CPU restart.
        close = client.close

        def stop_after_timeout():
            client.cancel()
            close()

        monkeypatch.setattr(client, "close", stop_after_timeout)
        with pytest.raises(RuntimeError, match="timed out"):
            client.start()
        assert client.cancelled.is_set() and len(children) == 1
    else:
        with client:
            assert client.ready["backend"] == "cpu"
            assert not client.cancelled.is_set() and len(children) == 2
    assert client.process is None
    assert all(child.poll() is not None for child in children)


def test_driver_startup_failure_restarts_once_on_cpu(tmp_path, monkeypatch):
    from zirmeto.cohere_client import CohereClient, SpeechModelClient

    monkeypatch.setenv("ZIRMETO_COHERE_BACKEND", "vulkan")
    (tmp_path / "libzirmeto_inference.so").touch()
    (tmp_path / "libggml-vulkan.so").touch()
    client = CohereClient(tmp_path, tmp_path, tmp_path)
    calls = []

    def fail_start(self):
        calls.append(self.worker_environment()["ZIRMETO_COHERE_BACKEND"])
        raise RuntimeError("exited")

    monkeypatch.setattr(SpeechModelClient, "start", fail_start)
    with pytest.raises(RuntimeError, match="exited"):
        client.start()
    assert calls == ["vulkan", "cpu"]
    calls.clear()
    client.cancel()
    with pytest.raises(RuntimeError, match="exited"):
        client.start()
    assert calls == ["cpu"]


@pytest.mark.parametrize("crashed", [True, False])
def test_cpu_retry_survives_warm_handoff_and_reuse_until_bundle_changes(tmp_path, monkeypatch, crashed):
    from zirmeto import cohere_model, recognition_cache
    from zirmeto.cohere_client import CohereClient, SpeechModelClient
    from zirmeto.transcription import TranscriptionQueue, _expected_worker_identities

    monkeypatch.delenv("ZIRMETO_TRANSCRIBE_LIB", raising=False)
    monkeypatch.setenv("ZIRMETO_TRANSCRIBE_BUNDLE", str(tmp_path))
    monkeypatch.setenv("ZIRMETO_COHERE_BACKEND", "vulkan")
    for lib in ("libzirmeto_inference.so", "libggml-vulkan.so", "libtranscribe.so"):
        (tmp_path / lib).write_bytes(b"first")
    requested, cpu = transcribe_runtime.runtime_identities()
    assert requested != cpu
    starts = []

    def start(self):
        backend = self.worker_environment()["ZIRMETO_COHERE_BACKEND"]
        starts.append(backend)
        if crashed and backend == "vulkan":
            raise RuntimeError("driver exited")
        self.ready = dict(
            backend="cpu",
            fallbackStatus=0 if crashed else 8,
            modelIdentity=recognition_cache.cohere_identity(cohere_model.MODEL_TAG, cpu),
        )
        return self

    monkeypatch.setattr(SpeechModelClient, "start", start)
    client = CohereClient(tmp_path, tmp_path, tmp_path).start()
    monkeypatch.setattr(client, "is_alive", lambda: True)
    queue = TranscriptionQueue(lambda: None, lambda: None, bundle=tmp_path)
    selected = cohere_model.MODEL_ID
    try:
        queue._warm_client, queue._warm_client_model = client, selected
        assert queue._claim_warm_client(selected, tmp_path) is client
        assert queue._identity_matches_expected(client, _expected_worker_identities(selected, tmp_path))
        assert starts == (["vulkan", "cpu"] if crashed else ["vulkan"])
        client.ready["modelIdentity"] = recognition_cache.cohere_identity(cohere_model.MODEL_TAG, requested)
        assert not queue._identity_matches_expected(client, _expected_worker_identities(selected, tmp_path))
        client.ready["modelIdentity"] = recognition_cache.cohere_identity(cohere_model.MODEL_TAG, cpu)
        (tmp_path / "libtranscribe.so").write_bytes(b"replacement")
        assert not queue._identity_matches_expected(client, _expected_worker_identities(selected, tmp_path))
    finally:
        queue.close()
        client.close()


def test_cpu_worker_does_no_extra_decode(tmp_path):
    from zirmeto.cohere_worker import check_vulkan_decode

    cpu = Mock(backend="cpu")
    check_vulkan_decode(cpu, tmp_path)
    cpu.transcribe.assert_not_called()


def _vulkan_sample(bundle):
    import wave

    with wave.open(str(Path(__file__).parent / "whistle/jfk.wav"), "rb") as wav:
        frames = wav.readframes(32000)
    (bundle / "jfk-2s.pcm").write_bytes(frames)
    return frames


@pytest.mark.parametrize("damage", ["missing", "empty", "wrong", "long", "symlink"])
def test_worker_rejects_replaced_sample_before_decode(tmp_path, damage):
    from zirmeto.cohere_worker import check_vulkan_decode

    frames = _vulkan_sample(tmp_path)
    sample = tmp_path / "jfk-2s.pcm"
    sample.unlink()
    if damage == "symlink":
        (tmp_path / "linked").write_bytes(frames)
        sample.symlink_to(tmp_path / "linked")
    elif damage != "missing":
        sample.write_bytes({"empty": b"", "wrong": bytes(len(frames)), "long": frames + b"!"}[damage])
    gpu = Mock(backend="vulkan")
    with pytest.raises((ValueError, OSError)):
        check_vulkan_decode(gpu, tmp_path)
    gpu.transcribe.assert_not_called()


@pytest.mark.parametrize("fault", [None, "empty", "tokens", "text", "backwards", "late", "nonfinite"])
def test_worker_checks_vulkan_words_and_timing(tmp_path, fault):
    from zirmeto.cohere_worker import check_vulkan_decode

    np = pytest.importorskip("numpy")
    frames = _vulkan_sample(tmp_path)
    text = "And so, my fellow Americans..."
    words = [dict(word=w, start=i / 3, end=(i + 1) / 3) for i, w in enumerate(text.split())]
    gpu = Mock(backend="vulkan")
    gpu.transcribe.return_value = dict(text=text, words=words)
    if fault == "empty":
        words.clear()
    elif fault == "tokens":
        words[2]["word"] = "bad"
    elif fault == "text":
        gpu.transcribe.return_value["text"] = "wrong"
    elif fault == "backwards":
        words[1]["start"] = 0.1
    elif fault == "late":
        words[-1]["end"] = 3
    elif fault == "nonfinite":
        words[2]["end"] = float("nan")
    if fault is None:
        check_vulkan_decode(gpu, tmp_path)
    else:
        with pytest.raises(ValueError):
            check_vulkan_decode(gpu, tmp_path)
    pcm = gpu.transcribe.call_args.args[0]
    assert pcm.dtype == np.float32
    np.testing.assert_array_equal(pcm, np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0)
