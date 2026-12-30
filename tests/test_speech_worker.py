# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise the speech child protocol with in-memory commands and no native models."""

import io
import json
import os
import sys
import wave
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from zirmeto import speech_worker, worker_voices
from zirmeto.cohere_worker import configure_job
from zirmeto.diarization_audio import StagedDiarization
from zirmeto.speech_worker import WorkerLifetime, run_commands
from zirmeto.whistle_worker import transcribe_wav

TRACK = dict(id="mic", path="mic.wav")
PIPELINE = dict(type="pipeline", tracks=[TRACK], initialRealtimeFactor=0.25, recognitionCache={"path": "cache"})
VOICES = dict(type="voiceprints", tracks=[TRACK], options={})


@pytest.fixture
def pipeline(monkeypatch):
    # The minimal Meson environment has no NumPy.
    module = ModuleType("zirmeto.speech_pipeline")
    module.SpeechDetector = Mock()
    module.process_tracks = Mock(side_effect=lambda *a, **k: dict(segments=2))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


def commands(monkeypatch, *messages):
    stream = io.BytesIO(b"".join(json.dumps(message).encode() + b"\n" for message in messages))
    monkeypatch.setattr(sys, "stdin", stream)


@pytest.mark.parametrize("lifetime", [WorkerLifetime.SINGLE_JOB, WorkerLifetime.UNTIL_VOICES])
def test_native_recognizer_closes_once_before_single_voice_request(monkeypatch, tmp_path, pipeline, lifetime):
    events = []
    model = SimpleNamespace(close=lambda: events.append("close"))
    commands(monkeypatch, dict(PIPELINE, keepForVoices=True), VOICES, VOICES)

    def voices(message, emit):
        assert message == VOICES
        emit("voices-complete")

    monkeypatch.setattr(worker_voices, "request", voices)
    assert run_commands(model, tmp_path, lambda kind, **kw: events.append(kind), ready={}, lifetime=lifetime) == 0
    assert events == ["ready", "complete", "close", "voices-complete"]
    pipeline.process_tracks.assert_called_once()


@pytest.mark.parametrize("followup", [None, dict(type="quit"), PIPELINE])
def test_voice_handoff_allows_eof_or_quit_but_never_reenters_asr(monkeypatch, tmp_path, pipeline, followup):
    model = SimpleNamespace(close=Mock())
    commands(monkeypatch, dict(PIPELINE, keepForVoices=True), *([followup] if followup else []))

    def run():
        return run_commands(model, tmp_path, Mock(), ready={}, lifetime=WorkerLifetime.UNTIL_VOICES)

    if followup == PIPELINE:
        with pytest.raises(ValueError, match="Expected voiceprint request"):
            run()
    else:
        assert run() == 0
    model.close.assert_called_once_with()
    pipeline.process_tracks.assert_called_once()


@pytest.mark.parametrize(
    ("lifetime", "voices", "release"),
    [
        (WorkerLifetime.SINGLE_JOB, False, True),
        (WorkerLifetime.SINGLE_JOB, True, True),
        (WorkerLifetime.UNTIL_VOICES, True, True),
        (WorkerLifetime.UNTIL_VOICES, False, False),
        (WorkerLifetime.PERSISTENT, True, False),
        (WorkerLifetime.PERSISTENT, False, False),
    ],
)
def test_release_only_the_last_recognizer_before_loading_speakers(
    monkeypatch, tmp_path, pipeline, lifetime, voices, release
):
    events = []
    model = SimpleNamespace(close=lambda: events.append("close"))
    pipeline_with_speakers = dict(PIPELINE, keepForVoices=voices, diarization={"modelPath": "speakers"})
    commands(monkeypatch, pipeline_with_speakers, *([VOICES] if voices else []), dict(type="quit"))
    monkeypatch.setattr(speech_worker.worker_diarization, "estimate", lambda *_: 1.0)

    def separate(*args, **kwargs):
        events.append("speakers")
        return {"turns": 2}

    monkeypatch.setattr(speech_worker.worker_diarization, "run", separate)
    monkeypatch.setattr(worker_voices, "request", lambda message, emit: emit("voices-complete"))

    def emit(kind, **fields):
        events.append(kind)
        if kind == "recognised":
            assert fields["summary"] == {"segments": 2}
        if kind == "complete":
            assert fields["diarization"] == {"turns": 2}

    assert run_commands(model, tmp_path, emit, ready={}, lifetime=lifetime) == 0
    expected = ["ready", "recognised"]
    if release:
        expected.append("close")
    expected += ["speakers", "complete"]
    if voices:
        expected.append("voices-complete")
    if not release and lifetime is not WorkerLifetime.PERSISTENT:
        expected.append("close")
    assert events == expected


def test_reused_cohere_releases_only_at_its_last_speaker_pass(monkeypatch, tmp_path, pipeline):
    events = []
    model = SimpleNamespace(close=lambda: events.append("close"))
    saved = dict(PIPELINE, diarization={"modelPath": "speakers"})
    commands(monkeypatch, saved, dict(saved, keepForVoices=True), VOICES)
    monkeypatch.setattr(speech_worker.worker_diarization, "estimate", lambda *_: 1.0)
    monkeypatch.setattr(worker_voices, "request", lambda message, emit: emit("voices-complete"))

    def separate(*args, **kwargs):
        events.append("speakers")
        if "close" in events:
            raise OSError("no space")
        return {"turns": 2}

    monkeypatch.setattr(speech_worker.worker_diarization, "run", separate)

    def emit(kind, **fields):
        events.append(kind)
        if kind == "complete" and "close" in events:
            assert fields["segments"] == 2
            assert fields["diagnostics"][0]["code"] == "diarization-kept-d11"

    assert run_commands(model, tmp_path, emit, ready={}, lifetime=WorkerLifetime.UNTIL_VOICES) == 0
    assert pipeline.process_tracks.call_count == 2
    assert events == [
        "ready",
        "recognised",
        "speakers",
        "complete",
        "recognised",
        "close",
        "speakers",
        "complete",
        "voices-complete",
    ]


def test_native_close_failure_leaves_the_recovery_marker_and_releases_the_warm_diarizer(
    monkeypatch, tmp_path, pipeline
):
    model = SimpleNamespace(close=Mock(side_effect=RuntimeError("close failed")))
    warm = SimpleNamespace(close=Mock())
    events = []
    monkeypatch.setattr(speech_worker.worker_diarization, "estimate", lambda *_: 1.0)
    commands(monkeypatch, dict(PIPELINE, diarization={"modelPath": "speakers"}))

    def prepare():
        owner = original()
        owner.model = warm
        return owner

    original = speech_worker.worker_diarization.WarmDiarizer
    monkeypatch.setattr(speech_worker.worker_diarization, "WarmDiarizer", prepare)
    with pytest.raises(RuntimeError, match="close failed"):
        run_commands(
            model, tmp_path, lambda kind, **kw: events.append(kind), ready={}, lifetime=WorkerLifetime.SINGLE_JOB
        )
    assert events == ["ready", "recognised"]
    model.close.assert_called_once_with()
    warm.close.assert_called_once_with()


@pytest.mark.parametrize("cohere", [False, True])
def test_native_worker_job_lifetime_and_metadata(monkeypatch, tmp_path, pipeline, cohere):
    detector = object()
    model = SimpleNamespace(close=Mock(), transcript_style="clean")
    ready = dict(model="cohere" if cohere else "parakeet", version="test", modelIdentity="verified")
    commands(monkeypatch, PIPELINE, dict(PIPELINE, transcriptStyle="verbatim"), dict(type="quit"))
    events = []
    assert (
        run_commands(
            model,
            tmp_path,
            lambda kind, **kw: events.append((kind, kw)),
            ready=ready,
            lifetime=WorkerLifetime.UNTIL_VOICES if cohere else WorkerLifetime.SINGLE_JOB,
            configure_job=configure_job if cohere else None,
            detector=detector,
            cohere_final=cohere,
        )
        == 0
    )
    count = 2 if cohere else 1
    assert (
        events
        == [("ready", dict(ready, pid=os.getpid()))] + [("complete", dict(segments=2, model=ready["model"]))] * count
    )
    assert model.transcript_style == ("verbatim" if cohere else "clean")
    model.close.assert_called_once_with()
    pipeline.SpeechDetector.assert_not_called()
    assert pipeline.process_tracks.call_count == count
    for call in pipeline.process_tracks.call_args_list:
        assert call.args[:3] == (model, [TRACK], tmp_path / "silero_vad.onnx")
        assert call.kwargs["detector"] is detector
        assert call.kwargs["cohere_final"] is cohere
        assert call.kwargs["recognition_cache"] == PIPELINE["recognitionCache"]
        assert call.kwargs["initial_realtime_factor"] == 0.25


def test_persistent_worker_keeps_lazy_detector_across_voiceprints_and_direct_wav(monkeypatch, tmp_path, pipeline):
    path = tmp_path / "short.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes(320))
    model = SimpleNamespace(transcribe=Mock(return_value=dict(text="test")))
    commands(monkeypatch, dict(type="transcribe", path=str(path)), dict(PIPELINE, keepForVoices=True), VOICES, PIPELINE)
    events = []

    def emit(kind, **values):
        if kind == "result":
            pipeline.SpeechDetector.assert_not_called()
            assert values["text"] == "test"
        if kind == "complete":
            assert values == dict(segments=2)
        events.append(kind)

    monkeypatch.setattr(worker_voices, "request", lambda message, emit: emit("voices-complete"))
    assert (
        run_commands(model, tmp_path, emit, ready={}, lifetime=WorkerLifetime.PERSISTENT, transcribe=transcribe_wav)
        == 0
    )
    assert events == ["ready", "result", "complete", "voices-complete", "complete"]
    model.transcribe.assert_called_once_with(str(path), language=None)
    pipeline.SpeechDetector.assert_called_once_with(tmp_path / "silero_vad.onnx")
    assert all(
        c.kwargs["detector"] is pipeline.SpeechDetector.return_value for c in pipeline.process_tracks.call_args_list
    )


@pytest.mark.parametrize("tracks", [None, [], [TRACK] * 65, [None], [dict(id=1, path="a")], [dict(id="mic")]])
def test_invalid_pipeline_is_rejected_before_lazy_load(monkeypatch, tmp_path, pipeline, tracks):
    commands(monkeypatch, dict(type="pipeline", tracks=tracks))
    with pytest.raises(ValueError, match="capture track"):
        run_commands(object(), tmp_path, Mock(), ready={}, lifetime=WorkerLifetime.PERSISTENT)
    pipeline.SpeechDetector.assert_not_called()
    pipeline.process_tracks.assert_not_called()


@pytest.mark.parametrize("exit_command", [dict(type="follow-stop", drain=False), PIPELINE, dict(type="quit")])
def test_follow_aliases_and_warm_resources_released_on_abort_failure_or_quit(
    monkeypatch, tmp_path, pipeline, exit_command
):
    model = SimpleNamespace(close=Mock())
    warm = SimpleNamespace(close=Mock())
    stream = io.BytesIO()
    staged = StagedDiarization(
        session_dir=str(tmp_path),
        track_id="mic",
        primary_file="mic.wav",
        stream=stream,
        origin_16k=0,
        samples=0,
        ownership_windows=None,
        spans=(),
        sha256_state=None,
    )
    detector = object()
    retained = {}

    def follow(model, bundle, message, emit, **state):
        retained.update(state)
        state["prefix_store"]["mic"] = object()
        state["diarization_store"].update(mic=staged, alias=staged)
        state["warm_diarizer"].model = warm
        return "continue", detector

    monkeypatch.setattr(speech_worker, "run_follow_loop", follow)
    commands(monkeypatch, dict(type="follow"), dict(type="follow-stop", directory="meeting"), exit_command)
    events = []

    def run():
        return run_commands(
            model, tmp_path, lambda kind, **kw: events.append((kind, kw)), ready={}, lifetime=WorkerLifetime.SINGLE_JOB
        )

    if exit_command == PIPELINE:
        pipeline.process_tracks.side_effect = ValueError("decode failed")
        with pytest.raises(ValueError, match="decode failed"):
            run()
        assert pipeline.process_tracks.call_args.kwargs["detector"] is detector
    else:
        assert run() == 0
    assert events[1] == (
        "follow-stopped",
        dict(directory="meeting", segments=0, prefixes=1, diarizationStaged=1, diarizerWarmed=True),
    )
    if exit_command["type"] == "follow-stop":
        assert events[2] == (
            "follow-stopped",
            dict(directory=None, segments=0, prefixes=0, diarizationStaged=0, diarizerWarmed=False),
        )
    assert retained["prefix_store"] == retained["diarization_store"] == {}
    assert stream.closed
    warm.close.assert_called_once_with()
    model.close.assert_called_once_with()
