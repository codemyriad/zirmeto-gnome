# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared command protocol for a verified, loaded speech recognizer in the child process."""

import json
import os
import sys
from contextlib import ExitStack, closing
from enum import Enum, auto

from . import worker_diarization
from .diarization_audio import close_diarization_store, discard_staged_for_track
from .session_follower import StdinLineReader, run_follow_loop


class WorkerLifetime(Enum):
    """Match the queue's reuse policy, including the optional voiceprint step."""

    SINGLE_JOB = auto()  # Parakeet
    UNTIL_VOICES = auto()  # Cohere can serve consecutive jobs until it releases ASR for CAM++.
    PERSISTENT = auto()  # Whistle stays available even after voiceprints.


def _pipeline_tracks(message):
    tracks = message.get("tracks")
    if not isinstance(tracks, list) or not 1 <= len(tracks) <= 64:
        raise ValueError("Expected one to 64 capture tracks")
    for track in tracks:
        if (
            not isinstance(track, dict)
            or not isinstance(track.get("id"), str)
            or not isinstance(track.get("path"), str)
        ):
            raise ValueError("Invalid capture track")
    return tracks


def run_commands(
    model,
    bundle,
    emit,
    *,
    ready,
    lifetime: WorkerLifetime,
    detector=None,
    configure_job=None,
    cohere_final=False,
    transcribe=None,
):
    """Own the reader and follow state from ready through EOF, quit or failure."""
    prefix_store = {}
    diarization_store = {}
    warm_diarizer = worker_diarization.WarmDiarizer()
    vad_model = bundle / "silero_vad.onnx"
    complete_fields = {"model": ready["model"]} if "model" in ready else {}

    def clear_job():
        prefix_store.clear()
        close_diarization_store(diarization_store)
        warm_diarizer.close()

    def pipeline(message, release_recognizer):
        nonlocal detector
        tracks = _pipeline_tracks(message)
        from .speech_pipeline import SpeechDetector, process_tracks

        if detector is None:
            detector = SpeechDetector(vad_model)
        options = message.get("diarization")
        try:
            summary = process_tracks(
                model,
                tracks,
                vad_model,
                emit,
                extra_seconds=worker_diarization.estimate(tracks, options, diarization_store),
                recognition_cache=message.get("recognitionCache"),
                detector=detector,
                cohere_final=cohere_final,
                prefix_store=prefix_store,
                on_prefix_mismatch=lambda track: discard_staged_for_track(diarization_store, track),
                initial_realtime_factor=message.get("initialRealtimeFactor"),
            )
        finally:
            prefix_store.clear()
        return worker_diarization.complete(
            summary,
            tracks,
            options,
            emit,
            diarization_store=diarization_store,
            warm_diarizer=warm_diarizer,
            release_recognizer=release_recognizer,
        )

    with ExitStack() as cleanup:
        # The optional recognizers must release their native handles before loading CAM++.
        recognizer = cleanup.enter_context(ExitStack())
        if lifetime is not WorkerLifetime.PERSISTENT:
            recognizer.callback(model.close)
        reader = cleanup.enter_context(closing(StdinLineReader(sys.stdin)))
        cleanup.callback(clear_job)
        emit("ready", pid=os.getpid(), **ready)
        voices_only = False
        while line := reader.readline():
            message = json.loads(line)
            command = message.get("type")
            if command == "quit":
                break
            if command == "voiceprints" and (voices_only or lifetime is WorkerLifetime.PERSISTENT):
                from .worker_voices import request

                request(message, emit)
                if voices_only:
                    break
                continue
            if voices_only:
                raise ValueError("Expected voiceprint request")
            if configure_job is not None and command in ("follow", "pipeline"):
                configure_job(model, message, prefix_store)
            if command == "follow":
                action, detector = run_follow_loop(
                    model,
                    bundle,
                    message,
                    emit,
                    reader=reader,
                    detector=detector,
                    prefix_store=prefix_store,
                    diarization_store=diarization_store,
                    warm_diarizer=warm_diarizer,
                )
                if action != "continue":
                    break
            elif command == "follow-stop":
                if message.get("drain", True) is False:
                    clear_job()
                emit(
                    "follow-stopped",
                    directory=message.get("directory"),
                    segments=0,
                    prefixes=len(prefix_store),
                    diarizationStaged=len({id(v) for v in diarization_store.values()}),
                    diarizerWarmed=warm_diarizer.model is not None,
                )
            elif command == "pipeline":
                voices_only = lifetime is not WorkerLifetime.PERSISTENT and bool(message.get("keepForVoices"))
                last = voices_only or lifetime is WorkerLifetime.SINGLE_JOB
                try:
                    summary = pipeline(message, recognizer.close if last else None)
                finally:
                    clear_job()
                emit("complete", **complete_fields, **summary)
                if voices_only:
                    # No speaker stage, or already empty. ExitStack runs each callback once.
                    recognizer.close()
                elif lifetime is WorkerLifetime.SINGLE_JOB:
                    break
            elif transcribe is not None:
                transcribe(model, message, emit)
            else:
                raise ValueError("Expected one to 64 capture tracks")
    return 0
