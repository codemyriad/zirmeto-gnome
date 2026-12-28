# SPDX-License-Identifier: GPL-3.0-or-later
"""D16 per-job recognizer. No network; Python ORT 1.31 is only for shared Silero."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zirmeto.parakeet_model import MODEL_TAG
from zirmeto.speech_threads import background_worker_priority
from zirmeto.whistle_worker import PRIVACY, emit, loading_recognizer, speech_detector


def block_network(event, _args):
    if event.startswith("socket."):
        raise RuntimeError("Network access is disabled in the Parakeet worker")


def main(bundle, model_path, runtime_path):
    if any(os.environ.get(key) != value for key, value in PRIVACY.items()):
        raise RuntimeError("Speech privacy flags must be set before loading Parakeet")
    background_worker_priority()
    sys.addaudithook(block_network)
    from zirmeto.parakeet import Parakeet

    with loading_recognizer(Parakeet, model_path, runtime_path) as pending:
        bundle, detector = speech_detector(bundle)
        from zirmeto.recognition_cache import parakeet_identity
        from zirmeto.speech_worker import WorkerLifetime, run_commands

        model_identity = parakeet_identity(MODEL_TAG, Path(__file__).with_name("sherpa-pins.json"))
        model = pending.result()
    return run_commands(
        model,
        bundle,
        emit,
        ready=dict(model=MODEL_TAG, modelIdentity=model_identity, version=model.version),
        lifetime=WorkerLifetime.SINGLE_JOB,
        detector=detector,
    )


def diarization_info(model_path, runtime_path):
    if any(os.environ.get(key) != value for key, value in PRIVACY.items()):
        raise RuntimeError("Speech privacy flags must be set before loading Nemotron")
    sys.addaudithook(block_network)
    from zirmeto.nemotron import Nemotron
    from zirmeto.nemotron_model import MODEL_TAG

    model = Nemotron(model_path, runtime_path)
    try:
        emit("ready", pid=os.getpid(), model=MODEL_TAG, version=model.version, sampleRate=16000)
        line = sys.stdin.buffer.readline(257)
        if len(line) > 256:
            raise ValueError("Model-info request exceeds limit")
        return 0
    finally:
        model.close()


def voice_job():
    if any(os.environ.get(key) != value for key, value in PRIVACY.items()):
        raise RuntimeError("Speech privacy flags must precede voice extraction")
    sys.addaudithook(block_network)
    emit("ready", pid=os.getpid())
    line = sys.stdin.buffer.readline(512 * 1024 + 1)
    if len(line) > 512 * 1024:
        raise ValueError("Voice request exceeds limit")
    message = json.loads(line)
    if message.get("type") == "voiceprints":
        from zirmeto.worker_voices import request

        request(message, emit)
    elif message.get("type") == "enrolSample":
        from zirmeto.worker_voices import enrol_sample

        enrol_sample(message, emit)
    elif message.get("type") != "quit":
        raise ValueError("Expected voiceprint request")
    return 0


def embedding_info(model_path, runtime_path):
    if any(os.environ.get(key) != value for key, value in PRIVACY.items()):
        raise RuntimeError("Speech privacy flags must precede native construction")
    sys.addaudithook(block_network)
    from zirmeto.campplus import SpeakerExtractor
    from zirmeto.campplus_model import MODEL_TAG

    model = SpeakerExtractor(model_path, runtime_path)
    try:
        emit(
            "ready",
            pid=os.getpid(),
            model=MODEL_TAG,
            version=model.version,
            sampleRate=16000,
            dimension=model.dimension,
        )
        line = sys.stdin.buffer.readline(257)
        if len(line) > 256:
            raise ValueError("Model-info request exceeds limit")
        return 0
    finally:
        model.close()


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from zirmeto.inference_gate import speech_priority

    try:
        with speech_priority():
            if sys.argv[1:] == ["--voices"]:
                sys.exit(voice_job())
            if len(sys.argv) == 4 and sys.argv[1] == "--diarization-info":
                sys.exit(diarization_info(*sys.argv[2:]))
            if len(sys.argv) == 4 and sys.argv[1] == "--embedding-info":
                sys.exit(embedding_info(*sys.argv[2:]))
            sys.exit(main(*sys.argv[1:]))
    except Exception as error:
        emit("error", message=str(error))
        sys.exit(1)
