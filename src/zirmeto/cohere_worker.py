# SPDX-License-Identifier: GPL-3.0-or-later
"""D-1288 per-job Cohere Transcribe 2 Nano recognizer. No network; Python ORT is only for shared Silero."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zirmeto.speech_threads import background_worker_priority
from zirmeto.whistle_worker import PRIVACY, emit, loading_recognizer, speech_detector


def block_network(event, _args):
    if event.startswith("socket."):
        raise RuntimeError("Network access is disabled in the Cohere Transcribe worker")


def configure_job(model, message, prefix_store):
    style = message.get("transcriptStyle", "clean")
    if style not in ("clean", "verbatim"):
        raise ValueError("Invalid Cohere transcript style")
    if style != model.transcript_style:
        prefix_store.clear()
    model.transcript_style = style


def check_vulkan_decode(model, runtime_path):
    """Exercise the graphics driver before the parent can send any recording."""
    if model.backend != "vulkan":
        return

    import hashlib
    import re

    from zirmeto.file_checks import regular_input
    from zirmeto.transcribe_runtime import library_path

    # Only ever decode the first two seconds of the public, pinned 16 kHz sample.
    with regular_input(library_path(runtime_path).with_name("jfk-2s.pcm")) as source:
        data = source.read(64001)
    if hashlib.sha256(data).hexdigest() != "3888ae92c9c592212752ff0a9922fee6a225e07b7e0cbb5971577cdfd3d955b2":
        raise ValueError("Invalid Vulkan test sample")

    import numpy as np

    result = model.transcribe(np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0)
    expected = ["and", "so", "my", "fellow", "americans"]
    words = result["words"]
    if re.findall(r"\w+", result["text"].lower()) != expected or len(words) != len(expected):
        raise ValueError("Vulkan test transcript mismatch")
    end = 0.0
    for word, token in zip(words, expected, strict=True):
        if re.findall(r"\w+", word["word"].lower()) != [token] or not end <= word["start"] < word["end"] <= 2.0:
            raise ValueError("Vulkan test word or timing mismatch")
        end = word["end"]


def main(bundle, model_path, runtime_path):
    if any(os.environ.get(key) != value for key, value in PRIVACY.items()):
        raise RuntimeError("Speech privacy flags must be set before loading Cohere Transcribe")
    background_worker_priority()
    sys.addaudithook(block_network)
    from zirmeto.cohere import CohereTranscribe

    with loading_recognizer(CohereTranscribe, model_path, runtime_path) as pending:
        bundle, detector = speech_detector(bundle)
        from zirmeto.cohere_model import MODEL_TAG
        from zirmeto.recognition_cache import cohere_identity
        from zirmeto.speech_worker import WorkerLifetime, run_commands
        from zirmeto.transcribe_runtime import runtime_identities

        requested, cpu = runtime_identities(runtime_path)
        model = pending.result()
        check_vulkan_decode(model, runtime_path)
        model_identity = cohere_identity(MODEL_TAG, cpu if model.backend == "cpu" else requested)
    return run_commands(
        model,
        bundle,
        emit,
        ready=dict(
            model=MODEL_TAG,
            modelIdentity=model_identity,
            version=model.version,
            backend=model.backend,
            device=model.device,
            fallbackStatus=model.fallback_status,
        ),
        lifetime=WorkerLifetime.UNTIL_VOICES,
        detector=detector,
        configure_job=configure_job,
        cohere_final=True,
    )


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from zirmeto.inference_gate import speech_priority

    try:
        with speech_priority():
            sys.exit(main(*sys.argv[1:]))
    except Exception as error:
        emit("error", message=str(error))
        sys.exit(1)
