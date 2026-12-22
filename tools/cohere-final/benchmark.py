#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Benchmark local PCM16 WAVs without recording paths or transcripts. See docs/cohere-final.md."""

import argparse
import hashlib
import json
import os
import platform
import resource
import shutil
import statistics
import sys
import tempfile
import time
import wave
from contextlib import closing
from pathlib import Path

from zirmeto import cohere_model
from zirmeto.cohere import CohereTranscribe
from zirmeto.file_checks import regular_input
from zirmeto.model_download import ModelStore, user_agent
from zirmeto.model_manifest import NOTICE, RECEIPT
from zirmeto.speech_models import SpeechModels
from zirmeto.speech_threads import background_worker_priority, cohere_threads
from zirmeto.transcribe_runtime import TRANSCRIBE_CPP_COMMIT, library_path, runtime_identity


def elapsed(start):
    return round((time.monotonic() - start) * 1000, 3)


def child_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_pcm(path):
    import numpy as np

    with wave.open(os.fspath(path) if isinstance(path, Path) else path, "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
            raise ValueError("Expected 16 kHz mono PCM16")
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768


# Public samples from handy-computer/transcribe.cpp, independent of future runtime bumps.
FIXTURE_REVISION = "fcdf11ce393741db1bf7a84c9d3b6d74c6684866"
FIXTURES = {
    "fleurs-en.wav": "7835bd6ffb54ce38a2a9bcde3905ba424faed94d50a474f21a9cbe9209b869df",
    "jfk.wav": "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e",
}


def public_pcm(directory, name):
    path = directory / name
    with regular_input(path) as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != FIXTURES[name]:
            raise ValueError(f"Unexpected public fixture: {name}")
        stream.seek(0)
        return read_pcm(stream)


def measure_clip(model, name, samples, runs):
    reference = model.transcribe(samples, language=None, word_timestamps=True)
    if not reference["text"] or not any(w["end"] > w["start"] for w in reference["words"]):
        raise ValueError(f"Missing text or timed words for {name}")
    times = []
    for _ in range(runs):
        start = time.monotonic()
        result = model.transcribe(samples, language=None, word_timestamps=True)
        times.append(elapsed(start))
        if result != reference:
            raise ValueError(f"Unstable language, text or timed words for {name}")
    return dict(
        fixture=name,
        audioMs=len(samples) / 16,
        passesMs=times,
        medianMs=statistics.median(times),
        words=len(reference["words"]),
        stable=True,
    )


def measure_clips(model, clips, runs):
    rows = [measure_clip(model, name, samples, runs) for name, samples in clips.items()]
    throughput = sum(row["audioMs"] for row in rows) / sum(row["medianMs"] for row in rows)
    return dict(clips=rows, throughputX=throughput)


def cpu_module(maps):
    modules = set()
    for line in maps.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and "x" in fields[1]:
            path = Path(fields[5])
            if path.match("libggml-cpu-*.so"):
                modules.add(path)
    if len(modules) != 1:
        raise RuntimeError("Expected exactly one mapped ggml CPU module")
    return modules.pop()


def require_backend(model, requested):
    if model.backend != requested or model.fallback_status or (requested != "cpu" and not model.device):
        raise RuntimeError(
            f"Cannot report {requested} timings. Got {model.backend} on {model.device!r} "
            f"with fallback status {model.fallback_status}"
        )


def shared(args):

    from zirmeto.cohere_worker import PRIVACY, block_network, configure_job

    os.environ.update(PRIVACY)
    os.environ["ZIRMETO_COHERE_BACKEND"] = args.backend
    for key in ("ZIRMETO_TRANSCRIBE_LIB", "ZIRMETO_TRANSCRIBE_BUNDLE"):
        os.environ.pop(key, None)
    background_worker_priority()
    sys.addaudithook(block_network)
    clips = {name: public_pcm(args.shared, name) for name in FIXTURES}
    cohere_model.verify_model(args.model)
    start = time.monotonic()
    with closing(CohereTranscribe(args.model, verify=False, n_threads=4)) as model:
        load_ms = elapsed(start)
        configure_job(model, {"transcriptStyle": "verbatim"}, {})
        require_backend(model, args.backend)
        report = measure_clips(model, clips, args.runs)
        # Native recovery is sticky for the session, including failures mid-decode.
        require_backend(model, args.backend)
        module = cpu_module(Path("/proc/self/maps").read_text())
        if module.parent != library_path().resolve().parent:
            raise RuntimeError("CPU module outside the inference bundle")
        cpu = next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        )
        return dict(
            mode="shared",
            fixtureRevision=FIXTURE_REVISION,
            model=cohere_model.MODEL_TAG,
            runtime=runtime_identity(),
            runtimeRevision=TRANSCRIBE_CPP_COMMIT,
            version=model.version,
            backend=model.backend,
            device=model.device,
            fallbackStatus=model.fallback_status,
            cpuModule=module.name,
            cpu=cpu,
            architecture=platform.machine(),
            os=platform.freedesktop_os_release()["PRETTY_NAME"],
            threads=model.n_threads,
            language="auto",
            style=model.transcript_style,
            wordTimestamps=True,
            loadMs=load_ms,
            warmupsPerClip=1,
            **report,
        )


def direct(args, report):
    background_worker_priority()
    clips = [read_pcm(path) for path in args.audio]
    report["samples"] = [len(samples) for samples in clips]
    start = time.monotonic()
    with closing(CohereTranscribe(args.model)) as model:
        report["loadMs"] = elapsed(start)
        model.transcript_style = args.style
        for _ in range(args.runs):
            rows = []
            for samples in clips:
                start = time.monotonic()
                cpu = time.process_time()
                result = model.transcribe(samples)
                cpu_ms = round((time.process_time() - cpu) * 1000, 3)
                rows.append(
                    dict(ms=elapsed(start), cpuMs=cpu_ms, words=len(result["words"]), sha256=fingerprint(result))
                )
            report["runs"].append(rows)


def prepare_worker_store(model, root):
    """Authenticate the supplied weights once, outside the installed-model timing."""
    source = cohere_model.resolve_gguf_path(model)
    os.environ["XDG_DATA_HOME"] = str(root.resolve())
    os.environ.pop("ZIRMETO_COHERE_MODEL", None)
    store = ModelStore(user_agent=user_agent("benchmark", "source"))
    directory = cohere_model.model_path(store.root)
    directory.mkdir(parents=True)
    target = directory / cohere_model.GGUF_FILENAME
    size, sha, _ = cohere_model.FILES[target.name]
    with regular_input(source) as stream:
        if os.fstat(stream.fileno()).st_size != size:
            raise ValueError("Unexpected benchmark model size")
        try:
            os.link(source, target, follow_symlinks=False)
        except OSError:
            # The input may be on another filesystem or mounted read-only.
            with target.open("xb") as output:
                shutil.copyfileobj(stream, output)
    cohere_model.verify_model(target)
    notice = f"{cohere_model.PIN['name']} ({cohere_model.PIN['license']}) – temporary benchmark".encode()
    receipt = dict(
        id=cohere_model.MODEL_ID,
        source_sha256=cohere_model.REVISION,
        name=cohere_model.PIN["name"],
        license=cohere_model.PIN["license"],
        files=[dict(path=target.name, size=size, sha256=sha)],
        notice_size=len(notice),
        notice_sha256=hashlib.sha256(notice).hexdigest(),
    )
    (store.root / "NOTICE.txt").write_bytes(notice)
    (directory / NOTICE).write_bytes(notice)
    (directory / RECEIPT).write_text(json.dumps(receipt))
    return store


def worker(args, report, root):
    store = prepare_worker_store(args.model, root)
    tracks = [dict(id=str(i), path=str(path.absolute()), offsetMs=0) for i, path in enumerate(args.audio)]
    start = time.monotonic()
    with closing(
        SpeechModels(
            cohere_model.MODEL_ID,
            lambda _: None,
            lambda: None,
            store=store,
            parakeet_available=lambda: False,
        )
    ) as models:
        models.wait_inspected()
        report["inspectMs"] = elapsed(start)
        for _ in range(args.runs):
            events = []
            cpu = child_cpu()
            start = time.monotonic()

            def progress(event, events=events):
                if event["type"] == "progress":
                    events.append(
                        {key: event[key] for key in ("trackId", "words", "language", "segment", "inputSha256")}
                    )

            client = models.start_cohere(args.bundle.absolute(), register=lambda _: None)
            if client is None:
                raise RuntimeError("Cohere not ready. Check runtime, model and Silero bundle.")
            with closing(client):
                ready = elapsed(start)
                client.transcript_style = args.style
                result = client.process_tracks(tracks, progress)
                total = elapsed(start)
            # Child CPU accounting becomes available after close has waited for the worker.
            worker_cpu_ms = round((child_cpu() - cpu) * 1000, 3)
            output = [events, result["cohereFinal"], result["language"]]
            report["runs"].append(
                dict(
                    readyMs=ready,
                    ms=total,
                    workerCpuMs=worker_cpu_ms,
                    words=sum(len(e["words"]) for e in events),
                    sha256=fingerprint(output),
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="*", type=Path)
    parser.add_argument("--shared", type=Path, help="Directory with the two pinned public WAVs")
    parser.add_argument("--backend", choices=("cpu", "vulkan", "cuda", "rocm"), help="Required backend for --shared")
    parser.add_argument("--model", type=Path, default=cohere_model.model_path())
    parser.add_argument("--bundle", type=Path, help="Measure the full worker with this Whistle/Silero bundle")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--style", choices=("clean", "verbatim"))
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    os.environ.pop("GGML_BACKEND_PATH", None)
    if args.shared:
        if args.audio or args.bundle or args.style == "clean" or args.runs < 3:
            parser.error("--shared requires Verbatim, at least three runs and no other audio or bundle")
        args.backend = args.backend or "cpu"
        print(json.dumps(shared(args), indent=2))
        return
    if args.backend:
        parser.error("--backend requires --shared")
    if not args.audio:
        parser.error("provide audio or --shared")
    args.style = args.style or "clean"
    report = dict(
        model=cohere_model.REVISION,
        runtime=runtime_identity(),
        threads=cohere_threads(),
        mode="worker" if args.bundle else "direct",
        style=args.style,
        runs=[],
    )
    if args.bundle:
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache, prefix="zirmeto-benchmark-") as root:
            worker(args, report, Path(root))
    else:
        direct(args, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
