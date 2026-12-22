"""Offline Linux qualification. Print one backend name for zi_open_backend."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import wave

JFK = "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e"
PROBES = {
    "vulkan": [["vulkaninfo", "--summary"]],
    "cuda": [["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv"]],
    "rocm": [["rocminfo"], ["modinfo", "amdgpu"]],
}
MODULE = {"vulkan": "vulkan", "cuda": "cuda", "rocm": "hip"}
ERRORS = (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(backend):
    results = []
    try:
        for command in PROBES[backend]:
            output = subprocess.check_output(command, timeout=15, text=True)
            if not output.strip():
                raise ValueError(f"empty output from {command[0]}")
            results.append(output)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"{backend} unavailable: {error}", file=sys.stderr)
        return None
    return results


def key(args, inventory):
    env = {k: v for k, v in os.environ.items() if k.startswith(
        ("GGML_", "TRANSCRIBE_", "VK_", "CUDA_", "HIP_", "ROCR_", "LD_"))}
    files = [Path(__file__), args.build / "zi-benchmark", args.build / "zi-parity",
             *sorted((args.build / "lib").glob("*.so"))]
    cpu = [line for line in Path("/proc/cpuinfo").read_text().splitlines()
           if line.startswith(("model name", "flags", "microcode"))]
    data = [cpu, platform.release(), sorted(os.sched_getaffinity(0)), args.threads,
            args.style, args.workload, inventory, env, digest(args.model),
            [(p.name, digest(p)) for p in files]]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def cost(rows, backend, sustained):
    header, first, *warm = rows
    if len(warm) != 5 or any(r["backend"] != backend or r["fallback"] or not r["words"]
                             for r in [first, *warm]):
        raise ValueError("missing output or backend fallback")
    # Estimate one phrase or a recording spanning ten consecutive windows.
    return (header["openMs"] + first["wallMs"] +
            (9 * statistics.median(r["wallMs"] for r in warm) if sustained else 0))


def trial(args, backend, clip):
    # Each child owns its discovery mask. A crash or timeout disqualifies it.
    env = dict(os.environ, ZI_BENCH_BACKEND=backend)
    out = subprocess.check_output([args.build / "zi-benchmark", str(args.threads),
                                   "5", args.style, args.model, clip],
                                  env=env, text=True, timeout=180)
    score = cost([json.loads(line) for line in out.splitlines()], backend,
                 args.workload == "recording")
    if backend != "cpu":
        subprocess.run([args.build / "zi-parity", args.model, clip, backend, str(args.threads)],
                       check=True, stdout=subprocess.DEVNULL, timeout=180)
    print(f"{backend} estimated {score:.1f} ms", file=sys.stderr)
    return score


def select(args):
    candidates = [b for b, module in MODULE.items()
                  if (args.build / "lib" / f"libggml-{module}.so").is_file()]
    if args.cpu or not candidates or os.getenv("GGML_VK_VISIBLE_DEVICES"):
        return "cpu"
    # Keep unavailable modules in the key so a repaired probe forces a new trial.
    inventory = {name: probe(name) for name in candidates}
    candidates = [name for name, result in inventory.items() if result is not None]
    if not candidates:
        return "cpu"
    identity = key(args, inventory)
    if args.cache.exists():
        try:
            record = json.loads(args.cache.read_text())
            if record["key"] == identity and record["backend"] in ["cpu", *candidates]:
                return record["backend"]
        except ERRORS:
            pass
    sample = args.sample.read_bytes()
    if hashlib.sha256(sample).hexdigest() != JFK:
        raise ValueError("expected pinned public samples/jfk.wav")
    with wave.open(io.BytesIO(sample), "rb") as f:
        raw = f.readframes(f.getnframes())
    pcm = b"".join(struct.pack("<f", x / 32768) for x, in struct.iter_unpack("<h", raw))
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "fixture.f32"
        clip.write_bytes(pcm[:3 * 16000 * 4] if args.workload == "phrase" else pcm * 2)
        scores = {"cpu": trial(args, "cpu", clip)}
        for backend in candidates:
            try:
                scores[backend] = trial(args, backend, clip)
            except ERRORS as error:
                print(f"{backend} disqualified: {error}", file=sys.stderr)
    choice = min(scores, key=scores.get)
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.cache.parent, delete=False) as f:
        json.dump({"key": identity, "backend": choice}, f)
    os.replace(f.name, args.cache)
    return choice


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "model", "sample", "cache"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workload", choices=["phrase", "recording"], required=True)
    parser.add_argument("--style", choices=["clean", "verbatim"], default="clean")
    parser.add_argument("--cpu", action="store_true")
    try:
        print(select(parser.parse_args()))
    except ERRORS as error:
        print(f"qualification unavailable: {error}", file=sys.stderr)
        print("cpu")
