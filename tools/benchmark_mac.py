#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare two Intel Mac runtimes through Zirmeto's unmodified C bridge."""

import argparse
import array
import ctypes as c
import json
import multiprocessing as mp
import os
import platform
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from statistics import median


class Word(c.Structure):
    _fields_ = [("text", c.c_char_p), ("start", c.c_int64), ("end", c.c_int64)]


class Result(c.Structure):
    _fields_ = [
        ("text", c.c_char_p),
        ("words", c.POINTER(Word)),
        ("count", c.c_int32),
        ("status", c.c_int32),
    ]


def loaded_slice(runtime):
    # lipo lists the available slices. Read the Mach-O header in memory to
    # find out which one the OS actually selected in this x86_64 process.
    library = c.CDLL(str(runtime))
    info = (c.c_void_p * 4)()  # Dl_info, including dli_fbase at index 1
    dladdr = c.CDLL(None).dladdr
    dladdr.argtypes = [c.c_void_p, c.c_void_p]
    if not dladdr(library.transcribe_version, c.byref(info)):
        raise RuntimeError("Cannot locate the loaded transcribe.cpp image")
    magic, cpu, subtype = (c.c_uint32 * 3).from_address(info[1])
    if magic != 0xFEEDFACF or cpu != 0x01000007:
        raise RuntimeError("Expected an Intel Mach-O image")
    return {3: "x86_64", 8: "x86_64h"}[subtype & 0x00FFFFFF]


def read_audio(path):
    with wave.open(str(path), "rb") as wav:
        n = wav.getnframes()
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
            16000,
            1,
            2,
        ) or not 0 < n <= 480000:
            raise ValueError("Expected mono 16 kHz 16-bit PCM WAV, up to 30 seconds")
        samples = array.array("h", wav.readframes(n))
        if len(samples) != n:
            raise ValueError("Truncated WAV")
        pcm = array.array("f", (sample / 32768 for sample in samples))
        return (c.c_float * n).from_buffer(pcm)


def measure(bridge, runtime, args):
    os.environ["DO_NOT_TRACK"] = "1"
    lib = c.CDLL(str(bridge))

    def bind(name, result, *params):
        f = getattr(lib, "zirmeto_cohere_" + name)
        f.argtypes = params
        f.restype = result
        return f

    ptr, string, integer = c.c_void_p, c.c_char_p, c.c_int32
    create = bind("create", ptr, string, string, integer, integer, string, c.c_size_t)
    destroy = bind("destroy", None, ptr)
    backend = bind("backend", string, ptr)
    decode = bind(
        "decode",
        c.POINTER(Result),
        ptr,
        c.POINTER(c.c_float),
        integer,
        string,
        string,
        c.c_size_t,
    )
    release = bind("result_destroy", None, c.POINTER(Result))
    error = c.create_string_buffer(1024)
    start = time.perf_counter()
    engine = create(
        bytes(runtime), bytes(args.model), args.threads, 0, error, len(error)
    )
    open_ms = 1000 * (time.perf_counter() - start)
    if not engine:
        raise RuntimeError(error.value.decode())
    try:
        if backend(engine) != b"cpu":
            raise RuntimeError("Expected the CPU backend")
        arch = loaded_slice(runtime)
        audio = [read_audio(path) for path in args.clips]
        runs = []
        for iteration in range(args.passes + 1):
            for index, pcm in enumerate(audio):
                start = time.perf_counter()
                result = decode(engine, pcm, len(pcm), None, error, len(error))
                ms = 1000 * (time.perf_counter() - start)
                if not result:
                    raise RuntimeError(error.value.decode())
                try:
                    r = result.contents
                    words = r.words[: r.count] if r.count else []
                    output = {
                        "status": r.status,
                        "text": r.text,
                        "words": [w.text for w in words],
                        "timings": [(w.start, w.end) for w in words],
                    }
                    runs.append((index, iteration, ms, output))
                finally:
                    release(result)
        return arch, open_ms, runs
    finally:
        destroy(engine)


def report(**fields):
    print(json.dumps(fields), flush=True)


def compare(args, bridge):
    # One fresh process per library per pair. Reverse the order every pair.
    # Compare complete results in memory and never print speech data.
    expected = {}
    changed = [set() for _ in args.clips]
    shifted_words = [set() for _ in args.clips]
    shifts = [0 for _ in args.clips]
    times = {key: [[] for _ in args.clips] for key in ("reference", "candidate")}
    with mp.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        for pair in range(args.pairs):
            order = reversed(times) if pair % 2 else times
            for label in order:
                image = getattr(args, label).resolve()
                arch, open_ms, runs = pool.apply(measure, (bridge, image, args))
                if label == "candidate" and arch != args.candidate_slice:
                    raise RuntimeError(
                        f"Expected {args.candidate_slice}, loaded {arch}"
                    )
                report(pair=pair, build=label, arch=arch, openMs=round(open_ms, 2))
                for index, iteration, ms, output in runs:
                    reference = expected.setdefault(index, output)
                    for key in output:
                        if output[key] != reference[key]:
                            changed[index].add(key)
                    if output["words"] == reference["words"]:
                        for word_index, a in enumerate(output["timings"]):
                            b = reference["timings"][word_index]
                            if a != b:
                                shifted_words[index].add(word_index)
                            shifts[index] = max(
                                shifts[index], abs(a[0] - b[0]), abs(a[1] - b[1])
                            )
                    if iteration:
                        times[label][index].append(ms)
                    report(
                        clip=index,
                        iteration=iteration,
                        wallMs=round(ms, 2),
                        status=output["status"],
                        words=len(output["words"]),
                    )
    for index, differences in enumerate(changed):
        summary = {"clip": index, "changed": sorted(differences)}
        if "words" not in differences:
            summary["shiftedWords"] = len(shifted_words[index])
            summary["maxShiftMs"] = shifts[index]
        if args.passes:
            a = median(times["reference"][index])
            b = median(times["candidate"][index])
            summary.update(
                referenceMs=round(a, 2),
                candidateMs=round(b, 2),
                speedup=round(a / b, 3),
            )
        report(**summary)
    if any(changed):
        raise SystemExit("Recognition results differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mac", "model", "reference", "candidate"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--candidate-slice", choices=("x86_64", "x86_64h"), default="x86_64h"
    )
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument(
        "--passes",
        type=int,
        default=3,
        help="timed passes after warm-up, 0 for parity only",
    )
    parser.add_argument("clips", nargs="+", type=Path)
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "x86_64":
        parser.error("Use an Intel Mac with an x86_64 Python interpreter")
    if args.pairs < 1 or args.passes < 0 or not 1 <= args.threads <= 64:
        parser.error("Expected positive pairs, nonnegative passes and 1 to 64 threads")
    source = args.mac / "Sources/ZirmetoCohereBridge"
    with tempfile.TemporaryDirectory() as work:
        bridge = Path(work) / "bridge.dylib"
        subprocess.run(
            [
                "xcrun",
                "clang",
                "-O3",
                "-arch",
                "x86_64",
                "-dynamiclib",
                "-I",
                source / "include",
                source / "bridge.c",
                "-o",
                bridge,
            ],
            check=True,
        )
        compare(args, bridge)


if __name__ == "__main__":
    main()
