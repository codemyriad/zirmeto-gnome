# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded audio loops for the recording indicator and isolated speech worker."""

import ctypes
import json
import os
from functools import lru_cache
from pathlib import Path


def helper_path():
    if build := os.environ.get("ZIRMETO_TEST_BUILD"):
        return Path(build) / "src/libzirmeto-spectro.so"
    try:
        return Path(json.loads(Path(__file__).with_name("paths.json").read_text())["spectro"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


@lru_cache(maxsize=1)
def helper():
    path = helper_path()
    if path is None:
        return None  # Unbuilt source checkout: keep the scalar reference path.
    return load(path)


def load(path):
    lib = ctypes.CDLL(str(path))
    lib.zirmeto_spectro_abi.restype = ctypes.c_int
    if lib.zirmeto_spectro_abi() != 1:
        raise OSError("Unsupported recording indicator helper ABI")
    fp, dp, up = (ctypes.POINTER(t) for t in (ctypes.c_float, ctypes.c_double, ctypes.c_uint))
    lib.zirmeto_spectro_mono.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint, fp]
    lib.zirmeto_spectro_window.argtypes = [fp, fp, ctypes.c_uint]
    lib.zirmeto_spectro_powers.argtypes = [ctypes.c_void_p, ctypes.c_uint, up, up, dp, dp, ctypes.c_double, dp]
    lib.zirmeto_spectro_codes.argtypes = [dp, dp, ctypes.c_int, ctypes.c_double, ctypes.c_void_p]
    return lib


def fir_filter(lib):
    apply = getattr(lib, "zirmeto_fir_48k_16k_v1", None)
    if apply is not None:
        ptr, size = ctypes.c_void_p, ctypes.c_size_t
        apply.argtypes = [ptr, size, size, ptr, ptr, size]
        apply.restype = None
    return apply


@lru_cache(maxsize=1)
def native_fir_filter():
    try:
        return fir_filter(helper())
    except (OSError, AttributeError):
        return None


def silero_filter(lib):
    # Older installs and unbuilt checkouts retain the Python filter.
    apply = getattr(lib, "zirmeto_silero_high_pass", None)
    if apply is not None:
        apply.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_double), ctypes.c_void_p]
        apply.restype = None
    return apply


@lru_cache(maxsize=1)
def native_silero_filter():
    try:
        return silero_filter(helper())
    except (OSError, AttributeError):
        return None


@lru_cache(maxsize=1)
def packet_pages(durations):
    """Check a prefix of one-packet pages from a buffered file with the private audio helper."""
    try:
        verify = helper().zirmeto_packet_pages_v1
    except (OSError, AttributeError):
        return None
    size = ctypes.c_size_t
    verify.restype = size
    verify.argtypes = [
        ctypes.c_char_p,
        size,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_void_p,
        size,
        ctypes.POINTER(size),
    ]
    table = (ctypes.c_uint16 * 256)(*durations)

    def consume(stream, serial, seq, digest):
        data = stream.peek(1)[:65536]
        if len(data) < 29 or seq >= 0xFFFFFFFF:
            return 0, 0
        out = ctypes.create_string_buffer(len(data))
        totals = (size * 3)()
        used = verify(data, len(data), serial, seq, table, out, len(out), totals)
        if used:
            if stream.read(used) != data[:used]:
                raise ValueError("Ogg data changed while reading")
            digest.update(out[: totals[0]])
        return totals[1], totals[2]

    return consume


def packet_group(durations):
    """Prepare the digest bytes for one verified audio page containing short packets."""
    try:
        assemble = helper().zirmeto_packet_group_v1
    except (OSError, AttributeError):
        return None
    size = ctypes.c_size_t
    assemble.restype = size
    assemble.argtypes = [
        ctypes.c_char_p,
        size,
        ctypes.c_char_p,
        size,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_void_p,
        size,
    ]
    table = (ctypes.c_uint16 * 256)(*durations)

    # Private to this digest. A page has up to 255 laces, here each
    # describing at most 254 bytes, plus a nine-byte packet prefix.
    out = ctypes.create_string_buffer(255 * (254 + 9))

    def convert(lacing, payload):
        samples = assemble(lacing, len(lacing), payload, len(payload), table, out, len(out))
        return (out[: len(payload) + 9 * len(lacing)], samples, len(lacing)) if samples else None

    return convert
