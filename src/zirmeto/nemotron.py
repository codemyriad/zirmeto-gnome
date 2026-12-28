# SPDX-License-Identifier: GPL-3.0-or-later
"""D24 Nemotron C API, instantiated only inside the existing speech worker."""

import ctypes as C
import os
import time
from pathlib import Path

from .diarization import normalize_turns
from .diarization_abi import SherpaOnnxOfflineSpeakerDiarizationConfig as Config
from .diarization_abi import SherpaOnnxOfflineSpeakerDiarizationSegment as Segment
from .nemotron_model import verify_model
from .sherpa_runtime import PINS, verify_runtime_with_signature
from .whistle_worker import PRIVACY

LOOK_AHEAD_FRAMES = 40


class Nemotron:
    def __init__(self, model, runtime, threads=2):
        if any(os.environ.get(key) != value for key, value in PRIVACY.items()):
            raise RuntimeError("Speech privacy flags must be set before loading Nemotron")
        self._model_sig = verify_model(model)
        runtime, self._runtime_sig = verify_runtime_with_signature(runtime)
        self.ort = C.CDLL(str(runtime / "libonnxruntime.so"), mode=C.RTLD_LOCAL)
        self.api = api = C.CDLL(str(runtime / "libsherpa-onnx-c-api.so"), mode=C.RTLD_LOCAL)
        self.callback_type = C.CFUNCTYPE(C.c_int32, C.c_int32, C.c_int32, C.c_void_p)
        signatures = {
            "GetVersionStr": ([], C.c_char_p),
            "CreateOfflineSpeakerDiarization": ([C.POINTER(Config)], C.c_void_p),
            "DestroyOfflineSpeakerDiarization": ([C.c_void_p], None),
            "OfflineSpeakerDiarizationGetSampleRate": ([C.c_void_p], C.c_int32),
            "OfflineSpeakerDiarizationProcessWithCallback": (
                [C.c_void_p, C.POINTER(C.c_float), C.c_int32, self.callback_type, C.c_void_p],
                C.c_void_p,
            ),
            "OfflineSpeakerDiarizationResultGetNumSpeakers": ([C.c_void_p], C.c_int32),
            "OfflineSpeakerDiarizationResultGetNumSegments": ([C.c_void_p], C.c_int32),
            "OfflineSpeakerDiarizationResultSortByStartTime": ([C.c_void_p], C.POINTER(Segment)),
            "OfflineSpeakerDiarizationDestroySegment": ([C.POINTER(Segment)], None),
            "OfflineSpeakerDiarizationDestroyResult": ([C.c_void_p], None),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(api, "SherpaOnnx" + name)
            function.argtypes, function.restype = arguments, result
        # Optional: runtimes built with the speaker memory calls. Without them live speakers join separate windows.
        memory = {
            "OfflineSpeakerDiarizationProcessStreamingChunk": (
                [C.c_void_p, C.POINTER(C.c_float), C.c_int32],
                C.c_void_p,
            ),
            "OfflineSpeakerDiarizationSaveStreamingState": ([C.c_void_p, C.POINTER(C.c_int32)], C.POINTER(C.c_float)),
            "OfflineSpeakerDiarizationRestoreStreamingState": (
                [C.c_void_p, C.POINTER(C.c_float), C.c_int32],
                C.c_int32,
            ),
            "OfflineSpeakerDiarizationDestroyStreamingState": ([C.POINTER(C.c_float)], None),
        }
        self.remembers_speakers = all(hasattr(api, "SherpaOnnx" + name) for name in memory)
        if self.remembers_speakers:
            for name, (arguments, result) in memory.items():
                function = getattr(api, "SherpaOnnx" + name)
                function.argtypes, function.restype = arguments, result
        self.version = api.SherpaOnnxGetVersionStr().decode()
        if self.version != PINS["nativeVersion"] or ".nemotron-diarization-v2" not in self.version:
            raise ValueError("The pinned runtime does not support D24 diarization")
        # Zero all unused embedding/clustering/segmentation fields. The fork
        # detects Nemotron from the model tail; there is no Sortformer C field.
        self.config = config = Config()
        self.threads = int(threads)
        self.model_bytes = os.fsencode(Path(model).resolve(strict=True) / "model.int8.onnx")
        config.segmentation.pyannote.model = self.model_bytes
        config.segmentation.num_threads = threads
        config.segmentation.provider = b"cpu"
        config.min_duration_on, config.min_duration_off = 0.3, 0.5
        self.handle = api.SherpaOnnxCreateOfflineSpeakerDiarization(C.byref(config))
        if not self.handle:
            raise RuntimeError("Could not construct the pinned Nemotron model")
        if api.SherpaOnnxOfflineSpeakerDiarizationGetSampleRate(self.handle) != 16000:
            self.close()
            raise ValueError("Nemotron sample rate differs from D24")

    def _check(self, samples):
        if (
            not self.handle
            or samples.ndim != 1
            or samples.dtype.str != "<f4"
            or not samples.flags.c_contiguous
            or len(samples) > 0x7FFFFFFF
        ):
            raise ValueError("Expected contiguous mono float32 16kHz PCM and an open model")

    def infer(self, samples, notify=lambda *_: None):
        self._check(samples)
        if len(samples) < 3200:
            return dict(turns=[], speakerCount=0, inferenceSeconds=0)
        api = self.api

        @self.callback_type
        def callback(done, total, _context):
            # Cancellation kills this child; the fork ignores return values.
            notify(done, total)
            return 0

        started = time.monotonic()
        result = api.SherpaOnnxOfflineSpeakerDiarizationProcessWithCallback(
            self.handle, samples.ctypes.data_as(C.POINTER(C.c_float)), len(samples), callback, None
        )
        return self._read(result, len(samples), started)

    def infer_next(self, samples, memory=None):
        """The next piece of one recording: (result, memory for the piece after it).

        Speaker numbers are the model's own and stay the same while the caller passes the memory on. `None` starts
        a recording. The caller owns the memory, so a reloaded model or another recording cannot change it.
        """
        self._check(samples)
        if not self.remembers_speakers:
            raise RuntimeError("The pinned runtime cannot keep speakers between calls")
        if len(samples) < 3200:
            return dict(turns=[], speakerCount=0, inferenceSeconds=0), memory
        started = time.monotonic()
        if memory is None:
            # Version, embedding size and speaker count from what the model holds now, and no remembered frames.
            held = self._memory()
            memory = (C.c_float * 7)(*held[:3]) if held is not None else None
        if memory is not None and not self.api.SherpaOnnxOfflineSpeakerDiarizationRestoreStreamingState(
            self.handle, memory, len(memory)
        ):
            raise ValueError("Nemotron rejected its speaker memory")
        result = self.api.SherpaOnnxOfflineSpeakerDiarizationProcessStreamingChunk(
            self.handle, samples.ctypes.data_as(C.POINTER(C.c_float)), len(samples)
        )
        return self._read(result, len(samples), started), self._memory()

    def forget_look_ahead(self, memory):
        """The memory after a call of MEMORY_READ_SAMPLES without the 40 frames that the next step reads again.

        After such a call the model's queue, the last part of the memory, holds exactly those frames.
        """
        width, queued = int(memory[1]), int(memory[4])
        kept = len(memory) - queued * width
        if queued != LOOK_AHEAD_FRAMES or kept < 7:
            raise ValueError("Unexpected queue in the Nemotron speaker memory")
        result = (C.c_float * kept)(*memory[:kept])
        result[4] = 0
        return result

    def _memory(self):
        """A copy of the speaker memory, or None before the first piece."""
        count = C.c_int32()
        state = self.api.SherpaOnnxOfflineSpeakerDiarizationSaveStreamingState(self.handle, C.byref(count))
        if not state:
            raise RuntimeError("Nemotron returned no speaker memory")
        try:
            if count.value == 0:
                return None
            if not 7 <= count.value <= 200000:
                raise ValueError("Invalid Nemotron speaker memory")
            return (C.c_float * count.value)(*state[: count.value])
        finally:
            self.api.SherpaOnnxOfflineSpeakerDiarizationDestroyStreamingState(state)

    def _read(self, result, length, started):
        """Copy and free one native result."""
        api, segments = self.api, None
        try:
            if not result:
                raise RuntimeError("Nemotron returned no result")
            count = api.SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(result)
            speakers = api.SherpaOnnxOfflineSpeakerDiarizationResultGetNumSpeakers(result)
            if not 0 <= count <= 100000 or not 0 <= speakers <= 8:
                raise ValueError("Invalid Nemotron result dimensions")
            segments = api.SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(result)
            if count and not segments:
                raise ValueError("Nemotron returned no turn array")
            raw = [
                dict(start=float(segments[i].start), end=float(segments[i].end), speaker=int(segments[i].speaker))
                for i in range(count)
            ]
            return dict(
                turns=normalize_turns(raw, length * 1000 // 16000),
                speakerCount=speakers,
                inferenceSeconds=time.monotonic() - started,
            )
        finally:
            if segments:
                api.SherpaOnnxOfflineSpeakerDiarizationDestroySegment(segments)
            if result:
                api.SherpaOnnxOfflineSpeakerDiarizationDestroyResult(result)

    def close(self):
        if self.handle:
            self.api.SherpaOnnxDestroyOfflineSpeakerDiarization(self.handle)
            self.handle = None
