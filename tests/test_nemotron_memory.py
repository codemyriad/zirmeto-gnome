# SPDX-License-Identifier: GPL-3.0-or-later
"""The optional speaker memory calls of the D24 runtime, against a stand-in C API."""

import ctypes as C

import pytest

from zirmeto.nemotron import Nemotron

np = pytest.importorskip("numpy")
P = "SherpaOnnxOfflineSpeakerDiarization"


class Api:
    """Remembers how many pieces it heard; its one turn carries that count as the speaker."""

    def __init__(self):
        self.heard = 0
        self.started = False
        self.states = self.results = 0
        self.accept = 1
        self.fail = False
        setattr(self, P + "ProcessStreamingChunk", self.process)
        setattr(self, P + "SaveStreamingState", self.save)
        setattr(self, P + "RestoreStreamingState", self.restore)
        setattr(self, P + "DestroyStreamingState", lambda _state: self.free("states"))
        setattr(self, P + "ResultGetNumSegments", lambda _result: 0)
        setattr(self, P + "ResultGetNumSpeakers", lambda _result: self.heard)
        setattr(self, P + "ResultSortByStartTime", lambda _result: None)
        setattr(self, P + "DestroyResult", lambda _result: self.free("results"))

    def free(self, kind):
        setattr(self, kind, getattr(self, kind) - 1)

    def process(self, _handle, _samples, _count):
        if self.fail:
            return None
        self.started = True
        self.heard += 1
        self.results += 1
        return 1

    def save(self, _handle, count):
        self.states += 1
        values = [1, 512, 8, self.heard, 0, 0, 0, 0.5] if self.started else []
        count._obj.value = len(values)
        return C.cast((C.c_float * max(1, len(values)))(*values), C.POINTER(C.c_float))

    def restore(self, _handle, memory, count):
        assert list(memory[:3]) == [1, 512, 8] and count == len(memory)
        if self.accept:
            self.heard = int(memory[3])
        return self.accept


def model(api, *, remembers=True):
    self = Nemotron.__new__(Nemotron)
    self.handle, self.api, self.remembers_speakers = 1, api, remembers
    return self


AUDIO = np.zeros(16000, dtype="<f4")


def test_memory_belongs_to_the_caller_and_every_native_copy_is_freed():
    api = Api()
    nemotron = model(api)
    first, memory = nemotron.infer_next(AUDIO)
    second, later = nemotron.infer_next(AUDIO, memory)
    assert (first["speakerCount"], second["speakerCount"]) == (1, 2)
    # The same memory gives the same answer again, whatever the model heard since.
    assert nemotron.infer_next(AUDIO, memory)[0]["speakerCount"] == 2
    # Another recording on the same warm model starts with nobody remembered.
    assert nemotron.infer_next(AUDIO)[0]["speakerCount"] == 1
    # A model that was closed and loaded again continues from the caller's copy.
    assert model(Api()).infer_next(AUDIO, later)[0]["speakerCount"] == 3
    assert api.states == api.results == 0


def test_a_piece_too_short_to_read_leaves_the_memory_as_it_was():
    api = Api()
    memory = object()
    assert model(api).infer_next(AUDIO[:3000], memory) == (dict(turns=[], speakerCount=0, inferenceSeconds=0), memory)
    assert not api.started


def test_a_whole_step_forgets_only_its_look_ahead():
    header, cache, queue = [1, 2, 8, 3, 40, 1, 24], [0.25] * (3 * 2 + 24), [0.5] * (40 * 2)
    memory = (C.c_float * (len(header) + len(cache) + len(queue)))(*header, *cache, *queue)
    kept = model(Api()).forget_look_ahead(memory)
    assert list(kept) == [1, 2, 8, 3, 0, 1, 24, *cache]
    assert memory[4] == 40  # The caller's copy is unchanged.
    memory[4] = 39
    with pytest.raises(ValueError, match="queue"):
        model(Api()).forget_look_ahead(memory)


def test_a_rejected_memory_a_failed_call_and_an_older_runtime_are_errors():
    api = Api()
    nemotron = model(api)
    _result, memory = nemotron.infer_next(AUDIO)
    api.accept = 0
    with pytest.raises(ValueError, match="speaker memory"):
        nemotron.infer_next(AUDIO, memory)
    api.accept, api.fail = 1, True
    with pytest.raises(RuntimeError, match="no result"):
        nemotron.infer_next(AUDIO, memory)
    assert api.states == api.results == 0
    with pytest.raises(RuntimeError, match="cannot keep speakers"):
        model(api, remembers=False).infer_next(AUDIO)
