# SPDX-License-Identifier: GPL-3.0-or-later
"""Speakers found in steps while recording, and every way back to the whole pass. No model, no clock, no sleeps."""

from __future__ import annotations

import itertools
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from fake_follow_worker import DeterministicDetector, DeterministicRecognizer  # noqa: E402

from zirmeto import live_diarizer, live_resources, session_follower, worker_diarization  # noqa: E402
from zirmeto.followed_speakers import FollowedSpeakers  # noqa: E402
from zirmeto.live_speakers import MEMORY_READ_SAMPLES, MEMORY_STEP_SAMPLES, RATE  # noqa: E402
from zirmeto.recording_session import RecordingSession  # noqa: E402

LOOK_AHEAD = MEMORY_READ_SAMPLES - MEMORY_STEP_SAMPLES
# Who speaks when, in ms. Turns and short pauses cross the step edges at 24, 48, 72, 96, ... s.
SPEECH = [
    (0, 500, 9000),
    (1, 9400, 23800),
    (1, 24200, 30000),  # The pause around 24 s is shorter than 0.5 s: one turn.
    (0, 47900, 55000),
    (2, 60000, 100000),
    (0, 71000, 72900),
    (0, 95750, 96250),  # Shorter than 0.3 s on both sides of the edge at 96 s, but not as a whole.
    (1, 119000, 121000),
    (0, 130000, 199000),
]
TRACK = "track-system.wav"


def pcm(first, last):
    """Every 10 ms of audio holds its own number, so the model sees where a call starts."""
    return ((np.arange(first, last) // 160) % 32000 + 1).astype("<i2").tobytes()


def native_turns(first, last):
    """SPEECH in [first, last) samples by the native rules, relative to *first*."""
    joined = []
    for speaker, start, end in SPEECH:
        start, end = (min(max(ms - first // 16, 0), (last - first) // 16) for ms in (start, end))
        before = next((turn for turn in reversed(joined) if turn["speaker"] == speaker), None)
        if end <= start:
            continue
        if before is not None and start - before["endMs"] <= 500:
            before["endMs"] = end
        else:
            joined.append(dict(speaker=speaker, startMs=start, endMs=end))
    turns = [turn for turn in joined if turn["endMs"] - turn["startMs"] > 300]
    return sorted(turns, key=lambda turn: (turn["startMs"], turn["endMs"], turn["speaker"]))


class Model:
    """Remembers up to which sample it has heard the track, and who spoke: it numbers people as it first hears them.

    Only live labels may leave a gap.
    """

    remembers_speakers = True
    seconds = 0.5

    def __init__(self, *_args, threads=2):
        self.threads = _args[2] if len(_args) > 2 else threads
        self.steps = []  # (first, last) sample of each remembering call
        self.whole = []  # samples of each whole pass
        self.fail = False
        self.closed = False

    def infer_next(self, samples, memory=None):
        first = (round(float(samples[0]) * 32768) - 1) * 160
        assert memory is None or memory[0] <= first
        if self.fail:
            raise RuntimeError("Nemotron returned no result")
        self.steps.append((first, first + len(samples)))
        turns = native_turns(first, first + len(samples))
        known = tuple(dict.fromkeys([*(memory[1] if memory else ()), *(turn["speaker"] for turn in turns)]))
        turns = [dict(turn, speaker=known.index(turn["speaker"])) for turn in turns]
        return dict(turns=turns, inferenceSeconds=self.seconds), [first + len(samples), known]

    def forget_look_ahead(self, memory):
        return [memory[0] - LOOK_AHEAD, memory[1]]

    def infer(self, samples, _notify):
        self.whole.append(len(samples))
        return dict(turns=native_turns(0, len(samples)), inferenceSeconds=1.0)

    def close(self):
        self.closed = True


class Warm:
    """The child's WarmDiarizer without files to check."""

    def __init__(self, model):
        self.model = model
        self.taken = []

    def warm(self, _options, **_kw):
        return True

    revalidate = warm

    def take(self, _options, *, threads=None):
        self.taken.append(threads)
        model, self.model = self.model, None
        return model if threads in (None, model.threads) else None

    def close(self):
        model, self.model = self.model, None
        if model is not None:
            model.close()


class Meeting:
    """One 16 kHz system track, followed by the real SessionFollower and LiveSpeakerEngine."""

    def __init__(self, tmp_path, monkeypatch, whole_steps=False):
        self.scratch = tmp_path / "scratch"
        self.scratch.mkdir()
        self.options = dict(modelPath="m", runtimePath="r", scratch=str(self.scratch))
        self.session = RecordingSession(tmp_path, "Followed", source="gnome")
        self.session.add_track("system", None, "system", RATE, 1, filename=TRACK)
        self.end = 0
        self.memory = 8 << 30  # Available, in bytes.
        self.events = []
        self.model = Model()
        self.loaded = []

        def load(*args):
            self.loaded.append(Model(*args))
            return self.loaded[-1]

        monkeypatch.setattr("zirmeto.nemotron.Nemotron", load)
        # Time passes only as audio is recorded.
        monkeypatch.setattr(live_diarizer, "time", SimpleNamespace(monotonic=lambda: self.end / RATE))
        monkeypatch.setattr(worker_diarization, "final_diarization_threads", lambda: 4)
        self.follower = session_follower.SessionFollower(
            self.session.directory,
            DeterministicRecognizer("whistle"),
            "whistle@" + "a" * 64,
            DeterministicDetector(),
            on_cache_entry=lambda _entry: None,
            diarization_options=self.options,
            live_speakers=True,
        )
        self.engine = live_diarizer.LiveSpeakerEngine(
            lambda kind, **payload: self.events.append((kind, payload)),
            "/rec",
            diarizer=Warm(self.model),
            diarization_options=self.options,
            whole_steps=whole_steps,
        )
        self.engine.diarizer_checked = True

    def append(self, seconds):
        for _ in range(round(seconds * 2)):
            self.session.append("system", pcm(self.end, self.end + RATE // 2), self.end * 1000 / RATE)
            self.end += RATE // 2
        self.session.checkpoint()

    def record(self, seconds):
        """The follow loop: recognition first, then live speakers, one second at a time."""
        for _ in range(round(seconds)):
            self.append(1)
            self.follow()

    def follow(self):
        self.follower.refresh()
        self.engine.free_memory(self.follower.all_drained())
        while self.follower.step():
            pass
        while self.engine.step(self.follower.live_window(), self.follower.diarization_stager()):
            pass

    @property
    def labels(self):
        return [tuple(turn) for kind, event in self.events if kind == "follow-speakers" for turn in event["turns"]]

    @property
    def followed(self):
        return self.follower.diarization_stager().speakers

    def tracks(self):
        track = dict(id=TRACK, path=str(self.session.directory / TRACK), offsetMs=0, speaker="others", kind="system")
        return [dict(track, frames=self.end, sampleRate=RATE)]

    def stop(self, *, tracks=None, **options):
        """Export the staged file and run D24 in the same child. Returns (result, last message, calls after Stop)."""
        store = self.follower.export_diarization_staged()
        self.session.finish()
        self.model.steps.clear()
        messages = []
        result = worker_diarization.run(
            tracks or self.tracks(),
            dict(self.options, **options),
            lambda kind, **value: messages.append(value) if kind == "diarized" else None,
            diarization_store=store,
            warm_diarizer=Warm(self.model),
        )
        assert not store and not result["diagnostics"]
        return result, messages[-1]


@pytest.fixture
def meeting(tmp_path, monkeypatch):
    return Meeting(tmp_path, monkeypatch)


@pytest.fixture
def small(tmp_path, monkeypatch):
    """A meeting on a computer with 4 or 5 CPUs."""
    return Meeting(tmp_path, monkeypatch, whole_steps=True)


def saved_steps(steps):
    """The parts that whole steps keep, of calls that read a full look-ahead."""
    return [(first, last - LOOK_AHEAD) for first, last in steps if last - first == MEMORY_READ_SAMPLES]


@pytest.mark.parametrize("seconds", [28, 47, 52, 76, 125, 200])
def test_after_stop_only_the_tail_is_left_and_the_turns_are_those_of_the_finished_file(meeting, seconds):
    meeting.record(seconds)
    position = meeting.followed.position
    kept = saved_steps(meeting.model.steps)
    # The steps cover the track from its start, each sample once, up to less than one step and its look-ahead.
    assert [first for first, _last in kept] == list(range(0, position, MEMORY_STEP_SAMPLES))
    assert kept[-1][1] == position > meeting.end - MEMORY_READ_SAMPLES - RATE
    # One pass serves both: at most one more call labels the live lines in each step, and one at the start.
    assert len(meeting.model.steps) <= 2 * len(kept) + 2

    meeting.append(0.5)  # Audio that arrives at Stop, after the last staged block.
    result, message = meeting.stop()
    assert result["followedGroups"] == 1 and message["method"] == "followed" and result["warmModelReused"]
    assert meeting.model.whole == [] and meeting.loaded == [] and meeting.model.closed
    assert meeting.model.steps[0][0] == position and meeting.model.steps[-1][1] == meeting.end
    assert len(meeting.model.steps) <= 2
    # A short tail must not change the speed estimate for whole recordings.
    assert result["realtimeFactor"] is None

    stepped = FollowedSpeakers(0).finish(Model(), np.frombuffer(pcm(0, meeting.end), dtype="<i2").astype("<f4") / 32768)
    assert message["turns"] == stepped == native_turns(0, meeting.end)


def test_a_meeting_shorter_than_one_step_keeps_the_whole_pass(meeting):
    meeting.record(27)
    result, message = meeting.stop()
    assert result["followedGroups"] == 0 and "method" not in message
    # The live model has two threads, the whole pass four.
    assert meeting.model.steps == [] and [model.whole for model in meeting.loaded] == [[meeting.end]]


def test_speakers_shed_for_a_while_are_caught_up_from_the_staged_file(meeting):
    meeting.record(30)
    meeting.engine.set_allowed(False, False)
    meeting.record(90)  # More than the live buffer holds.
    assert meeting.followed.position == MEMORY_STEP_SAMPLES
    calls = len(meeting.model.steps)
    meeting.engine.set_allowed(True, False)
    meeting.follow()
    # The live labels come first and start at the newest audio, as without the staged file.
    assert meeting.model.steps[calls][0] > 75 * RATE
    # Then one missed step at a time: a step of 0.5 s is followed by at least as long a rest.
    assert meeting.followed.position == 2 * MEMORY_STEP_SAMPLES
    meeting.record(1)
    assert meeting.followed.position == 3 * MEMORY_STEP_SAMPLES
    meeting.record(29)
    turns = meeting.labels
    assert turns == sorted(turns) and turns[-1][1] > meeting.end // 16 - 15000

    result, message = meeting.stop()
    assert result["followedGroups"] == 1 and len(meeting.model.steps) <= 2
    assert message["turns"] == native_turns(0, meeting.end)


@pytest.mark.parametrize("before, shed", [(30, 45), (30, 90), (0, 30), (0, 100)])
def test_after_a_catch_up_one_pass_serves_both_again_and_live_numbers_stay(meeting, before, shed):
    meeting.record(before)
    meeting.engine.set_allowed(False, False)
    meeting.record(shed)
    meeting.engine.set_allowed(True, False)
    meeting.record(60)
    calls = len(meeting.model.steps)
    meeting.record(96)
    assert len(meeting.model.steps) - calls <= 2 * 4 + 1
    window = meeting.follower.live_window()
    assert meeting.followed.position == window.saved_to and meeting.followed.memory is meeting.engine._memory

    # Each person has one live number, although the two memories numbered them in a different order.
    people = {}
    for start, end, live in meeting.labels:
        inside = {person for person, left, right in SPEECH if left <= start and end <= right}
        if len(inside) == 1:
            people.setdefault(inside.pop(), set()).add(live)
    assert len(people) >= 2 and all(len(lives) == 1 for lives in people.values())
    assert len(set.union(*people.values())) == len(people)
    # The labels have no hole after the change to the staged steps.
    since = (before + shed) * 1000 - 5000
    for _person, left, right in SPEECH:
        left, right = max(left, since), min(right, window.ran_to // 16)
        for at in range(left + 400, right - 400, 100):
            assert any(start <= at < end for start, end, _live in meeting.labels), at


def test_catch_up_does_not_rest_once_the_recording_is_drained(meeting):
    meeting.engine.set_allowed(False, False)
    meeting.record(130)
    meeting.engine.set_allowed(True, False)
    stager = meeting.follower.diarization_stager()
    while meeting.engine.step(meeting.follower.live_window(), stager, True):
        pass
    assert stager.speakers.position == 5 * MEMORY_STEP_SAMPLES


def test_one_slow_step_does_not_end_catching_up(meeting):
    meeting.record(30)
    meeting.engine.set_allowed(False, False)
    meeting.record(90)
    meeting.engine.set_allowed(True, False)
    meeting.model.seconds = 2.1
    meeting.record(1)
    slow = meeting.followed.position
    meeting.record(5)
    assert meeting.followed.position == slow
    meeting.model.seconds = 0.5
    meeting.record(60)
    assert meeting.followed.position > meeting.end - MEMORY_READ_SAMPLES - RATE


def test_speakers_shed_until_stop_are_finished_after_it_with_all_threads(meeting):
    meeting.record(30)
    meeting.engine.set_allowed(False, False)
    meeting.record(150)
    result, message = meeting.stop()
    assert result["followedGroups"] == 1 and message["turns"] == native_turns(0, meeting.end)
    (final,) = meeting.loaded
    assert final.threads == 4 and final.whole == [] and final.steps[0][0] == MEMORY_STEP_SAMPLES


def test_slow_steps_are_left_for_after_stop(meeting):
    meeting.model.seconds = 2.5
    meeting.record(30)
    meeting.engine.set_allowed(False, False)
    meeting.record(60)
    meeting.engine.set_allowed(True, False)
    meeting.record(5)
    assert meeting.followed.position == MEMORY_STEP_SAMPLES
    result, message = meeting.stop()
    assert result["followedGroups"] == 1 and message["turns"] == native_turns(0, meeting.end)


@pytest.mark.parametrize(
    "reason",
    [
        "import",
        "changed-audio",
        "two-groups",
        "step-fails",
        "live-step-fails",
        "bad-turns",
        "old-runtime",
        "look-ahead",
        "never",
    ],
)
def test_the_whole_pass_runs_whenever_the_steps_cannot_be_trusted(meeting, monkeypatch, reason):
    if reason == "look-ahead":

        def unexpected(_memory):
            raise ValueError("Unexpected queue")

        meeting.model.forget_look_ahead = unexpected
        # Without a dropped look-ahead the next live call goes on after it.
        meeting.model.infer_next = lambda samples, memory=None: (dict(turns=[]), object())
    if reason == "never":
        meeting.engine.set_allowed(False, False)
    meeting.record(60)
    assert not meeting.engine.unavailable
    if reason == "live-step-fails":
        assert meeting.followed.position > 0
        meeting.model.fail = True
        meeting.record(30)
        assert meeting.engine.unavailable and meeting.followed is None
        meeting.model.fail = False
    tracks = meeting.tracks()
    if reason == "import":
        meeting.follower.close_diarization_staging()
    elif reason == "changed-audio":
        with (meeting.session.directory / TRACK).open("r+b") as stream:
            stream.seek(44 + 2 * RATE)
            stream.write(struct.pack("<h", 9) * 100)
    elif reason == "two-groups":
        tracks.append(dict(tracks[0], id="tab", speaker="track-tab", kind="tab"))
    elif reason == "step-fails":
        meeting.model.fail = True
    elif reason == "bad-turns":
        monkeypatch.setattr(FollowedSpeakers, "joined", lambda _self: [dict(speaker=0, startMs=5, endMs=1 << 40)])
    elif reason == "old-runtime":
        meeting.model.infer_next = None
    result, message = meeting.stop(tracks=tracks)
    assert result["followedGroups"] == 0 and "method" not in message
    whole = meeting.model.whole + [length for model in meeting.loaded for length in model.whole]
    assert whole == [meeting.end] * len(tracks)
    # A model that failed after Stop is not used again, and the whole pass gets all threads.
    assert meeting.model.whole == [] and {model.threads for model in meeting.loaded} == {4}
    assert meeting.model.closed or reason not in ("step-fails", "bad-turns", "old-runtime")
    assert message["turns"] == native_turns(0, meeting.end)


def test_the_time_left_counts_only_the_audio_after_the_steps(meeting):
    meeting.record(200)
    options = dict(meeting.options, realtimeFactor=0.5)
    assert worker_diarization.estimate(meeting.tracks(), options) == 100
    store = meeting.follower.export_diarization_staged()
    assert worker_diarization.estimate(meeting.tracks(), options, store) == (200 - 8 * 24) / 2
    two = [*meeting.tracks(), dict(meeting.tracks()[0], id="tab", speaker="track-tab", kind="tab")]
    assert worker_diarization.estimate(two, options, store) == 200
    for staged in store.values():
        staged.close()
    assert worker_diarization.estimate(meeting.tracks(), options, store) == 100


def test_a_track_that_becomes_ineligible_or_starts_over_drops_its_steps(meeting):
    meeting.record(30)
    assert meeting.followed.position == MEMORY_STEP_SAMPLES
    meeting.follower.tracks["system"].prefix_invalidated = True
    assert meeting.follower.diarization_stager() is None
    assert not meeting.follower.export_diarization_staged()


def test_a_failed_catch_up_step_leaves_live_labels_alone(meeting):
    meeting.record(30)
    meeting.engine.set_allowed(False, False)
    meeting.record(60)
    meeting.engine.set_allowed(True, False)
    stager = meeting.follower.diarization_stager()

    def broken(*_args):
        raise RuntimeError("step")

    stager.speakers.step = broken
    meeting.follow()
    assert stager.speakers is None and not meeting.engine.unavailable
    meeting.record(15)
    assert meeting.events[-1][1]["turns"][-1][1] > 95000


def test_reused_turns_keep_saying_how_they_were_found(meeting, tmp_path):
    meeting.record(60)
    _result, message = meeting.stop()
    group = {key: message[key] for key in ("durationMs", "inputSHA256", "turns", "method")}
    stored = tmp_path / "speaker-turns.json"
    document = dict(format=worker_diarization.FORMAT, model=worker_diarization.MODEL_TAG)
    stored.write_text(json.dumps(dict(document, params=worker_diarization.PARAMS, groups=[dict(group, id="others")])))
    again = []
    worker_diarization.run(
        meeting.tracks(),
        dict(meeting.options, storedTurnsPath=str(stored)),
        lambda kind, **value: again.append(value) if kind == "diarized" else None,
    )
    assert again[-1]["reused"] and again[-1]["method"] == "followed" and again[-1]["turns"] == message["turns"]


@pytest.mark.parametrize("calls", [1, 3, 5])
def test_stop_during_a_native_step_keeps_that_step_whole(meeting, monkeypatch, calls):
    """The command waits in the pipe while the model runs; the loop reads it right after."""
    meeting.append(130)
    monkeypatch.setattr(live_diarizer, "time", SimpleNamespace(monotonic=itertools.count().__next__))

    class Reader:
        def try_readline(self, _timeout=0.0, **_kw):
            return b'{"type": "follow-stop"}\n' if len(meeting.model.steps) == calls else None

    store = {}
    session_follower.run_follow_loop(
        DeterministicRecognizer("whistle"),
        Path("/nonexistent"),
        dict(
            directory=str(meeting.session.directory),
            model="whistle@" + "a" * 64,
            diarization=meeting.options,
            liveSpeakers=dict(diarize=True, voiceprints=False),
        ),
        lambda *_args, **_kw: None,
        reader=Reader(),
        detector=DeterministicDetector(),
        prefix_store={},
        diarization_store=store,
        warm_diarizer=Warm(meeting.model),
    )
    staged = store[(str(meeting.session.directory.resolve()), "system")]
    kept = [(first, last) for first, last in saved_steps(meeting.model.steps) if last <= staged.speakers.position]
    assert staged.speakers.position == MEMORY_STEP_SAMPLES * len(set(kept))
    meeting.follower.export_diarization_staged = lambda: store
    result, message = meeting.stop()
    assert message["turns"] == native_turns(0, meeting.end)
    assert result["followedGroups"] == int(staged.speakers.position > 0)


def test_few_cpus_run_only_the_steps_that_stop_can_use(small):
    small.record(125)
    kept = saved_steps(small.model.steps)
    assert (
        len(small.model.steps) == len(kept) == 5 and kept[-1][1] == small.followed.position == 5 * MEMORY_STEP_SAMPLES
    )
    turns = small.labels
    assert turns == sorted(turns) and turns[-1][1] > 95000
    result, message = small.stop()
    assert result["followedGroups"] == 1 and result["warmModelReused"] and small.loaded == []
    assert len(small.model.steps) <= 2 and message["turns"] == native_turns(0, small.end)


def test_few_cpus_give_speakers_up_after_two_slow_steps_in_a_row(small):
    small.model.seconds = 2.1
    small.record(30)
    small.model.seconds = 2.0
    small.record(24)
    small.model.seconds = 2.1
    small.record(24)
    assert small.followed.position == 3 * MEMORY_STEP_SAMPLES and not small.model.closed
    small.record(24)
    assert small.engine.left_for_stop and not small.engine.unavailable
    calls = len(small.model.steps)
    small.engine.set_allowed(False, False)
    small.engine.set_allowed(True, False)
    small.record(140)
    assert len(small.model.steps) == calls == 4
    # What the steps found still counts, and the rest gets all threads.
    result, message = small.stop()
    assert result["followedGroups"] == 1 and message["turns"] == native_turns(0, small.end)
    (final,) = small.loaded
    assert final.threads == 4 and final.steps[0][0] == 4 * MEMORY_STEP_SAMPLES


@pytest.mark.parametrize("seconds", [0.5, 2.5])
@pytest.mark.parametrize("late", [20, 30, 36, 45, 130])
def test_few_cpus_read_only_what_stop_can_use_when_speakers_start_late(small, late, seconds):
    small.model.seconds = seconds
    small.engine.set_allowed(False, False)
    small.record(late)
    small.engine.set_allowed(True, False)
    small.record(100)
    kept = saved_steps(small.model.steps)
    assert len(small.model.steps) == len(kept)
    assert [first for first, _last in kept] == list(range(0, small.followed.position, MEMORY_STEP_SAMPLES))
    if seconds > live_diarizer.MAX_CATCH_UP_SECONDS:
        assert small.followed.position == 2 * MEMORY_STEP_SAMPLES and small.engine.left_for_stop
    else:
        # Caught up, and the live labels go on from the staged steps.
        assert small.followed.position > small.end - MEMORY_READ_SAMPLES - RATE
        assert small.labels[0][0] < 1000 and small.labels[-1][1] > (late + 60) * 1000
    result, message = small.stop()
    assert result["followedGroups"] == 1 and message["turns"] == native_turns(0, small.end)


def test_few_cpus_run_nothing_without_the_staged_track(small):
    small.record(20)
    small.follower.diarization_stager().speakers = None
    small.record(60)
    assert small.model.steps == [] and not small.engine.unavailable


def test_few_cpus_never_read_whole_windows_with_a_loaded_model_that_forgets_speakers(small):
    small.model.remembers_speakers = False
    small.record(60)
    assert small.engine.left_for_stop and small.model.steps == small.model.whole == [] and not small.model.closed


def test_few_cpus_do_not_keep_the_next_track_waiting(small):
    small.record(20)
    small.follower.diarization_stager().speakers = None
    small.record(20)
    window = small.follower.live_window()
    window.ended = True
    assert window.due()  # The follower offers the window of a track that ended for as long as this holds.
    small.follow()
    assert not window.due() and small.model.steps == []


def test_few_cpus_rest_longer_between_missed_steps(small):
    small.engine.set_allowed(False, False)
    small.record(130)
    small.engine.set_allowed(True, False)
    small.model.seconds = 1.0
    small.follow()
    positions = []
    for _ in range(7):
        positions.append(small.followed.position // MEMORY_STEP_SAMPLES)
        small.record(1)
    assert positions == [1, 1, 1, 2, 2, 2, 3]


class IdleReader:
    """Runs the next action whenever the follow loop has nothing left to do. The last one returns a command."""

    def __init__(self, *actions):
        self.actions = list(actions)

    def try_readline(self, timeout=0.0, **_kw):
        return self.actions.pop(0)() if timeout else None


def follow_on_few_cpus(meeting, monkeypatch, *actions, emit=lambda *_args, **_kw: None, reader=None, retained=False):
    """The real follow loop and WarmDiarizer. Returns the diarizer and the staged files."""
    monkeypatch.setattr(worker_diarization, "available_memory_bytes", lambda: meeting.memory)
    monkeypatch.setattr("zirmeto.speech_threads.final_diarization_threads", lambda: 3)
    warm, store = worker_diarization.WarmDiarizer(), {}
    if retained:
        assert warm.warm(meeting.options, threads=3)
    session_follower.run_follow_loop(
        DeterministicRecognizer("whistle"),
        Path("/nonexistent"),
        dict(
            directory=str(meeting.session.directory),
            model="whistle@" + "a" * 64,
            diarization=meeting.options,
            liveSpeakers=dict(diarize=True, voiceprints=False, wholeSteps=True),
        ),
        emit,
        reader=reader or IdleReader(*actions, lambda: b'{"type": "follow-stop"}\n'),
        detector=DeterministicDetector(),
        prefix_store={},
        diarization_store=store,
        warm_diarizer=warm,
    )
    return warm, store


def test_few_cpus_load_the_speaker_model_with_the_first_step(small, monkeypatch):
    loads = []

    def record(seconds):
        def action():
            small.append(seconds)
            loads.append(len(small.loaded))

        return action

    warm, store = follow_on_few_cpus(small, monkeypatch, record(20), record(5), record(5), lambda: loads.append(-1))
    assert loads == [0, 0, 0, -1]
    (model,) = small.loaded
    assert warm.model is model and model.threads == 3 and len(model.steps) == 1
    assert next(iter(store.values())).speakers.position == MEMORY_STEP_SAMPLES


@pytest.mark.parametrize("reason", ["short", "slow", "shed", "old-runtime"])
def test_few_cpus_have_the_final_model_ready_when_live_speakers_do_not_help(small, monkeypatch, reason):
    """As without live speakers, it is loaded while the recording is being saved, unless it is still loaded."""
    monkeypatch.setattr(Model, "seconds", 3.0 if reason == "slow" else 0.5)
    monkeypatch.setattr(Model, "remembers_speakers", reason != "old-runtime")

    def shed():
        return b'{"type": "follow-live", "diarize": false, "voiceprints": false}\n' if reason == "shed" else None

    actions = [lambda: small.append(20)]
    if reason != "short":
        actions += [lambda: small.append(20), shed, lambda: small.append(20), lambda: small.append(190)]
    warm, store = follow_on_few_cpus(small, monkeypatch, *actions, lambda: small.session.finish() and None)
    assert warm.model is small.loaded[-1] and warm.model.threads == 3 and not warm.model.closed
    assert len(small.loaded) == 1
    steps = dict(short=0, slow=2, shed=1)
    if reason in steps:
        assert next(iter(store.values())).speakers.position == steps[reason] * MEMORY_STEP_SAMPLES


def test_speech_during_a_step_is_written_down_before_the_next_step(small, monkeypatch):
    order = []
    infer_next = Model.infer_next

    def step(model, samples, memory=None):
        order.append("step")
        if order.count("step") < 4:
            small.append(30)  # People go on talking: at least one line of the longest length.
        return infer_next(model, samples, memory)

    monkeypatch.setattr(Model, "infer_next", step)
    monkeypatch.setattr(live_diarizer, "time", SimpleNamespace(monotonic=itertools.count(step=100).__next__))
    follow_on_few_cpus(
        small,
        monkeypatch,
        lambda: small.append(100),
        emit=lambda kind, **_kw: order.append("words") if kind == "follow-segment" else None,
    )
    steps = [at for at, kind in enumerate(order) if kind == "step"]
    assert len(steps) >= 2 and "words" in order[: steps[0]]
    assert all("words" in order[before:after] for before, after in itertools.pairwise(steps[:4]))


class StopAfterSteps:
    """Stop is sent during a model step: the loop reads it right after that step."""

    def __init__(self, meeting, steps):
        self.meeting, self.steps = meeting, steps
        self.idle = 0

    def try_readline(self, timeout=0.0, **_kw):
        self.idle += bool(timeout)
        assert self.idle < 100, "the steps never ran"
        done = sum(len(model.steps) for model in self.meeting.loaded)
        return b'{"type": "follow-stop"}\n' if done == self.steps else None


@pytest.mark.parametrize("steps", [1, 2])
def test_stop_during_a_slow_step_never_loads_the_model_again(small, monkeypatch, steps):
    monkeypatch.setattr(Model, "seconds", 4.0)
    monkeypatch.setattr(live_diarizer, "time", SimpleNamespace(monotonic=itertools.count(step=100).__next__))
    small.append(100)
    warm, store = follow_on_few_cpus(small, monkeypatch, reader=StopAfterSteps(small, steps))
    (model,) = small.loaded
    assert warm.model is model and model.threads == 3 and not model.closed
    assert next(iter(store.values())).speakers.position == steps * MEMORY_STEP_SAMPLES


@pytest.mark.parametrize("seconds, words", [(2.0, True), (6.0, False)])
def test_words_that_do_not_fit_after_a_step_at_stop_are_left_to_the_pipeline(small, monkeypatch, seconds, words):
    now = [0.0]
    order = []
    followers = []
    infer_next = Model.infer_next

    class Follower(session_follower.SessionFollower):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            followers.append(self)

    def step(model, samples, memory=None):
        # A line is ready when the step ends.
        small.append(40)
        followers[0].refresh()
        while not any(track.has_ready_segment() for track in followers[0].tracks.values()):
            assert followers[0].step()
        order.append("step")
        now[0] += seconds
        return infer_next(model, samples, memory)

    monkeypatch.setattr(Model, "infer_next", step)
    monkeypatch.setattr(session_follower, "SessionFollower", Follower)
    monkeypatch.setattr(session_follower, "time", SimpleNamespace(monotonic=lambda: now[0]))
    small.append(30)
    warm, store = follow_on_few_cpus(
        small,
        monkeypatch,
        reader=StopAfterSteps(small, 1),
        emit=lambda kind, **_kw: order.append(kind),
    )
    after = order[order.index("step") + 1 :]
    assert ("follow-segment" in after) is words and after[-1] == "follow-stopped"
    # The loaded model and the finished step survive either way.
    assert warm.model is small.loaded[0]
    assert next(iter(store.values())).speakers.position == MEMORY_STEP_SAMPLES


def test_the_child_gives_up_new_work_well_before_the_app_stops_waiting():
    from zirmeto import transcription

    wait = 3.0 + transcription.SMALL_SPEAKER_STEP_SECONDS
    assert wait >= session_follower.STEP_STOP_SECONDS + 2.0


@pytest.mark.parametrize("retained", [False, True])
@pytest.mark.parametrize("pressure", ["shed", "paused", "slow"])
def test_few_cpus_give_the_memory_of_an_unused_model_back(small, monkeypatch, pressure, retained):
    monkeypatch.setattr(Model, "seconds", 3.0 if pressure == "slow" else 0.5)
    closed = []

    def memory(value):
        def action():
            closed.append([model.closed for model in small.loaded])
            small.memory = value

        return action

    def command(kind):
        lines = dict(
            shed=b'{"type": "follow-live", "diarize": false, "voiceprints": false}\n',
            paused=b'{"type": "follow-pause"}\n',
            resumed=b'{"type": "follow-resume"}\n',
        )
        return lambda: lines.get(kind)

    small.append(30)
    warm, store = follow_on_few_cpus(
        small,
        monkeypatch,
        lambda: small.append(30),
        command("paused" if pressure == "paused" else None),
        command(None if pressure == "slow" else "shed"),
        memory(live_resources.PAUSE_DIARIZE_MEMORY),
        memory(live_resources.PAUSE_DIARIZE_MEMORY - 1),
        memory(8 << 30),
        command("resumed" if pressure == "paused" else None),
        lambda: small.session.finish() and None,
        retained=retained,
    )
    assert closed == [[False], [False], [True]]
    # Once the recording has ended, the final model is ready again, and the steps still count.
    assert len(small.loaded) == 2 and warm.model is small.loaded[1] and warm.model.threads == 3
    assert next(iter(store.values())).speakers.position == 2 * MEMORY_STEP_SAMPLES


def test_few_cpus_give_the_memory_back_before_waiting_speech_is_written_down(small, monkeypatch):
    waiting = []

    def shed():
        # The computer is behind: recognition finds work in every round of the loop from here on.
        small.append(60)
        small.memory = live_resources.PAUSE_DIARIZE_MEMORY - 1
        waiting.clear()
        return b'{"type": "follow-live", "diarize": false, "voiceprints": false}\n'

    def emit(kind, **_values):
        if kind == "follow-segment":
            waiting.append([model.closed for model in small.loaded])

    small.append(30)
    follow_on_few_cpus(small, monkeypatch, shed, emit=emit)
    assert len(waiting) > 2 and all(closed == [True] for closed in waiting)


def test_few_cpus_keep_a_model_in_use_and_larger_computers_keep_any(small, monkeypatch):
    small.record(30)
    monkeypatch.setattr(worker_diarization, "available_memory_bytes", lambda: 0)
    small.record(30)
    assert not small.model.closed
    small.engine.whole_steps = False
    small.engine.set_allowed(False, False)
    small.record(1)
    assert not small.model.closed
    small.engine.whole_steps = True
    small.follow()
    assert small.model.closed and not small.engine.diarizer_checked
