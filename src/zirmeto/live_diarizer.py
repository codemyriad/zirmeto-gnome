# SPDX-License-Identifier: GPL-3.0-or-later
"""D118 (D-1368) Tier 2: live speakers on the mixed track, inside the speech child.

The session follower hands the masked 16 kHz audio of the one mixed track (the
same track D24 would diarize, see SessionFollower) to a LiveWindow, which keeps
only the newest WINDOW_SAMPLES (1.8 MB). When recognition has caught up, the
follow loop lets the engine run the warm D24 Sortformer model once over the
window every HOP_SAMPLES of new audio. A runtime with speaker memory reads the
audio since the memory was saved, and keeps its speaker numbers for the whole
track; otherwise WindowStitcher joins separate windows by their overlap. When a
live speaker has MIN_PRINT_MS of clean speech in the window and voice prints are
allowed, one CAM++ print is taken and sent to the app, which matches it against
saved voices (the voice store never enters the child).

With speaker memory, a whole step on the staged track also counts for the
finished transcript (followed_speakers). Steps that the live labels missed, for
example while speakers were shed, are read from the staged file when nothing
else is due. Once these reach the live labels, one pass serves both again.

On a computer with 4 or 5 CPUs the app asks for whole steps only: each call is
the next step of the staged track. The model is loaded when the first step is due,
with the threads of the final pass. Steps end for this recording when they prove slow.

Recognition always comes first: the engine runs only when the follower has no
recognition work, and the app sheds prints, then speakers (HARMONY §3.1) with
`follow-live`. Nothing here reads or writes capture files.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import struct
import time
from collections import deque

from .diarization_audio import PREFIX_BLOCK_SAMPLES
from .live_speakers import (
    HOP_SAMPLES,
    MAX_EVENT_TURNS,
    MAX_TURNS,
    MEMORY_BUFFER_SAMPLES,
    MEMORY_HOP_SAMPLES,
    MEMORY_READ_SAMPLES,
    MEMORY_STEP_SAMPLES,
    MIN_PRINT_MS,
    MIN_WINDOW_SAMPLES,
    RATE,
    WINDOW_SAMPLES,
    WindowStitcher,
    print_pieces,
    window_state,
)
from .voices_logic import MAX_WINDOW_MS

# CAM++ takes at most this many samples per chunk (SpeakerExtractor.embed, D25 windows).
MAX_CHUNK_SAMPLES = MAX_WINDOW_MS * RATE // 1000

# A slower step could still be running when the app stops waiting for the child at Stop (3 s).
MAX_CATCH_UP_SECONDS = 2.0
# With whole steps only, this many slower steps in a row end live speakers: each also holds up the live words. One
# alone can be a passing load.
MAX_SLOW_STEPS = 2
# With whole steps only, the rest after a step that catches up, in step times.
SMALL_CATCH_UP_REST = 3

LOG = logging.getLogger(__name__)


class LiveWindow:
    """The newest WINDOW_SAMPLES of one track's masked 16 kHz audio, by track sample."""

    def __init__(self, track_id: str, to_session_ms, *, window: int = WINDOW_SAMPLES, hop: int = HOP_SAMPLES):
        self.track_id = track_id
        self.to_session_ms = to_session_ms
        self.window = int(window)
        self.hop = int(hop)
        self.keep = self.window
        self.saved_to = 0  # Track sample up to which the speaker memory is saved.
        self.generation = object()
        self.generation_start = 0
        self._blocks: deque = deque()
        self._length = 0
        self.start = 0  # Track sample of the first buffered sample.
        self.end = 0  # Track sample after the last buffered sample.
        self.ran_to = 0  # self.end at the last model run.
        self.flushed = False
        self.ended = False

    def feed(self, start: int, block) -> None:
        if not len(block):
            return
        if self._length and start != self.end:
            # A jump (the follower restarted the track): start a fresh window.
            self.generation = object()
            self.ran_to = start
            self.flushed = False
            self._blocks.clear()
            self._length = 0
        if not self._length:
            self.start = start
            self.generation_start = start
            self.saved_to = start
        self._blocks.append(block)
        self._length += len(block)
        self.end = start + len(block)
        while self._blocks and self._length - len(self._blocks[0]) >= self.keep:
            dropped = self._blocks.popleft()
            self._length -= len(dropped)
            self.start += len(dropped)

    def due(self) -> bool:
        fresh = self.end - self.ran_to
        if fresh <= 0 or self._length < MIN_WINDOW_SAMPLES:
            return False
        return fresh >= self.hop or self.step_ready() or (self.ended and not self.flushed)

    def step_ready(self) -> bool:
        """Whether a whole step is buffered. Until the track ends, wait for the last staged block to hold it too."""
        wait = 0 if self.ended else PREFIX_BLOCK_SAMPLES
        return self.keep > self.window and self.end - self.saved_to >= MEMORY_READ_SAMPLES + wait

    def remember(self) -> None:
        """Read steps for a model that remembers speakers, instead of whole windows."""
        self.hop = MEMORY_HOP_SAMPLES
        self.keep = max(self.window, MEMORY_BUFFER_SAMPLES)

    def piece(self):
        """(first track sample, contiguous <f4 array) since the memory was saved: at most one whole step."""
        import numpy as np

        self.saved_to = max(self.saved_to, self.start)  # Audio that left the buffer is lost.
        first, last = self.saved_to, min(self.end, self.saved_to + MEMORY_READ_SAMPLES)
        joined = np.concatenate(list(self._blocks))
        return first, np.ascontiguousarray(joined[first - self.start : last - self.start], dtype="<f4")

    def samples(self):
        """(first track sample, contiguous <f4 array) of at most the newest window."""
        import numpy as np

        joined = np.concatenate(list(self._blocks)) if len(self._blocks) > 1 else self._blocks[0]
        if len(joined) > self.window:
            return self.end - self.window, np.ascontiguousarray(joined[-self.window :], dtype="<f4")
        return self.start, np.ascontiguousarray(joined, dtype="<f4")


class LiveSpeakerEngine:
    """Runs live Sortformer (and CAM++ prints) over a LiveWindow when allowed; emits events."""

    def __init__(
        self,
        emit,
        directory,
        *,
        diarizer=None,
        diarization_options=None,
        voices=None,
        extractor_factory=None,
        diarize=True,
        voiceprints=True,
        whole_steps=False,
    ):
        self.emit = emit
        self.directory = directory
        self.diarizer = diarizer  # The child's WarmDiarizer (D24 Nemotron), shared with Stop.
        self.diarization_options = diarization_options
        self.voices = voices if isinstance(voices, dict) else None
        self.extractor_factory = extractor_factory or _speaker_extractor
        self.diarize = bool(diarize)
        self.voiceprints = bool(voiceprints)
        self.whole_steps = bool(whole_steps)
        self.left_for_stop = False  # Set once when whole steps are of no use on this computer.
        self._slow_steps = 0
        self.stitcher = WindowStitcher()
        self._memory = None  # What the model remembers of this track's speakers; never leaves the child.
        self._labels: deque = deque(maxlen=MAX_TURNS)  # Live turns of this track, to match speaker numbers in _rejoin.
        self._rejoined: list[dict] | None = None  # The staged turns whose numbers the next live call goes on with.
        self.step_seconds = 0.0  # Time of the latest whole step, live or staged.
        self._catch_up_at = 0.0
        # Digest and count of the committed turns (session ms) for the Stop report.
        self._turns_digest = hashlib.sha256()
        self.turn_count = 0
        # Only absolute track sample ranges from the latest inference, never PCM or a track reference.
        self._generation = None
        self._sequence = 0
        self._announced = False
        self.diarizer_checked = False
        self._pending: deque[tuple[int, list[tuple[int, int]]]] = deque()
        self.printed: set[int] = set()
        self.unavailable = False
        self._extractor = None
        self._extractor_failed = False
        self.runs = 0

    def set_allowed(self, diarize: bool, voiceprints: bool) -> None:
        self.diarize = bool(diarize)
        self.voiceprints = bool(voiceprints) and self.diarize
        if not self.voiceprints:
            # Shed prints first and give their memory back (HARMONY §3.1).
            self._pending.clear()
            self._close_extractor()

    def step(self, window: LiveWindow | None, stager=None, drained=False) -> bool:
        """Return to the follower for controls and recognition after each model load or call.

        *stager* writes the staged file of the meeting's mixed track, normally the one in *window*.
        *drained*: the recording has ended and all of it is recognised.
        """
        generation = window.generation if window is not None else None
        if generation is not self._generation:
            # A different track or a rewind can cover the same session times
            # with different speakers. Never link it to the previous audio.
            self._pending.clear()
            self.printed.clear()
            self.stitcher.reset_window()
            self._memory = None
            self._labels.clear()
            self._rejoined = None
            self._generation = generation
            if generation is not None:
                self._sequence += 1
                self._announced = False
        if not self.diarize or self.unavailable or self.left_for_stop:
            return False
        if window is None:
            return self._catch_up(None, stager, drained)
        model = getattr(self.diarizer, "model", None)
        remembers = _remembers(model)
        if self.whole_steps and self.diarizer_checked and model is not None and not remembers:
            self._leave_for_stop("this runtime cannot keep speakers between steps")
            return False
        if self.whole_steps or remembers:
            window.remember()
        if remembers:
            self._rejoin(window, stager)
        if not (self._step_due(window, stager, drained) if self.whole_steps else window.due()):
            if self.whole_steps and window.ended:
                window.ran_to = window.end  # The rest is read after Stop. Do not keep the next track waiting.
            return self._step_print(window) or self._catch_up(window, stager, drained)

        # A newer window supersedes any unfinished opportunities from the previous hop.
        self._pending.clear()
        if self.diarizer is None or self.diarization_options is None:
            self.unavailable = True
            return False
        model = self.diarizer.model
        if not self.diarizer_checked or model is None:
            return self._load()
        remembers = _remembers(model)
        whole = remembers and window.step_ready()
        first, samples = window.piece() if remembers else window.samples()
        window.ran_to = first + len(samples)
        if window.ended and window.ran_to == window.end:
            window.flushed = True
        try:
            if remembers:
                followed = self._followed_with(window, stager) if whole else None
                staged = stager.read(followed.position, MEMORY_READ_SAMPLES) if followed is not None else None
                result, memory = model.infer_next(samples if staged is None else staged, self._memory)
                if whole:
                    saved = self._save(window, model, memory)
                    if staged is not None and saved:
                        followed.add(result, MEMORY_STEP_SAMPLES, self._memory)
                    elif followed is not None and not saved:
                        stager.speakers = None
                    self._timed(result)
            else:
                result = model.infer(samples)
        except Exception:
            LOG.warning("Live speakers stopped: the diarization model failed", exc_info=True)
            self.unavailable = True
            if stager is not None:
                stager.speakers = None  # Read the whole recording after Stop.
            return True
        self.runs += 1
        window_start = window.to_session_ms(first)
        window_end = window.to_session_ms(first + len(samples))
        local = [
            dict(
                startMs=window_start + int(turn["startMs"]),
                endMs=window_start + int(turn["endMs"]),
                speaker=int(turn["speaker"]),
            )
            for turn in result.get("turns", ())
            if isinstance(turn, dict)
        ]
        if self._rejoined is not None:
            # The staged turns also label what the live calls had not reached.
            local, self._rejoined = self._rejoined + local, None
            self.stitcher.renumber(local, list(self._labels))
            fresh = self.stitcher.follow(local, 0, window_end)
        else:
            fresh = (self.stitcher.follow if remembers else self.stitcher.stitch)(local, window_start, window_end)
        if remembers:
            self._labels.extend(fresh)
        # A silent replacement also invalidates labels on a rewound part of a track.
        if fresh or (self._sequence > 1 and not self._announced):
            self._announced = True
            for start, end, live in fresh:
                self._turns_digest.update(struct.pack("<qqq", start, end, live))
            self.turn_count += len(fresh)
            # After a long time without live speakers, _rejoin brings the turns of all of it at once.
            for first_turn in range(0, len(fresh) or 1, MAX_EVENT_TURNS):
                self.emit(
                    "follow-speakers",
                    directory=self.directory,
                    track=window.track_id,
                    turns=[list(turn) for turn in fresh[first_turn : first_turn + MAX_EVENT_TURNS]],
                    generation=self._sequence,
                    fromMs=window.to_session_ms(window.generation_start),
                )
        if self.voiceprints and self.voices is not None and not self._extractor_failed:
            if remembers:
                # A piece can start later than the buffer. Earlier turns still in the buffer count towards a print too.
                first = max(window.start, window.end - window.window)
                window_start = window.to_session_ms(first)
                rows = [(max(start, window_start), end, live) for start, end, live in self.stitcher.turns]
                rows = [row for row in rows if row[1] > row[0]]
            else:
                rows = [
                    (turn["startMs"], turn["endMs"], self.stitcher.mapping[turn["speaker"]])
                    for turn in local
                    if turn["speaker"] in self.stitcher.mapping
                ]
            self._queue_prints(first, window.end, window_start, rows)
        return True

    def _load(self) -> bool:
        from .speech_threads import final_diarization_threads

        # With whole steps only, Stop never has to load the model again for more threads.
        threads = dict(threads=final_diarization_threads()) if self.whole_steps else {}
        if not self.diarizer.warm(self.diarization_options, **threads) or self.diarizer.model is None:
            self.unavailable = True
            LOG.info("Live speakers unavailable: the diarization model could not be loaded")
        else:
            self.diarizer_checked = True
        return True

    def _step_due(self, window, stager, drained) -> bool:
        """With whole steps only: whether the next step of the staged track is also the next live one.

        Any other live step would be lost for the finished transcript. _catch_up and _rejoin lead back here.
        """
        followed = self._followed_with(window, stager)
        return (
            followed is not None
            and window.step_ready()
            and not self._resting(drained)
            and stager.read(followed.position, MEMORY_READ_SAMPLES) is not None
        )

    def _resting(self, drained) -> bool:
        return not drained and time.monotonic() < self._catch_up_at

    def _timed(self, result) -> None:
        """Note the time of a whole step."""
        self.step_seconds = result.get("inferenceSeconds", 0.0)
        self._slow_steps = self._slow_steps + 1 if self.step_seconds > MAX_CATCH_UP_SECONDS else 0
        if self.whole_steps and self._slow_steps >= MAX_SLOW_STEPS:
            self._leave_for_stop(f"a step takes {self.step_seconds:.1f} s")

    def _leave_for_stop(self, reason) -> None:
        """End live speakers. The steps so far still count after Stop, which can come now and needs the loaded model."""
        LOG.info("Speakers will be found after Stop: %s", reason)
        self.left_for_stop = True

    def free_memory(self, drained) -> None:
        """With whole steps only: close an unused model while memory is short, so that recognition can go on.

        The next step loads it again, or else the follow loop once the recording is *drained*.
        """
        if not self.whole_steps or drained or (self.diarize and not self.left_for_stop):
            return
        if self.diarizer is None or self.diarizer.model is None:
            return
        from .live_resources import PAUSE_DIARIZE_MEMORY
        from .worker_diarization import has_memory_headroom

        if not has_memory_headroom(min_bytes=PAUSE_DIARIZE_MEMORY):
            LOG.info("The speaker model was closed while recording: memory is short")
            self.diarizer.close()
            self.diarizer_checked = False

    def _save(self, window, model, memory) -> bool:
        """Keep the memory after a whole step. False when it still holds the look-ahead."""
        try:
            self._memory = model.forget_look_ahead(memory)
            window.saved_to += MEMORY_STEP_SAMPLES
            return True
        except ValueError:
            # Live labels go on after the look-ahead. The finished transcript needs exact steps.
            LOG.warning("The speaker memory kept its look-ahead", exc_info=True)
            self._memory, window.saved_to = memory, window.ran_to
            return False

    def _followed_with(self, window, stager):
        """The staged track's FollowedSpeakers when the next live step is also its next step."""
        followed = stager.speakers if stager is not None and stager.track_id == window.track_id else None
        if (
            followed is not None
            and window.start <= window.saved_to
            and followed.position == followed.origin + window.saved_to
            and followed.memory is self._memory
        ):
            return followed
        return None

    def _rejoin(self, window, stager) -> None:
        """Let the live labels go on from the staged steps once these are ahead, so that one pass serves both again."""
        followed = stager.speakers if stager is not None and stager.track_id == window.track_id else None
        if followed is None or self._followed_with(window, stager) is not None:
            return
        position = followed.position - followed.origin
        # From here the next live call also reads everything that is already labelled.
        if not max(window.start, window.saved_to) <= position <= window.end:
            return

        def session_ms(ms):
            return window.to_session_ms(ms * RATE // 1000 - followed.origin)

        end = window.to_session_ms(position)
        self._rejoined = [
            dict(turn, startMs=session_ms(turn["startMs"]), endMs=min(end, session_ms(turn["endMs"])))
            for turn in followed.turns
        ]
        self._memory, window.saved_to = followed.memory, position

    def _catch_up(self, window, stager, drained) -> bool:
        """Read one staged step that the live labels did not read. Until _rejoin they keep their own memory.

        While recording, rest after each step for as long as it took, or longer with few CPUs: the app cannot see
        this load. With whole steps only, _timed ends slow steps, and the first step due loads the model.
        """
        followed = stager.speakers if stager is not None else None
        model = self.diarizer.model if self.diarizer is not None and self.diarizer_checked else None
        if (
            followed is None
            or not (_remembers(model) or (self.whole_steps and model is None))
            or (self.step_seconds > MAX_CATCH_UP_SECONDS and not self.whole_steps)
            or self._resting(drained)
            or (window is not None and self._followed_with(window, stager) is not None)
        ):
            return False
        try:
            samples = stager.read(followed.position, MEMORY_READ_SAMPLES)
            if samples is None:
                return False
            if model is None:
                return self._load()
            self._timed(followed.step(model, samples))
            rest = self.step_seconds * (SMALL_CATCH_UP_REST if self.whole_steps else 1)
            self._catch_up_at = time.monotonic() + rest
        except Exception:
            LOG.warning("Speakers will be found after Stop: following the recording failed", exc_info=True)
            stager.speakers = None
        return True

    def _queue_prints(self, first, last, window_start, live_rows) -> None:
        # Window turns under their live ids, so prints use the whole window's speech.
        for live in sorted({row[2] for row in live_rows} - self.printed):
            ranges = []
            for start, end in print_pieces(live_rows, live):
                left = first + max(0, (start - window_start) * RATE // 1000)
                right = min(last, first + (end - window_start) * RATE // 1000)
                if right > left:
                    ranges.append((left, right))
            if sum(end - start for start, end in ranges) >= MIN_PRINT_MS * RATE // 1000:
                self._pending.append((live, ranges))

    def _step_print(self, window: LiveWindow) -> bool:
        if not self.voiceprints or self.voices is None or not self._pending:
            return False
        # Recheck the buffered speech after recognition or extractor loading.
        oldest = max(window.start, window.end - window.window)
        while self._pending:
            live, ranges = self._pending[0]
            ranges = [(max(start, oldest), end) for start, end in ranges if end > oldest]
            if sum(end - start for start, end in ranges) >= MIN_PRINT_MS * RATE // 1000:
                break
            self._pending.popleft()
        if not self._pending:
            return False
        if self._extractor is None:
            if self._get_extractor() is None:
                self._pending.clear()
            return True

        self._pending.popleft()
        first, samples = window.samples()
        chunks = []
        for start, end in ranges:
            for cut in range(start, end, MAX_CHUNK_SAMPLES):
                chunks.append(samples[cut - first : min(end, cut + MAX_CHUNK_SAMPLES) - first])
        try:
            found = self._extractor.embed(chunks)
        except Exception:
            LOG.warning("Live voice prints stopped: the speaker model failed", exc_info=True)
            self._extractor_failed = True
            self._pending.clear()
            self._close_extractor()
            return True
        if found and found.get("embedding"):
            self.printed.add(live)
            self.emit(
                "follow-voiceprint",
                directory=self.directory,
                track=window.track_id,
                generation=self._sequence,
                speaker=live,
                embedding=list(found["embedding"]),
                seconds=float(found.get("seconds", 0.0)),
            )
        return True

    def _get_extractor(self):
        if self._extractor is None and not self._extractor_failed and self.voices is not None:
            try:
                self._extractor = self.extractor_factory(self.voices)
            except Exception:
                LOG.info("Live voice prints unavailable: the speaker model could not be loaded", exc_info=True)
                self._extractor_failed = True
        return self._extractor

    def _close_extractor(self) -> None:
        extractor, self._extractor = self._extractor, None
        if extractor is not None:
            with contextlib.suppress(Exception):
                extractor.close()

    def report(self) -> dict:
        """What Stop learns: the live state, always windowed, so never published (HARMONY §3.1)."""
        from .nemotron_model import MODEL_TAG
        from .worker_diarization import PARAMS

        return dict(
            runs=self.runs,
            state=window_state(
                model=MODEL_TAG,
                params=PARAMS,
                turns_digest=self._turns_digest.hexdigest(),
                turn_count=self.turn_count,
            ),
        )

    def close(self) -> None:
        self._pending.clear()
        self._close_extractor()


def _remembers(model) -> bool:
    return getattr(model, "remembers_speakers", False) is True


def _speaker_extractor(voices):
    from .campplus import SpeakerExtractor

    return SpeakerExtractor(voices["modelPath"], voices["runtimePath"])
