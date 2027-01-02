# SPDX-License-Identifier: GPL-3.0-or-later
"""D-1283: the partial transcript that grows while a meeting records.

The session follower (D-1121) recognises each speech segment of the capture
while it records and caches the raw recogniser output. This keeps what the
recording view shows of it: one line per segment, at its session time, in
session order, until Stop's transcription publishes the real transcript.
D130: while that first transcription runs, it adds the words not shown yet: all
of them when nothing was recognised while recording (`JobLines`).

It is a preview, never a file: placement, presence filtering, speakers and
voices all run after Stop on the one codepath that writes transcript.json.
D118 (D-1368) adds who speaks: each line keeps its track (Tier 1 labels) and
the recording keeps its live speaker turns and names (live_speakers.LiveSpeakers,
Tier 2), which a reader takes as an immutable snapshot whenever they change.

Pure and gi-free. Appends are O(log n) to locate plus the list insert (segments
almost always arrive at the end); readers take only what arrived since their
last read, so an 11-hour recording never makes the UI rebuild what it has.
"""

from __future__ import annotations

import heapq
import itertools
import threading
import time
from bisect import bisect_right, insort
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from .live_speakers import LiveSpeakers
from .transcript import join_display

# Recordings whose live transcript is kept at once (live, then saving, then
# transcribing); older ones are dropped first.
MAX_RECORDINGS = 4
_SERIALS = itertools.count(1)


@dataclass(frozen=True, order=True)
class LiveSegment:
    session_ms: int
    track: str
    key: str = field(compare=False)
    kind: str = field(compare=False, default="")
    text: str = field(compare=False, default="")
    # D118: length of the recognised audio and the participant name its track carries.
    duration_ms: int = field(compare=False, default=0)
    name: str = field(compare=False, default="")


def segment_text(entry) -> str:
    """The display text of one cache entry: its text, else its words joined; never None."""
    if not isinstance(entry, dict):
        return ""
    value = entry.get("text")
    if isinstance(value, str) and value.strip():
        return " ".join(value.split())
    words = entry.get("relativeWords")
    if isinstance(words, list):
        return " ".join(
            " ".join(word["text"].split())
            for word in words
            if isinstance(word, dict) and isinstance(word.get("text"), str) and word["text"].strip()
        )
    return ""


class LiveTranscript:
    """Segments of one recording in session order, plus their arrival order for readers."""

    def __init__(self):
        self.serial = next(_SERIALS)
        self.segments: list[LiveSegment] = []
        self.arrivals: list[LiveSegment] = []
        self._keys: set[tuple[str, str, int]] = set()
        self.speakers = LiveSpeakers()

    def add(self, segment: LiveSegment) -> bool:
        # A cache key identifies the audio. The same audio can play again at a different time.
        identity = (segment.track, segment.key, segment.session_ms)
        if identity in self._keys or not segment.text:
            return False
        self._keys.add(identity)
        position = bisect_right(self.segments, segment)
        self.segments.insert(position, segment)
        self.arrivals.append(segment)
        return True


class LiveTranscripts:
    """Thread-safe live transcripts by recording folder (and its aliases)."""

    def __init__(self, max_recordings=MAX_RECORDINGS):
        self._lock = threading.Lock()
        self._by_folder: OrderedDict[Path, LiveTranscript] = OrderedDict()
        self._max = max_recordings

    @staticmethod
    def _key(directory) -> Path:
        return Path(directory).absolute()

    def add(self, aliases, segment: LiveSegment) -> bool:
        """Add *segment* to the recording known by *aliases*; True when it is new."""
        keys = [self._key(alias) for alias in aliases]
        if not keys:
            return False
        with self._lock:
            return self._transcript_locked(keys).add(segment)

    def _transcript_locked(self, keys) -> LiveTranscript:
        transcript = next((self._by_folder[key] for key in keys if key in self._by_folder), None)
        if transcript is None:
            transcript = LiveTranscript()
        for key in keys:
            self._by_folder[key] = transcript
            self._by_folder.move_to_end(key)
        self._trim_locked()
        return transcript

    def add_speaker_turns(self, aliases, track: str, turns, *, generation=None, start=0) -> bool:
        """D118 Tier 2: live speaker turns ([start_ms, end_ms, live id]) of *track*; True when any is new."""
        keys = [self._key(alias) for alias in aliases]
        if not keys or not isinstance(track, str) or not isinstance(turns, list):
            return False
        with self._lock:
            return self._transcript_locked(keys).speakers.add_turns(track, turns, generation=generation, start=start)

    def add_voice_print(self, aliases, track: str, live: int, embedding, *, generation=None) -> dict | None:
        """D118: keep a live CAM++ print for a joint match within its source."""
        keys = [self._key(alias) for alias in aliases]
        if not keys:
            return None
        with self._lock:
            return self._transcript_locked(keys).speakers.add_print(track, live, embedding, generation=generation)

    def name_speakers(self, aliases, assigned, *, generation=None) -> bool:
        """D118: the automatic saved-voice matches of the recording's prints; lines read them in place."""
        keys = [self._key(alias) for alias in aliases]
        if not keys:
            return False
        with self._lock:
            return self._transcript_locked(keys).speakers.set_voice_names(assigned, generation=generation)

    def speakers(self, directory, revision=None):
        """A snapshot of the live speakers of *directory*, or None when *revision* is still current."""
        with self._lock:
            transcript = self._by_folder.get(self._key(directory))
            if transcript is None:
                return None
            speakers = transcript.speakers
            if revision is not None and revision == (transcript.serial, speakers.revision):
                return None
            return transcript.serial, speakers.snapshot()

    def link(self, aliases) -> None:
        """Make every name in *aliases* reach the live transcript any of them has (a job's aliases)."""
        keys = [self._key(alias) for alias in aliases]
        with self._lock:
            transcript = next((self._by_folder[key] for key in keys if key in self._by_folder), None)
            if transcript is not None:
                for key in keys:
                    self._by_folder[key] = transcript

    def _trim_locked(self) -> None:
        distinct = list(dict.fromkeys(id(value) for value in self._by_folder.values()))
        drop = set(distinct[: max(0, len(distinct) - self._max)])
        if drop:
            for key in [key for key, value in self._by_folder.items() if id(value) in drop]:
                del self._by_folder[key]

    def since(
        self, directory, cursor=None, limit: int | None = None
    ) -> tuple[tuple[LiveSegment, ...], tuple[int, int], bool]:
        """Segments that arrived after *cursor*, the cursor to pass next time, and whether
        the reader must start over (first read, or a different transcript now).

        With *limit*, a reader starting over gets only the newest *limit* segments in
        session order, and a later read at most the *limit* newest of what arrived, so
        opening an 11-hour recording costs *limit* segments, not the meeting.
        """
        serial, seen = cursor if cursor is not None else (0, 0)
        with self._lock:
            transcript = self._by_folder.get(self._key(directory))
            if transcript is None:
                return (), (0, 0), serial != 0
            reset = transcript.serial != serial
            next_cursor = (transcript.serial, len(transcript.arrivals))
            if reset and limit is not None:
                return tuple(transcript.segments[-limit:] if limit > 0 else ()), next_cursor, True
            arrived = transcript.arrivals[0 if reset else seen :]
        if limit is not None and len(arrived) > limit:
            arrived = sorted(heapq.nlargest(limit, arrived)) if limit > 0 else []
        return tuple(arrived), next_cursor, reset

    def has(self, directory) -> bool:
        with self._lock:
            transcript = self._by_folder.get(self._key(directory))
            return bool(transcript and transcript.segments)

    def clear(self, *directories) -> None:
        keys = {self._key(directory) for directory in directories}
        with self._lock:
            doomed = {id(self._by_folder[key]) for key in keys if key in self._by_folder}
            for key in [key for key, value in self._by_folder.items() if id(value) in doomed]:
                del self._by_folder[key]


class JobLines:
    """D130: shows the words of a meeting's first transcription as the job recognises them.

    Lines the recording already showed stay as they are. A word inside one of them,
    on the same track, is the same speech, so the job adds only the words between them.
    After a short loss of audio the capture can correct its clock when a file ends, which
    moves words later than the line that shows them. So the last words of a line also count
    as shown just after it, but only those that the job has not found inside it.

    Lines are shown at most once a second. Those at the end move none. A job
    recognises one track after another, so a second track's lines go between those on
    screen, and a reader rebuilds every line after the earliest new one. They wait
    until a second has passed since the last such update for every `MOVED_PER_SECOND`
    lines they move, so this work grows with the time the job takes, never with the
    square of the transcript.
    """

    MOVED_PER_SECOND = 50
    # The most a corrected clock moves a word: 1 % of capture_clock.END_LINE_S.
    CLOCK_MS = 2000

    def __init__(self, live, directory, aliases, changed, *, clock=time.monotonic):
        self._live, self._aliases, self._changed, self._clock = live, aliases, changed, clock
        self._between: list[LiveSegment] = []
        self._after: list[LiveSegment] = []
        self._looked = None
        self._moved = clock()
        self._count = 0
        shown = sorted(live.since(directory)[0])
        self._starts = [line.session_ms for line in shown]
        # Per track: the starts of the recording's lines, the latest end up to each, their texts
        # without spaces, and how many characters of each the job has not found yet.
        self._recorded: dict[str, tuple[list[int], list[int], list[str], list[int]]] = {}
        for line in shown:
            starts, ends, texts, left = self._recorded.setdefault(line.track, ([], [], [], []))
            starts.append(line.session_ms)
            ends.append(max(line.session_ms + max(0, line.duration_ms), ends[-1] if ends else 0))
            texts.append("".join(line.text.split()))
            left.append(len(texts[-1]))

    def _gap(self, track, word) -> int | None:
        """Which gap between the recording's lines on this track the word is in; None inside a line."""
        starts, ends, _, left = self._recorded.get(track, ((), (), (), ()))
        middle = (word["startMs"] + word["endMs"]) / 2
        index = bisect_right(starts, middle)
        if not index or middle > ends[index - 1]:
            return index
        left[index - 1] -= len("".join(word["text"].split()))
        return None

    def _not_shown(self, track, gap, words) -> list[dict]:
        """The words of a gap without those that end the line before it and were not found inside it."""
        if not gap:
            return words
        _, ends, texts, left = self._recorded[track]
        end, text = ends[gap - 1], texts[gap - 1]
        moved, count, found = "", 0, 0
        for number, word in enumerate(words, 1):
            moved += "".join(word["text"].split())
            if len(moved) > left[gap - 1] or (word["startMs"] + word["endMs"]) / 2 > end + self.CLOCK_MS:
                break
            if text.endswith(moved):
                count, found = number, len(moved)
        left[gap - 1] -= found
        return words[count:]

    def add(self, words, track: str, kind: str, name: str = "") -> None:
        # One result can span lines already shown. Its words on each side are separate lines.
        gaps: dict[int, list[dict]] = {}
        for word in words:
            gap = self._gap(track, word)
            if gap is not None:
                gaps.setdefault(gap, []).append(word)
        for gap, found in gaps.items():
            missing = self._not_shown(track, gap, found)
            if not missing:
                continue
            start = min(word["startMs"] for word in missing)
            duration = max(word["endMs"] for word in missing) - start
            self._count += 1
            text = join_display([word["text"] for word in missing])
            waiting = self._between if self._starts and start < self._starts[-1] else self._after
            waiting.append(LiveSegment(start, track, f"job:{self._count}", kind, text, duration, name))
        self.show()

    def show(self) -> None:
        """Show the waiting lines that are due."""
        if not self._between and not self._after:
            return
        now = self._clock()
        if self._looked is not None and now - self._looked < 1:
            return
        self._looked = now
        if self._between:
            moved = len(self._starts) - bisect_right(self._starts, min(self._between).session_ms)
            if moved <= self.MOVED_PER_SECOND * (now - self._moved):
                self._moved = now
                self._release(self._between)
        self._release(self._after)

    def finish(self) -> None:
        """Show every waiting line."""
        self._release(self._between)
        self._release(self._after)

    def _release(self, waiting) -> None:
        if not waiting:
            return
        aliases = self._aliases()
        for line in waiting:
            self._live.add(aliases, line)
            insort(self._starts, line.session_ms)
        waiting.clear()
        self._changed()
