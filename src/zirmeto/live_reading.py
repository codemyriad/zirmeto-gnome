# SPDX-License-Identifier: GPL-3.0-or-later
"""D130: project the capture preview onto the ordinary virtualised reading surface.

Only the worker reads the live store and builds snapshots. A segment is one
verbatim display item, with its real audio interval, never invented word times.
Keep speaker labels separate from turns so a voice match changes neither the
row identity nor a selection. Nothing here is written to the meeting.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from .i18n import using_language
from .library import LibrarySpeaker
from .live_speakers import LiveSpeakersSnapshot, speaker_label
from .live_transcript import LiveSegment
from .portable import Word
from .transcript import Turn


@dataclass(slots=True, kw_only=True)
class LiveTurn(Turn):
    segment: LiveSegment

    @classmethod
    def from_segment(cls, index, segment):
        start = segment.session_ms
        end = start + max(0, segment.duration_ms)
        word = Word(segment.track, start, end, segment.text, text_is_stored=True)
        return cls(index, segment.track, [word], index, start, end, display=(segment.text,), segment=segment)


@dataclass(frozen=True)
class LiveReading:
    cursor: tuple = (0, 0)
    voices: LiveSpeakersSnapshot | None = None
    language: str = ""
    turns: tuple = ()
    labels: tuple = ()
    speakers: tuple = ()
    ends: tuple = ()

    def at(self, position):
        row = self.row_at(position)
        return row if row is not None else -1

    def anchor_at(self, position):
        """A late insertion can move even a silent or overlapping row."""
        index = bisect_left(self.turns, position, key=lambda row: row.start_ms)
        return min(index, len(self.turns) - 1)

    def row_at(self, at_ms):
        """First segment covering a moment, including overlaps, excluding gaps and zero lengths."""
        index = bisect_right(self.ends, at_ms)
        if index < len(self.turns) and self.turns[index].start_ms <= at_ms:
            return index
        return None

    def read(self, source, directory, language):
        """Return the next snapshot and length of its unchanged turn prefix."""
        arrived, cursor, reset = source.live_since(directory, self.cursor)
        revision = (self.cursor[0], self.voices.revision) if self.voices is not None and not reset else None
        get_voices = getattr(source, "live_speakers", None)
        found = get_voices(directory, revision) if get_voices else None
        voices = None if reset else self.voices
        if found is not None and found[0] == cursor[0]:
            voices = found[1]
        if not reset and not arrived and voices is self.voices and language == self.language:
            return self, len(self.turns)

        turns, ends = self.turns, self.ends
        common = len(turns)
        if reset or arrived:
            # Late arrivals from another track only invalidate the suffix they interrupt.
            segments = sorted(arrived)
            common = 0 if reset else bisect_right(turns, segments[0], key=lambda row: row.segment)
            if not reset and common < len(turns):
                segments = sorted([row.segment for row in turns[common:]] + segments)
            added = tuple(LiveTurn.from_segment(i, s) for i, s in enumerate(segments, common))
            turns = turns[:common] + added
            latest = ends[common - 1] if common else 0
            suffix = []
            for row in added:
                latest = max(latest, row.end_ms)
                suffix.append(latest)
            ends = ends[:common] + tuple(suffix)

        append_only = common == len(self.turns) and voices is self.voices and language == self.language
        speakers = {s.id: s for s in self.speakers} if append_only else {}
        labels = []
        with using_language(language):
            for row in turns[common if append_only else 0 :]:
                label = speaker_label(row.segment, voices)
                if label.key not in speakers:
                    provenance = "unnamed" if label.provisional else "recognised" if label.recognised else "source"
                    speakers[label.key] = LibrarySpeaker(label.key, label.text, provenance, row.start_ms, len(speakers))
                labels.append(speakers[label.key])
        labels = (self.labels if append_only else ()) + tuple(labels)
        return LiveReading(cursor, voices, language, turns, labels, tuple(speakers.values()), ends), common
