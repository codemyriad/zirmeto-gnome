# SPDX-License-Identifier: GPL-3.0-or-later
"""D130: the uncapped recording projection, independent of GTK and the capture clock."""

import itertools
import time
import timeit
from statistics import median
from types import SimpleNamespace

import pytest

from zirmeto.i18n import using_language
from zirmeto.live_reading import LiveReading
from zirmeto.live_transcript import JobLines, LiveSegment, LiveTranscripts
from zirmeto.meeting_text import FollowRows, find_in_reading, live_markup, set_match_active
from zirmeto.portable import Word
from zirmeto.strings import text
from zirmeto.tokens import speaker_slot
from zirmeto.transcript import Turn

MEETING = SimpleNamespace(background_speakers=frozenset())
DIRECTORY = "recording"


def source():
    store = LiveTranscripts()
    return SimpleNamespace(store=store, live_since=store.since, live_speakers=store.speakers)


def add(queue, start, words, *, track="system", duration=1000):
    segment = LiveSegment(start, track, f"{start}:{track}", track, words, duration)
    assert queue.store.add([DIRECTORY], segment)


def test_published_scroll_anchor_uses_nearby_speech_across_gaps_without_changing_playback():
    # Display order need not match chronology.
    rows = FollowRows(
        [
            Turn(0, "a", [Word("a", 2200, 2800, "Later")], 0, 2200, 2800),
            Turn(1, "b", [Word("b", 100, 800, "Earlier")], 1, 100, 800),
        ]
    )
    assert [rows.anchor_at(ms) for ms in (0, 100, 800, 900, 2000, 2200, 2800)] == [1, 1, 1, 1, 0, 0, 0]
    assert all(rows.at(ms) == -1 for ms in (0, 800, 900, 2000, 2800))
    assert FollowRows(()).anchor_at(50) == -1


def test_late_track_and_overlap_use_the_earliest_covering_turn_without_filling_gaps():
    queue = source()
    add(queue, 0, "One", duration=6000)
    add(queue, 7000, "Three")
    before, common = LiveReading().read(queue, DIRECTORY, "en")
    assert common == 0
    add(queue, 3000, "Two", track="microphone")
    add(queue, 6000, "!", duration=0)
    after, common = before.read(queue, DIRECTORY, "en")
    assert common == 1 and after.turns[0] is before.turns[0]
    assert [turn.text for turn in after.turns] == ["One", "Two", "!", "Three"]
    assert [turn.index for turn in after.turns] == list(range(4))
    assert [after.row_at(ms) for ms in (-1, 0, 3000, 5999, 6000, 6999, 7000, 8000)] == [
        None,
        0,
        0,
        0,
        None,
        None,
        3,
        None,
    ]
    assert after.at(6000) == -1
    assert after.anchor_at(3000) == 1
    assert after.anchor_at(6000) == 2
    assert after.anchor_at(7000) == 3
    unchanged, common = after.read(queue, DIRECTORY, "en")
    assert unchanged is after and common == 4
    queue.store.clear(DIRECTORY)
    cleared, common = after.read(queue, DIRECTORY, "en")
    assert common == 0 and not cleared.turns and not cleared.labels and not cleared.speakers
    assert cleared.anchor_at(0) == -1
    add(queue, 0, "New session")
    restarted, common = after.read(queue, DIRECTORY, "en")
    assert common == 0 and len(restarted.turns) == 1 and restarted.turns[0].text == "New session"


def test_relabelling_changes_neither_the_transcript_nor_its_searchable_words():
    queue = source()
    add(queue, 0, "Budget < 5 & savings")
    add(queue, 1000, "Go", track="microphone")
    initial, _ = LiveReading().read(queue, DIRECTORY, "en")
    assert [s.name for s in initial.labels] == ["Others", "You"]
    assert queue.store.add_speaker_turns([DIRECTORY], "system", [[0, 1000, 1]])
    provisional, common = initial.read(queue, DIRECTORY, "en")
    assert common == 2 and provisional.turns is initial.turns
    assert provisional.labels[0].name == "Speaker 2" and speaker_slot(provisional.labels[0]) == 0
    assert queue.store.name_speakers([DIRECTORY], {("system", 1): ("Alex", "voice")})
    named, common = provisional.read(queue, DIRECTORY, "en")
    assert named.turns is initial.turns and common == 2
    assert named.labels[0].name == "Alex" and speaker_slot(named.labels[0]) != 0
    translated, _ = named.read(queue, DIRECTORY, "it")
    with using_language("it"):
        assert [s.name for s in translated.labels] == ["Alex", text("live.speaker.you")]
    assert translated.turns is initial.turns and named.labels[1].name == "You"
    assert not find_in_reading(named.turns, "Alex", MEETING)[0]
    matches, index, highlights = find_in_reading(named.turns, "< 5 &", MEETING)
    assert index == 0 and len(matches) == 1
    markup = live_markup(named.turns[0], dark=False, row_highlights=highlights[0])
    assert "&lt; 5 &amp;" in markup and 'underline="single"' in markup and "href=" not in markup
    assert "href=" not in live_markup(named.turns[1], dark=True)


def test_incremental_find_keeps_the_selected_hit_after_an_earlier_segment_arrives():
    queue = source()
    add(queue, 0, "One")
    add(queue, 3000, "One again")
    before, _ = LiveReading().read(queue, DIRECTORY, "en")
    hits, _, highlights = find_in_reading(before.turns, "one", MEETING)
    original = highlights[0]
    set_match_active(highlights, hits[0], False)
    set_match_active(highlights, hits[1], True)
    assert highlights[0] != original and highlights[1][(1, -1)][0] == ((0, 3, True),)
    add(queue, 2000, "One more", track="microphone")
    after, common = before.read(queue, DIRECTORY, "en")
    hits, index, highlights = find_in_reading(after.turns, "one", MEETING, hits, 1, common=common)
    assert [hit.start_ms for hit in hits] == [0, 2000, 3000] and index == 2
    assert highlights[2][(2, -1)][0] == ((0, 3, True),)


def test_eleven_hours_are_searchable_with_near_linear_worker_cost():
    def project(count):
        queue = source()
        for i in range(count):
            add(queue, i * 4000, f"Turn {i} has ten words about the upcoming budget review.")

        def read_and_find():
            reading, _ = LiveReading().read(queue, DIRECTORY, "en")
            hits, _, highlights = find_in_reading(reading.turns, "budget review", MEETING)
            assert len(reading.turns) == len(hits) == len(highlights) == count
            assert hits[0].start_ms == 0 and hits[-1].start_ms == (count - 1) * 4000

        # A full-suite run can charge one sample for collecting objects left by
        # thousands of other tests. timeit suspends cyclic GC only during each
        # sample. Each pass still projects and searches the entire history.
        samples = timeit.repeat(read_and_find, timer=time.thread_time, number=1, repeat=3)
        reading, _ = LiveReading().read(queue, DIRECTORY, "en")
        add(queue, count * 4000, "Newest")
        updated, common = reading.read(queue, DIRECTORY, "en")
        assert common == count and updated.turns[-2] is reading.turns[-1]
        return samples

    # Doubling the history should cost about 2x. A quadratic scan costs 4x.
    small = project(5000)
    large = project(10000)
    assert median(large) < 3.5 * median(small), (small, large)


def timed(start, *values, length=200):
    return [
        dict(startMs=start + i * length, endMs=start + (i + 1) * length, text=value) for i, value in enumerate(values)
    ]


def job_lines(queue, now, changed=lambda: None):
    return JobLines(queue.store, DIRECTORY, lambda: {DIRECTORY}, changed, clock=lambda: now[0])


def test_the_job_adds_only_what_the_recording_did_not_show():
    queue = source()
    add(queue, 0, "Shall we start?", track="me", duration=1000)
    add(queue, 5000, "Yes.", track="others", duration=1000)
    before, _ = LiveReading().read(queue, DIRECTORY, "en")
    job = job_lines(queue, [0])
    # The same speech, recognised again: nothing is added, moved or shown twice.
    job.add(timed(0, "Shall", "we", "start?"), "me", "microphone")
    same, common = before.read(queue, DIRECTORY, "en")
    assert same is before and common == 2
    # Another track may speak at the same moment, and a segment may start inside a shown line.
    job.add(timed(5000, "Go", "on"), "me", "microphone")
    job.add(timed(5600, "Yes.", "I", "agree"), "others", "system")
    job.finish()
    after, common = before.read(queue, DIRECTORY, "en")
    assert [turn.text for turn in after.turns] == ["Shall we start?", "Go on", "Yes.", "agree"]
    assert after.turns[0] is before.turns[0] and [turn.start_ms for turn in after.turns] == [0, 5000, 5000, 6000]


@pytest.mark.parametrize("repeated", [True, False])
def test_words_on_both_sides_of_a_shown_line_stay_in_order(repeated):
    queue = source()
    add(queue, 1000, "not", track="me", duration=400)
    add(queue, 3000, "this", track="me", duration=400)
    add(queue, 2100, "Hm.", track="others", duration=100)  # Another track's line splits nothing.
    job = job_lines(queue, [0])
    words = {500: "do", 1050: "not", 2000: "approve", 2400: "of", 3050: "this", 4000: "today"}
    if not repeated:
        del words[1050], words[3050]
    job.add([dict(startMs=at, endMs=at + 300, text=text) for at, text in words.items()], "me", "microphone")
    job.finish()
    reading, _ = LiveReading().read(queue, DIRECTORY, "en")
    assert [(turn.start_ms, turn.end_ms, turn.text) for turn in reading.turns if turn.speaker == "me"] == [
        (500, 800, "do"),
        (1000, 1400, "not"),
        (2000, 2700, "approve of"),
        (3000, 3400, "this"),
        (4000, 4300, "today"),
    ]


def test_repeated_audio_appears_at_each_position_and_stays_through_stop():
    queue = source()
    later = LiveSegment(5000, "system", "same audio", "system", "Again.", 700)
    earlier = LiveSegment(1000, "system", later.key, "system", later.text, 700)
    other = LiveSegment(1000, "microphone", later.key, "microphone", later.text, 700)
    assert queue.store.add([DIRECTORY], later)
    first, _ = LiveReading().read(queue, DIRECTORY, "en")
    assert [turn.start_ms for turn in first.turns] == [5000]

    assert queue.store.add([DIRECTORY], earlier)
    assert queue.store.add([DIRECTORY], other)
    queue.store.link([DIRECTORY, "published"])
    for line in (earlier, other, later):
        assert not queue.store.add(["published"], line)
    preview, common = first.read(queue, "published", "en")
    assert common == 0
    assert [(row.start_ms, row.speaker, row.text) for row in preview.turns] == [
        (1000, "microphone", "Again."),
        (1000, "system", "Again."),
        (5000, "system", "Again."),
    ]
    assert preview.row_at(5100) == 2

    job = job_lines(queue, [0])
    for line in (earlier, other, later):
        job.add(timed(line.session_ms, line.text), line.track, line.kind)
    job.finish()
    after, common = preview.read(queue, "published", "en")
    assert after is preview and common == 3


def test_words_that_a_corrected_clock_moved_past_their_line_are_not_shown_twice():
    queue = source()
    add(queue, 1000, "Is it done?", track="me", duration=1200)
    add(queue, 5000, "No.", track="me", duration=900)
    add(queue, 9000, "No.", track="me", duration=900)
    add(queue, 13000, "\u4eca\u65e5\u306f", track="me", duration=600)
    job = job_lines(queue, [0])
    job.add(timed(1750, "Is", "it", "done?", "Almost."), "me", "microphone")
    job.add(timed(5900, "No.", "No."), "me", "microphone")  # The line shows one of them.
    # Found where it was shown, so the same word soon after it is a new one.
    job.add(timed(9000, "No."), "me", "microphone")
    job.add(timed(10000, "No."), "me", "microphone")
    job.add(timed(13300, "\u4eca\u65e5", "\u306f"), "me", "microphone")
    job.finish()
    lines = [(line.session_ms, line.text) for line in sorted(queue.store.since(DIRECTORY)[0])]
    assert lines == [
        (1000, "Is it done?"),
        (2350, "Almost."),
        (5000, "No."),
        (6100, "No."),
        (9000, "No."),
        (10000, "No."),
        (13000, "\u4eca\u65e5\u306f"),
    ]


def test_job_lines_coalesce_until_due_and_name_the_voice_of_a_file():
    queue = source()
    now, changes = [0.0], []
    job = job_lines(queue, now, lambda: changes.append(now[0]))
    for start in (0, 1000, 2000):
        job.add(timed(start, "\u4eca\u65e5", "\u306f"), "received", "original")
    assert changes == [0.0]  # The first words at once, then at most one update a second.
    now[0] = 1.0
    job.show()  # A worker message without words is enough.
    assert changes == [0.0, 1.0]
    job.finish()
    assert changes == [0.0, 1.0]
    reading, _ = LiveReading().read(queue, DIRECTORY, "en")
    assert [turn.text for turn in reading.turns] == ["\u4eca\u65e5\u306f"] * 3
    assert [(s.id, s.name, s.provenance) for s in reading.speakers] == [("track-original", "Speaker 1", "unnamed")]


def test_a_line_between_shown_ones_does_not_hold_back_the_end():
    queue = source()
    for i in range(1, 2001):
        add(queue, i * 8000, "Shown", track="me")
    now, updates = [0], []
    job = job_lines(queue, now, lambda: updates.append(now[0]))
    job.add(timed(0, "Early"), "me", "microphone")
    for second in range(1, 41):
        now[0] = second
        job.add(timed((2000 + second) * 8000, "End"), "me", "microphone")
        reading, _ = LiveReading().read(queue, DIRECTORY, "en")
        assert reading.turns[-1].start_ms == (2000 + second) * 8000
        # The early line moves at least 2,000 lines, so it is not due before 40 seconds.
        assert reading.turns[0].text == "Shown"
    now[0] = 41
    job.show()
    reading, _ = LiveReading().read(queue, DIRECTORY, "en")
    assert reading.turns[0].text == "Early" and len(reading.turns) == 2041
    assert updates == list(range(1, 42))


def test_a_hundred_thousand_words_over_two_tracks_rebuild_a_bounded_number_of_lines():
    # The second track goes between all lines of the first: a refresh per segment would
    # rebuild about 12.5 million lines in total.
    queue = source()
    segments, words = 10000, 10
    now, updates = [0], []
    reading, rebuilt = LiveReading(), 0

    def changed():
        nonlocal reading, rebuilt
        reading, common = reading.read(queue, DIRECTORY, "en")
        rebuilt += len(reading.turns) - common
        updates.append(now[0])

    job = job_lines(queue, now, changed)
    for track, kind in (("me", "microphone"), ("others", "system")):
        for i in range(segments // 2):
            now[0] += 1
            job.add(timed(i * 8000, *["word"] * words), track, kind)
    # The first track, all at the end, shows every segment at once.
    assert updates[: segments // 2] == list(range(1, segments // 2 + 1))
    # The second also grows while the job runs: no wait is longer than moving the whole first track.
    waits = [after - before for before, after in itertools.pairwise(updates[segments // 2 - 1 :] + [now[0]])]
    assert max(waits) <= segments // 2 // JobLines.MOVED_PER_SECOND + 1
    assert len(reading.turns) > segments * 0.95
    job.finish()
    assert len(reading.turns) == segments and sum(len(t.text.split()) for t in reading.turns) == segments * words
    assert [turn.index for turn in reading.turns] == list(range(segments))
    assert rebuilt <= segments + JobLines.MOVED_PER_SECOND * now[0]
