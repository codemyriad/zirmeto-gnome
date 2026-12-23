# SPDX-License-Identifier: GPL-3.0-or-later
"""S-11 hand-authored shared vectors, byte pins, ABI and long derived IDs."""

import hashlib
import json
import random
import struct
import time
import wave
from pathlib import Path

import pytest

from zirmeto import diarization as d
from zirmeto.library_schema import valid
from zirmeto.meeting_store import read_metadata
from zirmeto.recording_session import RecordingSession
from zirmeto.strings import text

HERE = Path(__file__).parent / "ux/diarization"
CASES = json.loads((HERE / "assign-vectors.json").read_bytes())["cases"]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_shared_assignment_case(case, tmp_path):
    operation = case["operation"]
    if operation in ("assign", "applyGroup"):
        native, candidates = d.candidate_ids(case["groupId"], case["words"], case["turns"])
        actual = dict(nativeSpeakers=native, candidateWordSpeakerIds=candidates)
        if case["expected"].get("repeatWithReversedTurns"):
            assert d.candidate_ids(case["groupId"], case["words"], list(reversed(case["turns"]))) == (
                native,
                candidates,
            )
            actual["repeatWithReversedTurns"] = True
        if operation == "applyGroup":
            actual = d.apply_group(case["groupId"], case["words"], case["turns"])
            if "displayOrder" in case["expected"]:
                order = d.speaking_order(case["words"], actual["wordSpeakerIds"])
                actual.update(
                    displayOrder=order,
                    displayNames={s: text("common.speaker.unnamed", n=i + 1) for i, s in enumerate(order)},
                )
    elif operation == "normalize":
        actual = d.normalize_turns(case["rawTurns"], case["durationMs"])
    elif operation == "split":
        actual = d.split_segments(case["segments"], case["groupId"], case["turns"])
    elif operation == "groupTracks":
        actual = d.group_tracks(case["tracks"], origin=case["origin"])
    elif operation == "rejoin":
        np = pytest.importorskip("numpy")
        from zirmeto.diarization_audio import rejoin

        tracks = []
        for index, track in enumerate(case["tracks"]):
            path = tmp_path / f"track-{index}.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, track["sampleRate"], 0, "NONE", ""))
                audio.writeframes(struct.pack("<" + "h" * len(track["pcm"]), *track["pcm"]))
            tracks.append(dict(track, path=str(path)))
        with rejoin(tracks, scratch=tmp_path) as (stream, frames, _sha):
            actual = dict(
                sampleRate=16000,
                samples=np.fromfile(stream, dtype="<f4").tolist(),
                durationMs=frames * 1000 // 16000,
                invokeModel=frames >= 3200,
                turns=[],
            )
    else:
        pytest.fail("Unimplemented shared operation: " + operation)
    assert actual == case["expected"]


def test_shared_snapshot_bytes_and_frozen_voice_assignment():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest
    golden = json.loads((HERE / "golden.json").read_bytes())
    expected = golden["expected"]
    actual = d.apply_group("others", expected["words"], expected["turns"])
    assert actual["wordSpeakerIds"] == [word["speakerId"] for word in expected["words"]]
    assert actual["voiceIds"] == expected["voiceIds"]


def test_approved_long_group_ids_keep_the_required_voice_suffix(tmp_path):
    session = RecordingSession(tmp_path)
    try:
        metadata = read_metadata(session.directory)
        group = "track-" + "x" * 194
        words = [dict(startMs=10, endMs=90, text="one"), dict(startMs=110, endMs=190, text="two")]
        turns = [dict(startMs=0, endMs=100, speaker=0), dict(startMs=100, endMs=200, speaker=1)]
        result = d.apply_group(group, words, turns)
        assert result["voiceIds"] == [group + "~1", group + "~2"]
        metadata["speakers"] = [
            dict(id=s, name=None, provenance="unnamed", colourIndex=i) for i, s in enumerate(result["voiceIds"])
        ]
        assert valid(metadata)
        metadata["speakers"][0]["id"] = "x" * 256
        assert valid(metadata)
        metadata["speakers"][0]["id"] += "x"
        assert not valid(metadata)
    finally:
        session.finish()


@pytest.mark.parametrize(
    "silent_fields", [{"sourceTrackId": "second"}, {"sourceTrackId": "first", "labelSource": "dom"}]
)
def test_silent_remote_counts_in_layout_and_keeps_its_participant_label(silent_fields):
    tracks = [
        dict(id="speech", kind="remote", sourceTrackId="first"),
        dict(id="quiet", kind="remote", silent=True, **silent_fields),
    ]
    assert d.group_tracks(tracks) == [dict(id="track-first", tracks=["speech"], eligible=False, durationMs=0)]


def test_nearest_turn_after_an_interruption_or_a_tie():
    turns = [
        dict(startMs=0, endMs=500, speaker=2),
        dict(startMs=90, endMs=500, speaker=0),
        dict(startMs=150, endMs=200, speaker=1),
        dict(startMs=700, endMs=800, speaker=3),
    ]
    words = [
        dict(startMs=800, endMs=850),
        dict(startMs=190, endMs=210),
        dict(startMs=590, endMs=610),
        dict(startMs=601, endMs=601),
        dict(startMs=500, endMs=700),
        dict(startMs=0, endMs=0),
    ]
    assert d.assign_words(words, turns) == [3, 2, 2, 3, 2, 2]


def test_indexed_assignment_matches_all_turns_scan():
    def full_scan(word, turns):
        totals = {}
        start, end = word["startMs"], word["endMs"]
        for turn in turns:
            overlap = min(end, turn["endMs"]) - max(start, turn["startMs"])
            if overlap > 0:
                speaker = turn["speaker"]
                totals[speaker] = totals.get(speaker, 0) + overlap
        if totals:
            return max(totals, key=totals.get)
        return min(turns, key=lambda t: max(t["startMs"] - end, start - t["endMs"], 0))["speaker"]

    rng = random.Random(1673)
    for _ in range(200):
        turns = [
            dict(startMs=start, endMs=start + rng.randrange(1, 21), speaker=rng.randrange(4))
            for start in rng.choices(range(100), k=rng.randrange(1, 30))
        ]
        # Deliberately unsorted, including point words and reversed timestamps.
        words = [dict(startMs=start, endMs=start + rng.randrange(-1, 10)) for start in rng.choices(range(130), k=40)]
        union = d.union_turns(turns)
        assert d.assign_words(words, turns) == [full_scan(word, union) for word in words]


@pytest.mark.parametrize("monologue", [False, True])
def test_eleven_hours_with_alternating_speakers_or_a_long_monologue(monologue):
    duration = 11 * 60 * 60 * 1000
    words = [dict(startMs=t, endMs=t + 280) for t in range(0, duration, 400)]
    if monologue:
        # A long turn overlaps every word. A short interjection every ten
        # seconds must not be revisited for the rest of the meeting.
        turns = [dict(startMs=0, endMs=duration, speaker=0)]
        turns.extend(dict(startMs=t + 80, endMs=t + 600, speaker=1) for t in range(0, duration, 10000))
        expected = [0] * len(words)
    else:
        turns = [dict(startMs=t, endMs=t + 10000, speaker=t // 10000 % 2) for t in range(0, duration, 10000)]
        expected = [i // 25 % 2 for i in range(len(words))]
    started = time.thread_time()
    labels = d.assign_words(words, turns)
    elapsed = time.thread_time() - started
    assert labels == expected
    # Generous CPU limit for 99,000 words and about 4,000 turns. A full
    # scan would visit nearly 400 million pairs even for alternating voices.
    assert elapsed < 3.0
