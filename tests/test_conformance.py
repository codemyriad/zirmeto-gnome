# SPDX-License-Identifier: GPL-3.0-or-later
"""Run the reader against the format's published conformance vectors.

The vectors and index.json are vendored from zirmeto-format's
spec/conformance/ (CC0-1.0).
"""

import base64
import gzip
import hashlib
import json
from pathlib import Path

import pytest

from zirmeto import portable
from zirmeto.portable import State

HERE = Path(__file__).parent / "conformance"
INDEX = json.loads((HERE / "index.json").read_text())
VECTORS = {v["id"]: v for v in INDEX["vectors"]}

# States a reader that has not looked at the audio can reach on its own.
METADATA_STATES = {State.PLAIN_AUDIO, State.UNKNOWN_FORMAT, State.INVALID, State.UNVERIFIED}


def observe(path: Path):
    meeting = portable.read_meeting(str(path))
    word_counts, unavailable = {}, {}
    for entry in meeting.transcripts:
        try:
            word_counts[entry.id] = len(portable.load_words(meeting, entry.id))
        except portable.ZirmetoError as exc:
            unavailable[entry.id] = exc.code
    check = portable.verify_audio(str(path), meeting)
    return meeting, word_counts, unavailable, check


@pytest.mark.parametrize("vector_id", sorted(VECTORS))
def test_vector(vector_id):
    vector = VECTORS[vector_id]
    expect = vector["expect"]
    meeting, word_counts, unavailable, check = observe(HERE / vector["file"])

    expected = State(expect["state"])
    if expected in (State.OK, State.STALE_AUDIO):
        assert meeting.state == State.UNVERIFIED
        assert check.state == expected
    elif expected == State.UNVERIFIED and expect.get("audioTrust") == "unverified":
        # 011: the tag and the manifest disagree on the digest, so nothing can be verified.
        assert check.state == State.UNVERIFIED
    else:
        assert meeting.state == expected
        if expected == State.UNVERIFIED:
            # The metadata-profile expectation; a full reader may then reach ok.
            assert check.state in (State.UNVERIFIED, State.OK)

    if meeting.state in (State.INVALID, State.UNKNOWN_FORMAT):
        assert meeting.meeting_start is None
    if not meeting.is_readable:
        assert meeting.manifest is None
        return
    if "meetingStart" in expect:
        assert meeting.meeting_start == expect["meetingStart"]
    if "transcriptIds" in expect:
        assert [e.id for e in meeting.transcripts] == expect["transcriptIds"]
    if "defaultTranscriptId" in expect:
        assert meeting.default_transcript_id == expect["defaultTranscriptId"]
    if "wordCounts" in expect:
        word_ids = {e.id for e in meeting.transcripts if e.format == portable.WORDS_FORMAT}
        assert {k: v for k, v in word_counts.items() if k in word_ids} == expect["wordCounts"]
    if "speakerIds" in expect:
        assert [s.id for s in meeting.speakers] == expect["speakerIds"]
    if "audioOpusSha256" in expect and check.sha256:
        assert check.sha256 == expect["audioOpusSha256"]
    for error in expect.get("errors", []):
        if error["code"] == "chunk-missing":
            assert "chunk-missing" in unavailable.values()
    for warning in expect.get("warnings", []):
        if warning["code"] == "tag-manifest-disagreement" and warning["tag"].startswith("CASSINI_TX"):
            assert any(n.tag == warning["tag"] for n in meeting.warnings)


def decode_json(text):
    raw = text.encode()
    tags = {"X_000": base64.urlsafe_b64encode(gzip.compress(raw)).decode()}
    return portable.decode_chunk_set(tags, "X_", 1, sha256=hashlib.sha256(raw).hexdigest(), raw_bytes=len(raw))


@pytest.mark.parametrize(
    "containers, inside, valid",
    [(63, "1", True), (63, "{}", True), (64, "", True), (64, "1", False), (64, "[]", False), (65, "", False)],
)
def test_json_has_at_most_64_levels(containers, inside, valid):
    lists = "[" * containers + inside + "]" * containers
    text = '{"a":' + lists[1:-1] + "}"
    for value in (lists, text):
        if valid:
            assert json.dumps(decode_json(value), separators=(",", ":")) == value
        else:
            with pytest.raises(portable.ZirmetoError, match="nested too deeply") as error:
                decode_json(value)
            assert error.value.code == "json-invalid"


def test_json_names_the_first_repeated_member():
    assert decode_json('{"b":1,"a":{"b":1}}') == {"b": 1, "a": {"b": 1}}
    with pytest.raises(portable.ZirmetoError, match="repeats the member 'b'") as error:
        decode_json('{"x":{"a":1,"b":2,"b":2,"a":1}}')
    assert error.value.code == "json-invalid"


def test_plain_audio_digest_matches_multichunk():
    """002 and 003 share their audio: the digest must not depend on the tags."""
    with open(HERE / "opus/002-plain-audio.opus", "rb") as a, open(HERE / "opus/003-multichunk-v1.opus", "rb") as b:
        plain, multi = portable.compute_audio_digest(a), portable.compute_audio_digest(b)
    assert plain["sha256"] == multi["sha256"] == VECTORS["002-plain-audio"]["expect"]["audioOpusSha256"]


def test_ogg_crc_matches_reference():
    """The page CRC is not zlib's CRC-32; check the fast path against a bitwise one."""

    def slow(data):
        crc = 0
        for byte in data:
            crc ^= byte << 24
            for _ in range(8):
                crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if crc & 0x80000000 else (crc << 1) & 0xFFFFFFFF
        return crc

    for sample in (b"", b"OggS", bytes(range(256)) * 3, bytes(range(255)) * 255):
        expected = slow(sample)
        assert portable.ogg_crc(sample) == expected
        assert portable.ogg_crc(bytearray(sample)) == expected
