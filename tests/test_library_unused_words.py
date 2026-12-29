# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: E402 - runtime-dependent fixtures follow explicit dependency checks.
"""A published meeting's words come from its file, so its folder's transcript.json is not read."""

import hashlib
import json
from dataclasses import fields

import pytest

pytest.importorskip("numpy")
gi = pytest.importorskip("gi")
try:
    gi.require_version("Gst", "1.0")
except ValueError:
    pytest.skip("Real publication tests require GStreamer", allow_module_level=True)

from library_v2_support import simple_session

from zirmeto import library, portable
from zirmeto.library import LibraryScanner
from zirmeto.library_v2 import finalize
from zirmeto.meeting_store import update_metadata
from zirmeto.transcription import REFERENCE


@pytest.fixture
def reads(monkeypatch):
    """The transcript.json bodies read."""
    found = []
    original = library._sidecar_words

    def counted(body):
        found.append(body)
        return original(body)

    monkeypatch.setattr(library, "_sidecar_words", counted)
    return found


def write_down(directory):
    items = [dict(speaker="a", startMs=0, endMs=90, text="Folder words")]
    summary = dict(
        markdown="A summary",
        modelId="test",
        promptVersion="1",
        generatedAtUtc="2026-10-30T17:02:41Z",
        transcriptDigest=hashlib.sha256(b"Speaker 1: Folder words").hexdigest(),
    )
    body = dict(format=portable.WORDS_FORMAT, items=items)
    update_metadata(directory, transcript=dict(status="done", reference=REFERENCE), transcript_body=body)
    (directory / "transcript.json").write_text(json.dumps(body))  # As a finished job leaves it.
    path = directory / "meeting.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), summary=summary)))


@pytest.fixture
def published(tmp_path):
    sid, directory = simple_session(tmp_path, 0.1)
    file = tmp_path / finalize.finalize(tmp_path, sid).name
    write_down(directory)
    return tmp_path, directory, file


def everything(meeting):
    """All fields, also those that == leaves out."""
    return {field.name: getattr(meeting, field.name) for field in fields(meeting)}


def row_with_all_words_read(root, directory, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(LibraryScanner, "_words_unused", lambda *_: False, raising=False)
        return everything(LibraryScanner(root).scan_meeting(directory))


def set_status(directory, status):
    path = directory / "meeting.json"
    value = json.loads(path.read_text())
    value["transcript"]["status"] = status
    value["error"] = dict(id="transcribe-failed", action="Try again") if status == "failed" else None
    path.write_text(json.dumps(value))


@pytest.mark.parametrize("status", ["done", "queued", "running", "failed", "none", "damaged"])
def test_published_meeting_never_reads_the_words_of_its_folder(published, reads, monkeypatch, status):
    root, directory, _file = published
    set_status(directory, status)
    scanner = LibraryScanner(root)
    (row,) = scanner.scan().meetings
    assert scanner.scan_meeting(directory) == LibraryScanner(root).scan_meeting(directory) == row
    assert row.published_file and not reads
    assert everything(row) == row_with_all_words_read(root, directory, monkeypatch)


@pytest.mark.parametrize("damage", ["deleted", "broken", "audio changed"])
def test_session_without_a_usable_file_still_reads_its_words(published, reads, monkeypatch, damage):
    root, directory, file = published
    scanner = LibraryScanner(root)
    scanner.scan()
    content = file.read_bytes()
    if damage == "deleted":
        file.unlink()
    else:
        file.write_bytes(b"bad" if damage == "broken" else content[:-1] + bytes([content[-1] ^ 1]))
    for current in (scanner, LibraryScanner(root)):
        reads.clear()
        row = next(m for m in current.scan().meetings if m.directory == directory)
        assert row.published_missing and not row.words and len(reads) <= 1
        assert row.local_summary == "A summary"  # It counts only while it matches the words.
        assert everything(row) == row_with_all_words_read(root, directory, monkeypatch)
        reads.clear()
        assert everything(current.scan_meeting(directory)) == everything(row) and not reads

    file.write_bytes(content)
    row = scanner.scan_meeting(directory)
    assert row.published_file == file and [word.text for word in row.words] == ["Folder words"]


def test_file_removed_during_the_scan(published, monkeypatch):
    root, directory, file = published
    original = LibraryScanner.scan

    def removed_after_the_sessions(self, **kw):
        snapshot = original(self, **kw)
        if not self.include_published:
            file.unlink(missing_ok=True)
        return snapshot

    monkeypatch.setattr(LibraryScanner, "scan", removed_after_the_sessions)
    (row,) = LibraryScanner(root).scan().meetings
    assert row.published_missing and row.local_summary == "A summary"


def test_unfinished_publication_and_a_scan_of_the_sessions_read_the_words(published, reads):
    root, directory, file = published
    (hidden,) = LibraryScanner(directory.parent, include_published=False).scan().meetings
    assert hidden.words and len(reads) == 1

    path = directory / "meeting.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), published=False)))
    reads.clear()
    assert LibraryScanner(root).scan_meeting(directory).published_file == file and len(reads) == 1
    file.unlink()
    assert LibraryScanner(root).scan_meeting(directory).words


def test_unreadable_unused_words_are_not_reported(published):
    root, directory, file = published
    expected = everything(LibraryScanner(root).scan_meeting(directory))
    (directory / "transcript.json").write_text("bad")
    assert everything(LibraryScanner(root).scan_meeting(directory)) == expected
    assert not expected["diagnostics"]
    file.unlink()
    codes = [d.code for d in LibraryScanner(root).scan_meeting(directory).diagnostics]
    assert codes == ["transcript-unreadable", "published-file-missing"]
