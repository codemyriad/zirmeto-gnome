# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: E402 - runtime-dependent fixtures follow explicit dependency checks.
"""LibraryScanner.scan_meeting: the row of a full scan, without reading other meetings' files."""

import os
import shutil
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest

pytest.importorskip("numpy")
gi = pytest.importorskip("gi")
try:
    gi.require_version("Gst", "1.0")
except ValueError:
    pytest.skip("Real publication tests require GStreamer", allow_module_level=True)

from library_v2_support import simple_session
from test_library import capture

from zirmeto import library_v2_index, portable
from zirmeto.library import LibraryScanner
from zirmeto.library_v2 import edit, finalize, journal, xschema
from zirmeto.meeting_store import update_metadata
from zirmeto.portable_writer import MANIFEST_MIME, chunk_set


def rewrite(path, change):
    """Store a changed manifest in the file, as another writer could."""
    manifest = portable.read_meeting(str(path)).manifest
    change(manifest)
    tags, _ = chunk_set(edit.MANIFEST_PREFIX, manifest, MANIFEST_MIME)
    with path.open("rb") as stream:
        vendor, fields = edit.comment_fields(stream)
    stage = path.with_suffix(".test-stage")
    edit.rewrite(path, stage, edit.edited_fields(fields, tags, chunk_prefixes=(edit.MANIFEST_PREFIX,)), vendor)
    stage.replace(path)


def add_generation(path, change=lambda manifest: None):
    """Add the newer tag family beside the old one, with its own manifest."""
    old, new = portable.WRITE_PREFIX, portable.READ_PREFIXES[0]
    live = portable.read_meeting(str(path))
    manifest = live.manifest
    change(manifest)
    for group in ("transcripts", "readableTranscripts"):
        for entry in manifest.get(group, []):
            entry["payloadRef"]["prefix"] = entry["payloadRef"]["prefix"].replace(old, new)
    tags = {**live.tags, **chunk_set(edit.MANIFEST_PREFIX, manifest, MANIFEST_MIME)[0]}
    added = [f"{name.replace(old, new)}={value}".encode() for name, value in tags.items() if name.startswith(old)]
    with path.open("rb") as stream:
        vendor, fields = edit.comment_fields(stream)
    stage = path.with_suffix(".test-stage")
    edit.rewrite(path, stage, fields + added, vendor)
    stage.replace(path)


def damage_audio(path):
    """Keep the header, so the file still names its meeting, but not the audio it was made for."""
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)


@pytest.fixture
def library(tmp_path):
    """One Library with every kind of row; `files` are the files a scan of that meeting may read."""
    layout = journal.Layout(tmp_path)
    targets, files = {}, {}

    def add(kind, directory, *names):
        targets[kind], files[kind] = directory, set(names)

    def published(kind, title):
        # Files without our metadata are told apart by their audio.
        seconds = 0.1 + len(targets) / 50
        sid, directory = simple_session(tmp_path, seconds, title=title)
        name = finalize.finalize(tmp_path, sid).name
        add(kind, directory, name)
        return sid, directory, tmp_path / name

    def pending(kind, identity, **members):
        now = datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
        entry = dict(op=str(uuid4()), kind=kind, createdAt=now, identity=identity, **members)
        journal.write(layout, entry)

    published("published", "Plain")
    _sid, directory, _path = published("no session folder", "File only")
    shutil.rmtree(directory)

    _sid, directory, path = published("two revisions", "Older")
    older = tmp_path / "A copy of the older revision.opus"
    shutil.copyfile(path, older)
    update_metadata(directory, title="Newer", titleSource="user")
    (newer,) = (p.name for p in tmp_path.glob("*Newer*.opus"))
    add("two revisions", directory, older.name, newer)

    _sid, _directory, path = published("untrusted file", "Untrusted")
    damage_audio(path)
    add("untrusted file itself", path, path.name)

    _sid, directory, path = published("untrusted copy", "Has a copy")
    copy = tmp_path / "Damaged copy.opus"
    shutil.copyfile(path, copy)
    damage_audio(copy)
    add("untrusted copy", directory, path.name, copy.name)

    _sid, _directory, path = published("missing file", "Missing")
    path.unlink()
    files["missing file"] = set()

    _sid, directory, path = published("received", "Received")

    def make_received(manifest):
        ours = manifest["x"][xschema.DOMAIN]
        ours["origin"] = "Received"
        ours["meeting"]["received"] = dict(originalName="call.opus", sha256="0" * 64, importedAtMs=1)

    rewrite(path, make_received)
    add("received", layout.session("Received", _sid), path.name)
    shutil.rmtree(directory)

    _sid, directory, path = published("foreign file", "Foreign")
    rewrite(path, lambda manifest: manifest["x"].pop(xschema.DOMAIN))
    shutil.rmtree(directory)
    add("foreign file", path, path.name)

    _sid, _directory, path = published("two tag generations", "Both generations")
    add_generation(path)

    # The generations name different meetings: only a full read tells which one counts.
    for kind, damaged in (("newer", False), ("older", True)):
        _sid, directory, path = published(f"generations differ, {kind} counts", kind)
        other = str(uuid4())

        def name_other(manifest, other=other, damaged=damaged):
            manifest["x"][xschema.DOMAIN]["sessionId"] = other
            if damaged:
                manifest["integrity"]["opusAudioSha256"] = "0" * 64

        add_generation(path, name_other)
        add(f"generations differ, {kind} counts, other meeting", layout.session("Recording", other), path.name)

    broken = tmp_path / "broken.opus"
    broken.write_bytes(b"bad")
    add("broken file", broken, broken.name)

    _sid, directory = simple_session(tmp_path, 0.1, title="Unpublished")
    add("unpublished", directory)
    v1 = capture(tmp_path).directory
    add("v1 folder", v1)

    # The hidden session wins over a v1 folder of the same meeting.
    both = capture(tmp_path).directory
    shutil.copytree(both, layout.sessions / both.name)
    add("v1 folder with a session", both)
    add("session with a v1 folder", layout.sessions / both.name)

    sid, _directory, path = published("pending delete", "Deleted")
    pending(
        "delete",
        dict(origin="Recording", sessionId=sid),
        phase="intent",
        session=layout.relative(layout.session("Recording", sid)),
        oldPath=path.name,
        newPath=None,
    )
    steps = [dict(do="mkdir", path=".cassini/trash")]
    for kind in ("trash", "restore"):
        sid, _directory, _path = published(f"pending {kind}", kind)
        pending(kind, dict(session=f"Recording-{sid}"), entryId=str(uuid4()), steps=steps)
    _sid, directory, path = published("pending trash of a foreign file", "Foreign trash")
    rewrite(path, lambda manifest: manifest["x"].pop(xschema.DOMAIN))
    shutil.rmtree(directory)
    add("pending trash of a foreign file", path, path.name)
    sha = portable.read_meeting(str(path)).manifest["integrity"]["opusAudioSha256"]
    pending("trash", dict(sha=sha), entryId=str(uuid4()), steps=steps)
    assert len(journal.pending(layout, cleanup=False).entries) == 4

    add("unknown meeting", layout.session("Recording", str(uuid4())))
    return SimpleNamespace(root=tmp_path, targets=targets, files=files)


@pytest.fixture
def reads(monkeypatch):
    """Inodes of the files read in full."""
    found = []
    original = library_v2_index.root_audio

    def counted(stream, info):
        found.append(info.st_ino)
        return original(stream, info)

    monkeypatch.setattr(library_v2_index, "root_audio", counted)
    return found


def full(root):
    return {meeting.directory: meeting for meeting in LibraryScanner(root).scan().meetings}


GONE = {
    "generations differ, older counts, other meeting",
    "v1 folder with a session",
    "pending delete",
    "pending trash",
    "pending restore",
    "pending trash of a foreign file",
    "unknown meeting",
}


def test_one_meeting_is_the_row_of_a_full_scan_and_reads_only_its_files(library, reads):
    expected = full(library.root)
    names = {path.stat().st_ino: path.name for path in library.root.glob("*.opus")}
    shared = LibraryScanner(library.root)
    for kind, directory in library.targets.items():
        for scanner in (LibraryScanner(library.root), shared):
            reads.clear()
            meeting = scanner.scan_meeting(directory)
            assert meeting == expected.get(directory), kind
            assert (meeting is None) is (kind in GONE), kind
            found = {names[inode] for inode in reads}
            # The shared scanner may know a file already from an earlier meeting.
            assert found == library.files[kind] or scanner is shared and found < library.files[kind], kind
        reads.clear()
        assert shared.scan_meeting(directory) == meeting and not reads, kind

    rows = {kind: expected.get(directory) for kind, directory in library.targets.items()}
    assert rows["two revisions"].title == "Newer"
    assert rows["untrusted file"].published_missing and rows["missing file"].published_missing
    assert rows["untrusted file itself"].transcript == rows["broken file"].transcript == "damaged"
    assert rows["untrusted copy"].metadata_editable
    assert rows["generations differ, newer counts"].published_missing
    assert not rows["generations differ, older counts"].published_missing


def test_a_full_scan_after_one_meeting_is_complete_and_keeps_its_reads(library, reads):
    expected = full(library.root)
    scanner = LibraryScanner(library.root)
    for directory in library.targets.values():
        scanner.scan_meeting(directory)
    reads.clear()
    first = scanner.scan()
    assert {meeting.directory: meeting for meeting in first.meetings} == expected
    assert first.diagnostics == LibraryScanner(library.root).scan().diagnostics

    reads.clear()
    for directory in library.targets.values():
        assert scanner.scan_meeting(directory) == expected.get(directory)
    second = scanner.scan()
    assert not reads
    published = [m for m in first.meetings if m.published_file is not None and m.has_audio]
    assert published and all(any(m is again for again in second.meetings) for m in published)


def test_one_meeting_follows_changes_and_leaves_the_others_to_the_next_full_scan(library):
    scanner = LibraryScanner(library.root)
    scanner.scan()
    directory, other = library.targets["published"], library.targets["unpublished"]
    update_metadata(directory, title="Renamed", titleSource="user")
    shutil.rmtree(other)
    assert scanner.scan_meeting(directory).title == "Renamed"
    assert scanner.scan_meeting(directory, capture_activity={directory.name[10:]: "saving"}).lifecycle == "saving"
    assert scanner.scan_meeting(other) is None
    assert {meeting.directory: meeting for meeting in scanner.scan().meetings} == full(library.root)


def test_queueing_a_meeting_reads_no_other_published_file(library, reads):
    from zirmeto.transcription import _current_meeting

    directory = library.targets["published"]
    inode = (library.root / next(iter(library.files["published"]))).stat().st_ino
    assert _current_meeting(directory).title == "Plain"
    assert reads == [inode]
    with pytest.raises(ValueError):
        _current_meeting(library.targets["unknown meeting"])


def test_other_files_with_two_tag_generations_are_not_checked(library, monkeypatch):
    hashed, validated = [], []
    digest, validate = portable.compute_audio_digest, portable.validate_words

    def counted_digest(stream, *rest):
        hashed.append(os.fstat(stream.fileno()).st_ino)
        return digest(stream, *rest)

    def counted_validation(meeting, transcript_id):
        validated.append(meeting.title)
        return validate(meeting, transcript_id)

    monkeypatch.setattr(portable, "compute_audio_digest", counted_digest)
    monkeypatch.setattr(portable, "validate_words", counted_validation)
    inode = (library.root / next(iter(library.files["published"]))).stat().st_ino
    assert LibraryScanner(library.root).scan_meeting(library.targets["published"]) is not None
    assert set(hashed) == {inode} and not validated

    LibraryScanner(library.root).scan_meeting(library.targets["two tag generations"])
    assert validated and set(validated) == {"Both generations"}


def test_one_meeting_reads_no_other_session_folder(library, monkeypatch):
    folders = []
    original = LibraryScanner._read

    def counted(self, fd, directory, *rest):
        folders.append(directory.name)
        return original(self, fd, directory, *rest)

    monkeypatch.setattr(LibraryScanner, "_read", counted)
    directory = library.targets["published"]
    assert LibraryScanner(library.root).scan_meeting(directory) is not None
    assert folders == [directory.name]
