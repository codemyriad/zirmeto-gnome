# SPDX-License-Identifier: GPL-3.0-or-later
"""A discarded browser recording goes to the Trash once, without reading the other meetings."""

import os
import shutil
from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")
gi = pytest.importorskip("gi")
try:
    gi.require_version("Gst", "1.0")
    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("Real publication tests require GStreamer and Adwaita", allow_module_level=True)

from library_v2_support import simple_session  # noqa: E402
from test_meeting_trash import controller_for, drain  # noqa: E402

from zirmeto import library_location as location  # noqa: E402
from zirmeto import library_v2_index  # noqa: E402
from zirmeto import meeting_trash as module  # noqa: E402
from zirmeto.library import LibraryCollectionScanner, LibraryScanner  # noqa: E402
from zirmeto.library_v2 import finalize  # noqa: E402
from zirmeto.library_v2 import trash as storage  # noqa: E402


@pytest.fixture
def library(tmp_path, monkeypatch):
    root = tmp_path / "Library"
    root.mkdir()
    monkeypatch.setenv("ZIRMETO_LIBRARY_DIR", str(root))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    return root


@pytest.fixture
def calls(monkeypatch):
    """Every scan of the Library or of one meeting, and the names of the files read in full."""
    found = SimpleNamespace(all=0, one=0, files=[])
    scan, scan_meeting, root_audio = (
        LibraryCollectionScanner.scan,
        LibraryScanner.scan_meeting,
        library_v2_index.root_audio,
    )

    def counted_scan(self, **options):
        found.all += 1
        return scan(self, **options)

    def counted_meeting(self, directory, **options):
        found.one += 1
        return scan_meeting(self, directory, **options)

    def counted_audio(stream, info):
        found.files.append(info.st_ino)
        return root_audio(stream, info)

    monkeypatch.setattr(LibraryCollectionScanner, "scan", counted_scan)
    monkeypatch.setattr(LibraryScanner, "scan_meeting", counted_meeting)
    monkeypatch.setattr(library_v2_index, "root_audio", counted_audio)
    return found


@pytest.fixture
def start():
    """Start the app's Trash; a second call is the app after a restart."""
    started = []

    def begin():
        app = SimpleNamespace(transcriber=None, holds=0, completed=[], get_windows=lambda: [], _discarded_paths=set())
        app.hold = lambda: setattr(app, "holds", app.holds + 1)
        app.release = lambda: setattr(app, "holds", app.holds - 1)
        app.discard_meeting_paths = app.completed.append
        controller = controller_for(app)
        started.append(controller)
        return controller

    yield begin
    for controller in started:
        controller.executor.shutdown(wait=True)


def discard(controller, directory, *, attempts=3):
    controller.discard_recording(directory, attempts=attempts, delay=0)
    assert controller.hides(directory), "hidden at once"
    drain(controller, lambda: not controller.app.holds)


def published(root, title, seconds=0.1):
    sid, directory = simple_session(root, seconds, title=title)
    return directory, root / finalize.finalize(root, sid).name


def rows(root):
    return {meeting.directory for meeting in LibraryScanner(root).scan().meetings}


def test_only_the_discarded_recording_is_read_and_moved(library, calls, start):
    others = {published(library, f"Other {n}", 0.1 + n / 50)[0] for n in range(3)}
    directory, file = published(library, "Discarded", 0.3)
    inode = file.stat().st_ino
    controller = start()
    discard(controller, directory)
    assert (calls.all, calls.one, calls.files) == (0, 1, [inode])
    assert controller.app.completed == [directory] and controller.hides(directory)
    assert not directory.exists() and not file.exists() and rows(library) == others
    assert [e.key for e in storage.entries(library)] == [directory.name]


@pytest.mark.parametrize("then", ["in the Trash", "deleted", "restored"])
def test_a_restarted_app_does_not_act_on_the_same_mark_again(library, calls, start, then):
    directory, file = published(library, "Discarded")
    discard(start(), directory)
    (entry,) = storage.entries(library)
    if then == "deleted":
        storage.purge(library, entry.entry_id)
    elif then == "restored":
        storage.restore(library, entry.entry_id)
    calls.all = calls.one = 0
    controller = start()
    discard(controller, directory)
    assert calls.all == calls.one == 0 and not controller.app.completed
    assert not controller.hides(directory)
    assert file.exists() is directory.exists() is (then == "restored")
    assert len(storage.entries(library)) == (then == "in the Trash")


def test_a_recording_already_in_the_trash_is_not_looked_for(library, calls, start):
    """Also without the note of an earlier discard, as after a crash right behind the move."""
    directory, _file = published(library, "Discarded")
    _root, entry_id = module.trash_meeting(module.discarded_meeting(directory))
    calls.one = 0
    discard(start(), directory)
    assert calls.all == calls.one == 0
    storage.restore(library, entry_id)
    discard(start(), directory)
    assert calls.all == calls.one == 0 and directory.exists()


@pytest.mark.parametrize("moved", [False, True])
def test_a_restore_after_a_failed_discard_and_a_move_by_hand_stays(library, start, tmp_path, moved):
    directory, _file = published(library, "Discarded")
    controller = start()
    controller.app._discarded_paths.add(str(directory))
    if moved:  # The browser service still reports the old folder.
        library = tmp_path / "New Library"
        location.request(library)
        location.process()
    controller.app.settings_dialog = controller.app.comfort = controller.app.library_relocator = None
    controller.app._quitting = False
    window = SimpleNamespace(
        search_page=None,
        recording_controls=None,
        _external_meeting=None,
        toasts=SimpleNamespace(add_toast=lambda _toast: None),
    )
    controller.request(module.discarded_meeting(directory), window)
    drain(controller, lambda: not controller.operations)
    (entry,) = storage.entries(library)
    storage.restore(library, entry.entry_id)
    discard(start(), directory)
    assert location.owned_directory(directory).exists() and not storage.entries(library)


def test_a_recording_still_being_saved_is_moved_when_its_lease_ends(library, start, monkeypatch):
    directory, _file = published(library, "Discarded")
    descriptor = location.capture_lease(directory.name.removeprefix("Recording-"))
    looked = []
    original = module.discarded_meeting

    def look(path):
        looked.append(path)
        if len(looked) == 2:
            os.close(descriptor)
        return original(path)

    monkeypatch.setattr(module, "discarded_meeting", look)
    discard(start(), directory)
    assert len(looked) == 2 and not directory.exists() and len(storage.entries(library)) == 1


def test_a_recording_published_during_the_look_goes_with_its_file(library, start, monkeypatch):
    sid, directory = simple_session(library, 0.1, title="Discarded")
    found = []
    original = module.discarded_meeting

    def look(path):
        found.append(original(path))
        if len(found) == 1:
            finalize.finalize(library, sid)  # Published between the look and the move.
        return found[-1]

    monkeypatch.setattr(module, "discarded_meeting", look)
    discard(start(), directory)
    assert found[0].published_file is None and found[1].published_file is not None and len(found) == 2
    assert not directory.exists() and not list(library.glob("*.opus"))


def test_a_library_move_that_ends_during_the_look_is_followed(library, start, tmp_path, monkeypatch):
    directory, _file = published(library, "Discarded")
    target = tmp_path / "New Library"
    found = []
    original = module.discarded_meeting

    def look(path):
        found.append(original(path))
        if len(found) == 1:
            location.request(target)
            location.process()
        return found[-1]

    monkeypatch.setattr(module, "discarded_meeting", look)
    discard(start(), directory)
    assert [meeting.directory for meeting in found] == [directory, target / ".cassini/sessions" / directory.name]
    assert not rows(target) and [e.key for e in storage.entries(target)] == [directory.name]


def test_a_refusal_that_stays_the_same_is_not_repeated(library, calls, start, monkeypatch):
    """Each refused move reads the header of every published file."""
    published(library, "Other")
    directory, file = published(library, "Discarded", 0.3)
    data = bytearray(file.read_bytes())
    data[-1] ^= 1  # Damaged audio, but the header still names the recording.
    file.write_bytes(data)
    identity, read = storage.IDENTITY, []
    monkeypatch.setattr(storage, "IDENTITY", lambda path, **options: (read.append(path), identity(path, **options))[1])
    controller = start()
    discard(controller, directory, attempts=10)
    assert calls.one == 2 and len(read) == 4
    assert directory.exists() and file.exists() and not controller.hides(directory)
    assert not storage.entries(library) and not module.finished_discards()


def test_an_unsaved_recording_stays_and_a_restarted_app_tries_again(library, start):
    _sid, directory = simple_session(library, 0.1, title="Discarded")
    away = library / "away"
    directory.rename(away)
    controller = start()
    discard(controller, directory)
    assert not controller.hides(directory) and not controller.app.completed
    away.rename(directory)
    discard(start(), directory)
    assert not directory.exists() and len(storage.entries(library)) == 1


def test_a_file_without_its_folder_and_a_duplicate(library, start):
    directory, file = published(library, "Only a file")
    shutil.rmtree(directory)
    discard(start(), directory)
    assert not file.exists() and not rows(library)

    directory, file = published(library, "Copied")
    copy = library / "Copy.opus"
    shutil.copyfile(file, copy)
    discard(start(), directory)
    # As with Move to Trash: one file goes, and the folder stays with the other copy.
    assert file.exists() + copy.exists() == 1 and directory.exists()
    assert len(storage.entries(library)) == 2


def test_a_moved_library(library, start, tmp_path):
    waiting, _file = published(library, "Waiting to be moved")
    moved, _file = published(library, "Moved", 0.2)
    target = tmp_path / "New Library"
    location.request(target)
    discard(start(), waiting)
    assert not waiting.exists() and len(storage.entries(library)) == 1
    assert location.process()["pending"] == []
    assert not moved.exists() and rows(target) == {target / ".cassini/sessions" / moved.name}
    discard(start(), moved)
    assert not rows(target) and [e.key for e in storage.entries(target)] == [moved.name]


@pytest.mark.parametrize("phase", ["published", "retired"])
def test_an_unfinished_move_to_another_library_is_waited_for(library, tmp_path, monkeypatch, phase):
    directory, _file = published(library, "Discarded")
    location.request(tmp_path / "New Library")
    assert module.discarded_meeting(directory) is not None
    value = location.load()
    value["pending"][0]["pair"] = dict(phase=phase)
    monkeypatch.setattr(location, "load", lambda: value)
    assert module.discarded_meeting(directory) is None
