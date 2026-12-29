# SPDX-License-Identifier: GPL-3.0-or-later
"""A discarded browser recording goes to the Trash once, without reading the other meetings."""

import os
import shutil
from threading import Event
from types import MethodType, SimpleNamespace

import pytest

pytest.importorskip("numpy")
gi = pytest.importorskip("gi")
try:
    gi.require_version("Gst", "1.0")
    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("Real publication tests require GStreamer and Adwaita", allow_module_level=True)

from gi.repository import GLib  # noqa: E402
from library_v2_support import simple_session  # noqa: E402
from test_meeting_trash import controller_for, drain  # noqa: E402

from zirmeto import library_location as location  # noqa: E402
from zirmeto import library_v2_index  # noqa: E402
from zirmeto import meeting_trash as module  # noqa: E402
from zirmeto.atomic_file import DirectorySyncError, atomic_json  # noqa: E402
from zirmeto.library import LibraryCollectionScanner, LibraryScanner  # noqa: E402
from zirmeto.library_relocator import LibraryRelocator  # noqa: E402
from zirmeto.library_v2 import finalize  # noqa: E402
from zirmeto.library_v2 import trash as storage  # noqa: E402
from zirmeto.main import ZirmetoApplication  # noqa: E402
from zirmeto.meeting_store import read_metadata  # noqa: E402
from zirmeto.transcription import TranscriptionQueue  # noqa: E402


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
        app.settings_dialog = app.comfort = app.library_relocator = app.recorder = app.speech_models = None
        app._quitting = False
        controller = app.meeting_trash = controller_for(app)
        started.append(controller)
        return controller

    yield begin
    for controller in started:
        controller.executor.shutdown(wait=True)


def discard(controller, directory, *, attempts=3):
    controller.discard_recording(directory, attempts=attempts, delay=0)
    assert controller.hides(directory), "hidden at once"
    drain(controller, lambda: not controller.app.holds)


@pytest.fixture
def mover(monkeypatch):
    """The app's Library mover. Each call is one of its passes; the app starts one every second."""
    monkeypatch.setattr(GLib, "timeout_add_seconds", lambda *_: 0)
    started = {}

    def run(controller, *, retry=False):
        relocator = started.get(controller) or started.setdefault(controller, LibraryRelocator(controller.app))
        finish(relocator)
        relocator.retry() if retry else relocator.poll()
        finish(relocator)
        drain(controller, lambda: not controller.app.holds)
        return relocator.state["pending"]

    def finish(relocator):
        while relocator.future is not None:
            GLib.MainContext.default().iteration(True)

    yield run
    for relocator in started.values():
        relocator.close()


def move_by_hand(controller, directory):
    window = SimpleNamespace(
        search_page=None,
        recording_controls=None,
        _external_meeting=None,
        toasts=SimpleNamespace(add_toast=lambda _toast: None),
    )
    directory = location.owned_directory(directory)
    controller.request(LibraryScanner.for_meeting(directory).scan_meeting(directory), window)
    (operation,) = controller.operations.values()
    drain(controller, lambda: not controller.operations)
    return operation


def in_trash_window(controller):
    """What the Trash window lists."""
    found = []
    controller.entries(lambda result, error: found.append((result, error)))
    drain(controller, lambda: found)
    ((result, error),) = found
    assert error is None
    return result


def restore_in_trash_window(controller, entry):
    found = []
    controller.restore(entry.entry_id, lambda _result, error: found.append(error))
    drain(controller, lambda: found)
    assert found == [None]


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
    move_by_hand(controller, directory)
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
        if len(looked) == 4:
            os.close(descriptor)
        return original(path)

    monkeypatch.setattr(module, "discarded_meeting", look)
    discard(start(), directory, attempts=6)
    assert len(looked) == 4 and not directory.exists() and len(storage.entries(library)) == 1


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


def test_a_mark_with_the_old_folder_of_a_moved_recording(library, start, tmp_path):
    moved, _file = published(library, "Moved")
    target = tmp_path / "New Library"
    location.request(target)
    assert location.process()["pending"] == []
    assert not moved.exists() and rows(target) == {target / ".cassini/sessions" / moved.name}
    discard(start(), moved)
    assert not rows(target) and [e.key for e in storage.entries(target)] == [moved.name]


@pytest.mark.parametrize("saved", ["published", "folder only"])
@pytest.mark.parametrize("requested", ["before", "after the look"])
def test_a_discard_during_a_library_move_can_be_restored(
    library, start, mover, tmp_path, monkeypatch, saved, requested
):
    if saved == "published":
        directory, _file = published(library, "Discarded")
    else:
        _sid, directory = simple_session(library, 0.1, title="Discarded")
    target = tmp_path / "New Library"
    original, move = module.discarded_meeting, storage.move_to_trash
    controller = start()

    def look(path):
        meeting = original(path)
        if location.primary() != target:
            location.request(target)
        return meeting

    def busy_move(*args, **options):
        assert None in controller.hidden.values(), "the Library mover must see a running move as busy"
        return move(*args, **options)

    monkeypatch.setattr(storage, "move_to_trash", busy_move)
    if requested == "before":
        location.request(target)
    else:
        monkeypatch.setattr(module, "discarded_meeting", look)
    discard(controller, directory)
    # It waits where the person sees it, and where the Library mover does not count it as busy.
    assert directory.exists() and not controller.hides(directory) and not controller.hidden
    assert not storage.entries(library) and not module.finished_discards()

    assert mover(controller) == []
    moved = target / ".cassini/sessions" / directory.name
    assert not directory.exists() and not moved.exists() and not rows(target)
    assert controller.hides(moved) and controller.app.completed == [moved] and not controller.waiting
    assert not storage.entries(library)
    (entry,) = in_trash_window(controller)
    assert entry.key == directory.name
    restore_in_trash_window(controller, entry)
    assert rows(target) == {moved} and not in_trash_window(controller)

    mover(controller)
    restarted = start()
    discard(restarted, directory)
    mover(restarted)
    assert rows(target) == {moved} and not in_trash_window(restarted)


def test_a_discard_waits_for_a_library_move_that_is_busy_or_failed(library, start, mover, tmp_path):
    directory, _file = published(library, "Discarded")
    target = tmp_path / "New Library"
    location.request(target)
    lease = location.capture_lease(directory.name.removeprefix("Recording-"))
    controller = start()
    discard(controller, directory)
    for _ in range(2):
        assert [entry["state"] for entry in mover(controller)] == ["waiting"]
        assert rows(library) == {directory} and not controller.hidden
    os.close(lease)
    occupied = target / ".cassini/sessions" / directory.name
    occupied.mkdir(parents=True)
    for _ in range(2):
        assert [entry["state"] for entry in mover(controller)] == ["failed"]
        assert directory.exists() and not controller.hidden and not module.finished_discards()

    controller = start()  # The browser service still has the mark.
    discard(controller, directory)
    assert [entry["state"] for entry in mover(controller)] == ["failed"]
    assert directory.exists() and not controller.hidden
    occupied.rmdir()
    assert mover(controller, retry=True) == []
    assert not directory.exists() and not rows(target)
    assert [e.key for e in in_trash_window(controller)] == [directory.name]


@pytest.fixture
def queue(tmp_path):
    """The app's transcription queue, busy with another recording."""
    finish = Event()
    queue = TranscriptionQueue(lambda _: None, lambda _: None, bundle=tmp_path / "no model")
    queue.executor.submit(finish.wait)
    yield queue
    finish.set()
    queue.close()


@pytest.mark.parametrize("transcript", ["none", "queued"])
def test_a_waiting_discard_is_not_transcribed(library, start, mover, tmp_path, monkeypatch, queue, transcript):
    """A transcription would hold up the Library move, and the move the discard."""
    directory, _file = published(library, "Discarded")
    controller = start()
    app, window = controller.app, SimpleNamespace(observed=None, seen=[])

    def updated(snapshot):
        snapshot = controller.project(snapshot)
        ZirmetoApplication.observe_library(app, snapshot, window.observed)
        window.observed = {
            m.key: (m.lifecycle, m.capture_state, m.published_file is not None) for m in snapshot.meetings
        }
        window.seen.append({m.directory for m in snapshot.meetings})

    def refresh_now():
        window._source_snapshot = LibraryCollectionScanner().scan()
        updated(window._source_snapshot)

    window._updated, window.monitor = updated, SimpleNamespace(refresh_now=refresh_now, _closed=True)
    app.get_windows = lambda: [window]
    app.speech_models = SimpleNamespace(ready=lambda: True)
    app.transcriber, app.transcription_enabled, app.transcription_mode = queue, True, "transcribeWhileRecording"
    app._capture_exiting, app._setup_prompt_dismissed, app.voice_backfill = False, True, None
    app._voice_library_keys = app._transcription_generation = app._transcription_holds = 0
    app._ensure_transcriber, app._speech_model_ready = lambda: queue, lambda: True
    app.acquire_suspend_inhibit = app.release_suspend_inhibit = lambda: None
    app._sync_live_follower = lambda **_: None
    app.write_down = MethodType(ZirmetoApplication.write_down, app)
    app.stop_transcription = MethodType(ZirmetoApplication.stop_transcription, app)
    del controller._refresh  # The real one updates the window.
    refresh_now()

    def status():
        return read_metadata(directory)["transcript"]["status"]

    if transcript == "queued":
        assert queue.enqueue(directory)
        queue.preparer.submit(lambda: None).result(timeout=10)
        refresh_now()
    assert status() == transcript
    location.request(tmp_path / "New Library")
    controller.discard_recording(directory, delay=0)
    assert window.seen[-1] == set()
    while not controller.waiting or ZirmetoApplication.transcription_stopping(app, directory):
        GLib.MainContext.default().iteration(True)
    assert controller.waits(directory) and window.seen[-1] == {directory}
    window.observed = {}  # As in a window that did not list it yet.
    refresh_now()
    app.write_down(str(directory), resume=True)  # As when its saving ends.
    assert not queue.pending and status() == "none"

    assert mover(controller) == []
    assert not controller.waiting and window.seen[-1] == set()
    assert [e.key for e in in_trash_window(controller)] == [directory.name]


def test_waiting_discards_leave_the_trash_worker_free(library, start, mover, tmp_path, monkeypatch):
    waiting = [published(library, f"Discarded {n}", 0.1 + n / 50)[0] for n in range(3)]
    location.request(tmp_path / "New Library")
    slept = []
    monkeypatch.setattr(module.time, "sleep", slept.append)
    controller, served = start(), []
    for directory in waiting:
        controller.discard_recording(directory)
    controller.submit(lambda: "served", lambda result, _error: served.append(result), changes=False)
    drain(controller, lambda: served)
    assert not slept and len(controller.waiting) == 3
    assert mover(controller) == []
    assert {e.key for e in in_trash_window(controller)} == {directory.name for directory in waiting}


def test_a_move_by_hand_ends_a_waiting_discard(library, start, mover, tmp_path):
    """Also without a note of it, the recording stays after Undo."""
    directory, _file = published(library, "Discarded")
    target = tmp_path / "New Library"
    location.request(target)
    controller = start()
    discard(controller, directory)
    operation = move_by_hand(controller, directory)
    assert not directory.exists()
    controller.undo(operation)
    drain(controller, lambda: not controller.operations)
    assert directory.exists() and not module.finished_discards()
    for _ in range(2):
        assert mover(controller) == []
    assert rows(target) == {target / ".cassini/sessions" / directory.name} and not storage.entries(target)


@pytest.mark.parametrize("phase", ["published", "retired"])
def test_an_unfinished_move_to_another_library_is_waited_for(library, tmp_path, monkeypatch, phase):
    directory, _file = published(library, "Discarded")
    assert module.discarded_meeting(directory) is not None
    location.request(tmp_path / "New Library")
    value = location.load()
    value["pending"][0]["pair"] = dict(phase=phase)
    monkeypatch.setattr(location, "load", lambda: value)
    with pytest.raises(module.LibraryMoving) as moving:
        module.discarded_meeting(directory)
    assert moving.value.source == str(directory)


DAMAGED = {
    "unreadable": None,  # A folder has its name.
    "corrupt": b'["Recording-',
    "not text": b"\xff\xfe",
    "wrong shape": b'{"finished": []}',
    "wrong names": b'["Recording-1", 2]',
}


@pytest.fixture(params=DAMAGED)
def damage(request):
    def spoil():
        path, content = module._finished_discards_path(), DAMAGED[request.param]
        path.unlink(missing_ok=True)
        if content is None:
            path.mkdir()
        else:
            path.write_bytes(content)
        return lambda: path.is_dir() if content is None else path.read_bytes() == content

    return spoil


def test_an_unreadable_history_moves_nothing_and_stays(library, start, damage):
    restored, _file = published(library, "Restored")
    discard(start(), restored)
    (entry,) = storage.entries(library)
    storage.restore(library, entry.entry_id)
    other, _file = published(library, "Other", 0.2)
    unchanged = damage()
    controller = start()
    for directory in (restored, other):
        discard(controller, directory)
        assert not controller.hides(directory)
    assert rows(library) == {restored, other} and not storage.entries(library) and unchanged()


def test_a_move_by_hand_works_with_an_unreadable_history(library, start, damage):
    directory, _file = published(library, "Discarded")
    module.finish_discard("Recording-earlier")
    unchanged = damage()
    controller = start()
    controller.app._discarded_paths.add(str(directory))
    move_by_hand(controller, directory)
    assert not controller.errors and len(storage.entries(library)) == 1 and unchanged()


@pytest.mark.parametrize("restored", ["Trash window", "Undo"])
@pytest.mark.parametrize("written", [False, True])
def test_a_discard_that_cannot_be_noted_moves_nothing(library, start, monkeypatch, written, restored):
    directory, _file = published(library, "Discarded")
    module.finish_discard("Recording-earlier")

    def fail(path, value):
        if written:  # It may be lost in a crash.
            atomic_json(path, value)
            raise DirectorySyncError("generated sync failure")
        raise OSError("generated write failure")

    monkeypatch.setattr(module, "atomic_json", fail)
    controller = start()
    discard(controller, directory)
    assert rows(library) == {directory} and not controller.hides(directory) and not storage.entries(library)
    assert module.finished_discards() == ["Recording-earlier"]

    controller = start()
    controller.app._discarded_paths.add(str(directory))
    operation = move_by_hand(controller, directory)
    assert not controller.errors and len(storage.entries(library)) == 1
    monkeypatch.setattr(module, "atomic_json", atomic_json)
    if restored == "Undo":  # Both note it now.
        controller.undo(operation)
        drain(controller, lambda: not controller.operations)
    else:
        restore_in_trash_window(controller, *in_trash_window(controller))
    discard(start(), directory)
    assert rows(library) == {directory} and not storage.entries(library)


def test_a_discard_that_could_not_be_noted_is_tried_again_after_a_restart(library, start, monkeypatch):
    directory, _file = published(library, "Discarded")

    def fail(*_args):
        raise OSError("generated write failure")

    with monkeypatch.context() as patch:
        patch.setattr(module, "atomic_json", fail)
        discard(start(), directory)
    assert rows(library) == {directory}
    discard(start(), directory)
    assert not rows(library) and module.finished_discards() == [directory.name]


@pytest.mark.parametrize("step", ["plan_trash", "_run"])
def test_a_crash_before_the_move_never_trashes_a_restored_recording(library, start, monkeypatch, step):
    """Only a crash right behind the note keeps the recording. One while the move waits for
    the Library lock or reads the Library, as at the app's own restart, only delays the discard."""
    directory, _file = published(library, "Discarded")
    noted = [directory.name] if step == "_run" else []

    def crash(*_args, **_options):
        assert module.finished_discards() == noted, "the note comes right before the move"
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(storage, step, crash)
        with pytest.raises(KeyboardInterrupt):
            module.trash_discarded(directory, module.discarded_meeting(directory))
    controller = start()
    discard(controller, directory)
    assert rows(library) == ({directory} if noted else set()) and controller.hides(directory) is not bool(noted)


@pytest.mark.parametrize("moved", [False, True])
def test_a_failed_move_takes_the_note_back_only_if_nothing_moved(library, monkeypatch, moved):
    directory, _file = published(library, "Discarded")
    module.finish_discard("Recording-earlier")
    run = storage._run

    def fail(*args, **options):
        assert module.finished_discards() == ["Recording-earlier", directory.name]
        if moved:
            run(*args, **options)
        raise OSError("generated move failure")

    monkeypatch.setattr(storage, "_run", fail)
    with pytest.raises(OSError, match="generated"):
        module.trash_discarded(directory, module.discarded_meeting(directory))
    assert module.finished_discards() == ["Recording-earlier", directory.name][: 1 + moved]
