# SPDX-License-Identifier: GPL-3.0-or-later
"""A finished import stays the choice while a Library scan that started before it still runs."""

import time
from concurrent.futures import Future
from datetime import UTC
from types import SimpleNamespace

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK/Adwaita window integration runs in distro jobs", allow_module_level=True)
from gi.repository import Gio  # noqa: E402

from zirmeto.batch_import import Result  # noqa: E402
from zirmeto.import_dialog import ImportDialog  # noqa: E402
from zirmeto.library import LibrarySnapshot, Meeting  # noqa: E402
from zirmeto.library_window import LibraryWindow  # noqa: E402


class FakeWidget:
    def __init__(self):
        self.children, self.selected_row, self.label, self.visible_name = [], None, "", "loading"
        self.show_content = False

    def get_label(self):
        return self.label

    def set_label(self, value):
        self.label = value

    def set_visible_child_name(self, name):
        self.visible_name = name

    def get_visible_child_name(self):
        return self.visible_name

    def remove_all(self):
        self.children.clear()

    def append(self, item):
        self.children.append(item)

    def insert(self, item, index):
        self.children.insert(index, item)

    def get_parent(self):
        return None

    def select_row(self, row):
        self.selected_row = row

    def get_selected_row(self):
        return self.selected_row

    def set_show_content(self, value):
        self.show_content = value

    def ignore(self, *_args):
        pass

    set_visible = set_spinning = handler_block = handler_unblock = ignore


def make_window():
    hidden, observed = set(), []
    app = SimpleNamespace(
        library_recovery=None,
        meeting_trash=SimpleNamespace(
            hidden=hidden,
            scanned=lambda *_: None,
            hides=hidden.__contains__,
            allowed=lambda *_: False,
            project=lambda s: (
                LibrarySnapshot(tuple(m for m in s.meetings if m.directory not in hidden)) if hidden else s
            ),
        ),
        observe_library=lambda snapshot, _previous: observed.append([m.title for m in snapshot.meetings]),
        _quitting=False,
        library_relocator=None,
    )
    window = SimpleNamespace(
        get_application=lambda: app,
        observed=observed,
        opened=[],
        toasts=[],
        rescans=[],
        now_ms=1_793_107_080_000,
        tz=UTC,
        _fixed_now=None,
        _activity={},
        _source_snapshot=None,
        snapshot=None,
        _observed_phases=None,
        _awaiting_first_scan=True,
        _loaded_key=None,
        _attempted_audio=None,
        _playback_failed=False,
        _preview_key=None,
        _external_meeting=False,
        search_page=None,
        recording_controls=None,
        meeting_page=None,
        export_dialog=None,
        zip_export_dialog=None,
        rename_dialog=None,
        set_date_dialog=None,
        _pending_selection=None,
        _unscanned_imports={},
        _import_to_open=None,
        _fresh_imports=set(),
        _import_dialogs=SimpleNamespace(discard=lambda _dialog: None),
        _opening_files=0,
        _active_imports={},
        _failed_imports={},
        _import_row_widgets=[],
        _rendered_imports=(),
        _list_signature=None,
        _row_by_key={},
        _rows_layout=None,
        _group_layout_key=None,
        _rows_tz=None,
        _live_badges={},
        selected=None,
        _selection_handler=1,
        _updating_rows_selection=False,
        _focused_editors=set(),
        privacy_line=FakeWidget(),
        received_hint=FakeWidget(),
        root_box=FakeWidget(),
        rows=FakeWidget(),
        loading=FakeWidget(),
        split=FakeWidget(),
        open_pending_recording=lambda: False,
        lookup_action=lambda _name: None,
        _update_live=lambda: None,
        _refresh_export=lambda: None,
        _recording_line=lambda _recorder: None,
        _stop_playback=lambda **_kwargs: None,
        _close_right_meeting=lambda **_kwargs: window.split.set_show_content(False),
        _ensure_player=lambda *_args, **_kwargs: True,
        _day_heading=lambda _title: FakeWidget(),
        _failed_import_row=lambda *_: FakeWidget(),
        _row_signature=lambda m: (m.key, m.title),
    )
    window.toast = window.toasts.append
    window._show_right_meeting = lambda meeting, **_kwargs: window.opened.append(meeting.title)
    window.monitor = SimpleNamespace(
        _closed=False, scan_started=0.0, refresh_now=lambda: window.rescans.append(True), refresh=lambda: None
    )

    def fill(row, meeting, sig=None):
        row.meeting, row._row_signature = meeting, sig or window._row_signature(meeting)

    def build(meeting):
        row = FakeWidget()
        fill(row, meeting)
        return row

    window._fill_row, window._row = fill, build
    for name in (
        "_library_scanned",
        "_library_loaded",
        "_opened_file",
        "_selected",
        "_project_activity",
        "_privacy_markup",
        "_updated",
        "_finish_import_entries",
    ):
        setattr(window, name, getattr(LibraryWindow, name).__get__(window))
    return window


def saved(tmp_path, title, minutes=0, **kwargs):
    return Meeting(
        id=title,
        directory=tmp_path / title,
        title=title,
        started_at_ms=1_793_106_000_000 - minutes * 60_000,
        duration_ms=1000,
        lifecycle="saved",
        has_audio=True,
        **kwargs,
    )


def scanned(window, started, *meetings, **kwargs):
    window.monitor.scan_started = started
    window._library_scanned(LibrarySnapshot(meetings, directories=tuple(m.directory for m in meetings), **kwargs))


def finished(window, meeting=None, *, added=True, error=None):
    future = Future()
    if error is not None:
        future.set_exception(error)
    else:
        future.set_result((meeting, True, added))
    window._opening_files += 1
    window._opened_file(future, Gio.File.new_for_path("/synthetic/note.opus"), object())


def batch_finished(window, **result):
    future = Future()
    future.set_result(Result(**result))
    window._opening_files += 1
    dialog = SimpleNamespace(window=window, closed=False, force_close=lambda: None)
    ImportDialog._done(dialog, future)


def titles(window):
    return [m.title for m in window.snapshot.meetings]


def test_import_shows_at_once_and_survives_the_scan_that_started_before_it(tmp_path):
    window = make_window()
    newest, imported = saved(tmp_path, "Newest"), saved(tmp_path, "Imported", 5, origin="received")
    before = time.monotonic()
    finished(window, imported)
    assert window.selected is imported and window.opened[-1] == "Imported"
    assert window.root_box.visible_name == "library" and window.rescans == [True]
    assert window.observed == [], "Observers wait for the first full scan"

    scanned(window, before, newest)
    assert window.selected is imported and set(window.opened) == {"Imported"}
    assert titles(window) == ["Newest", "Imported"] == window.observed[-1]

    # Even if the older scan met the folder, it does not replace the newer row.
    scanned(window, before, newest, saved(tmp_path, "Imported", 9))
    assert window._row_by_key["Imported"].meeting is imported

    # A scan that started later is the authority again, also when the meeting has gone.
    later = saved(tmp_path, "Imported", 5, origin="received", transcript="done")
    scanned(window, time.monotonic(), newest, later)
    assert window.selected is later and window._unscanned_imports == {}
    scanned(window, time.monotonic(), newest)
    assert titles(window) == ["Newest"]


def test_batch_import_waits_for_a_later_scan_without_opening_another_meeting(tmp_path):
    window = make_window()
    newest, imported = saved(tmp_path, "Newest"), saved(tmp_path, "Imported", 5)
    before = time.monotonic()
    batch_finished(window, total=2, imported=2, last_key="Imported", added_keys=["Other", "Imported"])
    scanned(window, before, newest)
    assert window._pending_selection == "Imported" and window.opened == []
    # Activity redraws the older scan while the next one already runs.
    window.monitor.scan_started = time.monotonic()
    window._updated(LibrarySnapshot((newest,)))
    assert window._pending_selection == "Imported" and window.opened == []
    scanned(window, window.monitor.scan_started, newest, saved(tmp_path, "Other", 6), imported)
    assert window.selected is imported and window._pending_selection is None


def test_a_failed_scan_reopens_the_new_import_when_the_library_is_back(tmp_path):
    window = make_window()
    newest, imported = saved(tmp_path, "Newest"), saved(tmp_path, "Imported", 5)
    before = time.monotonic()
    finished(window, imported)
    for _ in range(2):
        scanned(window, before, unavailable=True)
        assert window.selected is None and not window.split.show_content
    scanned(window, time.monotonic(), newest, imported)
    assert window.selected is imported and window.split.show_content and set(window.opened) == {"Imported"}


@pytest.mark.parametrize("kind", ["new", "duplicate", "batch"])
def test_an_import_opens_its_page_in_a_narrow_window_once(tmp_path, kind):
    window = make_window()
    newest, imported = saved(tmp_path, "Newest"), saved(tmp_path, "Imported", 5)
    scanned(window, time.monotonic(), newest)
    assert window.selected is newest and not window.split.show_content, "A default selection stays in the list"
    if kind == "batch":
        batch_finished(window, total=1, imported=1, last_key="Imported")
    else:
        finished(window, imported, added=kind == "new")
    assert window.split.show_content == (kind == "new")
    scanned(window, time.monotonic(), newest, imported)
    assert window.selected is imported and window.split.show_content
    # Back in the list, the next scan does not open it again.
    window.split.set_show_content(False)
    scanned(window, time.monotonic(), newest, imported)
    assert not window.split.show_content


def test_a_later_scan_without_the_import_stops_waiting(tmp_path):
    window = make_window()
    batch_finished(window, total=1, imported=1, last_key="Imported")
    scanned(window, time.monotonic(), unavailable=True)
    assert window._pending_selection == "Imported", "An unreadable Library says nothing about the import"
    scanned(window, time.monotonic(), saved(tmp_path, "Newest"))
    assert window._pending_selection is None and window._unscanned_imports == {}


def test_imports_in_a_row_keep_every_row_and_open_the_last(tmp_path):
    window = make_window()
    newest = saved(tmp_path, "Newest")
    first, second = saved(tmp_path, "First", 5), saved(tmp_path, "Second", 6)
    before = time.monotonic()
    finished(window, first)
    between = time.monotonic()
    finished(window, second)
    finished(window, first, added=False)  # The same file again.
    assert window.selected is first
    scanned(window, before, newest)
    assert titles(window) == ["Newest", "First", "Second"] and window.selected is first
    # This scan covers the first import only.
    scanned(window, between, newest, first)
    assert titles(window) == ["Newest", "First", "Second"] and window.selected is first


def test_duplicate_opens_its_row_at_once_or_waits_for_it(tmp_path):
    window = make_window()
    newest, known = saved(tmp_path, "Newest"), saved(tmp_path, "Known", 5)
    before = time.monotonic()
    finished(window, known, added=False)
    assert window.snapshot is None and window._pending_selection == "Known"
    scanned(window, before, newest)
    assert window._pending_selection == "Known" and window.opened == []
    scanned(window, time.monotonic(), newest, known)
    assert window.selected is known
    finished(window, newest, added=False)
    assert window.selected is newest and window._fresh_imports == set()


def test_failed_import_does_not_drop_the_import_that_still_waits(tmp_path):
    window = make_window()
    newest = saved(tmp_path, "Newest")
    scanned(window, time.monotonic(), newest)
    finished(window, error=ValueError("synthetic"))
    assert window._pending_selection is None and window._unscanned_imports == {} and window.selected is newest

    before = time.monotonic()
    batch_finished(window, total=1, imported=1, last_key="Imported")
    finished(window, error=ValueError("synthetic"))
    scanned(window, before, newest, saved(tmp_path, "Older", 9))
    assert window._pending_selection == "Imported"


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("search", [False, True])
def test_a_meeting_the_user_chooses_meanwhile_stays_selected(tmp_path, batch, search):
    window = make_window()
    newest, older = saved(tmp_path, "Newest"), saved(tmp_path, "Older", 9)
    imported = saved(tmp_path, "Imported", 5)
    scanned(window, time.monotonic(), newest, older)
    if batch:
        batch_finished(window, total=1, imported=1, last_key="Imported")
    else:
        finished(window, imported)
    if search:
        LibraryWindow.open_meeting(window, older)
    else:
        row = window._row_by_key["Older"]
        window.rows.select_row(row)
        window._selected(window.rows, row)
    scanned(window, time.monotonic(), newest, imported, older)
    assert window.selected is older and titles(window) == ["Newest", "Imported", "Older"]


def test_real_import_during_a_running_monitor_scan(tmp_path, monkeypatch):
    import shutil
    import threading
    from pathlib import Path

    from gi.repository import GLib

    from zirmeto.library import LibraryScanner
    from zirmeto.library_monitor import LibraryMonitor
    from zirmeto.received import import_one

    root = tmp_path / "Library"
    monkeypatch.setenv("ZIRMETO_LIBRARY_DIR", str(root))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    fixtures = Path(__file__).parent / "conformance/opus"
    present, _added = import_one(shutil.copyfile(fixtures / "002-plain-audio.opus", tmp_path / "Present.opus"))
    read, release, delivered = threading.Event(), threading.Event(), []

    class HeldScanner(LibraryScanner):
        def scan(self, **kwargs):
            snapshot = super().scan(**kwargs)
            read.set()
            assert release.wait(5)
            return snapshot

    window = make_window()

    def deliver(snapshot):
        window._library_scanned(snapshot)
        delivered.append((len(snapshot.meetings), window.selected.key, len(window.snapshot.meetings)))

    window.monitor = monitor = LibraryMonitor(deliver, scanner=HeldScanner(root), debounce_ms=0)
    expired = []
    timer = GLib.timeout_add_seconds(5, lambda: expired.append(True))
    try:
        monitor.refresh_now()
        assert read.wait(5)
        imported, added = import_one(fixtures / "001-minimal-v1.opus")
        finished(window, imported, added=added)
        assert window.selected is imported
        release.set()
        while len(delivered) < 2 and not expired:
            GLib.MainContext.default().iteration(True)
        assert delivered[:2] == [(1, imported.key, 2), (2, imported.key, 2)]
        assert window.selected == imported and present.key in window._row_by_key
        assert window._unscanned_imports == {}
    finally:
        release.set()
        GLib.source_remove(timer)
        monitor.close()


def test_an_import_moved_to_trash_does_not_return_with_the_older_scan(tmp_path):
    window = make_window()
    newest, imported = saved(tmp_path, "Newest"), saved(tmp_path, "Imported", 5)
    before = time.monotonic()
    finished(window, imported)
    window.get_application().meeting_trash.hidden.add(imported.directory)
    window._updated(window._source_snapshot)
    assert titles(window) == []
    scanned(window, before, newest)
    assert titles(window) == ["Newest"] and window.selected is newest
