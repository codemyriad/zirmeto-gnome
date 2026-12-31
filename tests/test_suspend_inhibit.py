# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for ref-counted SUSPEND inhibition during transcription, diarization, and bulk ZIP export (D-1703)."""

import shutil
import subprocess
from concurrent.futures import CancelledError, Future
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def gtk_and_app(tmp_path_factory):
    gi = pytest.importorskip("gi")
    try:
        for namespace, version in (("Gtk", "4.0"), ("Adw", "1"), ("Gst", "1.0")):
            gi.require_version(namespace, version)
    except ValueError:
        pytest.skip("GTK/Adw/Gst bindings are required for application suspend-inhibit tests")
    from gi.repository import Gio, GLib, Gtk

    compiler = shutil.which("glib-compile-resources")
    if compiler is None:
        pytest.skip("The application resource compiler is unavailable")
    source = Path(__file__).parents[1] / "src"
    resource = tmp_path_factory.mktemp("suspend-inhibit-resources") / "zirmeto.gresource"
    subprocess.run(
        [
            compiler,
            str(source / "zirmeto.gresource.xml"),
            "--sourcedir=" + str(source),
            "--target=" + str(resource),
        ],
        check=True,
    )
    Gio.resources_register(Gio.Resource.load(str(resource)))
    from zirmeto.main import ZirmetoApplication
    from zirmeto.zip_export_dialog import ZipExportDialog

    return GLib, Gtk, ZirmetoApplication, ZipExportDialog


def _fake_app(app_cls, *, inhibit_cookies=None, active_window=None):
    cookies = iter(inhibit_cookies if inhibit_cookies is not None else range(101, 200))
    inhibit_calls = []
    uninhibit_calls = []
    holds = []
    releases = []

    def inhibit(window, flags, reason):
        cookie = next(cookies)
        inhibit_calls.append((window, flags, reason, cookie))
        return cookie

    def uninhibit(cookie):
        uninhibit_calls.append(cookie)

    app = SimpleNamespace(
        _quitting=False,
        _capture_exiting=False,
        _exit_begun=False,
        _transcription_holds=0,
        _transcription_stops=set(),
        _transcription_generation=0,
        _suspend_inhibit_holds=0,
        _suspend_inhibit_cookie=0,
        _summary_pending=set(),
        _setup_prompt_dismissed=True,
        _pending_transcribe_after_setup=[],
        _record_start_generation=0,
        _record_start_executor=SimpleNamespace(shutdown=lambda **_: None),
        _capture_background=False,
        meeting_trash=SimpleNamespace(hides=lambda _: False, waits=lambda _: False),
        speech_models=SimpleNamespace(ready=lambda: True, close=lambda: None),
        embedding_models=None,
        diarization_models=None,
        voice_models=None,
        voice_backfill=None,
        library_relocator=None,
        library_recovery=None,
        sound_check=None,
        browser_connection=None,
        browser_watch=None,
        summaries=None,
        transcriber=None,
        _on_publish_started=lambda *_: None,
        _on_publish_failed=lambda *_: None,
        set_auto_recording_hold=lambda _: None,
        get_windows=lambda: [],
        get_active_window=lambda: active_window,
        _transcription_changed=lambda: False,
        _speech_model_ready=lambda: bool(app.speech_models and app.speech_models.ready()),
        hold=lambda: holds.append(True),
        release=lambda: releases.append(True),
        inhibit=inhibit,
        uninhibit=uninhibit,
        inhibit_calls=inhibit_calls,
        uninhibit_calls=uninhibit_calls,
        holds=holds,
        releases=releases,
    )
    app.acquire_suspend_inhibit = lambda reason=None: app_cls.acquire_suspend_inhibit(app, reason)
    app.release_suspend_inhibit = lambda: app_cls.release_suspend_inhibit(app)
    app._clear_suspend_inhibit = lambda: app_cls._clear_suspend_inhibit(app)
    return app


def test_suspend_inhibit_refcount_balance_and_reacquire(gtk_and_app):
    _glib, Gtk, app_cls, _dialog_cls = gtk_and_app
    window = object()
    app = _fake_app(app_cls, inhibit_cookies=[11, 22], active_window=window)

    app.acquire_suspend_inhibit("Transcribing")
    assert app._suspend_inhibit_holds == 1
    assert app._suspend_inhibit_cookie == 11
    assert app.inhibit_calls == [(window, Gtk.ApplicationInhibitFlags.SUSPEND, "Transcribing", 11)]
    assert app.uninhibit_calls == []

    # Second concurrent job bumps refcount without calling inhibit() again.
    app.acquire_suspend_inhibit("Export all as ZIP")
    assert app._suspend_inhibit_holds == 2
    assert len(app.inhibit_calls) == 1
    assert app.uninhibit_calls == []

    # First release keeps inhibition active.
    app.release_suspend_inhibit()
    assert app._suspend_inhibit_holds == 1
    assert app._suspend_inhibit_cookie == 11
    assert app.uninhibit_calls == []

    # Final release uninhibits once and clears cookie.
    app.release_suspend_inhibit()
    assert app._suspend_inhibit_holds == 0
    assert app._suspend_inhibit_cookie == 0
    assert app.uninhibit_calls == [11]

    # Extra release at zero is a safe no-op.
    app.release_suspend_inhibit()
    assert app._suspend_inhibit_holds == 0
    assert app.uninhibit_calls == [11]

    # Subsequent acquire starts a new inhibition with a fresh cookie.
    app.acquire_suspend_inhibit()
    assert app._suspend_inhibit_holds == 1
    assert app._suspend_inhibit_cookie == 22
    assert len(app.inhibit_calls) == 2


def test_suspend_inhibit_zero_cookie_never_calls_uninhibit(gtk_and_app):
    _glib, _gtk, app_cls, _dialog_cls = gtk_and_app
    app = _fake_app(app_cls, inhibit_cookies=[0])

    app.acquire_suspend_inhibit()
    app.acquire_suspend_inhibit()
    assert app._suspend_inhibit_holds == 2
    assert app._suspend_inhibit_cookie == 0

    app.release_suspend_inhibit()
    app.release_suspend_inhibit()
    assert app._suspend_inhibit_holds == 0
    assert app.uninhibit_calls == []


def test_write_down_recompute_and_stop_balance_suspend_inhibit(gtk_and_app, monkeypatch):
    GLib, Gtk, app_cls, _dialog_cls = gtk_and_app
    app = _fake_app(app_cls, inhibit_cookies=[31])
    scheduled = []
    monkeypatch.setattr(GLib, "idle_add", lambda fn, *args: scheduled.append((fn, args)) or 1)

    enqueued = iter([True, True, False])
    recomputed = iter([True, False])
    stop_callbacks = []

    def stop(directory, done):
        if str(directory).endswith("skip"):
            return False
        stop_callbacks.append(done)
        return True

    queue = SimpleNamespace(
        enqueue=lambda _d, resume=False: next(enqueued),
        recompute_voices=lambda *_args: next(recomputed),
        stop=stop,
        stopping_meeting=lambda _p: False,
    )
    app.transcriber = queue
    app._ensure_transcriber = lambda: queue

    # Two accepted write_downs + one rejected; one accepted recompute + one rejected; one accepted stop + one rejected.
    app_cls.write_down(app, Path("/tmp/m1"))
    app_cls.write_down(app, Path("/tmp/m2"))
    app_cls.write_down(app, Path("/tmp/m3"))  # rejected
    app_cls.recompute_voices(app, Path("/tmp/m1"), {"s1"})
    app_cls.recompute_voices(app, Path("/tmp/m1"), {"s2"})  # rejected
    app_cls.stop_transcription(app, Path("/tmp/m2"))
    app_cls.stop_transcription(app, Path("/tmp/skip"))  # rejected

    assert app._transcription_holds == 4
    assert app._suspend_inhibit_holds == 4
    assert len(app.inhibit_calls) == 1
    assert app.inhibit_calls[0][1] == Gtk.ApplicationInhibitFlags.SUSPEND
    assert app.uninhibit_calls == []

    # Stale generation finish does nothing.
    app_cls._transcription_finished(app, generation=999)
    assert app._transcription_holds == 4
    assert app._suspend_inhibit_holds == 4

    # Three normal completions leave only stop_transcription holding.
    for _ in range(3):
        app_cls._transcription_finished(app, generation=0)
    assert app._transcription_holds == 1
    assert app._suspend_inhibit_holds == 1
    assert app.uninhibit_calls == []

    # stop_transcription callback completes on main loop and releases the last inhibit.
    assert len(stop_callbacks) == 1
    stop_callbacks[0]()
    assert len(scheduled) == 1
    fn, args = scheduled.pop()
    fn(*args)

    assert app._transcription_holds == 0
    assert app._suspend_inhibit_holds == 0
    assert app._suspend_inhibit_cookie == 0
    assert app.uninhibit_calls == [31]
    assert len(app.holds) == len(app.releases) == 4


def test_write_down_resume_without_ready_model_acquires_suspend_inhibit(gtk_and_app):
    _glib, Gtk, app_cls, _dialog_cls = gtk_and_app
    app = _fake_app(app_cls, inhibit_cookies=[41])
    app.speech_models = SimpleNamespace(ready=lambda: False, close=lambda: None)

    def enqueue(_directory, *, resume, only_if_queued):
        assert resume and only_if_queued
        return True

    queue = SimpleNamespace(enqueue=enqueue, stopping_meeting=lambda _p: False)
    app.transcriber = queue
    app._ensure_transcriber = lambda: queue

    meeting = SimpleNamespace(directory=Path("/tmp/stale"), transcript="running")
    app_cls.write_down(app, meeting, resume=True)
    assert app._transcription_holds == 1
    assert app._suspend_inhibit_holds == 1
    assert app.inhibit_calls[0][1] == Gtk.ApplicationInhibitFlags.SUSPEND

    app_cls._transcription_finished(app, generation=0)
    assert app._transcription_holds == 0
    assert app._suspend_inhibit_holds == 0
    assert app.uninhibit_calls == [41]


def test_begin_exit_releases_transcription_and_external_suspend_inhibits(gtk_and_app):
    _glib, _gtk, app_cls, _dialog_cls = gtk_and_app
    app = _fake_app(app_cls, inhibit_cookies=[51])
    queue = SimpleNamespace(
        enqueue=lambda _d, resume=False: True, close=lambda: None, stopping_meeting=lambda _p: False
    )
    app.transcriber = queue
    app._ensure_transcriber = lambda: queue

    # 2 transcription jobs + 1 external bulk ZIP export hold.
    app_cls.write_down(app, Path("/tmp/a"))
    app_cls.write_down(app, Path("/tmp/b"))
    app.acquire_suspend_inhibit("Export all as ZIP")
    assert app._transcription_holds == 2
    assert app._suspend_inhibit_holds == 3
    assert app.uninhibit_calls == []

    app_cls.begin_exit(app)
    assert app._transcription_holds == 0
    assert app._suspend_inhibit_holds == 0
    assert app._suspend_inhibit_cookie == 0
    assert app.uninhibit_calls == [51]
    assert len(app.holds) == len(app.releases) == 2

    # Late release from closing ZIP dialog after exit is a safe no-op.
    app.release_suspend_inhibit()
    assert app.uninhibit_calls == [51]


def _fake_zip_dialog(dialog_cls, app, *, submit_fn=None):
    window_ref = {"app": app}
    toasts = []
    refreshed = []
    closed_calls = []

    class FakeStack:
        def __init__(self):
            self.visible = "select"

        def set_visible_child_name(self, name):
            self.visible = name

    class FakeExecutor:
        def __init__(self):
            self.shutdown_calls = []

        def submit(self, fn, *args, **kwargs):
            if submit_fn is not None:
                return submit_fn(fn, *args, **kwargs)
            return Future()

        def shutdown(self, **kwargs):
            self.shutdown_calls.append(kwargs)

    meeting = SimpleNamespace(key="m1", title="Standup", directory=Path("/tmp/m1"))
    window = SimpleNamespace(
        get_application=lambda: window_ref["app"],
        snapshot=SimpleNamespace(meetings=(meeting,)),
        tz=None,
        _refresh_export=lambda: refreshed.append(True),
        visible_toasts=lambda: SimpleNamespace(add_toast=lambda toast: toasts.append(toast)),
    )

    dialog = SimpleNamespace(
        window=window,
        window_ref=window_ref,
        busy=False,
        closed=False,
        _suspend_inhibited=False,
        _inhibit_app=None,
        selected_keys=["m1"],
        active_directories=frozenset(),
        cancelled=SimpleNamespace(set=lambda: None, is_set=lambda: False),
        folder_cancel=None,
        future=None,
        output=None,
        success_toast=None,
        executor=FakeExecutor(),
        progress_label=SimpleNamespace(set_label=lambda _v: None),
        stack=FakeStack(),
        toasts=SimpleNamespace(add_toast=lambda toast: toasts.append(toast)),
        set_title=lambda _t: None,
        _sync_controls=lambda: None,
        update_snapshot=lambda _s: None,
        _progress=lambda *_args: False,
        _show_output=lambda *_args: None,
        force_close=lambda: closed_calls.append(True),
        toasts_added=toasts,
        closed_calls=closed_calls,
    )
    dialog._acquire_suspend_inhibit = lambda: dialog_cls._acquire_suspend_inhibit(dialog)
    dialog._release_suspend_inhibit = lambda: dialog_cls._release_suspend_inhibit(dialog)
    dialog._failed = lambda err: dialog_cls._failed(dialog, err)
    dialog._done = lambda fut: dialog_cls._done(dialog, fut)
    dialog._closed = lambda *args: dialog_cls._closed(dialog, *args)
    dialog.cancel = lambda *args: dialog_cls.cancel(dialog, *args)
    return dialog, meeting


def test_zip_export_dialog_inhibits_and_releases_on_success_failure_cancel_and_close(
    gtk_and_app, monkeypatch, tmp_path
):
    GLib, Gtk, app_cls, dialog_cls = gtk_and_app
    from zirmeto import zip_export_dialog as mod

    app = _fake_app(app_cls, inhibit_cookies=[61, 62, 63, 64])
    monkeypatch.setattr(GLib, "idle_add", lambda fn, *args: fn(*args) or 1)

    # 1. Success path: acquires on _start_export, releases once on _done, no double-release on _closed.
    dialog, meeting = _fake_zip_dialog(dialog_cls, app)
    monkeypatch.setattr(mod, "exportable_meetings", lambda _snap, trash=None: (meeting,))
    dialog_cls._start_export(dialog, tmp_path, all_items=True)
    assert app._suspend_inhibit_holds == 1
    assert app.inhibit_calls[-1][1] == Gtk.ApplicationInhibitFlags.SUSPEND
    assert app.uninhibit_calls == []

    dialog.future.set_result(tmp_path / "export.zip")
    assert app._suspend_inhibit_holds == 0
    assert app.uninhibit_calls == [61]

    dialog._closed()
    assert app._suspend_inhibit_holds == 0
    assert app.uninhibit_calls == [61]

    # 2. Failure path + retry: releases on error, re-acquires cleanly on retry.
    dialog2, meeting2 = _fake_zip_dialog(dialog_cls, app)
    monkeypatch.setattr(mod, "exportable_meetings", lambda _snap, trash=None: (meeting2,))
    dialog_cls._start_export(dialog2, tmp_path, all_items=True)
    assert app._suspend_inhibit_holds == 1
    dialog2.future.set_exception(OSError("disk full"))
    assert app._suspend_inhibit_holds == 0
    assert app.uninhibit_calls == [61, 62]
    assert not dialog2.busy

    # Retry succeeds and releases once.
    dialog_cls._start_export(dialog2, tmp_path, all_items=True)
    assert app._suspend_inhibit_holds == 1
    dialog2.future.set_result(tmp_path / "retry.zip")
    assert app._suspend_inhibit_holds == 0
    assert app.uninhibit_calls == [61, 62, 63]

    # 3. Cancel + close + late CancelledError completion: releases exactly once.
    dialog3, meeting3 = _fake_zip_dialog(dialog_cls, app)
    monkeypatch.setattr(mod, "exportable_meetings", lambda _snap, trash=None: (meeting3,))
    dialog_cls._start_export(dialog3, tmp_path, all_items=True)
    assert app._suspend_inhibit_holds == 1
    dialog3.cancel()
    assert app._suspend_inhibit_holds == 0
    assert app.uninhibit_calls == [61, 62, 63, 64]
    dialog3._closed()
    dialog3.future.set_exception(CancelledError())
    assert app._suspend_inhibit_holds == 0
    assert app.uninhibit_calls == [61, 62, 63, 64]


def test_zip_export_dialog_releases_even_if_window_detached_or_submit_raises(gtk_and_app, monkeypatch, tmp_path):
    GLib, _gtk, app_cls, dialog_cls = gtk_and_app
    from zirmeto import zip_export_dialog as mod

    app = _fake_app(app_cls, inhibit_cookies=[71, 72])
    monkeypatch.setattr(GLib, "idle_add", lambda fn, *args: fn(*args) or 1)

    # Detached window during _closed() still releases via saved _inhibit_app.
    dialog, meeting = _fake_zip_dialog(dialog_cls, app)
    monkeypatch.setattr(mod, "exportable_meetings", lambda _snap, trash=None: (meeting,))
    dialog_cls._start_export(dialog, tmp_path, all_items=True)
    assert app._suspend_inhibit_holds == 1
    dialog.window_ref["app"] = None
    dialog._closed()
    assert app._suspend_inhibit_holds == 0
    assert app.uninhibit_calls == [71]

    # Executor submit failure releases immediately without leaking.
    def boom(*_args, **_kwargs):
        raise RuntimeError("executor closed")

    dialog2, meeting2 = _fake_zip_dialog(dialog_cls, app, submit_fn=boom)
    monkeypatch.setattr(mod, "exportable_meetings", lambda _snap, trash=None: (meeting2,))
    with pytest.raises(RuntimeError, match="executor closed"):
        dialog_cls._start_export(dialog2, tmp_path, all_items=True)
    assert app._suspend_inhibit_holds == 0
    assert app.uninhibit_calls == [71, 72]
    assert not dialog2.busy


def test_concurrent_transcription_and_zip_export_stay_inhibited_until_both_finish(gtk_and_app, monkeypatch, tmp_path):
    GLib, _gtk, app_cls, dialog_cls = gtk_and_app
    from zirmeto import zip_export_dialog as mod

    app = _fake_app(app_cls, inhibit_cookies=[81])
    monkeypatch.setattr(GLib, "idle_add", lambda fn, *args: fn(*args) or 1)
    queue = SimpleNamespace(enqueue=lambda _d, resume=False: True, stopping_meeting=lambda _p: False)
    app.transcriber = queue
    app._ensure_transcriber = lambda: queue

    # Start transcription first.
    app_cls.write_down(app, Path("/tmp/m1"))
    assert app._suspend_inhibit_holds == 1
    assert len(app.inhibit_calls) == 1

    # Start bulk ZIP export while transcription is running.
    dialog, meeting = _fake_zip_dialog(dialog_cls, app)
    monkeypatch.setattr(mod, "exportable_meetings", lambda _snap, trash=None: (meeting,))
    dialog_cls._start_export(dialog, tmp_path, all_items=True)
    assert app._suspend_inhibit_holds == 2
    assert len(app.inhibit_calls) == 1
    assert app.uninhibit_calls == []

    # Transcription finishes first: still inhibited for ZIP export.
    app_cls._transcription_finished(app, generation=0)
    assert app._suspend_inhibit_holds == 1
    assert app.uninhibit_calls == []

    # ZIP export finishes: now uninhibited once.
    dialog.future.set_result(tmp_path / "all.zip")
    assert app._suspend_inhibit_holds == 0
    assert app.uninhibit_calls == [81]


def _fake_voice_backfill(app, *, accept_results=None, meeting_path=Path("/tmp/historical")):
    from zirmeto.voice_backfill import VoiceBackfill

    accept_iter = iter(accept_results) if accept_results is not None else None
    callbacks = []
    timers = []
    posted = []

    class SyncExecutor:
        def submit(self, fn, *args, **kwargs):
            future = Future()
            try:
                future.set_result(fn(*args, **kwargs))
            except BaseException as exc:
                future.set_exception(exc)
            return future

        def shutdown(self, **_kwargs):
            return None

    def backfill_voices(path, callback):
        accepted = True if accept_iter is None else next(accept_iter)
        if accepted:
            callbacks.append((path, callback))
        return accepted

    model = SimpleNamespace(snapshot=lambda: {"ready": True}, close=lambda: None)
    queue = SimpleNamespace(
        pending=set(),
        voice_pending=set(),
        backfill_voices=backfill_voices,
        enqueue=lambda _d, resume=False: True,
        close=lambda: None,
        stopping_meeting=lambda _p: False,
    )
    app.transcription_enabled = True
    app.voice_models = model
    app.diarization_models = model
    app.voice_store = SimpleNamespace(
        preparation=lambda _p: ({}, False),
        snapshot=lambda: {"readOnly": False},
    )
    app.transcriber = queue
    app._ensure_transcriber = lambda: queue

    controller = VoiceBackfill(
        app,
        later=lambda fn: timers.append(fn) or len(timers),
        post=lambda fn, *args: posted.append((fn, args)),
        cancel=lambda _id: None,
    )
    controller.executor.shutdown(wait=False, cancel_futures=True)
    controller.executor = SyncExecutor()

    meeting = SimpleNamespace(
        directory=meeting_path,
        lifecycle="saved",
        transcript="done",
        metadata_editable=True,
        has_audio=True,
        words=(SimpleNamespace(speaker="others"),),
        speakers=(SimpleNamespace(id="others"),),
    )

    def step():
        assert timers
        timers.pop(0)()
        assert posted
        fn, args = posted.pop(0)
        fn(*args)

    def drain_posted():
        while posted:
            fn, args = posted.pop(0)
            fn(*args)

    return controller, meeting, callbacks, timers, step, drain_posted


def test_voice_backfill_inhibits_on_accept_and_releases_on_completion_and_rejection(gtk_and_app):
    _glib, Gtk, app_cls, _dialog_cls = gtk_and_app
    app = _fake_app(app_cls, inhibit_cookies=[91])
    controller, meeting, callbacks, _timers, step, drain_posted = _fake_voice_backfill(
        app, accept_results=[False, True]
    )

    controller.observe(SimpleNamespace(unavailable=False, meetings=(meeting,)))

    # Rejected backfill_voices() does not acquire suspend inhibition and keeps the meeting queued.
    step()
    assert not controller.running
    assert app._suspend_inhibit_holds == 0
    assert app.inhibit_calls == []
    assert callbacks == []

    # Accepted backfill_voices() acquires suspend inhibition on the main thread.
    step()
    assert controller.running
    assert app._suspend_inhibit_holds == 1
    assert len(app.inhibit_calls) == 1
    assert app.inhibit_calls[0][1] == Gtk.ApplicationInhibitFlags.SUSPEND
    assert app.uninhibit_calls == []

    # Completion releases suspend inhibition exactly once.
    path, done = callbacks.pop()
    done(path, False)
    drain_posted()
    assert not controller.running
    assert app._suspend_inhibit_holds == 0
    assert app._suspend_inhibit_cookie == 0
    assert app.uninhibit_calls == [91]

    # Extra completion or close is a safe no-op.
    done(path, False)
    drain_posted()
    controller.close()
    assert app._suspend_inhibit_holds == 0
    assert app.uninhibit_calls == [91]


def test_voice_backfill_preemption_and_retry_releases_and_reacquires_cleanly(gtk_and_app):
    _glib, _gtk, app_cls, _dialog_cls = gtk_and_app
    app = _fake_app(app_cls, inhibit_cookies=[92, 93])
    controller, meeting, callbacks, timers, step, drain_posted = _fake_voice_backfill(app)

    controller.observe(SimpleNamespace(unavailable=False, meetings=(meeting,)))
    step()
    assert controller.running
    assert app._suspend_inhibit_holds == 1
    assert app._suspend_inhibit_cookie == 92

    # Preemption releases the inhibit and re-queues the meeting for retry.
    path, done = callbacks.pop()
    done(path, True)
    drain_posted()
    assert not controller.running
    assert app._suspend_inhibit_holds == 0
    assert app.uninhibit_calls == [92]
    assert len(timers) == 1

    # Retry acquires a fresh cookie and releases once on completion.
    step()
    assert controller.running
    assert app._suspend_inhibit_holds == 1
    assert app._suspend_inhibit_cookie == 93
    assert len(app.inhibit_calls) == 2

    path, done = callbacks.pop()
    done(path, False)
    drain_posted()
    assert not controller.running
    assert app._suspend_inhibit_holds == 0
    assert app.uninhibit_calls == [92, 93]
    controller.close()


def test_voice_backfill_shutdown_and_begin_exit_release_once(gtk_and_app):
    _glib, _gtk, app_cls, _dialog_cls = gtk_and_app

    # 1. Direct close() while running releases once; late completion callback is a no-op.
    app1 = _fake_app(app_cls, inhibit_cookies=[94])
    controller1, meeting1, callbacks1, _timers1, step1, drain1 = _fake_voice_backfill(app1)
    controller1.observe(SimpleNamespace(unavailable=False, meetings=(meeting1,)))
    step1()
    assert app1._suspend_inhibit_holds == 1

    controller1.close()
    assert not controller1.running
    assert app1._suspend_inhibit_holds == 0
    assert app1.uninhibit_calls == [94]

    path1, done1 = callbacks1.pop()
    done1(path1, False)
    drain1()
    controller1.close()
    assert app1._suspend_inhibit_holds == 0
    assert app1.uninhibit_calls == [94]

    # 2. Application begin_exit() closes voice_backfill and releases its inhibit once.
    app2 = _fake_app(app_cls, inhibit_cookies=[95])
    controller2, meeting2, callbacks2, _timers2, step2, drain2 = _fake_voice_backfill(app2)
    app2.voice_backfill = controller2
    controller2.observe(SimpleNamespace(unavailable=False, meetings=(meeting2,)))
    step2()
    assert app2._suspend_inhibit_holds == 1

    app_cls.begin_exit(app2)
    assert not controller2.running
    assert app2._suspend_inhibit_holds == 0
    assert app2._suspend_inhibit_cookie == 0
    assert app2.uninhibit_calls == [95]

    path2, done2 = callbacks2.pop()
    done2(path2, False)
    drain2()
    assert app2._suspend_inhibit_holds == 0
    assert app2.uninhibit_calls == [95]


def test_voice_backfill_overlap_with_foreground_transcription(gtk_and_app):
    _glib, _gtk, app_cls, _dialog_cls = gtk_and_app

    # 1. Backfill starts, foreground starts & preempts backfill, backfill finishes before foreground.
    app1 = _fake_app(app_cls, inhibit_cookies=[96])
    controller1, meeting1, callbacks1, _timers1, step1, drain1 = _fake_voice_backfill(app1)
    controller1.observe(SimpleNamespace(unavailable=False, meetings=(meeting1,)))
    step1()
    assert app1._suspend_inhibit_holds == 1
    assert len(app1.inhibit_calls) == 1

    app_cls.write_down(app1, Path("/tmp/fg1"))
    assert app1._suspend_inhibit_holds == 2
    assert len(app1.inhibit_calls) == 1
    assert app1.uninhibit_calls == []

    path1, done1 = callbacks1.pop()
    done1(path1, True)
    drain1()
    assert app1._suspend_inhibit_holds == 1
    assert app1.uninhibit_calls == []

    app_cls._transcription_finished(app1, generation=0)
    assert app1._suspend_inhibit_holds == 0
    assert app1.uninhibit_calls == [96]
    controller1.close()

    # 2. Foreground finishes before backfill's posted completion runs: stays inhibited until backfill releases.
    app2 = _fake_app(app_cls, inhibit_cookies=[97])
    controller2, meeting2, callbacks2, _timers2, step2, drain2 = _fake_voice_backfill(app2)
    controller2.observe(SimpleNamespace(unavailable=False, meetings=(meeting2,)))
    step2()
    app_cls.write_down(app2, Path("/tmp/fg2"))
    assert app2._suspend_inhibit_holds == 2

    app_cls._transcription_finished(app2, generation=0)
    assert app2._suspend_inhibit_holds == 1
    assert app2.uninhibit_calls == []

    path2, done2 = callbacks2.pop()
    done2(path2, False)
    drain2()
    assert app2._suspend_inhibit_holds == 0
    assert app2.uninhibit_calls == [97]
    controller2.close()

    # 3. Closing backfill during active foreground transcription only releases backfill's hold.
    app3 = _fake_app(app_cls, inhibit_cookies=[98])
    controller3, meeting3, _callbacks3, _timers3, step3, _drain3 = _fake_voice_backfill(app3)
    controller3.observe(SimpleNamespace(unavailable=False, meetings=(meeting3,)))
    step3()
    app_cls.write_down(app3, Path("/tmp/fg3"))
    assert app3._suspend_inhibit_holds == 2

    controller3.close()
    assert app3._suspend_inhibit_holds == 1
    assert app3.uninhibit_calls == []

    app_cls._transcription_finished(app3, generation=0)
    assert app3._suspend_inhibit_holds == 0
    assert app3.uninhibit_calls == [98]
