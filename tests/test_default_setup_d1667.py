# SPDX-License-Identifier: GPL-3.0-or-later
"""D-1662 / D-1667: unified default setup, dynamic sizes, Whistle retirement, and update reuse."""

from zirmeto import campplus_model, cohere_model, nemotron_model, parakeet_model
from zirmeto.default_setup import (
    DefaultSetupController,
    build_default_setup_plan,
    format_transfer_size,
    probe_space,
)
from zirmeto.model_download import ModelStore
from zirmeto.speech_models import SpeechModels
from zirmeto.strings import CATALOG, text


class _FakeModel:
    def __init__(self, state):
        self._state = dict(state)
        self.download_calls = []
        self.cancel_calls = []
        self.retry_calls = []

    def snapshot(self):
        return dict(self._state)

    def download(self, model_id=None):
        self.download_calls.append(model_id)
        if "cohere" in self._state and model_id == cohere_model.MODEL_ID:
            c = dict(self._state["cohere"])
            c.update(busy=True, downloading=True, error=False)
            self._state["cohere"] = c
        else:
            self._state.update(busy=True, downloading=True, error=False)
        return True

    def cancel_download(self, model_id=None):
        self.cancel_calls.append(model_id)
        if "cohere" in self._state and model_id == cohere_model.MODEL_ID:
            c = dict(self._state["cohere"])
            c.update(busy=False, downloading=False)
            self._state["cohere"] = c
        else:
            self._state.update(busy=False, downloading=False)

    def retry(self):
        self.retry_calls.append(True)
        self._state.update(busy=True, error=False)
        return True


def _speech_state(*, cohere_avail=True, cohere_dl=False, cohere_err=False, pk_avail=True, pk_dl=False):
    return dict(
        available=pk_avail,
        downloaded=pk_dl,
        busy=False,
        downloading=False,
        percent=100 if pk_dl else 0,
        error=False,
        selected=cohere_model.MODEL_ID if cohere_dl else (parakeet_model.MODEL_ID if pk_dl else ""),
        cohere=dict(
            available=cohere_avail,
            downloaded=cohere_dl,
            busy=False,
            downloading=False,
            percent=100 if cohere_dl else 0,
            error=cohere_err,
        ),
    )


def _opt_state(*, avail=True, dl=False, ready=False, err=False):
    return dict(
        available=avail,
        downloaded=dl,
        ready=ready,
        busy=False,
        downloading=False,
        percent=100 if dl else 0,
        error=err,
    )


def test_dynamic_remaining_bytes_all_three_and_voices_only():
    speech = _FakeModel(_speech_state(cohere_dl=False))
    diar = _FakeModel(_opt_state(dl=False, ready=False))
    voices = _FakeModel(_opt_state(dl=False, ready=False))

    plan = build_default_setup_plan(speech, diar, voices)
    expected_total = cohere_model.DOWNLOAD_BYTES + nemotron_model.DOWNLOAD_BYTES + campplus_model.DOWNLOAD_BYTES
    assert expected_total == 389_507_830
    assert plan.remaining_download_bytes == expected_total
    assert format_transfer_size(plan.remaining_download_bytes) == "390 MB"
    assert plan.remaining_installed_bytes == (
        cohere_model.INSTALLED_BYTES + nemotron_model.INSTALLED_BYTES + campplus_model.INSTALLED_BYTES
    )
    assert plan.needs_setup is True
    assert [c.id for c in plan.missing_components] == ["cohere", "diarization", "voices"]

    # If only voice recognition is missing, show 28 MB (27,138,478 bytes rounded up once).
    speech_ready = _FakeModel(_speech_state(cohere_dl=True))
    diar_ready = _FakeModel(_opt_state(dl=True, ready=True))
    plan_voices_only = build_default_setup_plan(speech_ready, diar_ready, voices)
    assert plan_voices_only.remaining_download_bytes == campplus_model.DOWNLOAD_BYTES
    assert format_transfer_size(plan_voices_only.remaining_download_bytes) == "28 MB"
    assert [c.id for c in plan_voices_only.missing_components] == ["voices"]


def test_never_prompts_when_verified_and_respects_parakeet_and_opt_out():
    speech_ready = _FakeModel(_speech_state(cohere_dl=True))
    diar_ready = _FakeModel(_opt_state(dl=True, ready=True))
    voices_ready = _FakeModel(_opt_state(dl=True, ready=True))

    # All verified -> never prompt.
    plan = build_default_setup_plan(speech_ready, diar_ready, voices_ready)
    assert plan.needs_setup is False
    assert plan.remaining_download_bytes == 0
    assert plan.all_ready is True

    # Explicit Parakeet choice already verified -> Cohere is not forced into default setup.
    pk_speech = _FakeModel(_speech_state(cohere_dl=False, pk_dl=True))
    plan_pk = build_default_setup_plan(pk_speech, diar_ready, voices_ready, speech_preference=parakeet_model.MODEL_ID)
    assert plan_pk.needs_setup is False
    assert plan_pk.remaining_download_bytes == 0

    # Explicit voice opt-out -> CAM++ excluded.
    voices_missing = _FakeModel(_opt_state(dl=False, ready=False))
    plan_optout = build_default_setup_plan(speech_ready, diar_ready, voices_missing, voice_opted_out=True)
    assert plan_optout.needs_setup is False
    assert plan_optout.remaining_download_bytes == 0


def test_no_transfer_before_consent_cancel_and_retry_missing_only():
    speech = _FakeModel(_speech_state(cohere_dl=False))
    diar = _FakeModel(_opt_state(dl=False, ready=False))
    voices = _FakeModel(_opt_state(dl=False, ready=False))
    ctrl = DefaultSetupController()

    # Zero transfers before explicit begin().
    ctrl.advance(speech, diar, voices)
    assert not speech.download_calls and not diar.download_calls and not voices.download_calls

    # Single explicit begin() starts all three missing components.
    assert ctrl.begin(speech, diar, voices) is True
    assert speech.download_calls == [cohere_model.MODEL_ID]
    assert diar.download_calls == [None]
    assert voices.download_calls == [None]

    # Cancel stops active downloads and prevents automatic restart.
    ctrl.cancel(speech, diar, voices)
    assert speech.cancel_calls == [cohere_model.MODEL_ID]
    assert diar.cancel_calls == [None]
    assert voices.cancel_calls == [None]
    ctrl.advance(speech, diar, voices)
    assert len(speech.download_calls) == 1

    # Partial failure: Cohere succeeds, diarization fails, voices succeeds -> retry_missing retries ONLY diarization.
    speech._state["cohere"].update(downloaded=True, busy=False, downloading=False, error=False)
    diar._state.update(downloaded=False, ready=False, busy=False, downloading=False, error=True)
    voices._state.update(downloaded=True, ready=True, busy=False, downloading=False, error=False)
    assert ctrl.retry_missing(speech, diar, voices) is True
    assert len(speech.download_calls) == 1  # verified Cohere NOT re-downloaded
    assert len(voices.download_calls) == 1  # verified CAM++ NOT re-downloaded
    assert len(diar.download_calls) == 2  # only missing diarization retried


def test_unsupported_component_keeps_working_components():
    speech = _FakeModel(_speech_state(cohere_avail=True, cohere_dl=False))
    diar_unsupported = _FakeModel(_opt_state(avail=False, dl=False, ready=False))
    voices_unsupported = _FakeModel(_opt_state(avail=False, dl=False, ready=False))
    plan = build_default_setup_plan(speech, diar_unsupported, voices_unsupported)
    assert [c.id for c in plan.missing_components] == ["cohere"]
    assert plan.remaining_download_bytes == cohere_model.DOWNLOAD_BYTES


def test_speech_models_retires_whistle_and_reuses_verified_cohere_across_update(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    monkeypatch.delenv("ZIRMETO_COHERE_MODEL", raising=False)
    store = ModelStore(
        root=tmp_path / "xdg-data" / "zirmeto" / "models",
        user_agent="CassiniTalk/test (GNOME; Linux; source)",
    )

    # Fresh install with no downloaded models: Whistle is retired, selected is "" (no network calls).
    net_called = False

    def fail_net(*_a, **_k):
        nonlocal net_called
        net_called = True
        raise AssertionError("No network transfer on launch or update")

    monkeypatch.setattr(store, "fetch_manifest", fail_net)
    persisted = []
    prefs = []
    sm = SpeechModels(
        "whistle",
        persisted.append,
        lambda: None,
        store=store,
        parakeet_available=lambda: True,
        cohere_available=lambda: True,
        preference="whistle",
        persist_preference=prefs.append,
    )
    sm.wait_inspected()
    snap = sm.snapshot()
    assert snap["selected"] == ""
    assert sm.ready() is False
    assert sm.select("whistle") is False
    assert prefs[-1] == "auto"
    assert net_called is False
    sm.close()

    # Simulate pre-existing verified Cohere install surviving a Linux package update:
    # zero bytes transferred, Cohere discovered & selected automatically on restart.
    verified_dir = store._directory(cohere_model.MODEL_ID, cohere_model.REVISION)
    verified_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        SpeechModels,
        "_verified_cohere",
        lambda self, *, cancelled=None: verified_dir,
    )
    sm2 = SpeechModels(
        "",
        persisted.append,
        lambda: None,
        store=store,
        parakeet_available=lambda: True,
        cohere_available=lambda: True,
        preference="auto",
        persist_preference=prefs.append,
    )
    sm2.wait_inspected()
    snap2 = sm2.snapshot()
    assert snap2["cohere"]["downloaded"] is True
    assert snap2["selected"] == cohere_model.MODEL_ID
    assert sm2.ready() is True
    assert net_called is False
    sm2.close()


def test_default_setup_strings_exist_in_all_supported_languages():
    required_keys = (
        "models.defaultSetup.title",
        "models.defaultSetup.body",
        "models.defaultSetup.details",
        "models.defaultSetup.sizes",
        "models.defaultSetup.lowSpace",
        "models.defaultSetup.componentSizes",
        "models.defaultSetup.pending",
        "models.defaultSetup.downloading",
        "models.defaultSetup.ready",
        "models.defaultSetup.partialFailure",
        "models.defaultSetup.privacy",
        "models.defaultSetup.downloadAction",
        "models.defaultSetup.retryAction",
        "models.defaultSetup.noAutoRouting",
    )
    for key in required_keys:
        assert key in CATALOG, f"Missing string key {key}"
    # Verify fallback & download-failed messages no longer mention Whistle in any locale.
    from zirmeto.i18n import using_language

    for lang in ("en", "it", "fr", "es", "pt-BR", "pt-PT"):
        with using_language(lang):
            for key in (
                "models.cohereNano.removedFallback",
                "models.cohereNano.invalidFallback",
                "models.parakeetUltra.removedFallback",
                "models.parakeetUltra.invalidFallback",
            ):
                assert "Whistle" not in text(key), f"{key} ({lang}) still mentions Whistle"
            assert "Whistle" not in text("errors.modelDownloadFailed.line", model="Cohere")


def test_default_setup_distinguishes_installed_size_from_required_free_space_and_probes_off_thread(tmp_path):
    import threading
    from collections import namedtuple

    from durable import durable

    from zirmeto.model_download import SMALL_LIMIT, recording_reserve

    Usage = namedtuple("Usage", ["total", "used", "free"])
    total = 200 * 1024**3
    reserve = recording_reserve(total)

    speech = _FakeModel(_speech_state(cohere_dl=False))
    diar = _FakeModel(_opt_state(dl=False, ready=False))
    voices = _FakeModel(_opt_state(dl=False, ready=False))

    # Free space exceeds final installed weights, but is below staging + installed + metadata + reserve.
    low_free = (
        cohere_model.INSTALLED_BYTES + nemotron_model.INSTALLED_BYTES + campplus_model.INSTALLED_BYTES + 10_000_000
    )
    entered, release, done = threading.Event(), threading.Event(), threading.Event()
    caller_tid = threading.get_ident()

    def blocked_disk_usage(_path):
        assert threading.get_ident() != caller_tid, "disk_usage ran on caller/GTK thread"
        entered.set()
        durable(release, "release blocked disk_usage probe")
        return Usage(total=total, used=total - low_free, free=low_free)

    low_store = ModelStore(
        root=tmp_path / "models-low",
        user_agent="CassiniTalk/test (GNOME; Linux; source)",
        disk_usage=blocked_disk_usage,
    )
    ctrl = DefaultSetupController()
    assert ctrl.refresh_space(low_store, on_ready=done.set) is True
    durable(entered, "disk probe entered worker thread")
    # Calling build_default_setup_plan while probe is blocked NEVER blocks the caller.
    unblocked_plan = build_default_setup_plan(speech, diar, voices, space=ctrl.cached_space())
    assert unblocked_plan.free_bytes is None
    release.set()
    durable(done, "disk probe finished and invoked on_ready")

    plan_low = build_default_setup_plan(speech, diar, voices, space=ctrl.cached_space())
    expected_overhead = 3 * 2 * SMALL_LIMIT
    expected_required = (
        plan_low.remaining_download_bytes + plan_low.remaining_installed_bytes + expected_overhead + reserve
    )
    assert plan_low.staging_overhead_bytes == expected_overhead
    assert plan_low.reserve_bytes == reserve
    assert plan_low.required_free_bytes == expected_required
    assert plan_low.required_free_bytes > plan_low.remaining_installed_bytes
    assert plan_low.has_enough_space is False

    # Low space blocks DefaultSetupController.begin() before any network transfer starts.
    assert ctrl.begin(speech, diar, voices) is False
    assert not speech.download_calls and not diar.download_calls and not voices.download_calls

    # With exact required_free_bytes available, setup is allowed.
    ok_store = ModelStore(
        root=tmp_path / "models-ok",
        user_agent="CassiniTalk/test (GNOME; Linux; source)",
        disk_usage=lambda _p: Usage(total=total, used=total - expected_required, free=expected_required),
    )
    ctrl.set_space(*probe_space(ok_store))
    plan_ok = build_default_setup_plan(speech, diar, voices, space=ctrl.cached_space())
    assert plan_ok.has_enough_space is True
    assert ctrl.begin(speech, diar, voices) is True
    assert speech.download_calls == [cohere_model.MODEL_ID]


def test_parakeet_preference_deadlock_recovers_on_default_setup_consent(tmp_path, monkeypatch):
    monkeypatch.delenv("ZIRMETO_COHERE_MODEL", raising=False)
    store = ModelStore(
        root=tmp_path / "models",
        user_agent="CassiniTalk/test (GNOME; Linux; source)",
    )
    verified_dir = store._directory(cohere_model.MODEL_ID, cohere_model.REVISION)
    verified_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(SpeechModels, "_verified_cohere", lambda self, *, cancelled=None: verified_dir)

    prefs = []
    sm = SpeechModels(
        parakeet_model.MODEL_ID,
        lambda _v: None,
        lambda: None,
        store=store,
        parakeet_available=lambda: True,
        cohere_available=lambda: True,
        preference=parakeet_model.MODEL_ID,
        persist_preference=prefs.append,
    )
    try:
        sm.wait_inspected()
        # Parakeet was chosen explicitly but is missing; Cohere is verified on disk -> selected is "".
        assert sm.snapshot()["selected"] == ""
        assert sm.snapshot()["cohere"]["downloaded"] is True
        diar = _FakeModel(_opt_state(dl=True, ready=True))
        voices = _FakeModel(_opt_state(dl=True, ready=True))
        plan = build_default_setup_plan(sm, diar, voices, speech_preference=parakeet_model.MODEL_ID)
        assert plan.all_ready is False  # Never declares all_ready while selected == ""!

        # Consenting to default setup resets deadlocked Parakeet preference to auto -> Cohere activates.
        ctrl = DefaultSetupController()
        assert ctrl.begin(sm, diar, voices, speech_preference=parakeet_model.MODEL_ID) is True
        assert prefs[-1] == "auto"
        assert sm.snapshot()["selected"] == cohere_model.MODEL_ID
        assert sm.ready() is True
    finally:
        sm.close()


def test_queue_saved_for_later_never_sticks_queued_without_model(tmp_path):
    from types import SimpleNamespace

    from test_library import capture

    from zirmeto.capture_guard import _queue_saved, queue_saved_for_later
    from zirmeto.meeting_store import read_metadata

    root = tmp_path / "library"
    root.mkdir()
    directory = capture(root).directory
    speech = _FakeModel(_speech_state(cohere_dl=False))
    app = SimpleNamespace(speech_models=speech)

    assert _queue_saved(app, directory) is False
    assert queue_saved_for_later(directory, queued_model="") is False
    assert read_metadata(directory)["transcript"]["status"] == "none"


def test_no_speech_runtime_never_launches_retired_whistle(tmp_path):
    from durable import Finished
    from test_library import capture

    from zirmeto.meeting_store import read_metadata
    from zirmeto.transcription import TranscriptionQueue

    root = tmp_path / "library"
    root.mkdir()
    directory = capture(root).directory
    finished = Finished()
    queue = TranscriptionQueue(lambda _: None, finished, root=root, bundle=tmp_path, models=None)
    try:
        assert queue.enqueue(directory)
        finished.wait(1, exactly=True)
        assert read_metadata(directory)["transcript"]["status"] == "none"
    finally:
        queue.close()


def test_write_down_again_preserves_historical_whistle_transcript_on_missing_or_failed_model(tmp_path):
    from types import SimpleNamespace

    from durable import Finished
    from test_library import capture

    from zirmeto.meeting_store import read_metadata, update_metadata
    from zirmeto.transcription import REFERENCE, TranscriptionQueue

    for mode in ("missing-model", "failed-load"):
        root = tmp_path / mode
        root.mkdir()
        directory = capture(root).directory
        prior = dict(status="done", reference=REFERENCE, model="whistle")
        (directory / "transcript.json").write_text('{"format":"cassini.words.v1","items":[]}\n')
        update_metadata(directory, transcript=prior, etaMinutes=None, error=None)

        if mode == "missing-model":
            models = SimpleNamespace(
                snapshot=lambda: dict(selected=""),
                choice_for_job=lambda: "",
            )
        else:
            models = SimpleNamespace(
                snapshot=lambda: dict(selected=cohere_model.MODEL_ID),
                choice_for_job=lambda: cohere_model.MODEL_ID,
                start_cohere=lambda *a, **k: None,
            )

        finished = Finished()
        queue = TranscriptionQueue(lambda _: None, finished, root=root, bundle=tmp_path, models=models)
        try:
            assert queue.enqueue(directory)
            finished.wait(1, exactly=True)
            saved = read_metadata(directory)
            assert saved["transcript"] == prior
            assert (directory / "transcript.json").is_file()
        finally:
            queue.close()


def test_fresh_install_record_setup_then_transcribe_without_settings_visit(tmp_path):
    import pytest

    pytest.importorskip("gi")
    from types import SimpleNamespace

    from durable import Finished
    from test_library import capture

    from zirmeto.main import ZirmetoApplication
    from zirmeto.meeting_store import read_metadata
    from zirmeto.transcription import TranscriptionQueue

    root = tmp_path / "library"
    root.mkdir()
    directory = capture(root).directory
    second_dir = capture(root).directory
    assert read_metadata(directory)["transcript"]["status"] == "none"

    class FakeCohereClient:
        def __init__(self):
            self.transcript_style = "clean"

        def start(self):
            pass

        def close(self):
            pass

        def is_alive(self):
            return True

        def process_tracks(self, tracks, notify):
            notify(dict(type="planned", etaMinutes=0))
            notify(
                dict(
                    type="progress",
                    trackId=tracks[0]["id"],
                    trackOrder=0,
                    language="en",
                    etaMinutes=0,
                    words=[dict(startMs=0, endMs=500, text="hello")],
                )
            )
            return dict(diagnostics=[])

    speech_state = _speech_state(cohere_dl=False)

    class FakeSpeech(_FakeModel):
        def ready(self):
            return bool(self._state["selected"])

        def choice_for_job(self, **_kwargs):
            return self._state["selected"]

        def start_cohere(self, _bundle, *, register, **_kwargs):
            client = FakeCohereClient()
            register(client)
            client.start()
            return client

    speech = FakeSpeech(speech_state)
    diar = _FakeModel(_opt_state(dl=False, ready=False))
    voices = _FakeModel(_opt_state(dl=False, ready=False))
    finished = Finished()
    queue = TranscriptionQueue(lambda _: None, finished, root=root, bundle=tmp_path, models=speech)
    opened_setup = []

    class FakeApp:
        _quitting = False
        _capture_exiting = False
        speech_models = speech
        diarization_models = diar
        voice_models = voices
        recording_settings = None
        meeting_trash = SimpleNamespace(hides=lambda _d: False, waits=lambda _d: False)
        transcriber = queue
        default_setup = DefaultSetupController()
        default_setup_dialog = None
        settings_dialog = None
        voice_backfill = None
        voice_setup = SimpleNamespace(advance=lambda *_a: None)
        _transcription_holds = 0
        _transcription_stops = set()

        def __init__(self):
            self._pending_transcribe_after_setup = []
            self._setup_prompt_dismissed = False

        def hold(self):
            pass

        def _ensure_transcriber(self):
            pass

        def _model_notices(self):
            pass

        def _refresh_speaker_dialogs(self):
            pass

        def close_voice_question(self):
            pass

        def open_default_setup(self, parent=None):
            opened_setup.append(True)
            return SimpleNamespace(closed=False)

        _speech_model_ready = ZirmetoApplication._speech_model_ready
        default_setup_plan = ZirmetoApplication.default_setup_plan
        write_down = ZirmetoApplication.write_down
        start_default_setup = ZirmetoApplication.start_default_setup
        dismiss_default_setup = ZirmetoApplication.dismiss_default_setup
        _advance_voice_setup = ZirmetoApplication._advance_voice_setup
        _models_changed = ZirmetoApplication._models_changed

    app = FakeApp()
    try:
        # 1. Background post-record resume & auto-write do not open setup or download anything.
        app.write_down(directory, resume=True)
        app.write_down(directory, user_initiated=False)
        assert not opened_setup and not speech.download_calls
        assert read_metadata(directory)["transcript"]["status"] == "none"

        # 2. User clicks Transcribe on the recording screen -> opens unified setup directly.
        app.write_down(directory, resume=False)
        assert len(opened_setup) == 1
        assert not speech.download_calls
        assert app._pending_transcribe_after_setup == [directory]

        # 3. User clicks Not now -> zero transfers, repeated auto-write recordings stay quiet.
        app.dismiss_default_setup()
        assert not app._pending_transcribe_after_setup
        app.write_down(second_dir, user_initiated=False)
        assert len(opened_setup) == 1
        assert not speech.download_calls
        assert read_metadata(directory)["transcript"]["status"] == "none"

        # 4. User returns later, clicks Transcribe -> consents to unified setup -> completes -> auto-transcribes.
        app.write_down(directory, resume=False)
        assert len(opened_setup) == 2
        assert app.start_default_setup() is True
        assert speech.download_calls == [cohere_model.MODEL_ID]
        assert diar.download_calls == [None]
        assert voices.download_calls == [None]

        # Simulate Cohere verification completing.
        speech._state["cohere"].update(downloaded=True, busy=False, downloading=False)
        speech._state["selected"] = cohere_model.MODEL_ID
        app._models_changed()
        finished.wait(1, exactly=True)
        saved = read_metadata(directory)
        assert saved["transcript"]["status"] == "done"
        assert saved["transcript"]["model"] == cohere_model.MODEL_TAG

        # 5. Upgrading user with Cohere + Nemotron ready but CAM++ missing (28 MB):
        #    Transcribe offers the 28 MB setup; Not now immediately proceeds to transcribe with Cohere.
        diar._state.update(downloaded=True, ready=True, busy=False, downloading=False)
        voices._state.update(downloaded=False, ready=False, busy=False, downloading=False)
        app._models_changed()
        assert app.default_setup.active is False
        app._setup_prompt_dismissed = False
        plan = app.default_setup_plan()
        assert plan.needs_setup is True
        assert format_transfer_size(plan.remaining_download_bytes) == "28 MB"
        app.write_down(second_dir, resume=False)
        assert len(opened_setup) == 3
        assert app._pending_transcribe_after_setup == [second_dir]
        app.dismiss_default_setup()
        finished.wait(2, exactly=True)
        assert read_metadata(second_dir)["transcript"]["status"] == "done"
        assert read_metadata(second_dir)["transcript"]["model"] == cohere_model.MODEL_TAG
    finally:
        queue.close()


def test_open_default_setup_never_caches_unmapped_dialog_without_window():
    import pytest

    pytest.importorskip("gi")
    from zirmeto.main import ZirmetoApplication

    class FakeDialog:
        closed = False

        def __init__(self):
            self.refreshed = 0
            self.presented_on = []

        def refresh(self):
            self.refreshed += 1

        def get_mapped(self):
            return False

        def present(self, parent):
            self.presented_on.append(parent)

    class HeadlessApp:
        default_setup_dialog = None
        speech_models = None
        diarization_models = None
        voice_models = None
        default_setup = DefaultSetupController()

        def get_active_window(self):
            return None

        _default_setup_store = ZirmetoApplication._default_setup_store
        refresh_default_setup_space = ZirmetoApplication.refresh_default_setup_space
        open_default_setup = ZirmetoApplication.open_default_setup

    app = HeadlessApp()
    assert app.open_default_setup() is None
    assert app.default_setup_dialog is None

    # An existing unmapped dialog is refreshed and re-presented on the supplied parent.
    stub = FakeDialog()
    parent = object()
    app.default_setup_dialog = stub
    assert app.open_default_setup(parent=parent) is stub
    assert stub.refreshed == 1
    assert stub.presented_on == [parent]


def test_dialog_primary_recovers_parakeet_preference_when_weights_on_disk(tmp_path, monkeypatch):
    import pytest

    pytest.importorskip("gi")
    from types import SimpleNamespace

    from durable import Finished
    from test_library import capture

    from zirmeto.default_setup_dialog import DefaultSetupDialog
    from zirmeto.main import ZirmetoApplication
    from zirmeto.meeting_store import read_metadata
    from zirmeto.transcription import TranscriptionQueue

    monkeypatch.delenv("ZIRMETO_COHERE_MODEL", raising=False)
    store = ModelStore(
        root=tmp_path / "models",
        user_agent="CassiniTalk/test (GNOME; Linux; source)",
    )
    verified_dir = store._directory(cohere_model.MODEL_ID, cohere_model.REVISION)
    verified_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(SpeechModels, "_verified_cohere", lambda self, *, cancelled=None: verified_dir)

    class FakeCohereClient:
        def __init__(self, *_a, **_k):
            self.transcript_style = "clean"

        def start(self):
            pass

        def close(self):
            pass

        def is_alive(self):
            return True

        def process_tracks(self, tracks, notify):
            notify(dict(type="planned", etaMinutes=0))
            notify(
                dict(
                    type="progress",
                    trackId=tracks[0]["id"],
                    trackOrder=0,
                    language="en",
                    etaMinutes=0,
                    words=[dict(startMs=0, endMs=500, text="recovered")],
                )
            )
            return dict(diagnostics=[])

    prefs = []
    sm = SpeechModels(
        parakeet_model.MODEL_ID,
        lambda _v: None,
        lambda: None,
        store=store,
        parakeet_available=lambda: True,
        cohere_available=lambda: True,
        cohere_client_factory=FakeCohereClient,
        preference=parakeet_model.MODEL_ID,
        persist_preference=prefs.append,
    )
    root = tmp_path / "library"
    root.mkdir()
    directory = capture(root).directory
    finished = Finished()
    queue = TranscriptionQueue(lambda _: None, finished, root=root, bundle=tmp_path, models=sm)

    class FakeSettings:
        def __init__(self):
            self.values = {
                "speech-model-preference": parakeet_model.MODEL_ID,
                "voice-setup": "enabled",
                "remember-voices": True,
            }

        def get_string(self, key):
            return self.values[key]

        def get_boolean(self, key):
            return self.values[key]

        def set_string(self, key, value):
            self.values[key] = value

        def set_boolean(self, key, value):
            self.values[key] = value

    settings = FakeSettings()

    class FakeApp:
        _quitting = False
        _capture_exiting = False
        speech_models = sm
        diarization_models = _FakeModel(_opt_state(dl=True, ready=True))
        voice_models = _FakeModel(_opt_state(dl=True, ready=True))
        recording_settings = settings
        meeting_trash = SimpleNamespace(hides=lambda _d: False, waits=lambda _d: False)
        transcriber = queue
        default_setup = DefaultSetupController()
        default_setup_dialog = None
        settings_dialog = None
        voice_backfill = None
        voice_setup = SimpleNamespace(advance=lambda *_a: None)
        _transcription_holds = 0
        _transcription_stops = set()

        def __init__(self):
            self._pending_transcribe_after_setup = [directory]
            self._setup_prompt_dismissed = False

        def hold(self):
            pass

        def _ensure_transcriber(self):
            pass

        def close_voice_question(self):
            pass

        _speech_model_ready = ZirmetoApplication._speech_model_ready
        default_setup_plan = ZirmetoApplication.default_setup_plan
        write_down = ZirmetoApplication.write_down
        start_default_setup = ZirmetoApplication.start_default_setup

    try:
        sm.wait_inspected()
        app = FakeApp()
        plan = app.default_setup_plan()
        assert plan.needs_setup is False
        assert plan.all_ready is False
        assert plan.needs_activation is True

        # Drive the dialog's primary action stub directly (no display required).
        closed = []
        refreshed = []
        dialog_stub = SimpleNamespace(
            app=app,
            _plan=app.default_setup_plan,
            close=lambda: closed.append(True),
            refresh=lambda: refreshed.append(True),
        )
        DefaultSetupDialog._on_primary(dialog_stub)
        assert not closed
        assert refreshed == [True]
        assert prefs[-1] == "auto"
        assert sm.snapshot()["selected"] == cohere_model.MODEL_ID
        finished.wait(1, exactly=True)
        saved = read_metadata(directory)
        assert saved["transcript"]["status"] == "done"
        assert saved["transcript"]["model"] == cohere_model.MODEL_TAG
    finally:
        queue.close()
        sm.close()


def test_closing_dialog_during_active_download_preserves_pending_transcription(tmp_path):
    import pytest

    pytest.importorskip("gi")
    from types import SimpleNamespace

    from durable import Finished
    from test_library import capture

    from zirmeto.main import ZirmetoApplication
    from zirmeto.meeting_store import read_metadata
    from zirmeto.transcription import TranscriptionQueue

    root = tmp_path / "library"
    root.mkdir()
    directory = capture(root).directory

    class FakeCohereClient:
        def __init__(self):
            self.transcript_style = "clean"

        def start(self):
            pass

        def close(self):
            pass

        def is_alive(self):
            return True

        def process_tracks(self, tracks, notify):
            notify(dict(type="planned", etaMinutes=0))
            notify(
                dict(
                    type="progress",
                    trackId=tracks[0]["id"],
                    trackOrder=0,
                    language="en",
                    etaMinutes=0,
                    words=[dict(startMs=0, endMs=500, text="after-close")],
                )
            )
            return dict(diagnostics=[])

    class FakeSpeech(_FakeModel):
        def ready(self):
            return bool(self._state["selected"])

        def choice_for_job(self, **_kwargs):
            return self._state["selected"]

        def start_cohere(self, _bundle, *, register, **_kwargs):
            client = FakeCohereClient()
            register(client)
            client.start()
            return client

    speech = FakeSpeech(_speech_state(cohere_dl=False))
    diar = _FakeModel(_opt_state(dl=False, ready=False))
    voices = _FakeModel(_opt_state(dl=False, ready=False))
    finished = Finished()
    queue = TranscriptionQueue(lambda _: None, finished, root=root, bundle=tmp_path, models=speech)

    class FakeApp:
        _quitting = False
        _capture_exiting = False
        speech_models = speech
        diarization_models = diar
        voice_models = voices
        recording_settings = None
        meeting_trash = SimpleNamespace(hides=lambda _d: False, waits=lambda _d: False)
        transcriber = queue
        default_setup = DefaultSetupController()
        default_setup_dialog = None
        settings_dialog = None
        voice_backfill = None
        voice_setup = SimpleNamespace(advance=lambda *_a: None)
        _transcription_holds = 0
        _transcription_stops = set()

        def __init__(self):
            self._pending_transcribe_after_setup = [directory]
            self._setup_prompt_dismissed = False

        def hold(self):
            pass

        def _ensure_transcriber(self):
            pass

        def _model_notices(self):
            pass

        def _refresh_speaker_dialogs(self):
            pass

        def close_voice_question(self):
            pass

        _speech_model_ready = ZirmetoApplication._speech_model_ready
        default_setup_plan = ZirmetoApplication.default_setup_plan
        write_down = ZirmetoApplication.write_down
        start_default_setup = ZirmetoApplication.start_default_setup
        dismiss_default_setup = ZirmetoApplication.dismiss_default_setup
        _advance_voice_setup = ZirmetoApplication._advance_voice_setup
        _models_changed = ZirmetoApplication._models_changed

    app = FakeApp()
    try:
        assert app.start_default_setup() is True
        # Controller must remain active while downloads are in flight!
        assert app.default_setup.active is True
        # Closing the dialog while downloads run must NOT drop pending transcription.
        app.dismiss_default_setup()
        assert app._pending_transcribe_after_setup == [directory]

        # Download finishes -> _models_changed() transcribes the pending recording.
        speech._state["cohere"].update(downloaded=True, busy=False, downloading=False)
        speech._state["selected"] = cohere_model.MODEL_ID
        diar._state.update(downloaded=True, ready=True, busy=False, downloading=False)
        voices._state.update(downloaded=True, ready=True, busy=False, downloading=False)
        app._models_changed()
        assert app.default_setup.active is False
        finished.wait(1, exactly=True)
        saved = read_metadata(directory)
        assert saved["transcript"]["status"] == "done"
        assert saved["transcript"]["model"] == cohere_model.MODEL_TAG
    finally:
        queue.close()


def test_needs_activation_requires_available_downloaded_cohere():
    # Sherpa-only build (Cohere unavailable), Nemotron + CAM++ ready, Parakeet not downloaded.
    speech = _FakeModel(_speech_state(cohere_avail=False, cohere_dl=False, pk_avail=True, pk_dl=False))
    diar = _FakeModel(_opt_state(dl=True, ready=True))
    voices = _FakeModel(_opt_state(dl=True, ready=True))
    plan = build_default_setup_plan(speech, diar, voices)
    assert plan.needs_setup is False
    assert plan.needs_activation is False
    assert plan.all_ready is False
    assert plan.speech_selected is False
    assert DefaultSetupController().begin(speech, diar, voices) is False


def test_sherpa_only_dialog_routes_to_parakeet_preferences_and_transcribes_pending(tmp_path):
    import pytest

    pytest.importorskip("gi")
    from types import SimpleNamespace

    from durable import Finished
    from test_library import capture

    from zirmeto.default_setup_dialog import DefaultSetupDialog
    from zirmeto.main import ZirmetoApplication
    from zirmeto.meeting_store import read_metadata
    from zirmeto.transcription import TranscriptionQueue

    root = tmp_path / "library"
    root.mkdir()
    directory = capture(root).directory

    class FakeParakeetClient:
        def start(self):
            pass

        def close(self):
            pass

        def is_alive(self):
            return True

        def process_tracks(self, tracks, notify):
            notify(dict(type="planned", etaMinutes=0))
            notify(
                dict(
                    type="progress",
                    trackId=tracks[0]["id"],
                    trackOrder=0,
                    language="en",
                    etaMinutes=0,
                    words=[dict(startMs=0, endMs=500, text="parakeet-ok")],
                )
            )
            return dict(diagnostics=[])

    class FakeSherpaSpeech(_FakeModel):
        def ready(self):
            return bool(self._state["selected"])

        def choice_for_job(self, **_kwargs):
            return self._state["selected"]

        def start_parakeet(self, _bundle, *, register, **_kwargs):
            client = FakeParakeetClient()
            register(client)
            client.start()
            return client

    speech = FakeSherpaSpeech(_speech_state(cohere_avail=False, cohere_dl=False, pk_avail=True, pk_dl=False))
    diar = _FakeModel(_opt_state(dl=True, ready=True))
    voices = _FakeModel(_opt_state(dl=True, ready=True))
    finished = Finished()
    queue = TranscriptionQueue(lambda _: None, finished, root=root, bundle=tmp_path, models=speech)
    opened_prefs = []

    class FakeApp:
        _quitting = False
        _capture_exiting = False
        speech_models = speech
        diarization_models = diar
        voice_models = voices
        recording_settings = None
        meeting_trash = SimpleNamespace(hides=lambda _d: False, waits=lambda _d: False)
        transcriber = queue
        default_setup = DefaultSetupController()
        default_setup_dialog = None
        settings_dialog = None
        voice_backfill = None
        voice_setup = SimpleNamespace(advance=lambda *_a: None)
        _transcription_holds = 0
        _transcription_stops = set()

        def __init__(self):
            self._pending_transcribe_after_setup = [directory]
            self._setup_prompt_dismissed = False

        def hold(self):
            pass

        def _ensure_transcriber(self):
            pass

        def _model_notices(self):
            pass

        def _refresh_speaker_dialogs(self):
            pass

        def open_transcription_preferences(self):
            opened_prefs.append(True)

        _speech_model_ready = ZirmetoApplication._speech_model_ready
        default_setup_plan = ZirmetoApplication.default_setup_plan
        write_down = ZirmetoApplication.write_down
        dismiss_default_setup = ZirmetoApplication.dismiss_default_setup
        _advance_voice_setup = ZirmetoApplication._advance_voice_setup
        _models_changed = ZirmetoApplication._models_changed

    app = FakeApp()
    try:
        closed = []
        dialog_stub = SimpleNamespace(
            app=app,
            closed=False,
            _routed_to_preferences=False,
            _plan=app.default_setup_plan,
            close=lambda: closed.append(True),
            refresh=lambda: None,
        )
        DefaultSetupDialog._on_primary(dialog_stub)
        assert opened_prefs == [True]
        assert closed == [True]
        assert dialog_stub._routed_to_preferences is True
        # Closing after routing to Preferences must keep the pending recording queued.
        DefaultSetupDialog._on_closed(dialog_stub)
        assert app._pending_transcribe_after_setup == [directory]

        # Once Parakeet finishes downloading in Preferences, _models_changed() transcribes it.
        speech._state.update(downloaded=True, selected=parakeet_model.MODEL_ID)
        app._models_changed()
        finished.wait(1, exactly=True)
        saved = read_metadata(directory)
        assert saved["transcript"]["status"] == "done"
        assert saved["transcript"]["model"] == parakeet_model.MODEL_TAG
    finally:
        queue.close()


def test_settings_default_setup_action_activates_directly_without_dialog():
    import pytest

    pytest.importorskip("gi")
    from types import SimpleNamespace

    from zirmeto.settings_dialog import SettingsDialog

    started = []
    opened = []
    rendered = []
    plan = SimpleNamespace(needs_activation=True)
    stub = SimpleNamespace(
        app=SimpleNamespace(
            default_setup_plan=lambda: plan,
            start_default_setup=lambda: started.append(True),
            open_default_setup=lambda parent: opened.append(parent),
        ),
        render_models=lambda: rendered.append(True),
    )
    SettingsDialog._default_setup_action(stub)
    assert started == [True]
    assert rendered == [True]
    assert not opened
