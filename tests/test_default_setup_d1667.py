# SPDX-License-Identifier: GPL-3.0-or-later
"""D-1662 / D-1667: unified default setup, dynamic sizes, Whistle retirement, and update reuse."""

from zirmeto import campplus_model, cohere_model, nemotron_model, parakeet_model
from zirmeto.default_setup import (
    DefaultSetupController,
    build_default_setup_plan,
    format_transfer_size,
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
    # Verify fallback messages no longer mention Whistle.
    assert "Whistle" not in text("models.cohereNano.removedFallback")
    assert "Whistle" not in text("models.cohereNano.invalidFallback")
