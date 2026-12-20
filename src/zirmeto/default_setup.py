# SPDX-License-Identifier: GPL-3.0-or-later
"""D-1662 / D-1667 unified default setup for transcription, speaker labels and saved voices.

Pure state, dynamic byte calculations and single-consent download orchestration.
No GTK or engine imports belong here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import campplus_model, cohere_model, nemotron_model, parakeet_model
from .model_download import SMALL_LIMIT
from .strings import text


def format_transfer_size(byte_count: int) -> str:
    """Round total compressed transfer bytes up once in decimal MB with localized units.

    Example (D-1662):
      297,453,684 + 64,915,668 + 27,138,478 = 389,507,830 -> 390 MB
      27,138,478 -> 28 MB
    """
    if type(byte_count) is not int or byte_count < 0:
        raise ValueError("Expected nonnegative integer bytes")
    if byte_count == 0:
        return text("format.size", n=0)
    mb = math.ceil(byte_count / 1_000_000)
    if mb < 1000:
        return text("format.size", n=mb)
    gb = math.ceil(byte_count / 100_000_000) / 10
    from .i18n import gettext as _
    from .i18n import number

    return _("{n} GB").format(n=number(gb))


@dataclass(frozen=True)
class SetupComponent:
    id: str
    name_key: str
    purpose_key: str
    download_bytes: int
    installed_bytes: int
    available: bool
    downloaded: bool
    ready: bool
    downloading: bool
    busy: bool
    error: bool
    percent: int
    opted_out: bool = False
    included_in_default: bool = True

    @property
    def needs_download(self) -> bool:
        return self.included_in_default and self.available and not self.opted_out and not self.downloaded


@dataclass(frozen=True)
class DefaultSetupPlan:
    components: tuple[SetupComponent, ...]
    reserve_bytes: int = 0
    free_bytes: int | None = None

    @property
    def missing_components(self) -> tuple[SetupComponent, ...]:
        return tuple(c for c in self.components if c.needs_download)

    @property
    def failed_components(self) -> tuple[SetupComponent, ...]:
        return tuple(
            c for c in self.components if c.included_in_default and c.available and not c.opted_out and c.error
        )

    @property
    def remaining_download_bytes(self) -> int:
        return sum(c.download_bytes for c in self.missing_components)

    @property
    def remaining_installed_bytes(self) -> int:
        return sum(c.installed_bytes for c in self.missing_components)

    @property
    def staging_overhead_bytes(self) -> int:
        """Per-model metadata/notice staging overhead for simultaneous downloads (ModelStore.plan)."""
        return len(self.missing_components) * 2 * SMALL_LIMIT

    @property
    def required_free_bytes(self) -> int:
        """Conservative free space required by ModelStore across simultaneous downloads + recording reserve."""
        if not self.missing_components:
            return 0
        return (
            self.remaining_download_bytes
            + self.remaining_installed_bytes
            + self.staging_overhead_bytes
            + self.reserve_bytes
        )

    @property
    def has_enough_space(self) -> bool:
        if not self.missing_components or self.free_bytes is None:
            return True
        return self.free_bytes >= self.required_free_bytes

    @property
    def needs_setup(self) -> bool:
        return bool(self.missing_components)

    @property
    def downloading(self) -> bool:
        return any(c.downloading for c in self.components if c.included_in_default)

    @property
    def busy(self) -> bool:
        return any(c.busy for c in self.components if c.included_in_default)

    @property
    def has_error(self) -> bool:
        return bool(self.failed_components)

    @property
    def all_ready(self) -> bool:
        required = [c for c in self.components if c.included_in_default and c.available and not c.opted_out]
        return bool(required) and all(c.downloaded and c.ready for c in required)

    @property
    def overall_percent(self) -> int:
        active = [c for c in self.components if c.included_in_default and c.available and not c.opted_out]
        total = sum(c.download_bytes for c in active)
        if total <= 0:
            return 100
        done = 0.0
        for c in active:
            if c.downloaded:
                done += c.download_bytes
            elif c.downloading:
                done += c.download_bytes * (max(0, min(99, c.percent)) / 100.0)
        return min(100, int(done * 100 / total))


def build_default_setup_plan(
    speech_models,
    diarization_models,
    voice_models,
    *,
    speech_preference: str = "auto",
    voice_opted_out: bool = False,
    store=None,
) -> DefaultSetupPlan:
    """Compute the exact missing components, transfer size, installed size and required free space."""
    speech_snap = speech_models.snapshot() if speech_models is not None else {}
    cohere_snap = speech_snap.get("cohere", {})
    parakeet_explicit_ready = (
        speech_preference in (parakeet_model.MODEL_ID, parakeet_model.LEGACY_MODEL_ID)
        and bool(speech_snap.get("available"))
        and bool(speech_snap.get("downloaded"))
    )
    cohere_component = SetupComponent(
        id="cohere",
        name_key="models.cohereNano.name",
        purpose_key="models.cohereNano.description.short",
        download_bytes=cohere_model.DOWNLOAD_BYTES,
        installed_bytes=cohere_model.INSTALLED_BYTES,
        available=bool(cohere_snap.get("available")),
        downloaded=bool(cohere_snap.get("downloaded")),
        ready=bool(cohere_snap.get("downloaded")),
        downloading=bool(cohere_snap.get("downloading")),
        busy=bool(cohere_snap.get("busy")),
        error=bool(cohere_snap.get("error")),
        percent=int(cohere_snap.get("percent", 0)),
        opted_out=False,
        included_in_default=not parakeet_explicit_ready,
    )

    diar_snap = diarization_models.snapshot() if diarization_models is not None else {}
    diar_component = SetupComponent(
        id="diarization",
        name_key="models.tellSpeakersApart.name",
        purpose_key="models.tellSpeakersApart.description.short",
        download_bytes=nemotron_model.DOWNLOAD_BYTES,
        installed_bytes=nemotron_model.INSTALLED_BYTES,
        available=bool(diarization_models is not None and diar_snap.get("available", True)),
        downloaded=bool(diar_snap.get("downloaded")),
        ready=bool(diar_snap.get("ready")),
        downloading=bool(diar_snap.get("downloading")),
        busy=bool(diar_snap.get("busy")),
        error=bool(diar_snap.get("error")),
        percent=int(diar_snap.get("percent", 0)),
        opted_out=False,
        included_in_default=True,
    )

    voice_snap = voice_models.snapshot() if voice_models is not None else {}
    voice_component = SetupComponent(
        id="voices",
        name_key="models.recogniseVoices.name",
        purpose_key="settings.phone.speakers.recognise.subtitle",
        download_bytes=campplus_model.DOWNLOAD_BYTES,
        installed_bytes=campplus_model.INSTALLED_BYTES,
        available=bool(voice_models is not None and voice_snap.get("available", True)),
        downloaded=bool(voice_snap.get("downloaded")),
        ready=bool(voice_snap.get("ready")),
        downloading=bool(voice_snap.get("downloading")),
        busy=bool(voice_snap.get("busy")),
        error=bool(voice_snap.get("error")),
        percent=int(voice_snap.get("percent", 0)),
        opted_out=bool(voice_opted_out),
        included_in_default=True,
    )

    components = (cohere_component, diar_component, voice_component)
    missing = [c for c in components if c.needs_download]
    resolved_store = store
    if resolved_store is None:
        for owner in (speech_models, diarization_models, voice_models):
            candidate = getattr(owner, "store", None)
            if candidate is not None and hasattr(candidate, "plan_new"):
                resolved_store = candidate
                break
    reserve_bytes = 0
    free_bytes = None
    if missing and resolved_store is not None:
        try:
            space = resolved_store.plan_new(
                sum(c.download_bytes for c in missing),
                sum(c.installed_bytes for c in missing),
            )
            reserve_bytes = int(space.reserve_bytes)
            free_bytes = int(space.free_bytes)
        except (OSError, ValueError):
            reserve_bytes = 0
            free_bytes = None
    return DefaultSetupPlan(components=components, reserve_bytes=reserve_bytes, free_bytes=free_bytes)


class DefaultSetupController:
    """Coordinates a single user-initiated download across Cohere, Nemotron and CAM++.

    - Zero transfers occur until `begin()` is called explicitly by the user.
    - Never re-downloads already verified components.
    - Keeps working components when another fails or is unsupported.
    - Allows `retry_missing()` to retry only missing/failed assets.
    - `cancel()` cancels any active downloads and prevents automatic restart.
    """

    def __init__(self):
        self.active = False
        self._started_ids: set[str] = set()
        self._voice_opted_out = False
        self._speech_preference = "auto"

    def begin(
        self,
        speech_models,
        diarization_models,
        voice_models,
        *,
        speech_preference: str = "auto",
        voice_opted_out: bool = False,
    ) -> bool:
        plan = build_default_setup_plan(
            speech_models,
            diarization_models,
            voice_models,
            speech_preference=speech_preference,
            voice_opted_out=voice_opted_out,
        )
        if (not plan.needs_setup and not plan.has_error) or not plan.has_enough_space:
            self.active = False
            return False
        self.active = True
        self._started_ids = set()
        self._speech_preference = speech_preference
        self._voice_opted_out = bool(voice_opted_out)
        self.advance(speech_models, diarization_models, voice_models)
        return True

    def retry_missing(
        self,
        speech_models,
        diarization_models,
        voice_models,
        *,
        speech_preference: str = "auto",
        voice_opted_out: bool = False,
    ) -> bool:
        """Retry only missing or failed components without re-downloading verified ones."""
        return self.begin(
            speech_models,
            diarization_models,
            voice_models,
            speech_preference=speech_preference,
            voice_opted_out=voice_opted_out,
        )

    def cancel(self, speech_models, diarization_models, voice_models):
        self.active = False
        self._started_ids.clear()
        if speech_models is not None and speech_models.snapshot().get("cohere", {}).get("downloading"):
            speech_models.cancel_download(cohere_model.MODEL_ID)
        if diarization_models is not None and diarization_models.snapshot().get("downloading"):
            diarization_models.cancel_download()
        if voice_models is not None and voice_models.snapshot().get("downloading"):
            voice_models.cancel_download()

    def end(self):
        self.active = False
        self._started_ids.clear()

    def advance(self, speech_models, diarization_models, voice_models):
        if not self.active:
            return
        plan = build_default_setup_plan(
            speech_models,
            diarization_models,
            voice_models,
            speech_preference=self._speech_preference,
            voice_opted_out=self._voice_opted_out,
        )
        by_id = {c.id: c for c in plan.components}

        # 1. Start Cohere if missing and not already started/busy/errored in this session.
        cohere = by_id["cohere"]
        if (
            cohere.needs_download
            and not cohere.downloading
            and not cohere.busy
            and "cohere" not in self._started_ids
            and speech_models is not None
            and speech_models.download(cohere_model.MODEL_ID)
        ):
            self._started_ids.add("cohere")

        # 2. Start Nemotron diarization if missing and not already started/busy.
        diar = by_id["diarization"]
        if (
            diar.needs_download
            and not diar.downloading
            and not diar.busy
            and "diarization" not in self._started_ids
            and diarization_models is not None
        ):
            if diarization_models.download():
                self._started_ids.add("diarization")
        elif (
            diar.downloaded
            and not diar.ready
            and diar.error
            and "diarization-retry" not in self._started_ids
            and diarization_models is not None
            and diarization_models.retry()
        ):
            self._started_ids.add("diarization-retry")

        # 3. Start CAM++ saved voices if missing and not opted out.
        voices = by_id["voices"]
        if (
            voices.needs_download
            and not voices.downloading
            and not voices.busy
            and "voices" not in self._started_ids
            and voice_models is not None
        ):
            if voice_models.download():
                self._started_ids.add("voices")
        elif (
            voices.downloaded
            and not voices.ready
            and voices.error
            and "voices-retry" not in self._started_ids
            and voice_models is not None
            and voice_models.retry()
        ):
            self._started_ids.add("voices-retry")

        # End active tracking once all requested items are done or settled (error/cancel).
        remaining_in_flight = any(
            c.included_in_default and c.available and not c.opted_out and (c.downloading or c.busy)
            for c in plan.components
        )
        if not remaining_in_flight and all(
            (not c.needs_download) or (c.id in self._started_ids) for c in plan.components
        ):
            self.active = False
