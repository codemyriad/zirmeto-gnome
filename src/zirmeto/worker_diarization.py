# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional D24 step 3b inside either existing recognition worker."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import time
from pathlib import Path

from .diarization import group_tracks
from .live_speakers import MEMORY_STEP_SAMPLES
from .nemotron_model import MODEL_TAG, model_signature_matches
from .received import regular_input
from .sherpa_runtime import runtime_signature_matches
from .speech_threads import final_diarization_threads

PARAMS = dict(minDurationOn=0.3, minDurationOff=0.5)
FORMAT = "cassini.speaker-turns.v1"
MIN_WARM_MEMORY_BYTES = 512 * 1024 * 1024
# With more than this left (2 minutes), the model is loaded again to use all final threads.
MAX_LIVE_MODEL_SAMPLES = 5 * MEMORY_STEP_SAMPLES

LOG = logging.getLogger(__name__)


def available_memory_bytes(meminfo: Path = Path("/proc/meminfo")) -> int | None:
    """Return Linux MemAvailable in bytes, or None when /proc/meminfo is unavailable."""
    try:
        for line in meminfo.read_text(encoding="ascii", errors="ignore").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    except (OSError, ValueError):
        return None
    return None


def has_memory_headroom(*, min_bytes: int = MIN_WARM_MEMORY_BYTES, mem_available=None) -> bool:
    avail = mem_available() if mem_available is not None else available_memory_bytes()
    return avail is None or avail >= min_bytes


class WarmDiarizer:
    """Bounded pre-verified Nemotron handle inside the background speech worker."""

    def __init__(self):
        self.model = None
        self.model_path: str | None = None
        self.runtime_path: str | None = None
        self.model_sig: tuple | None = None
        self.runtime_sig: tuple | None = None
        self.threads: int | None = None

    def _signatures_match(self, model_path: str, runtime_path: str, model_sig, runtime_sig) -> bool:
        if model_sig is not None and not model_signature_matches(model_path, model_sig):
            return False
        return runtime_sig is None or runtime_signature_matches(runtime_path, runtime_sig)

    def revalidate(self, options, *, statvfs=None, mem_available=None) -> bool:
        """Check a carried handle even when live work is disabled. Never load a model here."""
        return self.model is not None and self.warm(
            options, statvfs=statvfs, mem_available=mem_available, allow_load=False, threads=self.threads
        )

    def warm(self, options, *, statvfs=None, mem_available=None, allow_load=True, threads: int | None = None) -> bool:
        from .scratch_budget import live_recordings, shortfall

        if not isinstance(options, dict):
            self.close()
            return False
        model_path = options.get("modelPath")
        runtime_path = options.get("runtimePath")
        if not isinstance(model_path, str) or not model_path or not isinstance(runtime_path, str) or not runtime_path:
            self.close()
            return False
        if not has_memory_headroom(mem_available=mem_available):
            self.close()
            return False
        if shortfall(0, scratch=options.get("scratch"), statvfs=statvfs, recordings=live_recordings(options)):
            self.close()
            return False
        requested_threads = 2 if threads is None else int(threads)
        if (
            self.model is not None
            and self.model_path == model_path
            and self.runtime_path == runtime_path
            and (threads is None or self.threads == requested_threads)
            and self._signatures_match(model_path, runtime_path, self.model_sig, self.runtime_sig)
        ):
            return True
        self.close()
        if not allow_load:
            return False
        try:
            from .nemotron import Nemotron

            instance = Nemotron(model_path, runtime_path, requested_threads)
        except Exception:
            return False
        self.model = instance
        self.model_path = model_path
        self.runtime_path = runtime_path
        self.model_sig = getattr(instance, "_model_sig", None)
        self.runtime_sig = getattr(instance, "_runtime_sig", None)
        self.threads = int(getattr(instance, "threads", requested_threads))
        return True

    def take(self, options, *, threads: int | None = None):
        instance, self.model = self.model, None
        model_path, self.model_path = self.model_path, None
        runtime_path, self.runtime_path = self.runtime_path, None
        model_sig, self.model_sig = self.model_sig, None
        runtime_sig, self.runtime_sig = self.runtime_sig, None
        instance_threads, self.threads = self.threads, None
        if instance is None:
            return None
        if (
            isinstance(options, dict)
            and model_path == options.get("modelPath")
            and runtime_path == options.get("runtimePath")
            and model_path is not None
            and runtime_path is not None
            and (threads is None or instance_threads == int(threads))
            and self._signatures_match(model_path, runtime_path, model_sig, runtime_sig)
        ):
            return instance
        with contextlib.suppress(Exception):
            instance.close()
        return None

    def close(self) -> None:
        instance, self.model = self.model, None
        self.model_path = None
        self.runtime_path = None
        self.model_sig = None
        self.runtime_sig = None
        self.threads = None
        if instance is not None:
            with contextlib.suppress(Exception):
                instance.close()


def valid_group(group):
    return (
        isinstance(group, dict)
        and isinstance(group.get("id"), str)
        and type(group.get("durationMs")) is int
        and group["durationMs"] >= 0
        and isinstance(group.get("inputSHA256"), str)
        and len(group["inputSHA256"]) == 64
        and isinstance(group.get("turns"), list)
        and len(group["turns"]) <= 100000
        and all(
            isinstance(t, dict)
            and all(type(t.get(k)) is int for k in ("speaker", "startMs", "endMs"))
            and t["speaker"] >= 0
            and 0 <= t["startMs"] < t["endMs"] <= group["durationMs"]
            for t in group["turns"]
        )
    )


def eta_minutes(seconds: float) -> int:
    """D11 rounding for a diarization estimate: whole minutes, rounded up; 0 once nothing is left."""
    if not math.isfinite(seconds) or seconds <= 0:
        return 0
    return math.ceil(seconds / 60)


def group_remaining_seconds(duration_ms: int, factor: float, done: int = 0, total: int = 0, elapsed: float = 0.0):
    """D-1270: time left on one group, which falls as the diarizer reports progress.

    Before the first progress report this is the D11/W7 estimate (duration ×
    realtime factor). Afterwards the measured pace of this run decides it, so a
    default factor cannot keep a stale figure on screen for the whole step.
    """
    estimate = duration_ms * factor / 1000
    if type(done) is not int or type(total) is not int or total <= 0 or done <= 0:
        return estimate
    fraction = min(1.0, done / total)
    if elapsed > 0 and math.isfinite(elapsed):
        return elapsed * (1 - fraction) / fraction
    return estimate * (1 - fraction)


def group_checked_ms(duration_ms: int, done: int = 0, total: int = 0) -> int:
    """D121 (D-1411): how much of one running group the diarizer has checked so far."""
    if type(done) is not int or type(total) is not int or total <= 0 or done <= 0:
        return 0
    return min(duration_ms, duration_ms * done // total)


def read_cache(path):
    if not path:
        return {}
    try:
        with regular_input(path) as stream:
            raw = stream.read(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024:
            return {}
        value = json.loads(raw)
        if value.get("format") != FORMAT or value.get("model") != MODEL_TAG or value.get("params") != PARAMS:
            return {}
        groups = value["groups"]
        if not isinstance(groups, list) or len(groups) > 64 or not all(valid_group(g) for g in groups):
            return {}
        return {g["id"]: g for g in groups}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {}


def run(tracks, options, notify, *, statvfs=None, diarization_store=None, warm_diarizer: WarmDiarizer | None = None):
    """Failure keeps D11. Results are streamed in bounded messages, never words."""
    from .diarization_audio import (
        LowDiskFallbackError,
        close_diarization_store,
        pop_staged_for_track,
        rejoin_with_staged,
    )
    from .scratch_budget import live_recordings, shortfall

    live = live_recordings(options)
    by_id = {t["id"]: t for t in tracks}
    cached = read_cache(options.get("storedTurnsPath"))
    model = None
    staged_entry = None
    diagnostics, completed = [], []
    measured_seconds = measured_frames = 0
    staged_groups_reused = 0
    tail_frames_appended = 0
    warm_model_reused = False
    followed_groups = 0
    factor = options.get("realtimeFactor", 0.05)
    if type(factor) not in (int, float) or not math.isfinite(factor) or factor <= 0:
        factor = 0.05
    try:
        groups = group_tracks(tracks, origin=options.get("origin", "own"))
        eligible_groups = [group for group in groups if group["eligible"]]
        staged_idx: int | None = None
        if diarization_store:
            # G14: retain at most one single-track eligible staged file up front and
            # immediately close every other entry so <= 1 scratch file is ever open.
            for idx, group in enumerate(eligible_groups):
                if len(group["tracks"]) != 1:
                    continue
                candidate = pop_staged_for_track(diarization_store, by_id[group["tracks"][0]])
                if candidate is None:
                    continue
                if staged_entry is None and not candidate.closed:
                    staged_idx = idx
                    staged_entry = candidate
                else:
                    candidate.close()
            close_diarization_store(diarization_store)

        # Process any staged group first so its scratch file is consumed and closed
        # before any other group runs scratch budgeting or rejoin, then emit results
        # in canonical group_tracks order via next_emit.
        if staged_idx is not None and staged_idx > 0:
            exec_order = [staged_idx, *range(0, staged_idx), *range(staged_idx + 1, len(eligible_groups))]
        else:
            exec_order = list(range(len(eligible_groups)))
        outcomes: dict[int, tuple] = {}
        next_emit = 0
        # Estimated seconds for the groups that run after each one (D-1270).
        later_seconds = {
            idx: sum(eligible_groups[j]["durationMs"] for j in exec_order[pos + 1 :]) * factor / 1000
            for pos, idx in enumerate(exec_order)
        }
        # D121 (D-1411): Speakers & matching progress, as group audio checked of the
        # eligible groups' total. A finished group (run, reused, too short or skipped)
        # counts whole; the running one counts by the diarizer's own done/total.
        speakers_total_ms = sum(group["durationMs"] for group in eligible_groups)
        checked_ms = 0

        for idx in exec_order:
            group = eligible_groups[idx]
            identifier = group["id"]
            staged = followed = None
            if idx == staged_idx:
                staged = staged_entry
                staged_entry = None
                if len(eligible_groups) == 1:
                    followed = staged.speakers
            try:
                staged_ms = (staged.total_frames * 1000 // 16000) if staged is not None and not staged.closed else 0
                # G14: too little disk for this group's temp audio keeps D11,
                # as any other failure does, without creating the file.
                short = shortfall(
                    max(0, group["durationMs"] - staged_ms),
                    scratch=options.get("scratch"),
                    statvfs=statvfs,
                    recordings=live,
                )
                if short and staged is not None:
                    staged.close()
                    staged = followed = None
                    short = shortfall(
                        group["durationMs"],
                        scratch=options.get("scratch"),
                        statvfs=statvfs,
                        recordings=live,
                    )
                if short:
                    outcomes[idx] = (
                        "diag",
                        dict(
                            code="diarization-kept-d11",
                            group=identifier,
                            reason="lowDisk",
                            message="Not enough disk space",
                            **short,
                        ),
                    )
                else:
                    # Only the audio after the followed steps is left, unless they are rejected below.
                    pace = dict(
                        done=0, total=0, started=None, leftMs=max(0, group["durationMs"] - followed_ms(followed))
                    )

                    def heartbeat(
                        group=group, identifier=identifier, pace=pace, later=later_seconds[idx], checked=checked_ms
                    ):
                        elapsed = time.monotonic() - pace["started"] if pace["started"] is not None else 0.0
                        left = group_remaining_seconds(pace["leftMs"], factor, pace["done"], pace["total"], elapsed)
                        notify(
                            "diarizing",
                            groupId=identifier,
                            etaMinutes=eta_minutes(left + later),
                            speakersDoneMs=checked + group_checked_ms(group["durationMs"], pace["done"], pace["total"]),
                            speakersTotalMs=speakers_total_ms,
                        )

                    with rejoin_with_staged(
                        [by_id[t] for t in group["tracks"]],
                        staged=staged,
                        scratch=options.get("scratch"),
                        heartbeat=heartbeat,
                        check_full_budget=lambda group=group: shortfall(
                            group["durationMs"], scratch=options.get("scratch"), statvfs=statvfs, recordings=live
                        ),
                    ) as (stream, frames, sha, staged_reused, tail_frames):
                        if staged_reused:
                            staged_groups_reused += 1
                            tail_frames_appended += tail_frames
                        duration = frames * 1000 // 16000
                        # Only the verified file that the live steps read can be continued.
                        if followed is not None and not (
                            staged_reused and followed.origin < followed.position <= frames
                        ):
                            followed = None
                            pace["leftMs"] = group["durationMs"]
                        method = None
                        old = cached.get(identifier)
                        if old and old["inputSHA256"] == sha and old["durationMs"] == duration:
                            turns, reused, method = old["turns"], True, old.get("method")
                        elif frames < 3200:
                            turns, reused = [], False
                        else:
                            from .nemotron import Nemotron

                            target_threads = final_diarization_threads()
                            if model is None and warm_diarizer is not None:
                                short_rest = followed and frames - followed.position <= MAX_LIVE_MODEL_SAMPLES
                                model = warm_diarizer.take(options, threads=None if short_rest else target_threads)
                                if model is not None:
                                    warm_model_reused = True
                            if model is None:
                                model = Nemotron(options["modelPath"], options["runtimePath"], target_threads)
                            import numpy as np

                            # Mapping stays owned by this block, and all C pointers
                            # are released before closing it. No full PCM copy.
                            samples = np.memmap(stream, dtype="<f4", mode="r", shape=(frames,))
                            last = pace["started"] = time.monotonic()

                            def progress(done, total, pace=pace):
                                nonlocal last
                                pace["done"], pace["total"] = done, total
                                if time.monotonic() - last >= 1:
                                    heartbeat()
                                    last = time.monotonic()

                            try:
                                if followed is not None:
                                    try:
                                        turns = followed.finish(model, samples, progress)
                                        if not valid_group(
                                            dict(id=identifier, durationMs=duration, inputSHA256=sha, turns=turns)
                                        ):
                                            raise ValueError("Invalid followed speakers")
                                        method = "followed"
                                        followed_groups += 1
                                    except Exception:
                                        LOG.warning("Reading the whole recording for speakers again", exc_info=True)
                                        pace.update(done=0, total=0, leftMs=group["durationMs"])
                                        # The model that failed may be broken, or have only the live threads.
                                        failed, model = model, None
                                        failed.close()
                                        model = Nemotron(options["modelPath"], options["runtimePath"], target_threads)
                                        warm_model_reused = False
                                        pace["started"] = time.monotonic()
                                if method is None:
                                    result = model.infer(samples, progress)
                                    turns = result["turns"]
                                    measured_seconds += result["inferenceSeconds"]
                                    measured_frames += frames
                            finally:
                                samples._mmap.close()
                            reused = False
                    value = dict(id=identifier, durationMs=duration, inputSHA256=sha, turns=turns)
                    if not valid_group(value):
                        raise ValueError("Invalid diarization group")
                    outcomes[idx] = ("ok", (identifier, duration, sha, turns, reused, method))
            except LowDiskFallbackError as low_disk:
                outcomes[idx] = (
                    "diag",
                    dict(
                        code="diarization-kept-d11",
                        group=identifier,
                        reason="lowDisk",
                        message="Not enough disk space",
                        **low_disk.shortfall_info,
                    ),
                )
            except Exception as error:
                if staged is not None:
                    staged.close()
                outcomes[idx] = ("diag", dict(code="diarization-kept-d11", group=identifier, message=str(error)))
            checked_ms += group["durationMs"]

            while next_emit in outcomes:
                kind, payload = outcomes.pop(next_emit)
                next_emit += 1
                if kind == "diag":
                    diagnostics.append(payload)
                    continue
                emit_id, duration, sha, turns, reused, method = payload
                try:
                    # The existing transport limits each reply to 1 MiB. Long turns
                    # use separate messages, with an explicit final batch marker.
                    for first in range(0, max(1, len(turns)), 512):
                        notify(
                            "diarized",
                            groupId=emit_id,
                            durationMs=duration,
                            inputSHA256=sha,
                            turns=turns[first : first + 512],
                            first=first == 0,
                            final=first + 512 >= len(turns),
                            reused=reused,
                            # Only the groups yet to run are left (D-1270).
                            etaMinutes=eta_minutes(later_seconds[idx]),
                            speakersDoneMs=checked_ms,
                            speakersTotalMs=speakers_total_ms,
                            **({"method": method} if method else {}),
                        )
                    completed.append(emit_id)
                except Exception as error:
                    diagnostics.append(dict(code="diarization-kept-d11", group=emit_id, message=str(error)))
    finally:
        if staged_entry is not None:
            staged_entry.close()
        if model is not None:
            model.close()
        if warm_diarizer is not None:
            warm_diarizer.close()
        close_diarization_store(diarization_store)
    return dict(
        model=MODEL_TAG,
        params=PARAMS,
        groupIds=completed,
        realtimeFactor=measured_seconds * 16000 / measured_frames if measured_frames else None,
        diagnostics=diagnostics,
        stagedGroupsReused=staged_groups_reused,
        warmModelReused=warm_model_reused,
        tailFramesAppended=tail_frames_appended,
        followedGroups=followed_groups,
    )


def followed_ms(followed) -> int:
    """How much of the group's audio needs no more reading after Stop, if its staged file proves right."""
    return followed.position * 1000 // 16000 if followed is not None and followed.position > followed.origin else 0


def estimate(tracks, options, diarization_store=None):
    if not options:
        return 0
    from .diarization_audio import staged_for_track

    factor = options.get("realtimeFactor", 0.05)
    if type(factor) not in (int, float) or not math.isfinite(factor) or factor <= 0:
        factor = 0.05
    groups = [group for group in group_tracks(tracks, origin=options.get("origin", "own")) if group["eligible"]]
    left_ms = sum(group["durationMs"] for group in groups)
    if diarization_store and len(groups) == 1 and len(groups[0]["tracks"]) == 1:
        staged = staged_for_track(
            diarization_store, next(track for track in tracks if track["id"] == groups[0]["tracks"][0])
        )
        if staged is not None and not staged.closed:
            left_ms = max(0, left_ms - followed_ms(staged.speakers))
    return left_ms * factor / 1000


def complete(
    summary,
    tracks,
    options,
    notify,
    *,
    statvfs=None,
    diarization_store=None,
    warm_diarizer: WarmDiarizer | None = None,
    release_recognizer=None,
):
    from .diarization_audio import close_diarization_store

    if not options:
        close_diarization_store(diarization_store)
        if warm_diarizer is not None:
            warm_diarizer.close()
        return summary
    # If a native diarizer crashes after recognition, the parent still has
    # every word and this marker. It can finish the transcript with D11 names.
    notify("recognised", summary=summary, etaMinutes=eta_minutes(estimate(tracks, options, diarization_store)))
    # A worker that cannot take another speech job can make room for the speaker
    # model now. Send the words and recovery marker before touching native handles.
    if release_recognizer is not None:
        release_recognizer()
    try:
        summary["diarization"] = run(
            tracks,
            options,
            notify,
            statvfs=statvfs,
            diarization_store=diarization_store,
            warm_diarizer=warm_diarizer,
        )
    except Exception as error:
        summary.setdefault("diagnostics", []).append(dict(code="diarization-kept-d11", message=str(error)))
    finally:
        close_diarization_store(diarization_store)
        if warm_diarizer is not None:
            warm_diarizer.close()
    return summary
