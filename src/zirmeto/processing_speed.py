# SPDX-License-Identifier: GPL-3.0-or-later
"""Persisted EMA whole-job processing speed per (modelId, backend) and diarizer."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import threading
from pathlib import Path

from . import cohere_model, nemotron_model, parakeet_model

LOG = logging.getLogger(__name__)

FORMAT = "zirmeto.processing-speed.v1"
EMA_ALPHA = 0.3
MIN_FACTOR = 0.001
MAX_FACTOR = 10.0

DEFAULT_FACTORS: dict[str, float] = {
    cohere_model.MODEL_ID: 0.1,
    parakeet_model.MODEL_ID: 0.3,
    nemotron_model.MODEL_ID: 0.05,
    "whistle": 0.15,
}

_UNSET = object()


def default_speed_path() -> Path:
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    return state / "zirmeto" / "processing-speed.json"


def speed_key(model_id: str, backend: str | None = None) -> str:
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Invalid model_id for processing speed key")
    clean_model = model_id.strip()
    if isinstance(backend, str) and backend.strip():
        return f"processing.speed.{clean_model}.{backend.strip()}"
    return f"processing.speed.{clean_model}"


def default_factor(model_id: str | None) -> float:
    if isinstance(model_id, str) and model_id in DEFAULT_FACTORS:
        return DEFAULT_FACTORS[model_id]
    return 0.15


def _valid_factor(value) -> float | None:
    if type(value) in (int, float) and math.isfinite(value) and value > 0:
        return min(MAX_FACTOR, max(MIN_FACTOR, float(value)))
    return None


class ProcessingSpeedStore:
    """Thread-safe atomic JSON store for EMA processing realtime factors."""

    def __init__(self, path: Path | str | None = _UNSET, *, alpha: float = EMA_ALPHA, defer_load: bool = False):
        if path is _UNSET:
            self.path: Path | None = default_speed_path()
        elif path is None:
            self.path = None
        else:
            self.path = Path(path)
        self.alpha = float(alpha)
        self._lock = threading.Lock()
        self._speeds: dict[str, float] = {}
        self._stat: tuple[int, int, int, int] | None = None
        self._loaded = self.path is None
        if self.path is not None and not defer_load:
            with self._lock:
                self._reload_locked()

    def load(self) -> None:
        """Load persisted speeds from disk (call off the GTK main thread)."""
        with self._lock:
            self._reload_locked()

    def _reload_locked(self) -> None:
        if self.path is None:
            self._loaded = True
            return
        self._loaded = True
        try:
            info = os.stat(self.path)
        except OSError:
            return
        sig = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)
        if sig == self._stat:
            return
        try:
            raw = self.path.read_text(encoding="utf-8")
            doc = json.loads(raw)
        except (OSError, ValueError):
            return
        if not isinstance(doc, dict) or doc.get("format") != FORMAT:
            return
        speeds = doc.get("speeds")
        if not isinstance(speeds, dict):
            return
        parsed: dict[str, float] = {}
        for key, value in speeds.items():
            if not isinstance(key, str) or not key.startswith("processing.speed."):
                continue
            valid = _valid_factor(value)
            if valid is not None:
                parsed[key] = valid
        self._speeds = parsed
        self._stat = sig

    def _save_locked(self) -> None:
        if self.path is None:
            return
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            payload = json.dumps(
                dict(format=FORMAT, speeds=dict(sorted(self._speeds.items()))),
                indent=2,
                sort_keys=True,
            )
            with open(tmp, "w", encoding="utf-8") as stream:
                os.fchmod(stream.fileno(), 0o600)
                stream.write(payload)
                stream.flush()
            os.replace(tmp, self.path)
            info = os.stat(self.path)
            self._stat = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)
        except OSError:
            LOG.warning("Could not persist processing speed state", exc_info=True)
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)

    def get_cached(self, model_id: str | None, backend: str | None = None, *, default: float | None = None) -> float:
        """Pure in-memory lookup (zero disk I/O; safe on GTK main thread before background load)."""
        with self._lock:
            if isinstance(model_id, str) and model_id.strip():
                if isinstance(backend, str) and backend.strip():
                    exact = self._speeds.get(speed_key(model_id, backend))
                    if exact is not None:
                        return exact
                base = self._speeds.get(speed_key(model_id))
                if base is not None:
                    return base
        return float(default) if default is not None else default_factor(model_id)

    def get(self, model_id: str | None, backend: str | None = None, *, default: float | None = None) -> float:
        with self._lock:
            self._reload_locked()
            if isinstance(model_id, str) and model_id.strip():
                if isinstance(backend, str) and backend.strip():
                    exact = self._speeds.get(speed_key(model_id, backend))
                    if exact is not None:
                        return exact
                base = self._speeds.get(speed_key(model_id))
                if base is not None:
                    return base
        return float(default) if default is not None else default_factor(model_id)

    def record(self, model_id: str, factor: float, *, backend: str | None = None) -> float | None:
        if not isinstance(model_id, str) or not model_id.strip():
            return None
        sample = _valid_factor(factor)
        if sample is None:
            return None
        with self._lock:
            self._reload_locked()
            key = speed_key(model_id, backend)
            prev = self._speeds.get(key)
            updated = sample if prev is None else self.alpha * sample + (1.0 - self.alpha) * prev
            self._speeds[key] = updated
            if isinstance(backend, str) and backend.strip():
                base_key = speed_key(model_id)
                prev_base = self._speeds.get(base_key)
                self._speeds[base_key] = (
                    sample if prev_base is None else self.alpha * sample + (1.0 - self.alpha) * prev_base
                )
            self._save_locked()
            return updated

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            self._reload_locked()
            return dict(self._speeds)
