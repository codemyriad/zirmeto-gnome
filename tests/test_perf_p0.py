# SPDX-License-Identifier: GPL-3.0-or-later
"""P0 actual-efficiency and perceived-efficiency tests (Refs D-1673)."""

from __future__ import annotations

import json
import os
import sys
import threading
import types
import wave
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from fake_follow_worker import DeterministicDetector, DeterministicNemotron, DeterministicRecognizer  # noqa: E402
from test_session_follower import FakeBundle, make_speech_pcm16  # noqa: E402

from zirmeto import (  # noqa: E402
    cohere_model,
    live_speakers,
    nemotron_model,
    parakeet_model,
    recognition_cache,
    session_follower,
    speech_pipeline,
    worker_diarization,
)
from zirmeto.diarization_models import DiarizationModels  # noqa: E402
from zirmeto.live_diarizer import LiveWindow  # noqa: E402
from zirmeto.meeting_store import atomic_json, read_metadata  # noqa: E402
from zirmeto.model_download import ModelStore  # noqa: E402
from zirmeto.processing_speed import EMA_ALPHA, ProcessingSpeedStore, speed_key  # noqa: E402
from zirmeto.recording_session import RecordingSession  # noqa: E402
from zirmeto.transcription import TranscriptionMode, TranscriptionQueue, recognition_cache_model  # noqa: E402


def _append_pcm_chunks(session, track_id, pcm_bytes, *, rate=48000, channels=1, start_ms=0.0):
    frame_bytes = channels * 2
    step = rate * frame_bytes
    cursor = 0
    while cursor < len(pcm_bytes):
        chunk = pcm_bytes[cursor : cursor + step]
        offset_ms = start_ms + (cursor // frame_bytes) * 1000.0 / rate
        session.append(track_id, chunk, offset_ms)
        cursor += len(chunk)


def _make_followed_session(tmp_path: Path, *, tail_spec=()):
    """Record a 48 kHz WAV session, follow the prefix, and optionally append a tail."""
    session = RecordingSession(tmp_path, "Perf P0 Test", source="gnome")
    session.add_track("microphone", None, "microphone", 48000, 1, filename="track-microphone.wav")
    prefix_spec = [
        (1.2, 440.0, 0.3),
        (0.9, 0.0, 0.0),
        (1.2, 520.0, 0.3),
        (1.0, 0.0, 0.0),
    ]
    prefix_pcm = make_speech_pcm16(48000, 1, prefix_spec)
    _append_pcm_chunks(session, "microphone", prefix_pcm, rate=48000, channels=1, start_ms=0.0)
    session.checkpoint()

    model = DeterministicRecognizer("whistle")
    model_id = "whistle@" + "a" * 64
    detector = DeterministicDetector()
    cache_entries: dict[str, dict] = {}

    def on_cache(entry):
        key = entry["key"]
        cache_entries[key] = {k: entry[k] for k in ("sampleCount", "text", "language", "relativeWords")}

    follower = session_follower.SessionFollower(
        session.directory,
        model,
        model_id,
        detector,
        on_cache_entry=on_cache,
    )
    assert follower.refresh()
    while follower.step():
        pass
    assert len(cache_entries) >= 2
    prefixes = follower.export_prefixes()
    assert prefixes

    if tail_spec:
        tail_pcm = make_speech_pcm16(48000, 1, tail_spec)
        prefix_ms = (len(prefix_pcm) // 2) * 1000.0 / 48000.0
        _append_pcm_chunks(session, "microphone", tail_pcm, rate=48000, channels=1, start_ms=prefix_ms)
        session.checkpoint()
    session.finish()

    cache_path = session.directory / recognition_cache.FILE
    atomic_json(cache_path, recognition_cache.document(model_id, cache_entries))
    track_path = session.directory / "track-microphone.wav"
    with wave.open(str(track_path), "rb") as wav:
        frames = wav.getnframes()
        rate = wav.getframerate()
    track = dict(
        id="track-microphone.wav",
        captureTrackId="microphone",
        path=str(track_path),
        sessionDirectory=str(session.directory),
        offsetMs=0,
        speaker="me",
        kind="microphone",
        frames=frames,
        sampleRate=rate,
    )
    return session, track, prefixes, model_id, cache_path, cache_entries


# ---------------------------------------------------------------------------
# 1. Zero Stop-time re-decode/re-resample for SegmentationPrefix & cached segments
# ---------------------------------------------------------------------------


def test_segmentation_prefix_verifies_raw_wav_without_resampling_prefix(tmp_path, monkeypatch):
    session, track, prefixes, model_id, cache_path, _entries = _make_followed_session(
        tmp_path,
        tail_spec=[(1.1, 610.0, 0.3), (0.9, 0.0, 0.0)],
    )
    prefix = next(iter(prefixes.values()))
    assert prefix.spans is not None and len(prefix.spans) == 1
    assert len(prefix.cached_segments) >= 2

    # Baseline cold run (no prefix, no cache).
    cold_model = DeterministicRecognizer("whistle")
    cold_events = []
    speech_pipeline.process_tracks(
        cold_model,
        [track],
        None,
        lambda event, **payload: cold_events.append((event, payload)),
        detector=DeterministicDetector(),
    )
    cold_words = [w for ev, p in cold_events if ev == "progress" for w in p["words"]]
    assert len(cold_words) >= 6

    # Warm run: spy on resampled_chunks and audio_segments.
    resample_starts: list[int] = []
    orig_resampled_chunks = speech_pipeline.resampled_chunks

    def spy_resampled_chunks(path, start=0, end=None, chunk_size=16000):
        resample_starts.append(start)
        return orig_resampled_chunks(path, start=start, end=end, chunk_size=chunk_size)

    audio_seg_calls: list[list[dict]] = []
    orig_audio_segments = speech_pipeline.audio_segments

    def spy_audio_segments(tr, segments, heartbeat=None, *, clock=None):
        audio_seg_calls.append(list(segments))
        return orig_audio_segments(tr, segments, heartbeat=heartbeat, clock=clock)

    monkeypatch.setattr(speech_pipeline, "resampled_chunks", spy_resampled_chunks)
    monkeypatch.setattr(speech_pipeline, "audio_segments", spy_audio_segments)

    warm_model = DeterministicRecognizer("whistle")
    warm_events = []
    speech_pipeline.process_tracks(
        warm_model,
        [track],
        None,
        lambda event, **payload: warm_events.append((event, payload)),
        recognition_cache=dict(path=str(cache_path), model=model_id),
        detector=DeterministicDetector(),
        prefix_store=prefixes,
    )

    planned = [p for ev, p in warm_events if ev == "planned"][0]
    assert planned["prefixesReused"] == 1
    # Planning started directly at prefix.samples (zero resample/decode over [0, prefix.samples))!
    assert resample_starts and resample_starts[0] == prefix.samples
    # Only the uncached tail segment was decoded/recognised; cached prefix segments skipped audio_segments.
    cached_ranges = {(s, e) for s, e, _k, _h in prefix.cached_segments}
    assert len(audio_seg_calls) == 1
    assert all((seg["startSample"], seg["endSample"]) not in cached_ranges for seg in audio_seg_calls[0])
    assert warm_model.calls == len(audio_seg_calls[0]) < cold_model.calls

    warm_words = [w for ev, p in warm_events if ev == "progress" for w in p["words"]]
    assert warm_words == cold_words


def test_streamed_tracks_reopen_their_own_masked_tail_for_recognition(tmp_path, monkeypatch):
    # Same cached prefix, different session directories, tail start positions and ownership cuts.
    _, first, first_prefixes, model_id, cache_path, _ = _make_followed_session(
        tmp_path / "first", tail_spec=[(1.0, 0, 0), (1.3, 620, 0.3), (0.9, 0, 0)]
    )
    _, second, second_prefixes, _, _, _ = _make_followed_session(
        tmp_path / "second", tail_spec=[(2.0, 0, 0), (1.3, 760, 0.3), (0.9, 0, 0)]
    )
    tracks = [
        dict(first, id="first", ownershipWindows=[[0, 5950]]),
        dict(second, id="second", ownershipWindows=[[0, 5100], [6700, None]]),
    ]

    def run(**options):
        events = []
        speech_pipeline.process_tracks(
            DeterministicRecognizer("whistle"),
            tracks,
            None,
            lambda kind, **values: events.append((kind, values)),
            detector=DeterministicDetector(),
            **options,
        )
        return [(p["trackId"], p["segment"], p["inputSha256"], p["words"]) for kind, p in events if kind == "progress"]

    cold = run()
    starts = {track["path"]: [] for track in tracks}
    resample = speech_pipeline.resampled_chunks

    def record_start(path, start=0, **kwargs):
        starts[path].append(start)
        return resample(path, start=start, **kwargs)

    monkeypatch.setattr(speech_pipeline, "resampled_chunks", record_start)
    prefixes = first_prefixes | second_prefixes
    assert run(prefix_store=prefixes, recognition_cache=dict(model=model_id, path=str(cache_path))) == cold
    for track in tracks:
        prefix = prefixes[track["sessionDirectory"], "microphone"]
        tail_start = [s["startSample"] for tid, s, _, _ in cold if tid == track["id"]][-1]
        assert tail_start > prefix.samples
        assert starts[track["path"]] == [prefix.samples, tail_start]


def test_segmentation_prefix_all_cached_skips_audio_segments_entirely(tmp_path, monkeypatch):
    _session, track, prefixes, model_id, cache_path, _entries = _make_followed_session(tmp_path, tail_spec=())
    prefix = next(iter(prefixes.values()))

    resample_starts: list[int] = []
    orig_resampled_chunks = speech_pipeline.resampled_chunks

    def spy_resampled_chunks(path, start=0, end=None, chunk_size=16000):
        resample_starts.append(start)
        return orig_resampled_chunks(path, start=start, end=end, chunk_size=chunk_size)

    audio_seg_calls: list[list[dict]] = []
    orig_audio_segments = speech_pipeline.audio_segments

    def spy_audio_segments(tr, segments, heartbeat=None, *, clock=None):
        audio_seg_calls.append(list(segments))
        return orig_audio_segments(tr, segments, heartbeat=heartbeat, clock=clock)

    monkeypatch.setattr(speech_pipeline, "resampled_chunks", spy_resampled_chunks)
    monkeypatch.setattr(speech_pipeline, "audio_segments", spy_audio_segments)

    warm_model = DeterministicRecognizer("whistle")
    warm_events = []
    speech_pipeline.process_tracks(
        warm_model,
        [track],
        None,
        lambda event, **payload: warm_events.append((event, payload)),
        recognition_cache=dict(path=str(cache_path), model=model_id),
        detector=DeterministicDetector(),
        prefix_store=prefixes,
    )

    planned = [p for ev, p in warm_events if ev == "planned"][0]
    assert planned["prefixesReused"] == 1
    assert planned["etaMinutes"] == 0
    assert all(start >= prefix.samples for start in resample_starts)
    assert audio_seg_calls == []
    assert warm_model.calls == 0


def test_segmentation_prefix_tampered_wav_falls_back_to_full_decode(tmp_path, monkeypatch):
    _session, track, prefixes, model_id, cache_path, _entries = _make_followed_session(tmp_path, tail_spec=())

    # Flip one PCM byte inside the verified prefix on disk.
    wav_path = Path(track["path"])
    raw = bytearray(wav_path.read_bytes())
    raw[44 + 200] ^= 0xFF
    wav_path.write_bytes(bytes(raw))

    mismatches = []
    events = []
    model = DeterministicRecognizer("whistle")
    speech_pipeline.process_tracks(
        model,
        [track],
        None,
        lambda event, **payload: events.append((event, payload)),
        recognition_cache=dict(path=str(cache_path), model=model_id),
        detector=DeterministicDetector(),
        prefix_store=prefixes,
        on_prefix_mismatch=mismatches.append,
    )

    planned = [p for ev, p in events if ev == "planned"][0]
    assert planned["prefixesReused"] == 0
    assert len(mismatches) == 1
    # Modified segment missed cache and was decoded freshly.
    assert model.calls >= 1


def test_segmentation_prefix_cache_miss_decodes_only_missed_segments(tmp_path, monkeypatch):
    _session, track, prefixes, model_id, cache_path, entries = _make_followed_session(tmp_path, tail_spec=())
    prefix = next(iter(prefixes.values()))
    assert len(entries) >= 2

    # Drop one segment from .recognition-cache.json to force a single cache miss.
    dropped_key = next(iter(entries))
    reduced = {k: v for k, v in entries.items() if k != dropped_key}
    atomic_json(cache_path, recognition_cache.document(model_id, reduced))

    audio_seg_calls: list[list[dict]] = []
    orig_audio_segments = speech_pipeline.audio_segments

    def spy_audio_segments(tr, segments, heartbeat=None, *, clock=None):
        audio_seg_calls.append(list(segments))
        return orig_audio_segments(tr, segments, heartbeat=heartbeat, clock=clock)

    monkeypatch.setattr(speech_pipeline, "audio_segments", spy_audio_segments)

    model = DeterministicRecognizer("whistle")
    events = []
    speech_pipeline.process_tracks(
        model,
        [track],
        None,
        lambda event, **payload: events.append((event, payload)),
        recognition_cache=dict(path=str(cache_path), model=model_id),
        detector=DeterministicDetector(),
        prefix_store=prefixes,
    )

    planned = [p for ev, p in events if ev == "planned"][0]
    assert planned["prefixesReused"] == 1
    assert len(audio_seg_calls) == 1 and len(audio_seg_calls[0]) == 1
    assert model.calls == 1
    assert prefix.samples > 0


# ---------------------------------------------------------------------------
# 2. Persisted per-model whole-job speed & immediate Stop ETA
# ---------------------------------------------------------------------------


def test_processing_speed_store_persistence_and_ema(tmp_path):
    path = tmp_path / "state" / "processing-speed.json"
    store = ProcessingSpeedStore(path)
    assert store.get(cohere_model.MODEL_ID, "vulkan") == pytest.approx(0.1)
    assert store.get(parakeet_model.MODEL_ID, "cpu") == pytest.approx(0.3)
    assert store.get(nemotron_model.MODEL_ID) == pytest.approx(0.05)
    assert store.get("whistle") == pytest.approx(0.15)

    # First sample initializes directly; second sample blends via EMA_ALPHA.
    first = store.record(cohere_model.MODEL_ID, 0.2, backend="vulkan")
    assert first == pytest.approx(0.2)
    second = store.record(cohere_model.MODEL_ID, 0.1, backend="vulkan")
    expected_vulkan = EMA_ALPHA * 0.1 + (1.0 - EMA_ALPHA) * 0.2
    assert second == pytest.approx(expected_vulkan)

    # Separate backend keeps an independent EMA key.
    cpu_first = store.record(cohere_model.MODEL_ID, 0.4, backend="cpu")
    assert cpu_first == pytest.approx(0.4)
    assert store.get(cohere_model.MODEL_ID, "vulkan") == pytest.approx(expected_vulkan)
    assert store.get(cohere_model.MODEL_ID, "cpu") == pytest.approx(0.4)

    # Invalid samples are ignored.
    assert store.record(cohere_model.MODEL_ID, float("nan"), backend="vulkan") is None
    assert store.record(cohere_model.MODEL_ID, -1.0, backend="vulkan") is None
    assert store.record(cohere_model.MODEL_ID, 0.0, backend="vulkan") is None

    # Persisted file uses `processing.speed.<model>` keys and survives reload.
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert speed_key(cohere_model.MODEL_ID, "vulkan") in doc["speeds"]
    assert speed_key(cohere_model.MODEL_ID, "cpu") in doc["speeds"]

    reloaded = ProcessingSpeedStore(path)
    assert reloaded.get(cohere_model.MODEL_ID, "vulkan") == pytest.approx(expected_vulkan)
    assert reloaded.get(cohere_model.MODEL_ID, "cpu") == pytest.approx(0.4)

    # Corrupt JSON on disk falls back safely to defaults.
    path.write_text("{corrupt", encoding="utf-8")
    corrupt_store = ProcessingSpeedStore(path)
    assert corrupt_store.get(cohere_model.MODEL_ID, "vulkan") == pytest.approx(0.1)


def test_diarization_models_persists_nemotron_factor_across_instances(tmp_path):
    store = ModelStore(tmp_path / "models", user_agent="CassiniTalk/test")
    first = DiarizationModels(tmp_path / "bundle", lambda: None, store=store, defer_inspect=True)
    try:
        assert first._factor == pytest.approx(0.05)
        first.measured(0.02)
        assert first._factor == pytest.approx(0.02)
        first.measured(0.04)
        expected = EMA_ALPHA * 0.04 + (1.0 - EMA_ALPHA) * 0.02
        assert first._factor == pytest.approx(expected)
    finally:
        first.close()

    second = DiarizationModels(tmp_path / "bundle", lambda: None, store=store, defer_inspect=True)
    try:
        # Constructor must not read disk synchronously; serves in-memory default until inspection runs.
        assert second._factor == pytest.approx(0.05)
        second._inspect()
        assert second._factor == pytest.approx(expected)
    finally:
        second.close()


def test_deferred_speed_store_performs_zero_disk_io_during_construction(tmp_path, monkeypatch):
    from zirmeto.speech_models import SpeechModels

    store = ModelStore(tmp_path / "models", user_agent="CassiniTalk/test")
    speed_path = tmp_path / "processing-speed.json"
    seed = ProcessingSpeedStore(speed_path)
    seed.record(cohere_model.MODEL_ID, 0.22, backend="vulkan")
    seed.record(nemotron_model.MODEL_ID, 0.031)

    real_stat = os.stat
    real_read_text = Path.read_text
    disk_reads: list[str] = []

    def guarded_stat(path, *args, **kwargs):
        if Path(path) == speed_path:
            disk_reads.append("stat")
        return real_stat(path, *args, **kwargs)

    def guarded_read_text(self, *args, **kwargs):
        if self == speed_path:
            disk_reads.append("read_text")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(os, "stat", guarded_stat)
    monkeypatch.setattr(Path, "read_text", guarded_read_text)

    speech = SpeechModels(
        "",
        lambda _v: None,
        lambda: None,
        store=store,
        parakeet_available=lambda: False,
        cohere_available=lambda: False,
        defer_inspect=True,
    )
    diar = DiarizationModels(
        tmp_path / "bundle",
        lambda: None,
        store=store,
        defer_inspect=True,
        speed_store=speech.speed_store,
    )
    try:
        # Zero disk I/O during GTK-side construction; in-memory defaults served.
        assert disk_reads == []
        assert speech.speed_store.get_cached(cohere_model.MODEL_ID, "vulkan") == pytest.approx(0.1)
        assert diar._factor == pytest.approx(0.05)

        # Background inspection loads the shared store once and updates persisted factors.
        diar._inspect()
        assert disk_reads
        assert speech.speed_store.get_cached(cohere_model.MODEL_ID, "vulkan") == pytest.approx(0.22)
        assert diar._factor == pytest.approx(0.031)
    finally:
        diar.close()
        speech.close()


def test_planned_eta_subtracts_cached_segments(tmp_path):
    _session, track, prefixes, model_id, cache_path, _entries = _make_followed_session(
        tmp_path,
        tail_spec=[(1.2, 610.0, 0.3), (0.9, 0.0, 0.0)],
    )
    # Use a large initial_realtime_factor so ~3.6 s total vs ~1.2 s uncached yields distinct minute ETAs.
    factor = 50.0

    # 1) Cold (no cache): all ~3.6 s uncached -> ceil(3.6 * 50 / 60) >= 3 min.
    cold_events = []
    speech_pipeline.process_tracks(
        DeterministicRecognizer("whistle"),
        [track],
        None,
        lambda ev, **p: cold_events.append((ev, p)),
        detector=DeterministicDetector(),
        initial_realtime_factor=factor,
    )
    cold_eta = [p["etaMinutes"] for ev, p in cold_events if ev == "planned"][0]

    # 2) Warm prefix + .recognition-cache.json: verified prefix hits subtracted -> lower ETA.
    warm_events = []
    speech_pipeline.process_tracks(
        DeterministicRecognizer("whistle"),
        [track],
        None,
        lambda ev, **p: warm_events.append((ev, p)),
        recognition_cache=dict(path=str(cache_path), model=model_id),
        detector=DeterministicDetector(),
        prefix_store=prefixes,
        initial_realtime_factor=factor,
    )
    warm_eta = [p["etaMinutes"] for ev, p in warm_events if ev == "planned"][0]

    assert cold_eta >= 3
    assert warm_eta < cold_eta


def test_populated_cache_with_zero_matching_keys_never_reduces_eta(tmp_path):
    _session, track, _prefixes, model_id, cache_path, _entries = _make_followed_session(
        tmp_path,
        tail_spec=[(1.2, 610.0, 0.3), (0.9, 0.0, 0.0)],
    )
    # Overwrite cache with huge stale entries whose keys do not match any audio segment.
    stale_key = "b" * 64
    stale_entry = dict(
        sampleCount=600 * 16000,
        text="stale",
        language="en",
        relativeWords=[dict(startMs=0, endMs=500, text="stale")],
    )
    atomic_json(cache_path, recognition_cache.document(model_id, {stale_key: stale_entry}))

    factor = 50.0
    events = []
    speech_pipeline.process_tracks(
        DeterministicRecognizer("whistle"),
        [track],
        None,
        lambda ev, **p: events.append((ev, p)),
        recognition_cache=dict(path=str(cache_path), model=model_id),
        detector=DeterministicDetector(),
        initial_realtime_factor=factor,
    )
    planned_eta = [p["etaMinutes"] for ev, p in events if ev == "planned"][0]
    progress_etas = [p["etaMinutes"] for ev, p in events if ev == "progress"]
    assert planned_eta >= 3
    assert len(progress_etas) >= 2
    assert progress_etas[0] > 0


def test_clock_knot_correction_invalidates_prefix_and_matches_cold_transcript(tmp_path):
    """Blocker #1 regression: a 1.5 ms clock-knot edit invalidates prefix/stager and never reuses wrong audio."""
    from zirmeto.library_publication import capture_parent

    lib = tmp_path / "lib"
    lib.mkdir()
    session = RecordingSession(capture_parent(lib), "Knot Correction Test", source="gnome")
    session.add_track("system", None, "system", 48000, 1, filename="track-system.wav")
    drift_ppm = 100
    # 135 s recording with speech bursts in minute 1 and minute 2.
    spec = [
        (1.2, 430.0, 0.3),
        (58.0, 0.0, 0.0),
        (1.2, 570.0, 0.3),
        (74.6, 0.0, 0.0),
    ]
    pcm = make_speech_pcm16(48000, 1, spec)
    block_frames = 48000 * 5
    frame_bytes = 2
    total_frames = len(pcm) // frame_bytes
    cursor = 0
    # Write 125 s so 3 anchors exist (anchors[:-1] = 2 fixed knots covering [0..60 s]).
    while cursor < 48000 * 125:
        take = min(block_frames, 48000 * 125 - cursor)
        chunk = pcm[cursor * frame_bytes : (cursor + take) * frame_bytes]
        offset_ms = cursor * 1000.0 / 48000.0
        host_ns = session._native_clock_origin_ns + round(offset_ms * (1_000_000 + drift_ppm))
        session.append_native("system", chunk, offset_ms, host_ns=host_ns)
        cursor += take
    session.checkpoint()

    model_id = "whistle@" + "c" * 64
    cache_entries: dict[str, dict] = {}
    scratch_dir = tmp_path / "scratch"
    scratch_dir.mkdir()

    def on_cache(entry):
        key = entry["key"]
        cache_entries[key] = {k: entry[k] for k in ("sampleCount", "text", "language", "relativeWords")}

    follower = session_follower.SessionFollower(
        session.directory,
        DeterministicRecognizer("whistle"),
        model_id,
        DeterministicDetector(),
        on_cache_entry=on_cache,
        diarization_options=dict(scratch=str(scratch_dir)),
    )
    assert follower.refresh()
    while follower.step():
        pass
    assert len(cache_entries) >= 1
    assert follower.export_prefixes()
    assert follower.staged_diarization_count() == 1

    # Append remaining audio and retroactively apply a 1.5 ms clock correction to anchor[1] in session.json!
    while cursor < total_frames:
        take = min(block_frames, total_frames - cursor)
        chunk = pcm[cursor * frame_bytes : (cursor + take) * frame_bytes]
        offset_ms = cursor * 1000.0 / 48000.0
        host_ns = session._native_clock_origin_ns + round(offset_ms * (1_000_000 + drift_ppm))
        session.append_native("system", chunk, offset_ms, host_ns=host_ns)
        cursor += take
    session.checkpoint()

    manifest_path = session.directory / "session.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    track_row = manifest["tracks"][0]
    anchors = track_row.get("clockAnchors") or track_row["spans"][0]["clockAnchors"]
    assert len(anchors) >= 3
    anchors[1][1] += 1_500_000  # +1.5 ms retroactive knot correction
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Force mtime/size change detection and refresh follower.
    follower._manifest_sig = None
    assert follower.refresh()
    while follower.step():
        pass
    tr = follower.tracks["system"]
    assert tr.prefix_invalidated is True
    assert follower.export_prefixes() == {}
    assert follower.staged_diarization_count() == 0

    # Compare final pipeline output using the follower's cache+prefixes vs a completely cold run.
    cache_path = session.directory / recognition_cache.FILE
    atomic_json(cache_path, recognition_cache.document(model_id, cache_entries))
    track_path = session.directory / "track-system.wav"
    with wave.open(str(track_path), "rb") as wav:
        frames = wav.getnframes()
        rate = wav.getframerate()
    track = dict(
        id="track-system.wav",
        captureTrackId="system",
        path=str(track_path),
        sessionDirectory=str(session.directory),
        offsetMs=0,
        speaker="others",
        kind="system",
        frames=frames,
        sampleRate=rate,
        channels=1,
        clockAnchors=anchors,
    )

    warm_events = []
    speech_pipeline.process_tracks(
        DeterministicRecognizer("whistle"),
        [track],
        None,
        lambda ev, **p: warm_events.append((ev, p)),
        recognition_cache=dict(path=str(cache_path), model=model_id),
        detector=DeterministicDetector(),
        prefix_store=follower.export_prefixes(),
    )
    cold_events = []
    speech_pipeline.process_tracks(
        DeterministicRecognizer("whistle"),
        [track],
        None,
        lambda ev, **p: cold_events.append((ev, p)),
        detector=DeterministicDetector(),
    )
    warm_words = [w for ev, p in warm_events if ev == "progress" for w in p["words"]]
    cold_words = [w for ev, p in cold_events if ev == "progress" for w in p["words"]]
    assert warm_words == cold_words and len(cold_words) >= 4


def test_raw_prefix_verification_emits_periodic_heartbeats(tmp_path):
    """Major #3 regression: raw WAV prefix hashing emits periodic heartbeats on slow I/O."""
    session = RecordingSession(tmp_path, "Heartbeat Test", source="gnome")
    session.add_track("microphone", None, "microphone", 48000, 1, filename="track-microphone.wav")
    # 10 s at 48 kHz mono = 960,000 bytes (> 3 x 256 KiB read chunks).
    pcm = make_speech_pcm16(48000, 1, [(1.2, 440.0, 0.3), (8.8, 0.0, 0.0)])
    _append_pcm_chunks(session, "microphone", pcm, rate=48000, channels=1, start_ms=0.0)
    session.checkpoint()

    model_id = "whistle@" + "d" * 64
    follower = session_follower.SessionFollower(
        session.directory,
        DeterministicRecognizer("whistle"),
        model_id,
        DeterministicDetector(),
        on_cache_entry=lambda _e: None,
    )
    assert follower.refresh()
    while follower.step():
        pass
    prefixes = follower.export_prefixes()
    prefix = next(iter(prefixes.values()))
    session.finish()

    track_path = session.directory / "track-microphone.wav"
    with wave.open(str(track_path), "rb") as wav:
        frames = wav.getnframes()
        rate = wav.getframerate()
    track = dict(
        id="track-microphone.wav",
        captureTrackId="microphone",
        path=str(track_path),
        sessionDirectory=str(session.directory),
        offsetMs=0,
        speaker="me",
        kind="microphone",
        frames=frames,
        sampleRate=rate,
    )

    from zirmeto import recognition_fallback as fallback

    ticks = iter([0.0, 1.5, 3.0, 4.5, 6.0, 7.5, 9.0])
    beats = []
    meter = fallback.ActivityMeter(None)
    _ranges, reused = speech_pipeline.segment_ranges_with_prefix(
        track,
        DeterministicDetector(),
        meter,
        0,
        heartbeat=lambda: beats.append(1),
        prefix=prefix,
        clock=lambda: next(ticks, 10.0),
    )
    assert reused is True
    assert len(beats) >= 3


def test_enqueue_mark_queued_emits_immediate_eta_from_uncached_duration(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    bundle = FakeBundle.create(tmp_path)
    speed_store = ProcessingSpeedStore(tmp_path / "speed.json")
    # 10.0x factor so 24 s of audio -> 4 min uncached, 12 s cached -> 2 min.
    speed_store.record("whistle", 10.0)

    session = RecordingSession(lib, "Immediate ETA Test", source="gnome")
    session.add_track("microphone", None, "microphone", 16000, 1, filename="track-microphone.wav")
    pcm = make_speech_pcm16(16000, 1, [(24.0, 440.0, 0.25)])
    _append_pcm_chunks(session, "microphone", pcm, rate=16000, channels=1, start_ms=0.0)
    session.checkpoint()
    session.finish()

    gate = threading.Event()
    started_run = threading.Event()

    class BlockingClient:
        def __init__(self, *_args, **_kwargs):
            self.ready = dict(modelIdentity=recognition_cache_model("whistle", bundle), backend="cpu")

        def start(self):
            return self

        def is_alive(self):
            return True

        def process_tracks(self, tracks, progress):
            started_run.set()
            gate.wait(timeout=5.0)
            return dict(language="en", diagnostics=[], segments=0, realtimeFactor=5.0, processedSeconds=10.0)

        def cancel(self):
            gate.set()

        def close(self):
            gate.set()

    queue = TranscriptionQueue(
        lambda _d: None,
        lambda _d: None,
        bundle=bundle,
        root=lib,
        client_factory=BlockingClient,
        mode=TranscriptionMode.AFTER_STOP,
        speed_store=speed_store,
    )
    try:
        # 1) Uncached: immediate ETA at _mark_queued() is ceil(24 * 10 / 60) == 4.
        assert queue.enqueue(session.directory)
        assert started_run.wait(timeout=5.0)
        meta = read_metadata(session.directory)
        assert meta["etaMinutes"] == 4
        progress = queue.progress_for(session.directory)
        assert progress is not None and progress.eta_minutes == 4
    finally:
        gate.set()
        queue.close()

    # 2) Stale .recognition-cache.json with zero matching live keys must NOT falsely reduce ETA (still 4 min).
    session2 = RecordingSession(lib, "Immediate ETA Stale Cache Test", source="gnome")
    session2.add_track("microphone", None, "microphone", 16000, 1, filename="track-microphone.wav")
    _append_pcm_chunks(session2, "microphone", pcm, rate=16000, channels=1, start_ms=0.0)
    session2.checkpoint()
    session2.finish()

    cache_model = recognition_cache_model("whistle", bundle)
    fake_samples = np.zeros(12 * 16000, dtype="<f4")
    key = recognition_cache.samples_key(cache_model, fake_samples)
    entry = dict(
        sampleCount=12 * 16000, text="hello", language="en", relativeWords=[dict(startMs=0, endMs=500, text="hello")]
    )
    atomic_json(session2.directory / recognition_cache.FILE, recognition_cache.document(cache_model, {key: entry}))

    gate2 = threading.Event()
    started2 = threading.Event()
    speed_store2 = ProcessingSpeedStore(tmp_path / "speed2.json")
    speed_store2.record("whistle", 10.0)

    class BlockingClient2(BlockingClient):
        def process_tracks(self, tracks, progress):
            started2.set()
            gate2.wait(timeout=5.0)
            return dict(language="en", diagnostics=[], segments=0)

        def cancel(self):
            gate2.set()

        def close(self):
            gate2.set()

    queue2 = TranscriptionQueue(
        lambda _d: None,
        lambda _d: None,
        bundle=bundle,
        root=lib,
        client_factory=BlockingClient2,
        mode=TranscriptionMode.AFTER_STOP,
        speed_store=speed_store2,
    )
    try:
        assert queue2.enqueue(session2.directory)
        assert started2.wait(timeout=5.0)
        meta2 = read_metadata(session2.directory)
        assert meta2["etaMinutes"] == 4
    finally:
        gate2.set()
        queue2.close()

    # 3) Verified live-followed keys in queue.live matching .recognition-cache.json DO reduce ETA to 2 min.
    from zirmeto.live_transcript import LiveSegment

    session3 = RecordingSession(lib, "Immediate ETA Live Cached Test", source="gnome")
    session3.add_track("microphone", None, "microphone", 16000, 1, filename="track-microphone.wav")
    _append_pcm_chunks(session3, "microphone", pcm, rate=16000, channels=1, start_ms=0.0)
    session3.checkpoint()
    session3.finish()
    atomic_json(session3.directory / recognition_cache.FILE, recognition_cache.document(cache_model, {key: entry}))

    gate3 = threading.Event()
    started3 = threading.Event()
    speed_store3 = ProcessingSpeedStore(tmp_path / "speed3.json")
    speed_store3.record("whistle", 10.0)

    class BlockingClient3(BlockingClient):
        def process_tracks(self, tracks, progress):
            started3.set()
            gate3.wait(timeout=5.0)
            return dict(language="en", diagnostics=[], segments=0)

        def cancel(self):
            gate3.set()

        def close(self):
            gate3.set()

    queue3 = TranscriptionQueue(
        lambda _d: None,
        lambda _d: None,
        bundle=bundle,
        root=lib,
        client_factory=BlockingClient3,
        mode=TranscriptionMode.AFTER_STOP,
        speed_store=speed_store3,
    )
    try:
        queue3.live.add([session3.directory], LiveSegment(0, "microphone", key=key, text="hello", duration_ms=12000))
        assert queue3.enqueue(session3.directory)
        assert started3.wait(timeout=5.0)
        meta3 = read_metadata(session3.directory)
        assert meta3["etaMinutes"] == 2
    finally:
        gate3.set()
        queue3.close()


# ---------------------------------------------------------------------------
# 3. WarmDiarizer 2-thread regression & 27.19 s fallback window
# ---------------------------------------------------------------------------


def test_live_speakers_fallback_window_capped_at_27_19s():
    assert live_speakers.WINDOW_SAMPLES == 435_040
    assert live_speakers.WINDOW_SAMPLES / live_speakers.RATE <= 27.19
    window = LiveWindow("sys", lambda sample: sample * 1000 // live_speakers.RATE)
    # Feed 30 s of audio; samples() must cap strictly at WINDOW_SAMPLES (27.19 s).
    block = np.zeros(live_speakers.RATE, dtype="<f4")
    for sec in range(30):
        window.feed(sec * live_speakers.RATE, block)
    first, samples = window.samples()
    assert len(samples) == 435_040
    assert first == 30 * live_speakers.RATE - 435_040


def test_worker_diarization_rejects_2_thread_warm_handle_when_final_threads_higher(tmp_path, monkeypatch):
    created_threads: list[int] = []
    inferred_threads: list[int] = []
    closed_threads: list[int] = []

    class TrackingNemotron(DeterministicNemotron):
        def __init__(self, model_path, runtime_path, threads=2):
            super().__init__(model_path, runtime_path, threads=threads)
            created_threads.append(int(threads))

        def infer(self, samples, notify=lambda *_: None):
            inferred_threads.append(int(self.threads))
            return super().infer(samples, notify=notify)

        def close(self):
            if self.open:
                closed_threads.append(int(self.threads))
            super().close()

    monkeypatch.setitem(sys.modules, "zirmeto.nemotron", types.SimpleNamespace(Nemotron=TrackingNemotron))
    monkeypatch.setattr(worker_diarization, "final_diarization_threads", lambda: 4)
    monkeypatch.setattr(worker_diarization, "model_signature_matches", lambda *_a: True)
    monkeypatch.setattr(worker_diarization, "runtime_signature_matches", lambda *_a: True)

    wav_path = tmp_path / "track-system.wav"
    pcm = make_speech_pcm16(16000, 1, [(1.0, 420.0, 0.3), (1.0, 600.0, 0.3)])
    with wave.open(str(wav_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm)

    track = dict(
        id="track-system.wav",
        path=str(wav_path),
        offsetMs=0,
        speaker="others",
        kind="system",
        frames=32000,
        sampleRate=16000,
    )
    options = dict(
        modelPath=str(tmp_path / "model"),
        runtimePath=str(tmp_path / "runtime"),
        origin="own",
        scratch=str(tmp_path / "scratch"),
    )
    Path(options["scratch"]).mkdir()

    warm = worker_diarization.WarmDiarizer()
    assert warm.warm(options)  # default 2 threads (live speakers)
    assert created_threads == [2]

    result = worker_diarization.run([track], options, lambda *_a, **_kw: None, warm_diarizer=warm)
    assert result["warmModelReused"] is False
    assert created_threads == [2, 4]
    assert inferred_threads == [4]
    assert closed_threads == [2, 4]


def test_worker_diarization_reuses_warm_handle_when_threads_match_final(tmp_path, monkeypatch):
    created_threads: list[int] = []
    inferred_threads: list[int] = []

    class TrackingNemotron(DeterministicNemotron):
        def __init__(self, model_path, runtime_path, threads=2):
            super().__init__(model_path, runtime_path, threads=threads)
            created_threads.append(int(threads))

        def infer(self, samples, notify=lambda *_: None):
            inferred_threads.append(int(self.threads))
            return super().infer(samples, notify=notify)

    monkeypatch.setitem(sys.modules, "zirmeto.nemotron", types.SimpleNamespace(Nemotron=TrackingNemotron))
    monkeypatch.setattr(worker_diarization, "final_diarization_threads", lambda: 4)
    monkeypatch.setattr(worker_diarization, "model_signature_matches", lambda *_a: True)
    monkeypatch.setattr(worker_diarization, "runtime_signature_matches", lambda *_a: True)

    wav_path = tmp_path / "track-system.wav"
    pcm = make_speech_pcm16(16000, 1, [(1.0, 420.0, 0.3), (1.0, 600.0, 0.3)])
    with wave.open(str(wav_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm)

    track = dict(
        id="track-system.wav",
        path=str(wav_path),
        offsetMs=0,
        speaker="others",
        kind="system",
        frames=32000,
        sampleRate=16000,
    )
    options = dict(
        modelPath=str(tmp_path / "model"),
        runtimePath=str(tmp_path / "runtime"),
        origin="own",
        scratch=str(tmp_path / "scratch"),
    )
    Path(options["scratch"]).mkdir()

    warm = worker_diarization.WarmDiarizer()
    assert warm.warm(options, threads=4)
    assert created_threads == [4]

    result = worker_diarization.run([track], options, lambda *_a, **_kw: None, warm_diarizer=warm)
    assert result["warmModelReused"] is True
    assert created_threads == [4]
    assert inferred_threads == [4]
