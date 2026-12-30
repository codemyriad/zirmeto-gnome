# SPDX-License-Identifier: GPL-3.0-or-later
"""Measured native host stamps, sparse over hours; no device/arrival-time guesses."""

import json
import wave
from types import SimpleNamespace

import pytest

from zirmeto.capture_clock import ClockAnchors, mapped_end_sample
from zirmeto.recording_session import RecordingSession


def test_ten_second_boundaries_and_latest_stamp_keep_an_hour_bounded():
    clock = ClockAnchors(48000, 1_000_000_000)
    for second in range(3601):
        clock.add(second * 48000, 1_000_000_000 + second * 1_000_050_000)
    points = clock.values()
    assert len(points) == 361
    assert points[0] == [0, 0] and points[-1] == [3600 * 48000, 3600 * 1_000_050_000]
    clock.add(3600 * 48000 + 960, 1_000_000_000 + 3600 * 1_000_050_000 + 20_001_000)
    points = clock.values()
    assert len(points) == 362  # One recent point in addition to the ten-second observations.


def test_a_day_of_two_tracks_fits_half_a_worker_request_across_rotation():
    from zirmeto.session_follower import MAX_REQUEST_BYTES

    rate, origin = 48000, 1_000_000_000
    spans, clock, first = [], ClockAnchors(rate, origin), 0
    for second in range(24 * 3600 + 1):
        if second in (6 * 3600, 12 * 3600, 18 * 3600):  # A full WAV starts a new file and a new list.
            spans.append(clock.values())
            clock, first = ClockAnchors(rate, origin), second
        clock.add((second - first) * rate, origin + second * 1_000_050_000)
    spans.append(clock.values())
    # Ten seconds apart for the first eight hours, then a minute.
    steps = [{(b[0] - a[0]) // rate for a, b in zip(points[:-2], points[1:-1], strict=True)} for points in spans]
    assert steps == [{10}, {10, 60}, {60}, {60}]
    fast = [b[0] for a, b in zip(spans[1], spans[1][1:], strict=False) if b[0] - a[0] == 10 * rate]
    assert abs(fast[-1] / rate - 2 * 3600) <= 10  # Two hours into the file that starts at six.
    assert len(json.dumps([dict(spans=spans)] * 2)) < MAX_REQUEST_BYTES / 2


def test_noisy_stamps_move_no_sample_further_than_their_own_noise():
    pytest.importorskip("numpy")

    from zirmeto.library_v2.mixdown import Mapping

    noise = 2_000_000
    clock = ClockAnchors(48000, 0)
    clock.add(0, 0)
    for buffer in range(1, 60_000):  # Ten minutes of 10 ms buffers, +100 ppm.
        clock.add(buffer * 480, buffer * 10_001_000 + (buffer * 7919 % 4001 - 2000) * noise // 2000)
    anchors = tuple(map(tuple, clock.values()))
    mapping = Mapping(SimpleNamespace(info=SimpleNamespace(sample_rate=48000), start_ms=0, anchors=anchors))
    for second in range(600):
        truth = second * 48000 * 1.0001
        assert abs(mapping.end(second * 48000) - truth) <= noise * 48000 / 1e9 + 1


@pytest.mark.parametrize("loss_ms", [210, 500, 900])
@pytest.mark.parametrize("after", [5, 10, 20, 30])
def test_a_file_that_ends_soon_after_a_loss_ends_at_its_host_time(loss_ms, after):
    pytest.importorskip("numpy")

    from zirmeto.library_v2.mixdown import Mapping

    clock = ClockAnchors(48000, 0)
    for buffer in range((205 + after) * 100 + 1):  # The loss is at 205 s.
        clock.add(buffer * 480, buffer * 10_001_000 + (loss_ms * 1_000_000 if buffer >= 20500 else 0))
    live = clock.values()

    def error_ms(points):
        span = SimpleNamespace(info=SimpleNamespace(sample_rate=48000), start_ms=0, anchors=tuple(map(tuple, points)))
        return abs(Mapping(span).end(clock.latest[0]) / 48 - clock.latest[1] / 1e6)

    assert error_ms(clock.values(ended=True)) < 0.1
    # Points are only removed, never the first, and the running list stays as it was.
    assert clock.values(ended=True)[0] == [0, 0] and clock.values() == live
    assert all(point in live for point in clock.values(ended=True))
    if after <= 10:
        assert error_ms(live) > loss_ms * 0.9


@pytest.mark.parametrize(
    ("losses", "end"),
    [
        (((45, 300), (75, 300)), 80),
        (((60, 587), (109, 446)), 110),
        # Together they need more than 120 s of line.
        (((153, 295), (163, 396), (177, 531)), 273),
    ],
)
def test_a_file_that_ends_soon_after_several_losses_ends_at_its_host_time(losses, end):
    clock = ClockAnchors(48000, 0)
    for buffer in range(end * 100 + 1):
        lost = sum(ms for second, ms in losses if buffer >= second * 100)
        clock.add(buffer * 480, buffer * 10_001_000 + lost * 1_000_000)
    live, points = clock.values(), clock.values(ended=True)
    assert abs(mapped_end_sample(clock.latest[0], 48000, 0, points) / 48 - clock.latest[1] / 1e6) < 0.1
    assert abs(mapped_end_sample(clock.latest[0], 48000, 0, live) / 48 - clock.latest[1] / 1e6) > 500
    assert points[0] == [0, 0] and all(point in live for point in points) and clock.values() == live


def test_a_file_that_ends_too_soon_after_a_loss_keeps_its_points():
    clock = ClockAnchors(48000, 0)
    for second in range(41):  # 900 ms need 90 s, and the first point is never removed.
        clock.add(second * 48000, second * 1_000_100_000 + (900_000_000 if second >= 35 else 0))
    assert clock.values(ended=True) == clock.values()


def test_a_noisy_last_stamp_removes_no_point():
    clock = ClockAnchors(48000, 0)
    for second in range(31):
        clock.add(second * 48000, second * 1_000_100_000)
    clock.add(30 * 48000 + 480, 30 * 1_000_100_000 + 40_000_000)  # 30 ms late, 10 ms after a point.
    assert clock.values(ended=True) == clock.values()


@pytest.mark.parametrize("rotate", [False, True])
def test_stop_and_rotation_after_a_loss_save_the_true_end(tmp_path, monkeypatch, rotate):
    pytest.importorskip("numpy")

    from zirmeto.recording_session import WAVWriter

    capture = session(tmp_path, monkeypatch)
    if rotate:  # The first file is full after 40 s.
        capture.writer_factory = lambda *args: WAVWriter(*args, max_bytes=40 * 16000)
        capture.add_track("rotated", "Me", "microphone", 8000, 1)
    name = "rotated" if rotate else "mic"
    for second in range(45 if rotate else 40):
        lost = 210_000_000 if second >= 35 else 0
        capture.append_native(name, b"\x10\x00" * 8000, second * 1000, host_ns=1_000_000_000 + second * 10**9 + lost)
    capture.finish()
    track = next(t for t in capture.manifest["tracks"] if t["id"] == name)
    first = track["spans"][0] if rotate else track
    assert first["frames"] == 40 * 8000
    end = mapped_end_sample(first["frames"], 8000, 0, first["clockAnchors"]) / 48
    # The last stamp is at 39 s; the line's slope carries the remaining second.
    assert abs(end - 40_210) < 10
    if rotate:
        assert track["spans"][1]["startOffsetMs"] == end


def test_the_next_file_starts_at_its_host_time_after_two_losses(tmp_path, monkeypatch):
    from zirmeto.recording_session import WAVWriter

    capture = session(tmp_path, monkeypatch)
    capture.writer_factory = lambda *args: WAVWriter(*args, max_bytes=110 * 16000)
    capture.add_track("rotated", "Me", "microphone", 8000, 1)
    for second in range(115):
        lost = 587_000_000 * (second >= 60) + 446_000_000 * (second >= 109)
        host = 1_000_000_000 + second * 10**9 + lost
        capture.append_native("rotated", b"\x10\x00" * 8000, second * 1000, host_ns=host)
    capture.finish()
    first, second = next(t for t in capture.manifest["tracks"] if t["id"] == "rotated")["spans"]
    assert mapped_end_sample(first["frames"], 8000, 0, first["clockAnchors"]) / 48 == second["startOffsetMs"]
    assert abs(second["startOffsetMs"] - 111_033) < 10.5  # At most 1 % of the last second.


def test_invalid_duplicate_and_backwards_stamps_never_replace_an_observation():
    clock = ClockAnchors(8000, 10_000_000)
    clock.add(0, 10_000_000)
    assert clock.values() == [[0, 0]]
    clock.add(8000, 1_010_000_000)
    assert clock.values() == [[0, 0], [8000, 1_000_000_000]]
    for index, stamp in [
        (8000, 2_010_000_000),
        (16000, 9_000_000),
        (-1, 3_000_000_000),
        (16000, 500_000_000),
        (True, 3_000_000_000),
        (16000, None),
    ]:
        clock.add(index, stamp)
        assert clock.values() == [[0, 0], [8000, 1_000_000_000]]


def session(tmp_path, monkeypatch):
    monkeypatch.setenv("ZIRMETO_LIBRARY_DIR", str(tmp_path / "Library"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "private-config"))
    capture = RecordingSession(None, source="gnome")
    capture._native_clock_origin_ns = 1_000_000_000
    capture.add_track("mic", "Me", "microphone", 8000, 1)
    return capture


def test_native_anchors_count_materialized_gap_samples_once_and_keep_pcm_exact(tmp_path, monkeypatch):
    capture = session(tmp_path, monkeypatch)
    first, last = b"\x10\x00" * 8000, b"\x20\x00" * 8000
    capture.append_native("mic", first, 0, host_ns=1_000_000_000)
    capture.append_native("mic", last, 2000, gap_frames=8000, host_ns=3_000_000_000)
    capture.finish()
    (track,) = capture.manifest["tracks"]
    assert track["clockAnchors"] == [[0, 0], [16000, 2_000_000_000]]
    assert track["frames"] == 24000 and track["gapFrames"] == 8000
    with wave.open(str(capture.directory / track["file"])) as source:
        assert source.readframes(24000) == first + bytes(16000) + last
    saved = json.loads((capture.directory / "session.json").read_text())
    assert saved["tracks"][0]["clockAnchors"] == track["clockAnchors"]


def test_first_actual_sample_index_includes_the_preexisting_selection_prefix(tmp_path, monkeypatch):
    capture = session(tmp_path, monkeypatch)
    capture.manifest["tracks"][0]["startOffsetMs"] = 0
    capture.append_native("mic", b"\x10\x00" * 800, 100, host_ns=1_100_000_000)
    capture.append_native("mic", b"\x20\x00" * 800, 200, host_ns=1_200_000_000)
    capture.finish()
    (track,) = capture.manifest["tracks"]
    assert track["clockAnchors"] == [[800, 100_000_000], [1600, 200_000_000]]
    assert track["startOffsetMs"] == 0 and track["frames"] == 2400


def test_wire_or_inferred_offsets_are_not_native_clock_observations(tmp_path, monkeypatch):
    capture = session(tmp_path, monkeypatch)
    capture.append_native("mic", b"\x10\x00" * 800, 0)
    capture.append_native("mic", b"\x20\x00" * 800, 100)
    capture.finish()
    assert "clockAnchors" not in capture.manifest["tracks"][0]


def test_anchored_end_starts_at_the_d55_placement_of_a_fractional_offset():
    # 31999.96875 ms is 1535998.5 frames at 48 kHz: D55 places the first sample at 1535999,
    # where the publication's Mapping puts it; 10.000015 s elapsed is 480000.72 frames.
    pytest.importorskip("numpy")

    from zirmeto.library_v2.mixdown import Mapping

    offset, frames, anchors = 31999.96875, 480000, ((0, 5_000_000_000), (480000, 15_000_015_000))
    span = SimpleNamespace(info=SimpleNamespace(sample_rate=48000), start_ms=offset, anchors=anchors)
    assert Mapping(span).end(frames) == 1535999 + 480001
    # Rotation writes this end / 48 as the next span's startOffsetMs, so it stays on Mapping's end.
    assert mapped_end_sample(frames, 48000, offset, anchors) == Mapping(span).end(frames)


def test_unanchored_end_starts_at_the_d55_placement_of_a_half_frame_offset():
    # Without two anchors the span is nominal: 1535998.5 frames is placed at 1535999 (half away
    # from zero, D55), never at 1535998 (round half to even), where Mapping places it too.
    pytest.importorskip("numpy")

    from zirmeto.library_v2.mixdown import Mapping

    span = SimpleNamespace(info=SimpleNamespace(sample_rate=48000), start_ms=31999.96875, anchors=())
    assert mapped_end_sample(480000, 48000, 31999.96875, ()) == Mapping(span).end(480000) == 1535999 + 480000
    assert mapped_end_sample(160000, 16000, 31999.96875, ((0, 5_000_000_000),)) == 1535999 + 480000
