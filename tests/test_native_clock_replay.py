# SPDX-License-Identifier: GPL-3.0-or-later
"""D-1581. All times are simulated input milliseconds."""

import pytest

pytest.importorskip("numpy")

import native_clock_replay as clock

from zirmeto import capture_clock


def unread_seconds(trace):
    """The most committed audio the live reader could not use yet, over all polls before Stop."""
    return max((e["committed48"] - e["safe48"]) / 48000 for e in trace if e["stage"] == "poll" and not e["stopped"])


def test_first_minute(tmp_path):
    result, trace = clock.replay(tmp_path, "clean")
    first = result["first_ms"]
    assert first["missing_frames"] == 0
    assert first["committed"] == first["fixed_clock"] == 1000
    assert first["early_gate"] == first["early_decode_start"] == 3000
    assert first["early_decode_end"] == first["early_result"] == 3040
    assert first["readable"] == first["gate_close"] == first["decode_start"] == 11000
    assert first["decode_end"] == first["callback"] == 11040
    polls = {e["ms"]: e for e in trace if e["stage"] == "poll"}
    assert polls[10000]["committed48"] == 10 * 48000
    assert polls[10000]["safe48"] == 0
    assert polls[11000]["safe48"] == 480047
    assert polls[61000]["safe48"] == 2880287
    assert unread_seconds(trace) < 11
    for stage in ("early_gate", "gate_close"):
        phrase = next(e for e in trace if e["stage"] == stage)
        assert (phrase["start16"], phrase["end16"]) == (1024, 44544)
    assert result["pre_stop"] == 15
    assert result["extra"] == result["hash_mismatches"] == 13
    assert len([e for e in trace if e["stage"] == "callback"]) == result["final"] == 17


@pytest.mark.parametrize(
    ("case", "pre", "extra", "count"),
    [
        ("short", 0, 1, 2),
        ("jitter", 0, 2, 2),
        ("rotation", 2, 0, 2),
        ("mask", 0, 1, 1),
        ("stop", 0, 0, 1),
    ],
)
def test_sealed_parity(tmp_path, case, pre, extra, count):
    result, trace = clock.replay(tmp_path, case)
    assert result["pre_stop"] == pre
    assert result["extra"] == result["hash_mismatches"] == extra
    assert result["final"] == count
    if not pre:
        assert result["first_ms"]["gate_close"] == result["first_ms"]["stop"]
    if case == "stop":
        assert next(e["reason"] for e in trace if e["stage"] == "gate_close") == "flush"


@pytest.mark.parametrize(
    ("case", "unread", "pre", "count"),
    [
        ("noise", 11, 10, 12),
        # The 1 % speed limit spreads the 210 ms over 30 s, so the reader waits for that line once.
        ("step", 31, 10, 12),
        # 500 ms need 50 s after the last used point, and the next point is at 70 s.
        ("loss", 61, 20, 23),
    ],
)
def test_imperfect_stamps_stay_exact_and_soon_readable(tmp_path, case, unread, pre, count):
    # replay() itself requires the live samples, phrases and words to equal the final map's.
    result, trace = clock.replay(tmp_path, case)
    assert result["first_ms"]["readable"] == 11000
    assert unread_seconds(trace) < unread
    assert result["pre_stop"] == pre and result["final"] == count
    assert not result["fallback"]


def test_stop_soon_after_a_loss_reads_again_with_the_corrected_map(tmp_path):
    # replay() itself requires the reused words to equal a cold read of the final map.
    result, _ = clock.replay(tmp_path, "late")
    assert result["fallback"] and result["pre_stop"] and result["final"] == 12


def test_a_recording_with_a_point_per_minute_reads_as_before(tmp_path, monkeypatch):
    # What an earlier version wrote: the same reader takes any distance.
    monkeypatch.setattr(capture_clock, "SPACING_S", 60)
    result, trace = clock.replay(tmp_path, "clean")
    polls = {e["ms"]: e for e in trace if e["stage"] == "poll"}
    assert result["first_ms"]["readable"] == 61000 and polls[61000]["safe48"] == 2880287
    assert result["pre_stop"] == 15 and result["final"] == 17


def test_delay_controls(tmp_path):
    nominal, _ = clock.replay(tmp_path / "nominal", "nominal")
    busy, _ = clock.replay(tmp_path / "busy", "busy")
    quiet, _ = clock.replay(tmp_path / "quiet", "quiet")
    assert quiet["first_ms"]["quiet"] == 1000 and not quiet["final"]
    for result in (nominal, busy, quiet):
        assert not result["extra"] and "fixed_clock" not in result["first_ms"]
    assert nominal["first_ms"]["gate_close"] == busy["first_ms"]["gate_close"] == 3000
    assert nominal["first_ms"]["callback"] == 3040
    assert busy["first_ms"]["decoder_busy"] == 3000
    assert busy["first_ms"]["decode_start"] == 3250
    assert busy["first_ms"]["callback"] == 3290


@pytest.mark.parametrize("demand", [clock.Demand(interested=False), clock.Demand(spare=False)])
def test_no_speculative_io(tmp_path, demand, monkeypatch):
    monkeypatch.setattr(clock, "newest_phrase", lambda *_: pytest.fail("unexpected speculative read"))
    result, _ = clock.replay(tmp_path, "short", demand)
    assert not result["extra"] and result["final"] == 2


def test_generation_changes_during_read(tmp_path, monkeypatch):
    demand = clock.Demand()
    read = clock.newest_phrase

    def stale(*args):
        phrase = read(*args)
        if phrase:
            demand.generation += 1
        return phrase

    monkeypatch.setattr(clock, "newest_phrase", stale)
    result, _ = clock.replay(tmp_path, "short", demand)
    assert demand.generation == 1 and not result["extra"]


def test_fail_closed():
    row = dict(
        id="system",
        kind="system",
        file=clock.SOURCE,
        startOffsetMs=0,
        sampleRate=48000,
        channels=1,
        clockAnchors=[[0, 0]],
    )
    manifest = dict(state="recording", events=clock.OWNED, tracks=[row])
    demand = clock.Demand()
    assert clock.eligible(manifest, demand, 0)
    for change in (dict(gapFrames=1), dict(muted=True), dict(file="track-other.wav"), dict(startOffsetMs=None)):
        assert not clock.eligible(dict(manifest, tracks=[dict(row, **change)]), demand, 0)
    for events in (
        [],
        [dict(clock.OWNED[0], others=False), clock.OWNED[1]],
        [clock.OWNED[0], dict(clock.OWNED[1], source="browser")],
    ):
        assert not clock.eligible(dict(manifest, events=events), demand, 0)
