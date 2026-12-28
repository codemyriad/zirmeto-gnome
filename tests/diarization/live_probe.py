#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Live labels with the real model and the pinned runtime: a person who returns after a long silence keeps their number."""

import argparse
import json
import os
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", type=Path)
parser.add_argument("audio", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--modules", type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(args.modules))
import numpy as np  # noqa: E402

from zirmeto.followed_speakers import FollowedSpeakers  # noqa: E402
from zirmeto.live_diarizer import LiveSpeakerEngine, LiveWindow  # noqa: E402
from zirmeto.live_speakers import RATE, WINDOW_SAMPLES  # noqa: E402
from zirmeto.nemotron import Nemotron  # noqa: E402
from zirmeto.sherpa_runtime import runtime_path  # noqa: E402
from zirmeto.whistle_worker import PRIVACY  # noqa: E402

pins = json.loads((Path(__file__).parents[1] / "ux/diarization/fetch-pins.json").read_text())
with wave.open(str(args.audio)) as audio:
    pcm = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype("<f4") / 32768
first, second = (pcm[p["startFrame"] : p["startFrame"] + p["frames"]] for p in pins["placements"][:2])
gap = np.zeros(RATE // 2, dtype="<f4")

# The first reader, then the second for longer than a whole window, then the first again.
parts, spans, at = [], [], 0
for reader in (first, second, second, second, second, first):
    spans.append((at * 1000 // RATE, (at + len(reader)) * 1000 // RATE))
    parts += [reader, gap]
    at += len(reader) + len(gap)
track = np.concatenate(parts)
assert spans[-1][0] - spans[0][1] > WINDOW_SAMPLES * 1000 // RATE

os.environ.update(PRIVACY)
model = Nemotron(args.model, runtime_path())
assert model.remembers_speakers, "The pinned runtime has no speaker memory"
whole = model.infer(second)["turns"]


def live(interrupt):
    turns = []

    def emit(name, **event):
        if name == "follow-speakers":
            turns.extend(event["turns"])

    diarizer = SimpleNamespace(model=model, warm=lambda _options: True)
    engine = LiveSpeakerEngine(emit, "probe", diarizer=diarizer, diarization_options={})
    window = LiveWindow("mixed", lambda sample: sample * 1000 // RATE)
    for start in range(0, len(track), RATE // 10):
        window.feed(start, track[start : start + RATE // 10])
        window.ended = window.end == len(track)
        while engine.step(window):
            if interrupt:  # Stop uses the same model for a complete recording.
                assert model.infer(second)["turns"] == whole
    assert not engine.unavailable
    return turns


def heard(turns, span):
    """Milliseconds of each live number inside one reader's part."""
    found = {}
    for start, end, speaker in turns:
        overlap = min(end, span[1]) - max(start, span[0])
        if overlap > 0:
            found[speaker] = found.get(speaker, 0) + overlap
    return found


turns = live(False)
parts = [heard(turns, span) for span in spans]
print(json.dumps(dict(spans=spans, turns=turns, parts=parts)))
numbers = [max(part, key=part.get) for part in parts]
assert numbers[0] == numbers[-1], numbers
assert set(numbers[1:-1]) == {numbers[1]} and numbers[1] != numbers[0], numbers
assert len({speaker for _start, _end, speaker in turns}) == 2
assert live(True) == turns, "Another use of the model changed the live labels"

# The steps that a finished transcript may use: the look-ahead is dropped from the real memory.
steps = FollowedSpeakers(0)
stepped = [(turn["startMs"], turn["endMs"], turn["speaker"]) for turn in steps.finish(model, track)]
assert steps.position == len(track) > WINDOW_SAMPLES
followed = [max(part, key=part.get) for part in (heard(stepped, span) for span in spans)]
assert followed[0] == followed[-1] and set(followed[1:-1]) == {followed[1]} and followed[1] != followed[0], followed

model.remembers_speakers = False
separate = sorted({speaker for _start, _end, speaker in live(False)})
args.output.write_text(json.dumps(dict(turns=turns, withoutMemory=separate), indent=2) + "\n")
model.close()
print(f"PASS live labels: 2 numbers for 2 readers with speaker memory, {len(separate)} without")
