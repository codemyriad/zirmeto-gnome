# SPDX-License-Identifier: GPL-3.0-or-later
"""Speaker turns of the staged track, found in steps while it records.

Each step keeps 24 s, the period after which the D24 model updates its speaker
memory, and reads 3.2 s ahead like the model does on a whole recording. The next
step reads those 3.2 s again. After Stop only the audio after `position` is left.

The steps read the staged file that D24 would read after Stop. The result is
used only when that file has been verified against the finished recording.
"""

from __future__ import annotations

from .live_speakers import MEMORY_READ_SAMPLES, MEMORY_STEP_SAMPLES, RATE

# The native limits (nemotron.py): a shorter pause joins two turns, and a shorter turn is dropped.
MIN_PAUSE_MS = 500
MIN_TURN_MS = 300


class FollowedSpeakers:
    """What the model has found in one staged file, from its first real sample to `position`."""

    def __init__(self, origin: int):
        # The staged file holds only digital silence before its track starts.
        self.origin = self.position = origin
        self.memory = None
        self.turns: list[dict] = []

    def add(self, result, samples: int, memory) -> None:
        """Keep the turns that start in the first *samples* of a call that read on from `position`.

        The next call drops the rest of a turn when that is too short, so a turn keeps that much of it here.
        """
        start, length = self.position * 1000 // RATE, samples * 1000 // RATE
        self.turns += [
            dict(turn, startMs=start + turn["startMs"], endMs=start + min(turn["endMs"], length + MIN_TURN_MS))
            for turn in result["turns"]
            if turn["startMs"] < length
        ]
        self.position += samples
        self.memory = memory

    def step(self, model, samples) -> dict:
        """One whole step: *samples* are MEMORY_READ_SAMPLES from `position`. Returns the model's result."""
        result, memory = model.infer_next(samples, self.memory)
        self.add(result, MEMORY_STEP_SAMPLES, model.forget_look_ahead(memory))
        return result

    def finish(self, model, samples, notify=lambda *_: None) -> list[dict]:
        """Read the rest of the finished recording *samples* and return all its turns."""
        first, total = self.position, len(samples)
        while total - self.position > MEMORY_READ_SAMPLES:
            self.step(model, samples[self.position : self.position + MEMORY_READ_SAMPLES])
            notify(self.position - first, total - first)
        rest = samples[self.position :]
        if len(rest):
            result, memory = model.infer_next(rest, self.memory)
            self.add(result, len(rest), memory)
        return self.joined()

    def joined(self) -> list[dict]:
        """The turns by the rules of one whole pass, so that a step edge does not split a turn or leave a scrap."""
        last: dict[int, dict] = {}
        result = []
        for turn in sorted(self.turns, key=lambda turn: (turn["startMs"], turn["endMs"])):
            before = last.get(turn["speaker"])
            if before is not None and turn["startMs"] - before["endMs"] <= MIN_PAUSE_MS:
                before["endMs"] = max(before["endMs"], turn["endMs"])
            else:
                last[turn["speaker"]] = turn = dict(turn)
                result.append(turn)
        result = [turn for turn in result if turn["endMs"] - turn["startMs"] >= MIN_TURN_MS]
        return sorted(result, key=lambda turn: (turn["startMs"], turn["endMs"], turn["speaker"]))
