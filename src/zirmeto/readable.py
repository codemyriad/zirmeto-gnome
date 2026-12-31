# Copyright 2026 Codemyriad OÜ
# SPDX-License-Identifier: GPL-3.0-or-later
"""Portable readable blocks and timing repair; no IO or UI dependencies.

Port of the Go recorder 1111155, portable.ts and core/overlap.ts. Word indices
always address the input: neither grouping nor display repair edits the source.
"""

import re
from dataclasses import replace
from statistics import median

_SENTENCE = re.compile(r"""[.!?]["')\]]*$""")
_FINAL = re.compile(r"""[.?!,;:…。．！？；：，、।॥؛؟][)\]}"'’”»›」』〉》]*$""")


def _joined(words, indices):
    text = ""
    for index in indices:
        part = words[index].text.strip()
        if part:
            text += (" " if text and part[0] not in ",.;:!?)" else "") + part
    return text


def _word_count(words, indices):
    return len(_joined(words, indices).split())


def _ends_sentence(words, indices):
    """Whether the joined text ends a sentence, from its last words only."""
    text = ""
    for index in reversed(indices):
        text = words[index].text.strip() + text
        # Only a word that starts with ")" can close a sentence ended before it.
        if text and text[0] != ")":
            break
    return bool(_SENTENCE.search(text))


def readable_blocks(words, gaps, gap_break):
    """Group in file order, then merge small neighbors (portable.ts)."""
    grouped = []
    current = []
    for index, word in enumerate(words):
        if current:
            first, last = words[current[0]], words[current[-1]]
            gap = max(0, word.start_ms - last.end_ms)
            target = len(current) >= 96 or last.end_ms - first.start_ms >= 45000
            if (
                word.speaker != first.speaker
                or gap_break(gaps, last, word)
                or gap > 4200
                or word.end_ms - first.start_ms > 90000
                or len(current) + 1 > 140
                or target
                and (gap >= 2200 or _ends_sentence(words, current))
            ):
                grouped.append(current)
                current = []
        current.append(index)
    if current:
        grouped.append(current)
    merged = []
    previous_count = 0
    for block in grouped:
        block_count = _word_count(words, block)
        if merged:
            previous = merged[-1]
            a, b = words[previous[0]], words[previous[-1]]
            c, d = words[block[0]], words[block[-1]]
            small = (
                previous_count < 18 or block_count < 18 or b.end_ms - a.start_ms < 8000 or d.end_ms - c.start_ms < 8000
            )
            if (
                a.speaker == c.speaker
                and not gap_break(gaps, b, c)
                and max(0, c.start_ms - b.end_ms) <= 4200
                and previous_count + block_count <= 140
                and d.end_ms - a.start_ms <= 90000
                and small
            ):
                previous.extend(block)
                previous_count = _word_count(words, previous)
                continue
        merged.append(block)
        previous_count = block_count
    return merged


def spoken(text):
    """Whether *text* has a letter or digit, usually its first character."""
    return text[:1].isalnum() or any(map(str.isalnum, text))


def _candidates(words, indices, said):
    candidates = []
    position = 0
    while position < len(indices):
        index = indices[position]
        if not said[index]:
            position += 1
            continue
        end = position + 1
        while end < len(indices) and not said[indices[end]]:
            end += 1
        if end == position + 1:
            text = words[index].text.rstrip()
        else:
            text = "".join(words[i].text for i in indices[position:end]).rstrip()
        # _FINAL never matches after a letter or digit.
        if not text[-1:].isalnum() and _FINAL.search(text):
            candidates.append(indices[position:end])
        position = end
    return candidates


def repair_word_ends(words, blocks):
    """Clip inflated terminal-word runs with speaker/meeting median budgets.

    Candidates and punctuation are excluded from the reference population.
    Fewer than eight reference words falls back to a 250 ms median. The
    provenance flag is carried on decoded words and skips only this repair.
    """
    if not words or all(word.ends_bounded_by_audio for word in words):
        return list(words)
    said = [spoken(word.text) for word in words]
    candidates = [run for block in blocks for run in _candidates(words, block, said)]
    excluded = {index for run in candidates for index in run}
    durations = {}
    for index, word in enumerate(words):
        samples = durations.setdefault(word.speaker, [])
        if index not in excluded and word.end_ms > word.start_ms and said[index]:
            samples.append(word.end_ms - word.start_ms)
    population = [duration for samples in durations.values() for duration in samples]
    fallback = median(population) if len(population) >= 8 else 250
    budgets = {
        speaker: max(1000, 4 * (median(samples) if len(samples) >= 8 else fallback))
        for speaker, samples in durations.items()
    }
    repaired = list(words)
    for run in candidates:
        start = min(words[i].start_ms for i in run)
        end = max(words[i].end_ms for i in run)
        budget = int(budgets[words[run[0]].speaker])
        if end - start > budget:
            for i in run:
                word = words[i]
                repaired[i] = replace(word, end_ms=max(word.start_ms, min(word.end_ms, start + budget)))
    return repaired
