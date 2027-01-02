# SPDX-License-Identifier: GPL-3.0-or-later
"""Voice clips keep source order and the full weight of overlapping native turns."""

from zirmeto.voices_logic import select_windows


def span(speaker, start, end):
    return dict(speaker=speaker, startMs=start, endMs=end)


def clips(turns, words, **options):
    return select_windows(turns, words, 1000, 60_000, min_seconds=0, max_seconds=None, **options)


def test_tied_voices_keep_first_valid_input_even_if_it_started_later():
    turns = [span(8, 0, 0), span(-1, 0, 18_000), span(4, 6000, 12_000), span(8, 0, 6000)]
    words = [span("Ada", 0, 12_000)]
    assert clips(turns, words) == {"Ada": [(6200, 11_800)]}
    assert clips(turns[::-1], words) == {"Ada": [(200, 5800)]}


def test_overlapping_turns_of_one_voice_each_count_but_interruptions_cut_only_once():
    # 7 gets ten seconds of credit, 2 gets nine. Merging before scoring would give 7 only six.
    turns = [span(2, 6000, 15_000), span(7, 1000, 6000), span(7, 0, 5000)]
    words = [span("A", 0, 15_000)]
    assert clips(turns, words) == {"A": [(200, 5800)]}
    assert clips(turns, words, own_labels={"A": {2}}) == {"A": [(6200, 14_800)]}
    assert clips(turns, words, own_labels={"A": set()}) == {}


def test_clean_a_merged_voice_in_one_pass_over_nested_and_touching_interruptions():
    turns = [
        span(3, 9000, 10_000),
        span(8, 4000, 9000),
        span(4, 1000, 17_000),
        span(7, 6000, 7000),
        span(2, 10_000, 12_000),
        span(0, 12_000, 17_000),
    ]
    words = [span("A", 0, 17_000)]
    assert clips(turns, words, own_labels={"A": {0, 4}}) == {"A": [(200, 3800), (12_200, 16_800)]}


def test_start_runs_in_document_order_and_only_then_visit_turns_in_time_order():
    turns = [span(2, 0, 9000), span(3, 9000, 22_000), span(5, 5500, 6000)]
    words = [
        span("B", 15_000, 22_000),
        span("A", 0, 3500),
        span("A", 5001, 9000),
        span("C", 9500, 9500),
        span("B", 10_000, 13_000),
        span("B", 9000, 12_500),
    ]
    result = clips(turns, words, max_pause_ms=1500, own_labels={"B": {3}})
    assert list(result.items()) == [
        ("B", [(10_200, 12_800), (15_200, 21_800)]),
        ("A", [(200, 3300), (6200, 8800)]),
    ]


def test_a_long_turn_survives_shorter_ones_and_distant_turns_do_not_shorten_a_gap():
    turns = [span(0, 1000, 35_000), *(span(1, n, n + 10) for n in range(5000, 25_000, 1000))]
    words = [span("A", 1000, 35_000), span("B", 36_000, 40_000)]
    assert clips(turns, words, own_labels={"A": {0}}) == {
        "A": [(1200, 4800), (24_210, 29_505), (29_505, 34_800)],
        "B": [(36_200, 39_800)],
    }


def test_separated_replies_do_not_reread_the_whole_conversation():
    reads = 0

    class Turn(dict):
        def __getitem__(self, key):
            nonlocal reads
            reads += 1
            return super().__getitem__(key)

    count = 240
    turns = [Turn(span(i % 2, i * 4000, i * 4000 + 3900)) for i in range(count)]
    words = [span("AB"[i % 2], i * 4000, i * 4000 + 3800) for i in range(count)]
    for labels in (None, {"A": {0}, "B": {1}}):
        reads = 0
        result = select_windows(turns, words, 1000, count * 4000, own_labels=labels, max_seconds=None)
        assert result == {
            name: [(i * 4000 + 200, i * 4000 + 3600) for i in range(offset, count, 2)]
            for offset, name in enumerate("AB")
        }
        # A scan per word or per run visits all 240 turns for each reply.
        assert reads < 80 * count
