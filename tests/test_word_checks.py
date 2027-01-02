# SPDX-License-Identifier: GPL-3.0-or-later
"""Validate the same stored transcript, whether or not its word list is needed."""

import pytest

from zirmeto import portable
from zirmeto.portable_writer import WORDS_MIME, chunk_set


def meeting(items):
    body = dict(format=portable.WORDS_FORMAT, items=items)
    tags, ref = chunk_set("CASSINI_TX_TEST_PAYLOAD_", body, WORDS_MIME)
    entry = portable.TranscriptEntry("test", portable.WORDS_FORMAT, "en", None, None, ref)
    return portable.Meeting(portable.State.UNVERIFIED, tags=tags, transcripts=[entry])


WORD = dict(speaker="one", startMs=7, endMs=10, text="word")


@pytest.mark.parametrize("items", [None, [], [WORD], [dict(WORD, startMs=-8, endMs=-9), WORD] * 500])
def test_validation_needs_no_word_objects(items, monkeypatch):
    note = meeting(items)
    words = portable.load_words(note, "test")
    assert len(words) == len(items or [])
    monkeypatch.setattr(portable, "Word", lambda *a, **kw: pytest.fail("unused word object"))
    assert portable.validate_words(note, "test") is None


@pytest.mark.parametrize(
    "items",
    [
        {},
        [WORD, None],
        [WORD, dict(WORD, speaker="")],
        [WORD, dict(WORD, speaker=1)],
        [WORD, dict(WORD, text=None)],
        [WORD, dict(WORD, startMs=True)],
        [WORD, dict(WORD, endMs=False)],
        [WORD, dict(WORD, endMs=1.5)],
        [WORD, dict(WORD, startMs="7")],
    ],
)
def test_invalid_item_errors_match_the_reader(items):
    note = meeting(items)
    with pytest.raises(portable.ZirmetoError) as normal:
        portable.load_words(note, "test")
    with pytest.raises(portable.ZirmetoError) as validation:
        portable.validate_words(note, "test")
    assert validation.value.code == normal.value.code == "json-invalid"
    assert str(validation.value) == str(normal.value)


def test_validation_still_checks_the_stored_bytes():
    note = meeting([WORD])
    note.transcripts[0].payload_ref["sha256"] = "0" * 64
    with pytest.raises(portable.ZirmetoError) as normal:
        portable.load_words(note, "test")
    with pytest.raises(portable.ZirmetoError) as validation:
        portable.validate_words(note, "test")
    assert validation.value.code == normal.value.code
    assert str(validation.value) == str(normal.value)
