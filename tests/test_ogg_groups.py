# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a verified page's digest input as a group without moving a single page boundary."""

import ctypes
import io

import pytest
from test_audio_digest import FRAME, check, ogg, split, whole

from zirmeto import portable, spectro_native


@pytest.fixture
def groups(compiled_helper, monkeypatch):
    monkeypatch.setattr(spectro_native, "helper", lambda: compiled_helper)
    native = spectro_native.packet_group
    calls = []

    def observe(table):
        convert = native(table)
        assert convert is not None

        def measure(lacing, payload):
            result = convert(lacing, payload)
            calls.append(result and result[2])
            return result

        return measure

    monkeypatch.setattr(spectro_native, "packet_group", observe)
    return calls


def test_each_short_length_and_duration_is_in_the_same_order(groups):
    sizes = [FRAME + bytes([i]) * (i - 1) for i in range(1, 255)]
    tocs = [bytes([toc]) for toc in range(256) if toc & 3 != 3]
    check(sizes + tocs, whole(*sizes), whole(*tocs))
    assert groups == [254, 192]


def test_maximum_output_and_the_group_threshold(groups):
    full = [FRAME + bytes(253)] * 255
    check(full + [FRAME] * 31, whole(*full), whole(*[FRAME] * 15), whole(*[FRAME] * 16))
    assert groups == [255, 16]


@pytest.mark.parametrize("special", [b"", b"\x7b", b"\x7b\x00", b"\x7b\x07", b"\x7b\x01"])
def test_first_unsupported_packet_returns_the_entire_page_to_the_reader(special, groups, monkeypatch):
    page = whole(*[FRAME] * 31, special, *[FRAME] * 17)

    def read():
        source = ogg(page, whole(FRAME))
        try:
            return portable.compute_audio_digest(source), source.tell()
        except ValueError as error:
            return str(error), source.tell()

    actual = read()
    assert groups == [None]
    monkeypatch.setattr(spectro_native, "packet_group", lambda _: None)
    assert actual == read()


def test_a_long_packet_and_its_continuation_use_the_full_reader(groups):
    packets = [FRAME] * 17 + [FRAME + bytes(290)] + [FRAME] * 17
    check(packets, whole(*packets))
    check(packets, *split(packets, 18))
    assert not groups


def test_mixed_pages_back_off_and_then_try_again(groups):
    packets = [FRAME] * 16 + [b"\x7b\x01"]
    regular = [FRAME] * 16
    check(packets + 34 * regular, whole(*packets), *[whole(*regular)] * 34)
    assert groups == [None, 16, 16, 16]


def test_a_bad_crc_is_rejected_before_formatting(groups):
    data = ogg(whole(*[FRAME] * 50)).getvalue()
    with pytest.raises(ValueError, match="Ogg CRC mismatch on page 2"):
        portable.compute_audio_digest(io.BytesIO(data[:-1] + bytes([data[-1] ^ 1])))
    assert not groups


def test_cancellation_stays_between_pages(groups):
    page = whole(*[FRAME] * 50)
    source = ogg(page, page, page)
    positions = []

    def cancel():
        positions.append(source.tell())
        return len(positions) == 4

    with pytest.raises(InterruptedError):
        portable.compute_audio_digest(source, cancelled=cancel)
    assert source.tell() == len(ogg(page).getvalue())
    assert groups == [50]


def test_installation_without_the_new_symbol_reads_every_packet(monkeypatch):
    monkeypatch.setattr(spectro_native, "helper", object)
    assert spectro_native.packet_group(portable.TOC_SAMPLES) is None
    packets = [FRAME] * 50
    check(packets * 3, *[whole(*packets)] * 3)


def test_native_output_is_bounded_even_for_inconsistent_sizes(compiled_helper, monkeypatch):
    monkeypatch.setattr(spectro_native, "helper", lambda: compiled_helper)
    convert = spectro_native.packet_group(portable.TOC_SAMPLES)
    for sizes, data in [
        (b"\xff", bytes(255)),
        (b"\1", b""),
        (b"\2", FRAME),
        (b"\1", FRAME * 2),
        (b"\1" * 256, FRAME * 256),
    ]:
        assert convert(sizes, data) is None

    assemble = compiled_helper.zirmeto_packet_group_v1
    table = (ctypes.c_uint16 * 256)(*portable.TOC_SAMPLES)
    out = ctypes.create_string_buffer(12)
    out.raw = b"!" * 12
    assert not assemble(b"\1", 1, FRAME, 1, table, out, 9)
    assert out.raw == b"!" * 12
    assert assemble(b"\1", 1, FRAME, 1, table, out, 10) == portable.packet_samples(FRAME)
    assert out.raw[10:] == b"!!"
