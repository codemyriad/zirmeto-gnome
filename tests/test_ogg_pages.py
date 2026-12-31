# SPDX-License-Identifier: GPL-3.0-or-later
"""One complete packet per middle page. The scalar path remains the format reference."""

import io

import pytest
from test_audio_digest import FRAME, HEAD, TAGS, expected, ogg, split, whole

from zirmeto import portable, spectro_native
from zirmeto.portable_writer import _page


@pytest.fixture
def batches(compiled_helper, monkeypatch):
    sizes = []
    monkeypatch.setattr(spectro_native, "helper", lambda: compiled_helper)
    native = spectro_native.packet_pages.__wrapped__(portable.TOC_SAMPLES)
    assert native is not None

    def observe(*args):
        pages, samples = native(*args)
        sizes.append(pages)
        return pages, samples

    monkeypatch.setattr(spectro_native, "packet_pages", lambda _: observe)
    return sizes


def result(data, buffer_size=None):
    raw = io.BytesIO(data)
    with io.BufferedReader(raw, buffer_size) if buffer_size else raw as stream:
        try:
            return portable.compute_audio_digest(stream), stream.tell()
        except ValueError as error:
            return str(error), stream.tell()


def test_combines_all_short_lengths_and_fixed_duration_tocs(tmp_path, batches):
    packets = [FRAME, *(FRAME + bytes([i]) * (i - 1) for i in range(1, 255))]
    packets.extend(bytes([toc, 0]) for toc in range(256) if toc & 3 != 3)
    packets.append(FRAME)
    path = tmp_path / "meeting.opus"
    path.write_bytes(ogg(*(whole(p) for p in packets)).getvalue())
    with path.open("rb", buffering=65536) as stream:
        actual = portable.compute_audio_digest(stream)
        assert stream.tell() == path.stat().st_size
    assert (actual["sha256"], actual["sampleCount"]) == expected(packets)
    # First audio page opens the batch. The last carries the final granule.
    assert sum(batches) == len(packets) - 2


def page(seq, packet=FRAME, serial=7, flags=0, granule=0):
    return _page(serial, seq, flags, granule, *whole(packet))


PREFIX = page(0, HEAD, flags=2) + page(1, TAGS) + b"".join(page(i) for i in range(2, 12))
END = page(13, flags=4, granule=8000)


@pytest.mark.parametrize(
    "tail",
    [
        page(12, serial=6) + END,
        page(112) + END,
        page(12, flags=1) + END,
        page(12, flags=4, granule=960),
        page(12, flags=4, granule=100),
        page(12, b"") + END,
        page(12, b"\x7b") + END,
        page(12, b"\x7b\x01") + END,
        page(12, b"\x7b\0") + END,
        page(12, b"\x7b\x07") + END,
        page(12)[:-1] + b"\x7b" + END,
        page(12)[:-1],
        page(12)[:22],
        page(12)[:26],
        page(12)[:27],
        b"X" + page(12)[1:] + END,
        page(12)[:4] + b"\x01" + page(12)[5:] + END,
        page(12, FRAME * 255) + END,
        _page(7, 12, 0, 0, *whole(FRAME, FRAME)) + END,
    ],
)
def test_returns_to_the_first_unhandled_page_with_the_same_result_and_position(tail, batches):
    blob = PREFIX + tail
    assert result(blob, 4096) == result(blob)
    assert batches[0] == 9


@pytest.mark.parametrize("buffer", [1, 28, 29, 59, 256, 4093, 65536, 131072])
def test_buffer_edges_and_continuations(buffer, batches):
    packets = [FRAME * (i + 1) for i in range(254)] * 3
    pages = [whole(p) for p in packets]
    pages.extend(split([FRAME * 510, FRAME * 300, FRAME], 1))
    pages.extend(whole(p) for p in reversed(packets))
    blob = ogg(*pages).getvalue()
    assert result(blob, buffer) == result(blob)
    if buffer >= 4093:
        assert sum(batches) > 0


def test_repeated_code_three_or_long_packets_do_not_try_a_batch(batches):
    blob = ogg(*[whole(b"\x7b\x01"), whole(FRAME * 310)] * 40).getvalue()
    assert result(blob, 4096) == result(blob)
    assert not batches


def test_cancellation_keeps_the_per_page_check(batches):
    positions = []
    with io.BufferedReader(io.BytesIO(PREFIX + page(12) + END)) as stream:

        def cancel():
            positions.append(stream.tell())
            return len(positions) == 13

        with pytest.raises(InterruptedError):
            portable.compute_audio_digest(stream, cancelled=cancel)
        assert stream.tell() == len(PREFIX)
    assert not batches


def test_without_the_new_symbol_the_existing_reader_still_checks_the_audio(monkeypatch):
    monkeypatch.setattr(spectro_native, "helper", object)
    assert spectro_native.packet_pages.__wrapped__(portable.TOC_SAMPLES) is None
    monkeypatch.setattr(spectro_native, "packet_pages", lambda _: None)
    blob = PREFIX + page(12)[:-1] + b"\0" + END
    assert result(blob, 8192) == result(blob) == ("Ogg CRC mismatch on page 12", len(PREFIX) + len(page(12)))


def test_mixed_recordings_back_off_after_an_unproductive_batch(batches):
    blob = ogg(*[whole(FRAME), whole(b"\x7b\x01")] * 200).getvalue()
    assert result(blob, 8192) == result(blob)
    assert 0 < len(batches) <= 7
    assert sum(batches) == 0


def test_a_changed_buffer_cannot_mix_verification_with_other_audio(compiled_helper, monkeypatch):
    monkeypatch.setattr(spectro_native, "helper", lambda: compiled_helper)
    native = spectro_native.packet_pages.__wrapped__(portable.TOC_SAMPLES)
    assert native is not None

    class Changed:
        def peek(self, _size):
            return bytes(page(7))

        def read(self, size):
            return page(7, b"\x70")[:size]

    with pytest.raises(ValueError, match="Ogg data changed"):
        native(Changed(), 7, 7, None)


def test_large_file_buffers_still_bound_the_native_batch(compiled_helper, monkeypatch):
    from hashlib import sha256

    monkeypatch.setattr(spectro_native, "helper", lambda: compiled_helper)
    native = spectro_native.packet_pages.__wrapped__(portable.TOC_SAMPLES)
    assert native is not None
    data = b"".join(page(i) for i in range(3000))
    with io.BufferedReader(io.BytesIO(data), len(data)) as stream:
        pages, samples = native(stream, 7, 0, sha256())
        assert pages == 65536 // len(page(0))
        assert samples == pages * portable.packet_samples(FRAME)
        assert stream.tell() == pages * len(page(0))


def test_page_crc_keeps_the_high_sequence_bytes_and_the_lace(compiled_helper, monkeypatch):
    from hashlib import sha256

    monkeypatch.setattr(spectro_native, "helper", lambda: compiled_helper)
    native = spectro_native.packet_pages.__wrapped__(portable.TOC_SAMPLES)
    assert native is not None
    serial, sequence = 0x92A6E5B4, 0xADF036C5
    for length in range(1, 255):
        packet = FRAME + bytes(range(length - 1))
        data = page(sequence, packet, serial, granule=0x0123456789ABCDEF)
        with io.BufferedReader(io.BytesIO(data)) as stream:
            assert native(stream, serial, sequence, sha256()) == (1, portable.packet_samples(packet))
            assert stream.tell() == len(data)


@pytest.mark.parametrize("size", [1, 7, 8, 9, 254])
def test_one_changed_byte_leaves_the_page_for_the_full_reader(size, batches):
    data = page(12, FRAME + bytes(range(size - 1)), granule=0x0123456789ABCDEF)
    for offset in range(len(data)):
        changed = bytearray(data)
        changed[offset] ^= 0x80
        blob = PREFIX + changed + END
        batches.clear()
        assert result(blob, 4096) == result(blob)
        assert batches[0] == 9
