# SPDX-License-Identifier: GPL-3.0-or-later
"""exact-opus-audio-v1: pages of whole packets are hashed at once, with the results and errors of one by one."""

import hashlib
import io
import struct
from types import SimpleNamespace

import pytest

from zirmeto import portable
from zirmeto.library_v2 import ogg as validator
from zirmeto.portable_writer import _page

HEAD = b"OpusHead\x01\x01" + struct.pack("<HIH", 312, 48000, 0) + b"\0"
TAGS = b"OpusTags" + struct.pack("<I", 0) * 2
FRAME = bytes([0x78])  # TOC: one 20 ms CELT frame


def lace(packets):
    return b"".join(bytes([255]) * (len(p) // 255) + bytes([len(p) % 255]) for p in packets)


def ogg(*pages):
    """An Ogg stream of (lacing, payload) pages, after one page for each header."""
    pages = [(lace([HEAD]), HEAD), (lace([TAGS]), TAGS), *pages]
    out, continued = b"", 0
    for number, (lacing, payload) in enumerate(pages):
        flags = continued | (2 if number == 0 else 0) | (4 if number == len(pages) - 1 else 0)
        out += _page(7, number, flags, 1 << 40, lacing, payload)
        if lacing:
            continued = int(lacing[-1] == 255)
    return io.BytesIO(out)


def whole(*packets):
    return lace(packets), b"".join(packets)


def split(packets, segments):
    """The packets in pages of so many segments, so that packets continue on the next page."""
    lacing, payload = whole(*packets)
    while lacing:
        size = sum(lacing[:segments])
        yield lacing[:segments], payload[:size]
        lacing, payload = lacing[segments:], payload[size:]


def expected(packets):
    """The definition, packet by packet."""
    head = HEAD[:12] + bytes(4) + HEAD[16:]
    data = b"org.cassini.opus-packets/1\0H" + struct.pack("<Q", len(head)) + head
    for packet in packets:
        data += b"A" + struct.pack("<Q", len(packet)) + packet
    samples = sum(map(portable.packet_samples, packets)) - 312
    data += b"E" + struct.pack("<QQ", len(packets), samples)
    return hashlib.sha256(data).hexdigest(), samples


def check(packets, *pages):
    result = portable.compute_audio_digest(ogg(*pages))
    assert (result["sha256"], result["sampleCount"]) == expected(packets)


SIZES = [FRAME + bytes([n % 251]) * (n - 1) for n in (1, 2, 254, 255, 256, 509, 510, 511, 1276, 3000)]


def test_packets_of_any_size_whole_or_continued():
    check(SIZES, whole(*SIZES))
    check(SIZES, *(whole(packet) for packet in SIZES))
    check(SIZES, (b"", b""), whole(*SIZES), (b"", b""))
    for segments in (1, 2, 3, 7):
        check(SIZES, *split(SIZES, segments))


def test_every_toc_byte():
    packets = [bytes([toc, 1, 0]) for toc in range(256)]  # the 1 is the frame count of code 3
    check(packets, *(whole(*packets[n : n + 100]) for n in range(0, 256, 100)))
    check(packets, *(whole(packet) for packet in packets))


def test_validate_every_toc_and_packet_boundary(monkeypatch):
    # A complete packet on this page needs only its first byte, except for code 3.
    calls = []

    def inspect(packet):
        calls.append(packet)
        return portable.packet_samples(packet)

    monkeypatch.setattr(validator, "packet_samples", inspect)
    packets = [bytes([toc, 1, 0]) for toc in range(256)]
    pages = [whole(*packets[n : n + 100]) for n in range(0, 256, 100)]
    facts = validator.validate(ogg(*pages, whole(*SIZES)))
    assert facts.audio_packets == len(packets) + len(SIZES)
    assert facts.decoded == sum(map(portable.packet_samples, packets + SIZES))
    assert facts.audio_granules == (1 << 40,) * 4
    assert calls == packets[3::4]


@pytest.mark.parametrize("segments", [1, 2, 3, 7])
def test_validate_continued_packets_and_granules(segments):
    pages = list(split(SIZES, segments))
    # A page with a packet prefix and no packet end has no audio granule.
    completed = sum(any(size < 255 for size in lacing) for lacing, _ in pages)
    facts = validator.validate(ogg(*pages))
    assert facts.audio_packets == len(SIZES)
    assert facts.decoded == sum(map(portable.packet_samples, SIZES))
    assert facts.audio_granules == (1 << 40,) * completed


def test_validate_mixed_page_respects_header_policy():
    data = _page(7, 0, 2, 0, *whole(HEAD)) + _page(7, 1, 4, 1920, *whole(TAGS, FRAME, FRAME))
    facts = validator.validate(io.BytesIO(data), strict=False)
    assert (facts.audio_packets, facts.decoded, facts.audio_granules) == (2, 1920, (1920,))
    with pytest.raises(validator.OggError, match="OpusTags shares"):
        validator.validate(io.BytesIO(data))


def test_validate_continued_code_three_needs_a_frame_count():
    first = (b"\x01\xff", FRAME + b"\x7b\0" + FRAME * 253)
    with pytest.raises(validator.OggError, match="declares zero frames"):
        validator.validate(ogg(first, (b"\0\1", FRAME)))


def test_single_segment_prefixes_match_the_format():
    packets = [FRAME + bytes([n]) * (n - 1) for n in range(1, 255)]
    check(packets, whole(*packets))
    check(packets, *(whole(packet) for packet in packets))
    # One additional byte requires another segment, including a zero-length end segment for 255.
    check(packets[-1:] + SIZES[3:5], whole(packets[-1], *SIZES[3:5]))


def test_single_packet_page_checks_integrity_before_looking_at_the_toc():
    data = ogg(whole(FRAME)).getvalue()
    with pytest.raises(ValueError, match="Ogg CRC mismatch on page 2"):
        portable.compute_audio_digest(io.BytesIO(data[:-1] + b"\x7b"))
    with pytest.raises(ValueError, match="truncated Ogg page"):
        portable.compute_audio_digest(io.BytesIO(data[:-1]))


def test_audio_on_the_page_of_the_tags():
    data = _page(7, 0, 2, 0, *whole(HEAD)) + _page(7, 1, 4, 1 << 40, *whole(TAGS, *SIZES))
    assert portable.compute_audio_digest(io.BytesIO(data))["sha256"] == expected(SIZES)[0]


EMPTY, NO_COUNT, NO_FRAMES, TOO_LONG = b"", b"\x7b", b"\x7b\0", b"\x7b\x07"


@pytest.mark.parametrize(
    "packets, message",
    [
        ([EMPTY], "empty Opus packet"),
        ([NO_COUNT], "has no frame count"),
        ([NO_FRAMES], "declares zero frames"),
        ([TOO_LONG], "longer than 120 ms"),
        ([FRAME, EMPTY], "empty Opus packet"),
        ([EMPTY, FRAME], "empty Opus packet"),
        ([FRAME, NO_COUNT, EMPTY], "has no frame count"),
        ([FRAME, NO_FRAMES, EMPTY, NO_COUNT], "declares zero frames"),
        ([EMPTY, NO_FRAMES], "empty Opus packet"),
        ([FRAME, TOO_LONG, NO_FRAMES], "longer than 120 ms"),
    ],
)
def test_the_first_bad_packet_names_the_error(packets, message):
    with pytest.raises(validator.OggError, match=message):
        validator.validate(ogg(whole(FRAME, FRAME), whole(*packets)))
    with pytest.raises(ValueError, match=message):
        portable.compute_audio_digest(ogg(whole(FRAME, FRAME), whole(*packets)))
    # Also when a later page is damaged.
    damaged = ogg(whole(*packets), whole(FRAME)).getvalue()[:-1] + b"\0"
    with pytest.raises(ValueError, match=message):
        portable.compute_audio_digest(io.BytesIO(damaged))


def test_a_stream_that_ends_inside_a_packet():
    with pytest.raises(ValueError, match="ends inside a packet"):
        portable.compute_audio_digest(ogg(whole(FRAME), (b"\x01\xff", FRAME * 256)))


def test_a_page_of_whole_packets_is_hashed_at_once(monkeypatch):
    """Work, not time: hashing each packet by itself is what made long meetings slow to check."""
    updates = []

    def sha256(data):
        real = hashlib.sha256(data)
        return SimpleNamespace(
            update=lambda more: (updates.append(len(more)), real.update(more)), hexdigest=real.hexdigest
        )

    packets = [FRAME * 80, b"\x7b\x01" + bytes(298)] * 25  # the second has code 3
    monkeypatch.setattr(portable, "hashlib", SimpleNamespace(sha256=sha256))
    check(packets * 10, *[whole(*packets)] * 10)
    assert len(updates) == 12  # OpusHead, ten pages, the totals


@pytest.mark.parametrize("page", [whole(FRAME), whole(FRAME, FRAME)])
def test_cancel_is_asked_before_every_page(page):
    asked = []
    stream = ogg(*[page] * 5)
    portable.compute_audio_digest(stream, lambda: asked.append(stream.tell()))
    assert len(asked) == 8  # two headers, five pages, the end
    with pytest.raises(InterruptedError):
        portable.compute_audio_digest(stream, lambda: stream.tell() >= asked[4])
    assert stream.tell() == asked[4]
