# SPDX-License-Identifier: GPL-3.0-or-later
"""The Library only needs a large buffer for long Opus reads."""

import io
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from test_audio_digest import FRAME, ogg, whole

from zirmeto import library_files, portable


@pytest.fixture
def directory(tmp_path):
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        yield fd
    finally:
        os.close(fd)


@pytest.mark.parametrize("kind", ["opus", "published-opus"])
def test_check_long_audio_in_larger_blocks(tmp_path, directory, kind):
    cache = library_files.FileCache()
    path = tmp_path / "long.opus"
    page = whole(FRAME + bytes(100))
    content = ogg(*([page] * 640)).getvalue()
    path.write_bytes(content)

    def verify(stream, info):
        value = portable.compute_audio_digest(stream)
        assert stream.tell() == info.st_size
        return value

    with patch.object(os, "fdopen", wraps=os.fdopen) as opened:
        actual = cache.get(directory, path, kind, verify)
        assert actual == portable.compute_audio_digest(io.BytesIO(content))
        assert cache.get(directory, path, kind, verify) is actual
        assert opened.call_count == 1
        default = max(io.DEFAULT_BUFFER_SIZE, path.stat().st_blksize)
        assert opened.call_args.kwargs.get("buffering", -1) == (65536 if default < 65536 else -1)

    # An error in the middle of a buffered read still invalidates the replacement.
    damaged = bytearray(content)
    damaged[45000] ^= 1
    other = tmp_path / "replacement.opus"
    other.write_bytes(damaged)
    other.replace(path)
    with pytest.raises(ValueError, match="Ogg CRC mismatch"):
        cache.get(directory, path, kind, verify)


@pytest.mark.parametrize("kind, size", [("opus", 128), ("published-opus", 65535), ("json", 100000)])
def test_keep_default_buffer_for_short_audio_and_other_files(tmp_path, directory, kind, size):
    path = tmp_path / "note"
    path.write_bytes(bytes(size))
    with patch.object(os, "fdopen", wraps=os.fdopen) as opened:
        assert library_files.FileCache().get(directory, path, kind, lambda f, _: f.read(1)) == b"\0"
        assert opened.call_args.kwargs.get("buffering", -1) == -1


@pytest.mark.parametrize(
    "default, block, expected", [(8192, 4096, 65536), (131072, 4096, -1), (8192, 65536, -1), (8192, 131072, -1)]
)
def test_preserve_large_python_and_filesystem_buffers(tmp_path, directory, default, block, expected):
    path = tmp_path / "long.opus"
    path.write_bytes(bytes(65536))
    info = SimpleNamespace(st_mode=path.stat().st_mode, st_size=65536, st_blksize=block)
    with (
        patch.object(io, "DEFAULT_BUFFER_SIZE", default),
        patch.object(os, "fstat", return_value=info),
        patch.object(os, "fdopen", wraps=os.fdopen) as opened,
        library_files.regular(directory, path.name, opus=True) as (stream, _),
    ):
        assert stream.read() == bytes(65536)
        assert opened.call_args.kwargs.get("buffering", -1) == expected
