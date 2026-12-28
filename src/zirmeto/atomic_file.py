# SPDX-License-Identifier: GPL-3.0-or-later
"""Private, durable replacements of app-owned JSON and JSON Lines files."""

import contextlib
import json
import os
import tempfile
from pathlib import Path

from .library_v2.fsutil import fsync_dir


class DirectorySyncError(OSError):
    """The replacement is visible, but may not survive a crash."""


@contextlib.contextmanager
def atomic_text(path, *, before_commit=None, max_bytes=None):
    """Write beside the destination, then publish the closed and synced file."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix="." + path.name + "-", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            os.fchmod(stream.fileno(), 0o600)
            yield stream
            stream.flush()
            if max_bytes is not None and os.fstat(stream.fileno()).st_size > max_bytes:
                raise ValueError("JSON metadata exceeds limit")
            os.fsync(stream.fileno())
        if before_commit is not None:
            before_commit()
        temporary.replace(path)
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise
    try:
        fsync_dir(path.parent)
    except OSError as error:
        raise DirectorySyncError(*error.args) from error


def atomic_json(path, value, *, before_commit=None, max_bytes=None, ensure_ascii=False):
    with atomic_text(path, before_commit=before_commit, max_bytes=max_bytes) as stream:
        json.dump(value, stream, ensure_ascii=ensure_ascii, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
