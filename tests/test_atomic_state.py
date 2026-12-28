# SPDX-License-Identifier: GPL-3.0-or-later
"""Durable browser settings, processing speeds and call history rewrites."""

import errno
import json
import os
import stat
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from browser_fixture import BOUND

from zirmeto import call_history
from zirmeto.processing_speed import FORMAT, ProcessingSpeedStore


def test_state_replacements_sync_the_private_file_then_the_directory(service, tmp_path, monkeypatch):
    speeds = ProcessingSpeedStore(tmp_path / "state" / "speed.json")
    history = service.history
    history.record("callStarted", recording="gone")
    history.record("callStarted", recording="kept")
    history.record("callEnded", recording="kept")
    events = []
    sources = set()
    fsync, replace = os.fsync, os.replace

    def sync(fd):
        events.append(os.fstat(fd))
        fsync(fd)

    def publish(source, target):
        assert Path(source).parent == Path(target).parent
        assert source not in sources
        sources.add(source)
        events.append(Path(target))
        replace(source, target)

    def check(path):
        file, target, directory = events
        assert target == path
        assert os.path.samestat(file, path.stat())
        assert file.st_size == path.stat().st_size > 0
        assert stat.S_IMODE(file.st_mode) == stat.S_IMODE(path.stat().st_mode) == 0o600
        assert os.path.samestat(directory, path.parent.stat())
        events.clear()

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "replace", publish)
    service.configure(True)
    check(service.config)
    service.configure(False)
    check(service.config)
    speeds.record("model", 0.3)
    check(speeds.path)
    assert ProcessingSpeedStore(speeds.path).get("model") == 0.3
    call_history.forget("gone", history.path)
    check(history.path)
    assert [json.loads(line)["event"] for line in history.path.read_text().splitlines()] == ["callStarted", "callEnded"]
    call_history.forget("kept", history.path)
    assert history.path.read_bytes() == b""


@pytest.mark.parametrize("failure", ["fsync", "replace"])
def test_failed_replacements_clean_up_and_keep_the_previous_files(service, tmp_path, monkeypatch, caplog, failure):
    service.configure(False)
    revision = service.auto_record_revision
    speeds = ProcessingSpeedStore(tmp_path / "speed.json")
    speeds.record("model", 0.3)
    history = service.history
    history.record("callStarted", recording="kept")
    files = {path: path.read_bytes() for path in (service.config, speeds.path, history.path)}
    before = set(tmp_path.iterdir())

    def fail(*args):
        raise OSError("injected write failure")

    monkeypatch.setattr(os, failure, fail)
    with pytest.raises(OSError, match="injected write failure"):
        service.configure(True)
    assert service.auto_record_revision == revision
    assert not service.auto_record and not service.policy.auto
    # Speed and history writes are best effort. A failure must not stop a job.
    assert speeds.record("other", 0.4) == speeds.get_cached("other") == 0.4
    call_history.forget("kept", history.path)
    assert "Could not persist processing speed state" in caplog.text
    assert "Could not purge" in caplog.text
    assert set(tmp_path.iterdir()) == before
    assert {path: path.read_bytes() for path in files} == files


def test_history_serialization_error_discards_even_a_partly_written_file(tmp_path):
    path = tmp_path / "history.jsonl"
    with pytest.raises(TypeError):
        call_history._write(path, [dict(at=0, event="callStarted"), object()])
    assert not list(tmp_path.iterdir())


def test_escaped_surrogates_in_saved_speed_keys_do_not_break_later_writes(tmp_path):
    path = tmp_path / "speed.json"
    path.write_text(json.dumps(dict(format=FORMAT, speeds={"processing.speed.\udfff": 0.1})))
    ProcessingSpeedStore(path).record("model", 0.3)
    assert ProcessingSpeedStore(path).get("model") == 0.3


def test_directory_sync_error_reports_failure_but_respects_the_visible_setting(service, monkeypatch):
    revision = service.configure(True)["autoRecordRevision"]
    fsync = os.fsync

    def fail_directory(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EIO, "directory sync failed")
        fsync(fd)

    monkeypatch.setattr(os, "fsync", fail_directory)
    with pytest.raises(OSError, match="directory sync failed") as error:
        service.configure(False)
    assert error.value.errno == errno.EIO
    assert json.loads(service.config.read_text()) == {"autoRecord": False}
    assert service.auto_record_revision > revision
    assert not service.auto_record and not service.policy.auto


def test_concurrent_configure_holds_the_service_lock_through_directory_sync(service, monkeypatch):
    start = threading.Barrier(2)
    syncing, release = threading.Event(), threading.Event()
    published = []
    fsync = os.fsync

    def configure(enabled):
        start.wait(BOUND)
        return service.configure(enabled)

    def gated(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            published.append(json.loads(service.config.read_text())["autoRecord"])
            syncing.set()
            assert release.wait(BOUND)
        fsync(fd)

    monkeypatch.setattr(os, "fsync", gated)
    with ThreadPoolExecutor(max_workers=2) as pool:
        writes = [pool.submit(configure, enabled) for enabled in (True, False)]
        try:
            assert syncing.wait(BOUND)
            if service.lock.acquire(blocking=False):
                service.lock.release()
                pytest.fail("another configure could overtake the pending write")
        finally:
            release.set()
        for write in writes:
            write.result(timeout=BOUND)
    assert sorted(published) == [False, True]
    assert service.auto_record == service.policy.auto == published[-1]
    assert json.loads(service.config.read_text()) == {"autoRecord": published[-1]}
