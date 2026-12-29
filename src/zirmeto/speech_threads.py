# Copyright 2026 Codemyriad OÜ
# SPDX-License-Identifier: GPL-3.0-or-later
"""D92 logical CPU headroom, respecting the process affinity and CPU quota."""

import logging
import os
from pathlib import Path

LOG = logging.getLogger(__name__)


def _cgroup_cpu_limit(cgroup_root=Path("/sys/fs/cgroup"), proc_cgroup=Path("/proc/self/cgroup")):
    # A private cgroup namespace may expose only its root. Always inspect that
    # root as well as the visible process path and its enclosing quota limits.
    candidates = [cgroup_root]
    try:
        for line in proc_cgroup.read_text().splitlines():
            if line.startswith("0::"):
                root = cgroup_root.resolve()
                current = (root / line[3:].strip().lstrip("/")).resolve()
                if current.is_relative_to(root):
                    while current != root:
                        candidates.append(current)
                        current = current.parent
                break
    except (OSError, ValueError):
        pass
    limits = []
    for directory in candidates:
        try:
            quota_text, period_text = (directory / "cpu.max").read_text().split()
            if quota_text != "max":
                quota, period = int(quota_text), int(period_text)
                if quota > 0 and period > 0:
                    limits.append(max(1, quota // period))
        except (OSError, ValueError):
            pass
    return min(limits) if limits else None


def _affinity():
    get_affinity = getattr(os, "sched_getaffinity", None)
    if get_affinity is not None:
        try:
            return get_affinity(0) or None
        except OSError:
            pass
    return None


def available_cpus():
    counts = []
    total = os.cpu_count()
    if total and total > 0:
        counts.append(total)
    affinity = _affinity()
    if affinity is not None:
        counts.append(len(affinity))
    quota = _cgroup_cpu_limit()
    if quota is not None:
        counts.append(quota)
    return min(counts) if counts else 1


def recognition_threads():
    return min(8, max(2, available_cpus() - 2))


def physical_cores(cpu_root=Path("/sys/devices/system/cpu")):
    """Distinct physical CPU cores visible to this process, bounded by available_cpus()."""
    limit = available_cpus()
    affinity = _affinity()
    pairs = set()
    try:
        for entry in cpu_root.iterdir():
            name = entry.name
            if not name.startswith("cpu") or not name[3:].isdigit():
                continue
            # A cpuset can expose both SMT siblings of just a few cores.
            if affinity is not None and int(name[3:]) not in affinity:
                continue
            topo = entry / "topology"
            try:
                core_id = (topo / "core_id").read_text().strip()
                pkg_id = (topo / "physical_package_id").read_text().strip()
            except OSError:
                continue
            if core_id and pkg_id:
                pairs.add((pkg_id, core_id))
    except OSError:
        pass
    if pairs:
        return max(1, min(len(pairs), limit))
    # Keep the original ceiling if topology is unavailable.
    return min(4, max(1, limit // 2))


def _onnx_threads():
    """The logical budget, but three threads once four CPUs are usable.

    On four real cores, three threads finished about 23% sooner than two, also
    beside a program that kept one core busy. Four were faster still on an idle
    computer, but beside that program they took half as long again as two.
    """
    return max(recognition_threads(), min(3, available_cpus() - 1))


def final_diarization_threads():
    """Bound CPU work when a finished recording needs a new speaker model."""
    return min(4, physical_cores(), _onnx_threads())


def parakeet_threads():
    """Use the logical budget, but never more threads than physical cores.

    With four cores and eight hardware threads, six threads were about 20%
    slower than four and used three quarters more processor time.
    """
    return min(physical_cores(), _onnx_threads())


def cohere_threads():
    """Keep ggml's spin barriers within the worker's physical cores."""
    cores = physical_cores()
    if cores <= 4:
        return cores
    # When only some cores have a second usable hardware thread, the
    # logical budget can let ggml occupy every core. A delayed worker
    # then leaves its peers spinning at the next barrier. Leave two
    # cores free above the original four-worker floor in that case.
    usable = available_cpus()
    if usable < 2 * cores:
        return min(8, max(4, min(cores, usable) - 2))
    return min(8, cores)


def background_worker_priority():
    """Lower only the recognition child before native pools inherit its priority."""
    try:
        if os.getpriority(os.PRIO_PROCESS, 0) < 5:
            os.setpriority(os.PRIO_PROCESS, 0, 5)
    except OSError:
        # A scheduling preference must not turn a valid transcription into an error.
        LOG.debug("Recognition worker priority is unavailable", exc_info=True)
