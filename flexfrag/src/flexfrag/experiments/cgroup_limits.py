"""Read and verify cgroup v2 resource limits; never mutate the hierarchy."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LimitRequest:
    cpu_quota_us: int
    memory_max_bytes: int
    cpu_period_us: int = 100_000

    def __post_init__(self) -> None:
        if self.cpu_quota_us < 1000 or self.memory_max_bytes < 64 * 1024**2:
            raise ValueError("quota >= 1000 us and memory >= 64 MiB required")
        if self.cpu_quota_us % 1000:
            raise ValueError("CPU quota must be a multiple of 1000 us (whole percent)")
        if self.cpu_period_us != 100_000:
            raise ValueError("only the fixed 100000 us period is supported")


def cgroup_path(membership: str) -> str:
    entries = [line[3:] for line in membership.splitlines() if line.startswith("0::")]
    if len(entries) != 1:
        raise ValueError("exactly one unified cgroup membership required")
    value = entries[0]
    if not value.startswith("/") or ".." in value.split("/") or value == "/":
        raise ValueError("a non-root absolute cgroup path is required")
    return value


def current_cgroup() -> str:
    return cgroup_path(Path("/proc/self/cgroup").read_text())


def counters(path: Path) -> dict[str, int]:
    result = {}
    for line in path.read_text().splitlines():
        key, value = line.split()
        result[key] = int(value)
    return result


def memory_diagnostics(group: Path) -> dict[str, Any]:
    """Keep kernel memory categories and PSI text without adding overlapping fields."""
    stat = group / "memory.stat"
    pressure = group / "memory.pressure"
    return {
        "memory_stat": counters(stat) if stat.exists() else None,
        "memory_pressure": pressure.read_text().strip() if pressure.exists() else None,
    }


def snapshot(
    request: LimitRequest,
    *,
    root: Path = Path("/sys/fs/cgroup"),
    membership: str | None = None,
) -> dict[str, Any]:
    """Fail closed if the requested local limits or ancestor bounds disagree."""
    relative = current_cgroup() if membership is None else cgroup_path(membership)
    group = root / relative.lstrip("/")
    group_inode = group.stat().st_ino
    records: list[dict[str, str]] = []
    current = group
    while True:
        record = {"path": str(current.relative_to(root))}
        for name in (
            "cpu.max",
            "cpu.max.burst",
            "memory.max",
            "memory.high",
            "memory.swap.max",
            "cpuset.cpus.effective",
            "cpuset.mems.effective",
        ):
            path = current / name
            if path.exists():
                record[name] = path.read_text().strip()
        quota, period = record["cpu.max"].split()
        if quota != "max" and (
            int(quota) * request.cpu_period_us < request.cpu_quota_us * int(period)
        ):
            raise ValueError("ancestor CPU limit is tighter than requested")
        for name in ("memory.max", "memory.high"):
            limit = record.get(name, "max")
            if limit != "max" and int(limit) < request.memory_max_bytes:
                raise ValueError(f"tighter {name} at {current}")
        if int(record.get("cpu.max.burst", "0")) != 0:
            raise ValueError("CPU burst allowance must be zero")
        records.append(record)
        if current == root:
            break
        current = current.parent
    local = records[0]
    if local["cpu.max"].split() != [
        str(request.cpu_quota_us),
        str(request.cpu_period_us),
    ]:
        raise ValueError("local CPU quota/period does not match request")
    if local["memory.max"] != str(request.memory_max_bytes):
        raise ValueError("local memory limit does not match request")
    if local["memory.swap.max"] != "0":
        raise ValueError("local swap must be disabled")
    cpu = counters(group / "cpu.stat")
    events = counters(group / "memory.events")
    if not {"usage_usec", "nr_periods", "nr_throttled", "throttled_usec"} <= cpu.keys():
        raise ValueError("CPU bandwidth accounting unavailable")
    if not {"max", "oom", "oom_kill"} <= events.keys():
        raise ValueError("memory enforcement accounting unavailable")
    return {
        "cgroup": relative,
        "inode": group_inode,
        "cgroup_namespace": str(Path("/proc/self/ns/cgroup").readlink()),
        "limits_and_ancestors": records,
        "cpu_stat": cpu,
        "memory_events": events,
        **memory_diagnostics(group),
        "memory_current_bytes": int((group / "memory.current").read_text()),
        "memory_peak_bytes": int((group / "memory.peak").read_text()),
        "memory_swap_current_bytes": int((group / "memory.swap.current").read_text()),
    }


def summarize(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    for field in ("cgroup", "inode", "cgroup_namespace", "limits_and_ancestors"):
        if before[field] != after[field]:
            raise ValueError("cgroup identity or limits changed during profiling")
    deltas = {}
    for field in ("cpu_stat", "memory_events"):
        if before[field].keys() != after[field].keys():
            raise ValueError("cgroup counter fields changed")
        delta = {key: value - before[field][key] for key, value in after[field].items()}
        if any(value < 0 for value in delta.values()):
            raise ValueError("cgroup counters moved backwards")
        deltas[field] = delta
    if any(deltas["memory_events"].get(key, 0) for key in ("oom", "oom_kill")):
        raise ValueError("OOM occurred; refuse a successful training profile")
    return {
        "schema_version": "0.1",
        "scope": "pre-Torch-import through post-training snapshot; includes warmup",
        "cpu_control": "cgroup v2 aggregate CPU bandwidth ceiling",
        "memory_control": "cgroup v2 charged host memory; excludes GPU VRAM",
        "exclusive_cpu_reservation": False,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "before": before,
        "after": after,
        "counter_deltas": deltas,
    }
