import argparse
import copy
import importlib
import sys
from pathlib import Path
from typing import Any

import pytest

from flexfrag.cli import profile_limited_training, profile_training
from flexfrag.experiments.cgroup_limits import (
    LimitRequest,
    cgroup_path,
    snapshot,
    summarize,
)


@pytest.fixture
def hierarchy(tmp_path: Path) -> Path:
    for folder in (tmp_path, tmp_path / "parent", tmp_path / "parent/job"):
        folder.mkdir(exist_ok=True)
        for name, value in {
            "cpu.max": "max 100000",
            "cpu.max.burst": "0",
            "memory.max": "max",
            "memory.high": "max",
            "memory.swap.max": "max",
        }.items():
            (folder / name).write_text(value)
    group = tmp_path / "parent/job"
    for name, value in {
        "cpu.max": "100000 100000",
        "memory.max": "536870912",
        "memory.swap.max": "0",
        "memory.swap.current": "0",
        "memory.current": "1000",
        "memory.peak": "2000",
        "cpu.stat": "usage_usec 20\nnr_periods 1\nnr_throttled 1\nthrottled_usec 3\n",
        "memory.events": "max 0\noom 0\noom_kill 0\n",
    }.items():
        (group / name).write_text(value)
    return tmp_path


def read(root: Path) -> dict[str, Any]:
    return snapshot(
        LimitRequest(100000, 512 * 1024**2), root=root, membership="0::/parent/job\n"
    )


@pytest.mark.parametrize(
    "membership", ["", "0::/", "0::relative", "0::/a/../b", "0::/a\n0::/b", "2:cpu:/a"]
)
def test_reject_invalid_membership(membership: str) -> None:
    with pytest.raises(ValueError):
        cgroup_path(membership)


def test_snapshot_and_counter_deltas(hierarchy: Path) -> None:
    before = read(hierarchy)
    (hierarchy / "parent/job/cpu.stat").write_text(
        "usage_usec 100\nnr_periods 2\nnr_throttled 2\nthrottled_usec 7\n"
    )
    result = summarize(before, read(hierarchy))
    assert result["counter_deltas"]["cpu_stat"]["usage_usec"] == 80
    assert len(result["before"]["limits_and_ancestors"]) == 3
    assert result["exclusive_cpu_reservation"] is False


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("parent/cpu.max", "50000 100000"),
        ("parent/cpu.max", "100000 200000"),
        ("parent/memory.max", "268435456"),
        ("parent/memory.high", "268435456"),
        ("parent/job/cpu.max", "max 100000"),
        ("parent/job/cpu.max", "200000 100000"),
        ("parent/job/memory.max", "max"),
        ("parent/job/memory.swap.max", "max"),
        ("parent/job/cpu.max.burst", "1000"),
        ("parent/job/cpu.stat", "usage_usec 1"),
    ],
)
def test_limits_fail_closed(hierarchy: Path, path: str, value: str) -> None:
    (hierarchy / path).write_text(value)
    with pytest.raises(ValueError):
        read(hierarchy)


@pytest.mark.parametrize("field", ["cgroup", "inode", "limits_and_ancestors"])
def test_midrun_identity_or_limit_change_rejected(hierarchy: Path, field: str) -> None:
    before = read(hierarchy)
    after = copy.deepcopy(before)
    after[field] = "changed"
    with pytest.raises(ValueError, match="changed"):
        summarize(before, after)


def test_worker_oom_does_not_become_success(hierarchy: Path) -> None:
    before = read(hierarchy)
    after = copy.deepcopy(before)
    after["memory_events"]["oom_kill"] += 1
    with pytest.raises(ValueError, match="OOM"):
        summarize(before, after)


def test_counter_reset_rejected(hierarchy: Path) -> None:
    before = read(hierarchy)
    after = copy.deepcopy(before)
    after["cpu_stat"]["usage_usec"] -= 1
    with pytest.raises(ValueError, match="backwards"):
        summarize(before, after)


def test_limits_checked_before_torch_import(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def reject(request: LimitRequest) -> None:
        raise ValueError("wrong cgroup")

    def forbidden(name: str) -> None:
        raise AssertionError("Torch must not be imported before validation")

    monkeypatch.setattr(profile_training, "cgroup_snapshot", reject)
    monkeypatch.setattr(importlib, "import_module", forbidden)
    args = argparse.Namespace(
        expected_cpu_quota_us=100000, expected_memory_max_bytes=536870912
    )
    with pytest.raises(ValueError, match="wrong cgroup"):
        profile_training.run_profile(args, (0,), (0,))


def test_data_worker_rejects_cgroup_escape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(profile_training, "current_cgroup", lambda: "/other")
    with pytest.raises(RuntimeError, match="inherit cgroup"):
        profile_training.check_worker_affinity((0,), 1, "/expected")


def test_launcher_uses_venv_literal_arguments_and_fixed_limits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(sys, "executable", "/venv/bin/python")
    output = tmp_path / "literal-$HOME.json"
    command = profile_limited_training.build_command(
        LimitRequest(100000, 512 * 1024**2),
        ["--run-id", "literal-$HOME"],
        output,
        "unique.service",
        900,
    )
    assert "--expand-environment=no" in command
    assert "/venv/bin/python" in command
    assert "CPUQuota=100%" in command
    assert "MemoryMax=536870912" in command
    assert "literal-$HOME" in command
    assert command[-1] == str(output)


@pytest.mark.parametrize(
    "flag", ["--output=x", "--expected-cpu-quota-us", "--expected-memory-max-bytes=1"]
)
def test_launcher_rejects_guard_overrides(tmp_path: Path, flag: str) -> None:
    with pytest.raises(ValueError, match="owned"):
        profile_limited_training.build_command(
            LimitRequest(100000, 512 * 1024**2),
            [flag],
            tmp_path / "out",
            "u",
            900,
        )


def test_failed_service_retains_attempt_and_stops_owned_unit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import json
    import subprocess

    directory = tmp_path / "attempt"
    stopped: list[str] = []

    def git_output(command: list[str], **kwargs: Any) -> str:
        return "revision\n" if command[1] == "rev-parse" else ""

    def service(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if command[0] == "systemd-run":
            kwargs["stdout"].write("retained OOM diagnostic\n")
            return subprocess.CompletedProcess(command, 1)
        stopped.append(command[-1])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(subprocess, "check_output", git_output)
    monkeypatch.setattr(subprocess, "run", service)
    with pytest.raises(RuntimeError, match="limited training failed"):
        profile_limited_training.main(
            [
                "--cpu-quota-us",
                "100000",
                "--memory-max-mib",
                "512",
                "--run-directory",
                str(directory),
                "--",
                "--run-id",
                "test",
            ]
        )
    status = json.loads((directory / "execution.json").read_text())
    assert status["success"] is False
    assert status["systemd_run_returncode"] == 1
    assert stopped == [status["unit"]]
    assert (directory / "invocation.json").is_file()
    assert "OOM diagnostic" in (directory / "training.log").read_text()
    assert not (directory / "profile.json").exists()
    with pytest.raises(FileExistsError):
        profile_limited_training.main(
            [
                "--cpu-quota-us",
                "100000",
                "--memory-max-mib",
                "512",
                "--run-directory",
                str(directory),
                "--",
                "--run-id",
                "test",
            ]
        )


@pytest.mark.parametrize("quota", [1001, 10001, 100001])
def test_reject_fractional_percent_cpu_quota(quota: int) -> None:
    with pytest.raises(ValueError, match="whole percent"):
        LimitRequest(quota, 512 * 1024**2)
