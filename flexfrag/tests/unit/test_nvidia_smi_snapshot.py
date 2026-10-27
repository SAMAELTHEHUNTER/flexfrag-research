import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from flexfrag.cli.profile_training import (
    nvidia_smi_snapshot,
    successful_command_stdout,
)
from flexfrag.experiments.cgroup_limits import memory_diagnostics


@pytest.mark.parametrize("resolved", [None, "/usr/bin/nvidia-smi"])
def test_smi_uses_path_or_documented_wsl_location(
    monkeypatch: pytest.MonkeyPatch,
    resolved: str | None,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: resolved)
    calls = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        assert kwargs["timeout"] == 10
        return subprocess.CompletedProcess(command, 0, "GPU snapshot\n", "")

    monkeypatch.setattr(subprocess, "run", run)
    record = nvidia_smi_snapshot()
    assert calls == [[resolved or "/usr/lib/wsl/lib/nvidia-smi"]]
    assert successful_command_stdout(record) == "GPU snapshot"
    assert record["error"] is None


@pytest.mark.parametrize(
    "error",
    [FileNotFoundError("not found"), subprocess.TimeoutExpired(["nvidia-smi"], 10)],
)
def test_smi_failure_is_explained_instead_of_silent_null(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise error

    monkeypatch.setattr(subprocess, "run", run)
    record = nvidia_smi_snapshot()
    assert record["error"].startswith(type(error).__name__)
    assert record["returncode"] is None
    assert successful_command_stdout(record) is None


def test_smi_nonzero_return_retains_driver_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvidia-smi")

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 9, "", "NVML diagnostic\n")

    monkeypatch.setattr(subprocess, "run", run)
    record = nvidia_smi_snapshot()
    assert record["returncode"] == 9
    assert record["stderr"] == "NVML diagnostic"
    assert successful_command_stdout(record) is None


def test_memory_categories_and_counter_units_are_not_summed(tmp_path: Path) -> None:
    (tmp_path / "memory.stat").write_text("anon 600\nfile 300\nshmem 100\npgfault 12\n")
    pressure = "some avg10=0.00 avg60=0.00 avg300=0.00 total=10"
    (tmp_path / "memory.pressure").write_text(pressure)
    result = memory_diagnostics(tmp_path)
    assert result["memory_stat"] == {
        "anon": 600,
        "file": 300,
        "shmem": 100,
        "pgfault": 12,
    }
    assert result["memory_pressure"] == pressure


def test_unavailable_memory_diagnostics_are_explicit(tmp_path: Path) -> None:
    assert memory_diagnostics(tmp_path) == {
        "memory_stat": None,
        "memory_pressure": None,
    }
