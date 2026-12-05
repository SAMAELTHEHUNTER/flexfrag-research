from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from flexfrag.experiments import synergy_allocation_grid as grid
from flexfrag.experiments.synergy_native import (
    SYNERGY_COMMIT,
    declared_oracles,
    fixture_inputs,
)
from flexfrag.experiments.upstream_baselines import BaselineSourceCheck

LOCK = Path(__file__).resolve().parents[3] / "setup/upstream-baselines.lock.json"


def setup_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path, Path]:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    fixture = tmp_path / "fixture.py"
    fixture.write_text("# fixture\n")
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "execution.json").write_text("{}\n")
    native = dict(
        protocol=fixture_inputs()["protocol"],
        cases=[
            dict(case_id=key, states=value) for key, value in declared_oracles().items()
        ],
    )
    monkeypatch.setattr(grid, "load_native_evidence", lambda *a: ({}, native))
    monkeypatch.setattr(grid, "verify_baseline_source", lambda *a: audit())
    return checkout, fixture, reference, tmp_path / "run"


def audit(passed: bool = True) -> BaselineSourceCheck:
    return BaselineSourceCheck(
        baseline_id="synergy",
        expected_commit=SYNERGY_COMMIT,
        verified_file_count=8 if passed else 0,
        source_integrity_passed=passed,
        errors=() if passed else ("modified checkout",),
    )


def test_native_failure_retains_logs_and_final_source_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout, fixture, reference, directory = setup_run(tmp_path, monkeypatch)

    def fail(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert command[1:3] == ["-I", "-B"]
        kwargs["stderr"].write("native failure\n")
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(
        "flexfrag.experiments.synergy_allocation_grid.subprocess.run", fail
    )
    with pytest.raises(RuntimeError, match="native grid failed"):
        grid.run_allocation_grid(LOCK, checkout, fixture, reference, directory)
    report = json.loads((directory / "execution.json").read_bytes())
    assert report["success"] is False
    assert report["source_after"]["source_integrity_passed"] is True
    assert report["allocation_component_parity_verified"] is False
    assert (directory / "native.stderr").read_text() == "native failure\n"


def test_timeout_is_recorded_and_evidence_is_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout, fixture, reference, directory = setup_run(tmp_path, monkeypatch)

    def timeout(command: list[str], **kwargs: Any) -> None:
        raise subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr(
        "flexfrag.experiments.synergy_allocation_grid.subprocess.run", timeout
    )
    with pytest.raises(subprocess.TimeoutExpired):
        grid.run_allocation_grid(LOCK, checkout, fixture, reference, directory)
    report = json.loads((directory / "execution.json").read_bytes())
    assert report["success"] is False
    assert "TimeoutExpired" in report["error"]
    with pytest.raises(FileExistsError):
        grid.run_allocation_grid(LOCK, checkout, fixture, reference, directory)


def test_bad_source_prevents_native_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout, fixture, reference, directory = setup_run(tmp_path, monkeypatch)
    monkeypatch.setattr(grid, "verify_baseline_source", lambda *a: audit(False))
    with pytest.raises(ValueError, match="source audit failed"):
        grid.run_allocation_grid(LOCK, checkout, fixture, reference, directory)
    assert not directory.exists()


def test_native_runtime_controls_are_required() -> None:
    with pytest.raises(ValueError, match="runtime controls"):
        grid._validate_runtime({"runtime": {}})
