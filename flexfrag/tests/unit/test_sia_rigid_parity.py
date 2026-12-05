from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from flexfrag.experiments.sia_rigid_oracles import (
    PINS,
    exhaustive_rigid_oracle,
    rigid_mip_inputs,
    validate_rigid_mip_result,
)
from flexfrag.experiments.sia_rigid_parity import check_rigid_port

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT.parent / "setup/upstream-baselines.lock.json"
RECORDED = ROOT / "tests/fixtures/sia-rigid-recorded-cases.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence(tmp_path: Path) -> tuple[Path, Path]:
    directory = tmp_path / "native"
    directory.mkdir()
    fixture = tmp_path / "fixture.py"
    fixture.write_text("# controlled unit evidence fixture\n")
    (directory / "rigid_mip_fixture.py").write_bytes(fixture.read_bytes())
    (directory / "cases.json").write_text(
        json.dumps(rigid_mip_inputs(), indent=2) + "\n"
    )
    (directory / "exhaustive-oracles.json").write_text(
        json.dumps(
            [exhaustive_rigid_oracle(c) for c in rigid_mip_inputs()["cases"]], indent=2
        )
        + "\n"
    )
    data = json.loads(RECORDED.read_bytes())
    data.pop("capture_scope")
    data.pop("upstream_commit")
    data["runtime"] = dict(
        versions=PINS.copy(),
        python_major_minor=[3, 10],
        solver="CBC",
        installed_solvers=["CBC"],
        isolated=True,
        dont_write_bytecode=True,
        source_patches=False,
        solver_configuration=dict(verbose=False, threads=1, relative_gap=0),
    )
    (directory / "native-results.json").write_text(json.dumps(data, indent=2) + "\n")
    (directory / "native.stdout").write_text("")
    (directory / "native.stderr").write_text("")
    commit = "aaf7a0de7b6cb5eab06ea020467ede5d2fd18e70"
    source = dict(
        source_integrity_passed=True,
        expected_commit=commit,
        observed_commit=commit,
        verified_file_count=8,
        errors=[],
    )
    report = dict(
        success=True,
        scope="native_sia_rigid_optimize_and_placement_snapshots",
        upstream_commit=commit,
        native_policy_optimize_executed=True,
        cbc_mip_executed=True,
        case_count=8,
        whole_trace_simulator_executed=False,
        adaptive_jobs_executed=False,
        ready_for_paper_comparison=False,
        measured_learning_goodput=None,
        lock_sha256=digest(LOCK),
        source_before=source,
        source_after=source,
        fixture_sha256=digest(fixture),
        runner_sha256=digest(ROOT / "src/flexfrag/experiments/sia_rigid_native.py"),
        oracle_source_sha256=digest(
            ROOT / "src/flexfrag/experiments/sia_rigid_oracles.py"
        ),
        cases_sha256=digest(directory / "cases.json"),
        oracles_sha256=digest(directory / "exhaustive-oracles.json"),
        cases=validate_rigid_mip_result(data),
        runtime=data["runtime"],
        evidence_sha256={
            name: digest(directory / name)
            for name in ("native-results.json", "native.stdout", "native.stderr")
        },
    )
    (directory / "execution.json").write_text(json.dumps(report, indent=2) + "\n")
    return directory, fixture


def test_port_evidence_reconciliation_retains_limited_scope(tmp_path: Path) -> None:
    directory, fixture = evidence(tmp_path)
    report = check_rigid_port(directory, fixture, LOCK)
    assert report["case_count"] == 8
    assert report["native_decision_component_parity_verified"] is True
    assert report["full_scheduler_parity_verified"] is False
    assert report["common_wrapper_native_parity"] is False
    assert report["ready_for_paper_comparison"] is False
    assert report["measured_learning_goodput"] is None


@pytest.mark.parametrize(
    "name",
    [
        "native-results.json",
        "native.stdout",
        "native.stderr",
        "cases.json",
        "exhaustive-oracles.json",
        "rigid_mip_fixture.py",
    ],
)
def test_modified_native_evidence_is_rejected(tmp_path: Path, name: str) -> None:
    directory, fixture = evidence(tmp_path)
    path = directory / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        check_rigid_port(directory, fixture, LOCK)


def test_changed_source_audit_cannot_promote_parity(tmp_path: Path) -> None:
    directory, fixture = evidence(tmp_path)
    path = directory / "execution.json"
    report = json.loads(path.read_bytes())
    report["source_after"]["source_integrity_passed"] = False
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="source audit"):
        check_rigid_port(directory, fixture, LOCK)
