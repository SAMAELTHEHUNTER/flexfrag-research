from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from flexfrag.cli.check_synergy_progress import main
from flexfrag.experiments import synergy_progress_parity as parity
from flexfrag.experiments.synergy_native import (
    PROTOCOL,
    SYNERGY_COMMIT,
    declared_oracles,
    fixture_inputs,
)

LOCK = Path(__file__).resolve().parents[3] / "setup/upstream-baselines.lock.json"


def encode(value: Any) -> bytes:
    return (json.dumps(value, indent=2) + "\n").encode()


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def evidence(tmp_path: Path) -> tuple[Path, Path]:
    directory = tmp_path / "native"
    directory.mkdir()
    fixture = tmp_path / "allocation_fixture.py"
    fixture.write_text("# controlled test fixture\n")
    spec = next(
        row
        for row in json.loads(LOCK.read_bytes())["baselines"]
        if row["baseline_id"] == "synergy"
    )
    runtime = dict(
        numpy="2.2.6",
        isolated=True,
        dont_write_bytecode=True,
        mapping_alias_installed=True,
        numa_enabled=False,
        numa_guard_access_count=0,
        native_modules={
            name: {"path": path, "sha256": spec["files"][path]}
            for name, path in (
                ("jobs.job", "simulator/jobs/job.py"),
                ("resources.cluster", "simulator/resources/cluster.py"),
            )
        },
    )
    result = dict(
        protocol=PROTOCOL,
        runtime=runtime,
        cases=[
            dict(case_id=key, states=value) for key, value in declared_oracles().items()
        ],
    )
    audit = dict(
        source_integrity_passed=True,
        expected_commit=SYNERGY_COMMIT,
        observed_commit=SYNERGY_COMMIT,
        verified_file_count=8,
        errors=[],
    )
    (directory / "allocation_fixture.py").write_bytes(fixture.read_bytes())
    (directory / "cases.json").write_bytes(encode(fixture_inputs()))
    (directory / "oracles.json").write_bytes(encode(declared_oracles()))
    (directory / "native-results.json").write_bytes(encode(result))
    (directory / "native.stdout").write_bytes(b"")
    (directory / "native.stderr").write_bytes(b"")
    report = dict(
        protocol=PROTOCOL,
        upstream_commit=SYNERGY_COMMIT,
        success=True,
        scope="native_synergy_cluster_job_components_with_compatibility_controls",
        native_components_executed=True,
        hand_computed_oracles_passed=True,
        lock_sha256=digest(LOCK.read_bytes()),
        full_scheduler_executed=False,
        flexfrag_adapter_parity_verified=False,
        ready_for_comparison=False,
        learning_goodput=None,
        fixture_sha256=digest(fixture.read_bytes()),
        runner_sha256=digest(
            Path(parity.__file__).with_name("synergy_native.py").read_bytes()
        ),
        source_before=audit,
        source_after=audit,
        case_count=8,
        snapshot_count=11,
        runtime=runtime,
        cases_sha256=digest(encode(fixture_inputs())),
        oracles_sha256=digest(encode(declared_oracles())),
        evidence_sha256={
            name: digest((directory / name).read_bytes())
            for name in ("native-results.json", "native.stdout", "native.stderr")
        },
    )
    (directory / "execution.json").write_bytes(encode(report))
    return directory, fixture


def test_progress_port_matches_all_recorded_fields_without_allocation_claim(
    tmp_path: Path,
) -> None:
    directory, fixture = evidence(tmp_path)
    report = parity.check_synergy_progress(directory, fixture, LOCK)
    assert report["case_count"] == 8
    assert report["snapshot_count"] == 11
    assert report["job_snapshot_count"] == 13
    assert report["progress_component_parity_verified"] is True
    for flag in (
        "allocation_decision_parity_verified",
        "tune_branch_selection_parity_verified",
        "full_scheduler_parity_verified",
        "ready_for_paper_comparison",
    ):
        assert report[flag] is False


@pytest.mark.parametrize(
    "name",
    [
        "native-results.json",
        "native.stdout",
        "native.stderr",
        "cases.json",
        "oracles.json",
        "allocation_fixture.py",
    ],
)
def test_mutated_evidence_fails_before_comparison(tmp_path: Path, name: str) -> None:
    directory, fixture = evidence(tmp_path)
    path = directory / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        parity.check_synergy_progress(directory, fixture, LOCK)


@pytest.mark.parametrize("mutation", ["failed", "source", "runtime", "count", "scope"])
def test_inconsistent_or_promoted_report_fails(tmp_path: Path, mutation: str) -> None:
    directory, fixture = evidence(tmp_path)
    path = directory / "execution.json"
    report = json.loads(path.read_bytes())
    if mutation == "failed":
        report["success"] = False
    elif mutation == "source":
        report["source_after"]["source_integrity_passed"] = False
    elif mutation == "runtime":
        report["runtime"]["numa_enabled"] = True
    elif mutation == "count":
        report["snapshot_count"] = 8
    else:
        report["ready_for_comparison"] = True
    path.write_bytes(encode(report))
    with pytest.raises(ValueError):
        parity.check_synergy_progress(directory, fixture, LOCK)


def test_rehashed_wrong_progress_still_fails_native_oracles(tmp_path: Path) -> None:
    directory, fixture = evidence(tmp_path)
    path = directory / "native-results.json"
    data = json.loads(path.read_bytes())
    data["cases"][0]["states"][0]["jobs"][0]["iterations"] = 9
    path.write_bytes(encode(data))
    path = directory / "execution.json"
    report = json.loads(path.read_bytes())
    report["evidence_sha256"]["native-results.json"] = digest(encode(data))
    path.write_bytes(encode(report))
    with pytest.raises(ValueError, match="differs from oracles"):
        parity.check_synergy_progress(directory, fixture, LOCK)


def test_wrong_ported_progress_fails_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory, fixture = evidence(tmp_path)
    altered = parity.replay_declared_progress()
    altered[0]["states"][0][0]["iterations"] = 0
    monkeypatch.setattr(parity, "replay_declared_progress", lambda: altered)
    with pytest.raises(ValueError, match="native/ported progress mismatch"):
        parity.check_synergy_progress(directory, fixture, LOCK)


def test_output_cannot_overwrite_native_evidence(tmp_path: Path) -> None:
    directory, fixture = evidence(tmp_path)
    with pytest.raises(ValueError, match="outside retained native evidence"):
        main(
            [
                str(directory),
                "--fixture",
                str(fixture),
                "--lock",
                str(LOCK),
                "--output",
                str(directory / "execution.json"),
            ]
        )
