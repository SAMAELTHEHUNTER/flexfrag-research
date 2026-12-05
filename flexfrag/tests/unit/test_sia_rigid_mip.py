from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from flexfrag.experiments import sia_rigid_native as runner
from flexfrag.experiments.sia_fixed_batch import SIA_COMMIT
from flexfrag.experiments.sia_rigid_oracles import (
    PINS,
    PROTOCOL,
    exhaustive_rigid_oracle,
    rigid_mip_inputs,
    validate_rigid_mip_result,
)
from flexfrag.experiments.upstream_baselines import BaselineSourceCheck

LOCK = Path(__file__).resolve().parents[3] / "setup/upstream-baselines.lock.json"


def observations() -> dict[str, Any]:
    rows = []
    for case in rigid_mip_inputs()["cases"]:
        names = list(case["cluster_nodes"])
        oracle = exhaustive_rigid_oracle(case)
        choice = oracle["optimal_choices"][0]
        placements = {}
        previous_after = {}
        for job, cluster_index in zip(case["jobs"], choice, strict=True):
            previous_after[job["name"]] = cluster_index if cluster_index >= 0 else None
            placements[job["name"]] = [
                names[cluster_index] if cluster_index >= 0 else None,
                [i // 4 for i in range(job["gpus"])] if cluster_index >= 0 else [],
            ]
        rows.append(
            dict(
                case_id=case["case_id"],
                objective=oracle["objective"],
                placements=placements,
                previous_after=previous_after,
            )
        )
    return dict(
        protocol=PROTOCOL,
        cases=rows,
        runtime=dict(
            versions=PINS.copy(),
            python_major_minor=[3, 10],
            solver="CBC",
            installed_solvers=["CBC"],
            isolated=True,
            dont_write_bytecode=True,
            source_patches=False,
            solver_configuration=dict(verbose=False, threads=1, relative_gap=0),
        ),
    )


def test_frozen_inputs_and_requirements_agree() -> None:
    raw = json.dumps(rigid_mip_inputs(), indent=2) + "\n"
    assert hashlib.sha256(raw.encode()).hexdigest() == (
        "da32c00de41884ede9ce17214cd1e0c78865d9e54b5345aafb143e329ddd9ff9"
    )
    requirements = LOCK.parent / "sia-mip-requirements.txt"
    assert (
        dict(
            line.split("==")
            for line in requirements.read_text().splitlines()
            if line and not line.startswith("#")
        )
        == PINS
    )


def test_exhaustive_oracles_have_independent_simple_values_and_ties() -> None:
    cases = rigid_mip_inputs()["cases"]
    expected = [0.5, 0.75, 1.85, 0.91, 1, 1, 0.64, 20]
    for case, objective in zip(cases, expected, strict=True):
        assert exhaustive_rigid_oracle(case)["objective"] == pytest.approx(objective)
    assert exhaustive_rigid_oracle(cases[1])["optimal_choices"] == [[1, 0]]
    assert len(exhaustive_rigid_oracle(cases[2])["optimal_choices"]) == 2
    assert exhaustive_rigid_oracle(cases[3])["optimal_choices"] == [[1]]
    assert exhaustive_rigid_oracle(cases[4])["optimal_choices"] == [[0]]
    assert exhaustive_rigid_oracle(cases[5])["optimal_choices"] == [[0]]
    assert exhaustive_rigid_oracle(cases[6])["optimal_choices"] == [[0, 1]]


def test_valid_optimal_placements_and_second_tied_answer_are_accepted() -> None:
    data = observations()
    assert len(validate_rigid_mip_result(data)) == 8
    row = data["cases"][2]
    row["placements"]["job-b"] = ["slow", [0, 0, 0, 0]]
    row["placements"]["job-c"] = [None, []]
    row["previous_after"].update({"job-b": 0, "job-c": None})
    assert len(validate_rigid_mip_result(data)) == 8


@pytest.mark.parametrize(
    "mutation",
    [
        "objective",
        "nonoptimal",
        "capacity",
        "bad-node",
        "node-boolean",
        "gpu-count",
        "state-update",
        "boolean-state",
        "case-count",
        "runtime",
        "shape",
    ],
)
def test_invalid_native_mip_evidence_cannot_pass(mutation: str) -> None:
    data = copy.deepcopy(observations())
    if mutation == "objective":
        data["cases"][0]["objective"] = 0
    elif mutation == "nonoptimal":
        data["cases"][0]["placements"]["job-a"] = ["slow", [0]]
    elif mutation == "capacity":
        data["cases"][6]["placements"]["job-a"] = ["slow", [0] * 8]
    elif mutation == "bad-node":
        data["cases"][0]["placements"]["job-a"] = ["fast", [1]]
    elif mutation == "node-boolean":
        data["cases"][0]["placements"]["job-a"] = ["fast", [False]]
    elif mutation == "gpu-count":
        data["cases"][0]["placements"]["job-a"] = ["fast", []]
    elif mutation == "state-update":
        data["cases"][0]["previous_after"]["job-a"] = 0
    elif mutation == "boolean-state":
        data["cases"][4]["previous_after"]["job-a"] = False
    elif mutation == "case-count":
        data["cases"].pop()
    elif mutation == "shape":
        data["cases"][0]["placements"]["job-a"] = []
    else:
        data["runtime"]["solver"] = "other"
    with pytest.raises(ValueError):
        validate_rigid_mip_result(data)


def audit(passed: bool = True) -> BaselineSourceCheck:
    return BaselineSourceCheck(
        baseline_id="sia",
        expected_commit=SIA_COMMIT,
        verified_file_count=8 if passed else 0,
        source_integrity_passed=passed,
        errors=() if passed else ("modified checkout",),
    )


def test_native_failure_retains_logs_and_venv_entry_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    fixture = tmp_path / "fixture.py"
    fixture.write_text("# fixture\n")
    target = tmp_path / "base-python"
    target.write_text("# not executed\n")
    binary = tmp_path / "mip-venv/bin/python"
    binary.parent.mkdir(parents=True)
    binary.symlink_to(target)
    directory = tmp_path / "run"
    monkeypatch.setattr(runner, "verify_baseline_source", lambda *a: audit())

    def fail(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert command[0] == str(binary) and command[0] != str(binary.resolve())
        assert command[1:3] == ["-I", "-B"]
        kwargs["stderr"].write("CBC dependency missing\n")
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr("flexfrag.experiments.sia_rigid_native.subprocess.run", fail)
    with pytest.raises(RuntimeError, match="retained native.stderr"):
        runner.run_rigid_mip_fixture(LOCK, checkout, fixture, binary, directory)
    report = json.loads((directory / "execution.json").read_bytes())
    assert report["success"] is False
    assert report["native_policy_optimize_executed"] is False
    assert report["whole_trace_simulator_executed"] is False
    assert report["adaptive_jobs_executed"] is False
    assert report["ready_for_paper_comparison"] is False
    assert report["measured_learning_goodput"] is None
    assert report["source_after"]["source_integrity_passed"] is True
    with pytest.raises(FileExistsError):
        runner.run_rigid_mip_fixture(LOCK, checkout, fixture, binary, directory)
