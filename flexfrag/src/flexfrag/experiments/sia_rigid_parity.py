"""Reconcile the bounded decision port with retained original Sia MIP evidence."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from flexfrag.experiments.sia_rigid_oracles import (
    rigid_mip_inputs,
    validate_rigid_mip_result,
)
from flexfrag.policies.sia_rigid_core import UPSTREAM_COMMIT, RigidDemand, solve_rigid


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_rigid_port(directory: Path, fixture: Path, lock: Path) -> dict[str, Any]:
    report = json.loads((directory / "execution.json").read_bytes())
    if (
        report.get("success") is not True
        or report.get("scope") != "native_sia_rigid_optimize_and_placement_snapshots"
        or report.get("upstream_commit") != UPSTREAM_COMMIT
        or report.get("native_policy_optimize_executed") is not True
        or report.get("cbc_mip_executed") is not True
        or report.get("lock_sha256") != _digest(lock)
        or report.get("case_count") != 8
        or report.get("whole_trace_simulator_executed") is not False
        or report.get("adaptive_jobs_executed") is not False
        or report.get("ready_for_paper_comparison") is not False
        or report.get("measured_learning_goodput") is not None
    ):
        raise ValueError("not a successful reviewed Sia rigid native run")
    for key in ("source_before", "source_after"):
        source = report.get(key, {})
        if (
            source.get("source_integrity_passed") is not True
            or source.get("observed_commit") != UPSTREAM_COMMIT
            or source.get("expected_commit") != UPSTREAM_COMMIT
            or source.get("verified_file_count") != 8
            or source.get("errors") != []
        ):
            raise ValueError("missing/inconsistent native Sia source audit")
    for key, path in (
        ("fixture_sha256", fixture),
        ("runner_sha256", Path(__file__).with_name("sia_rigid_native.py")),
        ("oracle_source_sha256", Path(__file__).with_name("sia_rigid_oracles.py")),
        ("cases_sha256", directory / "cases.json"),
        ("oracles_sha256", directory / "exhaustive-oracles.json"),
    ):
        if report.get(key) != _digest(path):
            raise ValueError("native Sia source/input digest mismatch: " + key)
    if _digest(directory / "rigid_mip_fixture.py") != _digest(fixture):
        raise ValueError("retained native fixture differs")
    inputs = rigid_mip_inputs()
    if (directory / "cases.json").read_bytes() != (
        json.dumps(inputs, indent=2) + "\n"
    ).encode():
        raise ValueError("native frozen inputs differ")
    for name in ("native-results.json", "native.stdout", "native.stderr"):
        if _digest(directory / name) != report.get("evidence_sha256", {}).get(name):
            raise ValueError("native Sia evidence digest mismatch: " + name)
    data = json.loads((directory / "native-results.json").read_bytes())
    native = validate_rigid_mip_result(data)
    if native != report.get("cases") or data["runtime"] != report.get("runtime"):
        raise ValueError("native Sia report and raw evidence disagree")
    compared = []
    for case, observed in zip(inputs["cases"], native, strict=True):
        types = list(case["cluster_nodes"])
        jobs = tuple(
            RigidDemand(
                j["name"],
                j["gpus"],
                tuple(j["ratios"]),
                j["age"],
                j["attained_service"],
                j["num_restarts"],
                types.index(j["previous"]) if j["previous"] else None,
                j["scaling_underway"],
            )
            for j in case["jobs"]
        )
        counts = tuple(4 * n for n in case["cluster_nodes"].values())
        result = solve_rigid(jobs, (counts[0], counts[1]), p=case["p"])
        encoded = [index if index is not None else -1 for index in result.choices]
        if encoded not in observed["exhaustive_oracle"][
            "optimal_choices"
        ] or not math.isclose(
            result.objective,
            observed["objective"],
            abs_tol=1e-7,
        ):
            raise ValueError("bounded/native Sia decision mismatch: " + case["case_id"])
        compared.append(
            dict(
                case_id=case["case_id"],
                choices=list(result.choices),
                objective=result.objective,
            )
        )
    return dict(
        success=True,
        scope="eight_recorded_sia_rigid_decision_cases",
        case_count=len(compared),
        native_decision_component_parity_verified=True,
        full_scheduler_parity_verified=False,
        common_wrapper_native_parity=False,
        measured_learning_goodput=None,
        ready_for_paper_comparison=False,
        native_report_sha256=_digest(directory / "execution.json"),
        decision_port_sha256=_digest(
            Path(__file__).parents[1] / "policies/sia_rigid_core.py"
        ),
        cases=compared,
    )
