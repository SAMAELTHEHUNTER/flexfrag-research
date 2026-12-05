"""Reconcile a bounded progress port with retained, audited Synergy observations.

Allocation decisions and TUNE branch selections are declared fixture inputs.
This verifies progress conditional on those branches, never allocation parity.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from flexfrag.experiments.synergy_native import (
    PROTOCOL,
    SYNERGY_COMMIT,
    declared_oracles,
    fixture_inputs,
    validate_native_result,
)
from flexfrag.experiments.upstream_baselines import BaselineSourceLock
from flexfrag.policies.synergy_progress import SynergyRoundProgress

ADAPTATION_CONTRACT: dict[str, Any] = {
    "contract_id": "synergy-fixed-work-adaptation-v1",
    "status": "progress_mapping_declared_allocation_adapter_not_implemented",
    "native_progress": "floor_each_round_clip_total_full_attained_round_time",
    "common_runner_progress": "continuous_steps_with_exact_completion_boundary",
    "comparison_progress": "same_common_runner_for_all_policies",
    "native_attained_time_is_jct": False,
    "native_round_progress_may_be_loaded_into_common_runner": False,
    "planning_may_rewrite_already_executed_work": False,
    "comparison_requires_preserved_effective_batch": True,
    "comparison_requires_explicit_rate_for_each_selected_configuration": True,
    "missing_rate_may_be_inferred_from_synthetic_speedup": False,
    "native_memory_units": "upstream_GB_labelled_numeric_units",
    "common_memory_units": "MiB",
    "implicit_memory_unit_conversion_allowed": False,
    "common_policy_available": False,
    "allocation_parity_verified": False,
    "full_scheduler_parity_verified": False,
    "ready_for_paper_comparison": False,
    "learning_goodput": None,
}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _serialized(value: Any) -> bytes:
    return (json.dumps(value, indent=2) + "\n").encode()


def load_native_evidence(
    directory: Path,
    fixture: Path,
    lock_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reconcile retained files and declared source identity, without executing code.

    Digests establish consistency of the local evidence, not signed third-party
    attestation or renewed verification of an upstream checkout's current state.
    """
    native = json.loads((directory / "execution.json").read_bytes())
    lock_bytes = lock_path.read_bytes()
    lock = BaselineSourceLock.model_validate_json(lock_bytes)
    spec = next(row for row in lock.baselines if row.baseline_id == "synergy")
    if (
        spec.commit != SYNERGY_COMMIT
        or native.get("upstream_commit") != SYNERGY_COMMIT
        or native.get("protocol") != PROTOCOL
        or native.get("scope")
        != ("native_synergy_cluster_job_components_with_compatibility_controls")
        or native.get("success") is not True
        or native.get("native_components_executed") is not True
        or native.get("hand_computed_oracles_passed") is not True
        or native.get("lock_sha256") != hashlib.sha256(lock_bytes).hexdigest()
        or native.get("full_scheduler_executed") is not False
        or native.get("flexfrag_adapter_parity_verified") is not False
        or native.get("ready_for_comparison") is not False
        or native.get("learning_goodput") is not None
    ):
        raise ValueError("evidence is not a successful reviewed Synergy component run")
    expected_fixture = _digest(fixture)
    if native.get("fixture_sha256") != expected_fixture or (
        _digest(directory / "allocation_fixture.py") != expected_fixture
    ):
        raise ValueError("native fixture digest mismatch")
    if native.get("runner_sha256") != _digest(
        Path(__file__).with_name("synergy_native.py")
    ):
        raise ValueError("native runner source differs from retained evidence")
    for key in ("source_before", "source_after"):
        source = native.get(key, {})
        if (
            source.get("source_integrity_passed") is not True
            or source.get("observed_commit") != SYNERGY_COMMIT
            or source.get("expected_commit") != SYNERGY_COMMIT
            or source.get("verified_file_count") != len(spec.files)
            or source.get("errors") != []
        ):
            raise ValueError("native source audit is missing or inconsistent")
    for name, value, digest_key in (
        ("cases.json", fixture_inputs(), "cases_sha256"),
        ("oracles.json", declared_oracles(), "oracles_sha256"),
    ):
        raw = (directory / name).read_bytes()
        if raw != _serialized(value) or native.get(digest_key) != (
            hashlib.sha256(raw).hexdigest()
        ):
            raise ValueError("native protocol input/oracle mismatch: " + name)
    evidence_hashes = native.get("evidence_sha256", {})
    for name in ("native-results.json", "native.stdout", "native.stderr"):
        if _digest(directory / name) != evidence_hashes.get(name):
            raise ValueError("native evidence digest mismatch: " + name)
    data = json.loads((directory / "native-results.json").read_bytes())
    rows = validate_native_result(data)
    if native.get("runtime") != data["runtime"] or (
        native.get("case_count") != len(rows)
        or native.get("snapshot_count") != sum(len(row["states"]) for row in rows)
    ):
        raise ValueError("native report and retained observations disagree")
    # The runner has already reconciled all transitive imports with the commit.
    # Require the primary imported modules and their lock-listed bytes here too.
    modules = data["runtime"].get("native_modules", {})
    for name, path in (
        ("jobs.job", "simulator/jobs/job.py"),
        ("resources.cluster", "simulator/resources/cluster.py"),
    ):
        if modules.get(name) != {"path": path, "sha256": spec.files[path]}:
            raise ValueError("native primary source import identity mismatch")
    return native, data


def replay_declared_progress() -> list[dict[str, Any]]:
    """Replay the eight fixed cases with independently declared TUNE branches.

    Branch selection is intentionally not inferred from ported allocation logic
    or from observed progress. Resource vectors are not produced by this port.
    """
    rows = []
    for case in fixture_inputs()["cases"]:
        jobs = {
            item["id"]: SynergyRoundProgress(
                total_iterations=item["total_iterations"],
                base_iteration_s=2,
                speedup=2,
            )
            for item in case["jobs"]
        }
        states = []
        for action in case["actions"]:
            identifier = action["job_id"]
            if action["operation"] == "release":
                jobs[identifier] = jobs[identifier].release()
            else:
                own_fallback = case["case_id"] == "own-fair-fallback"
                if case["case_id"] == "peer-fair-reallocation" and identifier == 1:
                    jobs[0] = (
                        jobs[0]
                        .rollback_round()
                        .allocate_round(
                            action["time_s"],
                            fair=True,
                            speedup=1,
                        )
                    )
                jobs[identifier] = jobs[identifier].allocate_round(
                    action["time_s"],
                    fair=action["fair"],
                    speedup=1 if own_fallback else 2,
                )
            states.append([state.snapshot(key) for key, state in jobs.items()])
        rows.append(dict(case_id=case["case_id"], states=states))
    return rows


def check_synergy_progress(
    directory: Path,
    fixture: Path,
    lock_path: Path,
) -> dict[str, Any]:
    native, data = load_native_evidence(directory, fixture, lock_path)
    ported = replay_declared_progress()
    comparisons = []
    snapshot_count = 0
    job_snapshot_count = 0
    for observed_case, ported_case in zip(data["cases"], ported, strict=True):
        if observed_case["case_id"] != ported_case["case_id"]:
            raise ValueError("native/ported case ordering differs")
        states = []
        for observed_state, ported_state in zip(
            observed_case["states"],
            ported_case["states"],
            strict=True,
        ):
            observed = [
                {key: value for key, value in job.items() if key != "allocation"}
                for job in observed_state["jobs"]
            ]
            if observed != ported_state:
                raise ValueError(
                    "native/ported progress mismatch: " + observed_case["case_id"]
                )
            states.append(ported_state)
            snapshot_count += 1
            job_snapshot_count += len(ported_state)
        comparisons.append(dict(case_id=observed_case["case_id"], states=states))
    return dict(
        success=True,
        scope="eight_recorded_synergy_progress_cases_given_declared_branches",
        upstream_commit=SYNERGY_COMMIT,
        case_count=len(comparisons),
        snapshot_count=snapshot_count,
        job_snapshot_count=job_snapshot_count,
        progress_component_parity_verified=True,
        allocation_decision_parity_verified=False,
        tune_branch_selection_parity_verified=False,
        full_scheduler_parity_verified=False,
        ready_for_paper_comparison=False,
        native_report_sha256=_digest(directory / "execution.json"),
        native_fixture_sha256=native["fixture_sha256"],
        progress_port_sha256=_digest(
            Path(__file__).parents[1] / "policies/synergy_progress.py"
        ),
        adaptation_contract=ADAPTATION_CONTRACT.copy(),
        comparisons=comparisons,
    )
