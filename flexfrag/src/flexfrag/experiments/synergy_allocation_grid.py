"""Frozen native/ported single-server Synergy resource-allocation regression grid."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from flexfrag.experiments.synergy_native import (
    SYNERGY_COMMIT,
    _verify_imports,
    fixture_inputs,
)
from flexfrag.experiments.synergy_progress_parity import load_native_evidence
from flexfrag.experiments.upstream_baselines import (
    BaselineSourceLock,
    verify_baseline_source,
)
from flexfrag.policies.synergy_allocation import replay_allocation_cases

PROTOCOL = "synergy-single-server-allocation-grid-v1"
GRID_CASES_SHA256 = "5722a6edcfea8e409e34b6f823e332b396f767cf55e79b5128feb2855b8ab695"


def allocation_grid_inputs() -> dict[str, Any]:
    shapes = [
        (cpu, memory) for cpu in (1, 2, 4, 6, 10) for memory in (50, 100, 200, 300)
    ]

    def job(identifier: int, shape: tuple[int, int]) -> dict[str, int]:
        return dict(id=identifier, cpu=shape[0], memory=shape[1], total_iterations=20)

    def action(identifier: int, fair: bool, tune: bool) -> dict[str, Any]:
        return dict(
            operation="allocate", job_id=identifier, time_s=5, fair=fair, tune=tune
        )

    cases = []
    for index, shape in enumerate(shapes):
        for fair in (False, True):
            for tune in (False, True):
                # Non-TUNE failures are tested separately. The native TUNE final
                # failure path exits the process, so this grid admits only fits
                # or fair-share-feasible states, with a free GPU for each call.
                if not fair and not tune and shape[0] > 8:
                    continue
                cases.append(
                    dict(
                        case_id=f"single-{index}-fair{int(fair)}-tune{int(tune)}",
                        jobs=[job(0, shape)],
                        actions=[action(0, fair, tune)],
                    )
                )
    for first, shape_a in enumerate(shapes):
        for second, shape_b in enumerate(shapes):
            cases.append(
                dict(
                    case_id=f"pair-{first}-{second}",
                    jobs=[job(0, shape_a), job(1, shape_b)],
                    actions=[action(0, False, True), action(1, False, True)],
                )
            )
    return dict(protocol=PROTOCOL, cases=cases)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> Any:
    if type(value) is float and value.is_integer():
        return int(value)
    if isinstance(value, list):
        return [_canonical(item) for item in value]
    if isinstance(value, dict):
        return {key: _canonical(item) for key, item in value.items()}
    return value


def reconcile_allocations(
    inputs: dict[str, Any],
    native: dict[str, Any],
) -> dict[str, Any]:
    if native.get("protocol") != inputs["protocol"]:
        raise ValueError("native allocation protocol mismatch")
    rows = native.get("cases")
    ported = replay_allocation_cases(inputs)
    if not isinstance(rows, list) or len(rows) != len(ported):
        raise ValueError("native allocation case count mismatch")
    compared = []
    for observed, expected in zip(rows, ported, strict=True):
        comparable = dict(case_id=expected["case_id"], states=expected["states"])
        if json.dumps(_canonical(observed), sort_keys=True, allow_nan=False) != (
            json.dumps(_canonical(comparable), sort_keys=True, allow_nan=False)
        ):
            raise ValueError(
                "native/ported allocation mismatch: " + expected["case_id"]
            )
        compared.append(expected)
    return dict(
        case_count=len(compared),
        snapshot_count=sum(len(row["states"]) for row in compared),
        job_snapshot_count=sum(
            len(state["jobs"]) for row in compared for state in row["states"]
        ),
        ported_branch_counts=dict(
            Counter(
                decision["branch"] for row in compared for decision in row["decisions"]
            )
        ),
        cases=compared,
    )


def _validate_runtime(data: dict[str, Any]) -> None:
    runtime = data.get("runtime", {})
    if (
        runtime.get("numpy") != "2.2.6"
        or runtime.get("isolated") is not True
        or runtime.get("dont_write_bytecode") is not True
        or runtime.get("mapping_alias_installed") is not True
        or runtime.get("numa_enabled") is not False
        or type(runtime.get("numa_guard_access_count")) is not int
        or runtime["numa_guard_access_count"] != 0
    ):
        raise ValueError("native allocation fixture runtime controls differ")


def run_allocation_grid(
    lock_path: Path,
    checkout: Path,
    fixture: Path,
    native_reference: Path,
    run_directory: Path,
    *,
    timeout_s: int = 120,
) -> dict[str, Any]:
    # Read-only reconciliation of the user's existing eight independent oracles.
    _, reference_data = load_native_evidence(native_reference, fixture, lock_path)
    reference = reconcile_allocations(fixture_inputs(), reference_data)
    lock_bytes = lock_path.read_bytes()
    lock = BaselineSourceLock.model_validate_json(lock_bytes)
    spec = next(row for row in lock.baselines if row.baseline_id == "synergy")
    checkout = checkout.resolve(strict=True)
    before = verify_baseline_source(spec, checkout)
    if not before.source_integrity_passed:
        raise ValueError("Synergy source audit failed: " + "; ".join(before.errors))
    if sys.version_info[:2] != (3, 10):
        raise ValueError("native fixture requires Python 3.10")
    fixture_bytes = fixture.read_bytes()
    directory = run_directory.resolve()
    if directory.is_relative_to(checkout) or directory.is_relative_to(
        native_reference.resolve()
    ):
        raise ValueError(
            "run directory must be outside upstream and reference evidence"
        )
    directory.mkdir(parents=True, exist_ok=False)
    local_fixture = directory / "allocation_fixture.py"
    local_fixture.write_bytes(fixture_bytes)
    inputs = allocation_grid_inputs()
    encoded_inputs = (json.dumps(inputs, indent=2) + "\n").encode()
    if hashlib.sha256(encoded_inputs).hexdigest() != GRID_CASES_SHA256:
        raise ValueError("frozen allocation protocol bytes changed")
    input_path = directory / "cases.json"
    input_path.write_bytes(encoded_inputs)
    output_path = directory / "native-results.json"
    command = [
        sys.executable,
        "-I",
        "-B",
        str(local_fixture),
        "--checkout",
        str(checkout),
        "--cases",
        str(input_path),
        "--output",
        str(output_path),
    ]
    report: dict[str, Any] = dict(
        success=False,
        protocol=PROTOCOL,
        scope="frozen_single_server_whole_gpu_allocation_components",
        upstream_commit=SYNERGY_COMMIT,
        lock_sha256=hashlib.sha256(lock_bytes).hexdigest(),
        fixture_sha256=_digest(local_fixture),
        cases_sha256=_digest(input_path),
        runner_sha256=_digest(Path(__file__)),
        allocation_port_sha256=_digest(
            Path(__file__).parents[1] / "policies/synergy_allocation.py"
        ),
        progress_port_sha256=_digest(
            Path(__file__).parents[1] / "policies/synergy_progress.py"
        ),
        native_reference_report_sha256=_digest(native_reference / "execution.json"),
        reference_case_count=reference["case_count"],
        source_before=before.model_dump(mode="json"),
        command=command,
        native_components_executed=False,
        allocation_component_parity_verified=False,
        progress_component_parity_verified=False,
        full_scheduler_executed=False,
        full_scheduler_parity_verified=False,
        common_runner_policy_implemented=False,
        ready_for_paper_comparison=False,
        learning_goodput=None,
    )
    try:
        print(
            f"Frozen Synergy allocation grid: {len(inputs['cases'])} cases; no GPU.",
            flush=True,
        )
        with (
            (directory / "native.stdout").open("w") as stdout,
            (directory / "native.stderr").open("w") as stderr,
        ):
            process = subprocess.run(
                command, cwd=directory, stdout=stdout, stderr=stderr, timeout=timeout_s
            )
        report["returncode"] = process.returncode
        if process.returncode:
            raise RuntimeError("native grid failed; inspect retained native.stderr")
        data = json.loads(output_path.read_bytes())
        _validate_runtime(data)
        _verify_imports(data, checkout)
        compared = reconcile_allocations(inputs, data)
        (directory / "parity.json").write_text(json.dumps(compared, indent=2) + "\n")
        report.update(
            native_components_executed=True,
            allocation_component_parity_verified=True,
            progress_component_parity_verified=True,
            runtime=data["runtime"],
            case_count=compared["case_count"],
            snapshot_count=compared["snapshot_count"],
            job_snapshot_count=compared["job_snapshot_count"],
            ported_branch_counts=compared["ported_branch_counts"],
        )
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        after = verify_baseline_source(spec, checkout)
        report["source_after"] = after.model_dump(mode="json")
        report["success"] = bool(
            report["allocation_component_parity_verified"]
            and after.source_integrity_passed
        )
        report["evidence_sha256"] = {
            p.name: _digest(p)
            for p in (
                output_path,
                directory / "parity.json",
                directory / "native.stdout",
                directory / "native.stderr",
            )
            if p.exists()
        }
        (directory / "execution.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["success"]:
        raise ValueError("upstream source changed during native allocation execution")
    return report
