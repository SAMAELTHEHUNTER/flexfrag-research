"""Run the original Sia rigid optimizer/CBC/placement path on frozen small inputs."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from flexfrag.experiments.sia_fixed_batch import SIA_COMMIT
from flexfrag.experiments.sia_rigid_oracles import (
    PROTOCOL,
    exhaustive_rigid_oracle,
    rigid_mip_inputs,
    validate_rigid_mip_result,
)
from flexfrag.experiments.upstream_baselines import (
    BaselineSourceLock,
    verify_baseline_source,
)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_rigid_imports(data: dict[str, Any], checkout: Path) -> None:
    modules = data["runtime"].get("native_modules", {})
    expected = {"sia", "simulator_config", "utils", "goodput", "speedup"}
    if set(modules) != expected:
        raise ValueError("native Sia MIP import set differs")
    for name in sorted(expected):
        relative = f"sia-simulator/{name}.py"
        path = checkout / relative
        if not path.resolve().is_relative_to(checkout) or any(
            p.is_symlink() for p in (path, *path.parents) if p != checkout
        ):
            raise ValueError("indirect native Sia source path")
        committed = subprocess.check_output(
            ["git", "-C", str(checkout), "show", f"{SIA_COMMIT}:{relative}"],
            timeout=30,
        )
        if modules[name] != dict(
            path=relative, sha256=hashlib.sha256(committed).hexdigest()
        ) or (_digest(path) != modules[name]["sha256"]):
            raise ValueError("native Sia MIP import differs from pinned source")


def run_rigid_mip_fixture(
    lock_path: Path,
    checkout: Path,
    fixture: Path,
    python_binary: Path,
    run_directory: Path,
    *,
    timeout_s: int = 180,
) -> dict[str, Any]:
    lock_bytes = lock_path.read_bytes()
    lock = BaselineSourceLock.model_validate_json(lock_bytes)
    spec = next(row for row in lock.baselines if row.baseline_id == "sia")
    if spec.commit != SIA_COMMIT:
        raise ValueError("Sia MIP probe requires the reviewed commit")
    checkout = checkout.resolve(strict=True)
    before = verify_baseline_source(spec, checkout)
    if not before.source_integrity_passed:
        raise ValueError("Sia source audit failed: " + "; ".join(before.errors))
    binary = python_binary.expanduser().absolute()
    if not binary.is_file():
        raise ValueError("dedicated Sia MIP Python binary is missing")
    fixture_bytes = fixture.read_bytes()
    directory = run_directory.resolve()
    if directory.is_relative_to(checkout):
        raise ValueError("run directory must be outside the Sia checkout")
    directory.mkdir(parents=True, exist_ok=False)
    local = directory / "rigid_mip_fixture.py"
    local.write_bytes(fixture_bytes)
    inputs = rigid_mip_inputs()
    cases = directory / "cases.json"
    cases.write_text(json.dumps(inputs, indent=2) + "\n")
    oracles = directory / "exhaustive-oracles.json"
    oracles.write_text(
        json.dumps([exhaustive_rigid_oracle(c) for c in inputs["cases"]], indent=2)
        + "\n"
    )
    output = directory / "native-results.json"
    command = [
        str(binary),
        "-I",
        "-B",
        str(local),
        "--checkout",
        str(checkout),
        "--cases",
        str(cases),
        "--output",
        str(output),
    ]
    report: dict[str, Any] = dict(
        success=False,
        scope="native_sia_rigid_optimize_and_placement_snapshots",
        protocol=PROTOCOL,
        upstream_commit=SIA_COMMIT,
        lock_sha256=hashlib.sha256(lock_bytes).hexdigest(),
        fixture_sha256=_digest(local),
        runner_sha256=_digest(Path(__file__)),
        oracle_source_sha256=_digest(Path(__file__).with_name("sia_rigid_oracles.py")),
        cases_sha256=_digest(cases),
        oracles_sha256=_digest(oracles),
        command=command,
        source_before=before.model_dump(mode="json"),
        native_policy_optimize_executed=False,
        cbc_mip_executed=False,
        whole_trace_simulator_executed=False,
        adaptive_jobs_executed=False,
        cpu_memory_constraints_verified=False,
        common_adapter_parity_verified=False,
        ready_for_paper_comparison=False,
        measured_learning_goodput=None,
        synthetic_relative_performance_inputs=True,
    )
    try:
        print(
            "Running original Sia rigid optimize + CBC + placement; no GPU.",
            flush=True,
        )
        with (
            (directory / "native.stdout").open("w") as stdout,
            (directory / "native.stderr").open("w") as stderr,
        ):
            result = subprocess.run(
                command, cwd=directory, stdout=stdout, stderr=stderr, timeout=timeout_s
            )
        report["returncode"] = result.returncode
        if result.returncode:
            raise RuntimeError("Sia MIP probe failed; inspect retained native.stderr")
        data = json.loads(output.read_bytes())
        rows = validate_rigid_mip_result(data)
        if Path(data["runtime"]["prefix"]).resolve() != binary.parent.parent.resolve():
            raise ValueError("native Python did not select the dedicated MIP venv")
        verify_rigid_imports(data, checkout)
        report.update(
            native_policy_optimize_executed=True,
            cbc_mip_executed=True,
            exhaustive_objective_and_capacity_passed=True,
            case_count=len(rows),
            runtime=data["runtime"],
            cases=rows,
        )
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        after = verify_baseline_source(spec, checkout)
        report["source_after"] = after.model_dump(mode="json")
        report["success"] = bool(
            report.get("exhaustive_objective_and_capacity_passed")
            and after.source_integrity_passed
        )
        report["evidence_sha256"] = {
            p.name: _digest(p)
            for p in (output, directory / "native.stdout", directory / "native.stderr")
            if p.exists()
        }
        (directory / "execution.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["success"]:
        raise ValueError("Sia source changed during native MIP execution")
    return report
