"""Native Sia fixed-batch/normalization evidence, separate from a scheduler port."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from flexfrag.contracts import JobConfiguration, JobSpec
from flexfrag.experiments.upstream_baselines import (
    BaselineSourceLock,
    verify_baseline_source,
)

SIA_COMMIT = "aaf7a0de7b6cb5eab06ea020467ede5d2fd18e70"
PROTOCOL = "sia-fixed-batch-components-v1"
PINS = {"numpy": "1.23.5", "scipy": "1.10.1", "autograd": "1.6.2", "future": "1.0.0"}
# batch, replicas, atomic limit, accumulation, hand-computed atomic, accum, effective
SHAPES = (
    (32, 1, 32, False, 32, 0, 32),
    (32, 2, 32, False, 16, 0, 32),
    (32, 3, 32, False, 11, 0, 33),
    (320, 1, 16, True, 16, 19, 320),
    (320, 2, 16, True, 16, 9, 320),
    (320, 3, 16, True, 16, 6, 336),
    (320, 4, 16, True, 16, 4, 320),
    (320, 5, 16, True, 16, 3, 320),
    (320, 7, 16, True, 16, 2, 336),
    (320, 8, 16, True, 14, 2, 336),
    (320, 3, 320, False, 107, 0, 321),
    (320, 8, 320, False, 40, 0, 320),
)


def fixed_batch_inputs() -> dict[str, Any]:
    cases = [
        dict(
            case_id=f"batch-{i:02d}",
            batch=b,
            replicas=r,
            atomic_max=m,
            accumulation=acc,
            grad_params=[1, 0],
        )
        for i, (b, r, m, acc, _, _, _) in enumerate(SHAPES)
    ]
    cases.append(
        dict(
            case_id="statistics-contrast",
            batch=320,
            replicas=3,
            atomic_max=16,
            accumulation=True,
            grad_params=[0, 1],
        )
    )
    return dict(protocol=PROTOCOL, cases=cases)


def declared_batch_oracles() -> dict[str, dict[str, Any]]:
    rows = {}
    for case, shape in zip(
        fixed_batch_inputs()["cases"], (*SHAPES, SHAPES[5]), strict=True
    ):
        batch, replicas, limit, accumulation, atomic, accum, effective = shape
        # Inspected constant synthetic model: compute time 1, network time 1
        # for replicated jobs and 1e-8 + 1e-16 for a single replica.
        network = (1e-8 + 1e-16) if replicas == 1 else 1
        throughput = effective / (accum + 1 + network)
        efficiency = batch / effective if case["grad_params"] == [1, 0] else 1
        goodput = throughput * efficiency
        baseline_microsteps = math.ceil(batch / limit) if accumulation else 1
        base = batch / (baseline_microsteps + 1e-8 + 1e-16)
        rows[case["case_id"]] = dict(
            atomic_batch=atomic,
            accumulation_steps=accum,
            effective_batch=effective,
            synthetic_throughput_samples_s=throughput,
            synthetic_efficiency=efficiency,
            synthetic_goodput_samples_s=goodput,
            uncached_goodput=goodput,
            normalized_speedup=goodput / base,
        )
    return rows


def common_batch_accepts(case: dict[str, Any], row: dict[str, Any]) -> bool:
    """Exercise the actual common batch contract; the dummy rate is not exported."""
    config = JobConfiguration(
        configuration_id="batch-contract-only",
        gpu_type="synthetic",
        replicas=case["replicas"],
        cpu_millicores_per_replica=1000,
        memory_mib_per_replica=1,
        global_batch_size=case["batch"],
        local_batch_size=row["atomic_batch"],
        accumulation_steps=row["accumulation_steps"],
        predicted_throughput_steps_per_second=1,
        predicted_goodput_samples_per_second=None,
    )
    try:
        JobSpec(
            job_id="batch-contract-only",
            application="synthetic",
            submission_time_s=0,
            total_steps=1,
            min_replicas=case["replicas"],
            max_replicas=case["replicas"],
            preserve_effective_batch=True,
            configurations=(config,),
        )
    except ValidationError:
        return False
    return True


def validate_batch_result(data: dict[str, Any]) -> list[dict[str, Any]]:
    expected = declared_batch_oracles()
    inputs = fixed_batch_inputs()
    rows = data.get("cases")
    if (
        data.get("protocol") != PROTOCOL
        or not isinstance(rows, list)
        or len(rows) != 13
    ):
        raise ValueError("native Sia protocol/case count mismatch")
    compared = []
    for case, row in zip(inputs["cases"], rows, strict=True):
        if (
            not isinstance(row, dict)
            or row.get("case_id") != case["case_id"]
            or (set(row) != {"case_id", *expected[case["case_id"]]})
        ):
            raise ValueError("native Sia case identity/fields mismatch")
        oracle = expected[case["case_id"]]
        for key, value in oracle.items():
            actual = row[key]
            if key in {"atomic_batch", "accumulation_steps", "effective_batch"}:
                matches = type(actual) is int and actual == value
            else:
                matches = type(actual) in {int, float} and math.isclose(
                    actual,
                    value,
                    rel_tol=1e-9,
                    abs_tol=1e-10,
                )
            if not matches:
                raise ValueError(f"native Sia oracle mismatch: {case['case_id']}/{key}")
        eligible = common_batch_accepts(case, row)
        if eligible != (row["effective_batch"] == case["batch"]):
            raise ValueError(
                "common preserved-batch contract disagrees with effective batch"
            )
        compared.append(dict(**row, common_fixed_work_batch_eligible=eligible))
    runtime = data.get("runtime", {})
    if (
        runtime.get("versions") != PINS
        or runtime.get("python_major_minor") != [3, 10]
        or runtime.get("isolated") is not True
        or runtime.get("dont_write_bytecode") is not True
        or runtime.get("source_patches") is not False
    ):
        raise ValueError("unexpected Sia native runtime/compatibility state")
    return compared


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _imports(data: dict[str, Any], root: Path) -> None:
    modules = data["runtime"].get("native_modules", {})
    if set(modules) != {"goodput", "speedup"}:
        raise ValueError("missing original Sia native modules")
    for name in ("goodput", "speedup"):
        relative = f"sia-simulator/{name}.py"
        path = root / relative
        record = modules[name]
        committed = subprocess.check_output(
            ["git", "-C", str(root), "show", f"{SIA_COMMIT}:{relative}"],
            timeout=30,
        )
        if (
            path.is_symlink()
            or record
            != dict(path=relative, sha256=hashlib.sha256(committed).hexdigest())
            or _digest(path) != record["sha256"]
        ):
            raise ValueError("native Sia import differs from pinned source")


def run_sia_batch_fixture(
    lock_path: Path,
    checkout: Path,
    fixture: Path,
    python_binary: Path,
    run_directory: Path,
    *,
    timeout_s: int = 120,
) -> dict[str, Any]:
    lock_bytes = lock_path.read_bytes()
    lock = BaselineSourceLock.model_validate_json(lock_bytes)
    spec = next(row for row in lock.baselines if row.baseline_id == "sia")
    if spec.commit != SIA_COMMIT:
        raise ValueError("Sia probe requires the reviewed upstream commit")
    checkout = checkout.resolve(strict=True)
    before = verify_baseline_source(spec, checkout)
    if not before.source_integrity_passed:
        raise ValueError("Sia source audit failed: " + "; ".join(before.errors))
    # Keep the venv entry-point path: resolving its symlink loses venv selection.
    binary = python_binary.expanduser().absolute()
    if not binary.is_file():
        raise ValueError("dedicated Sia Python binary is missing")
    fixture_bytes = fixture.read_bytes()
    directory = run_directory.resolve()
    if directory.is_relative_to(checkout):
        raise ValueError("run directory must be outside the Sia checkout")
    directory.mkdir(parents=True, exist_ok=False)
    local = directory / "fixed_batch_fixture.py"
    local.write_bytes(fixture_bytes)
    cases = directory / "cases.json"
    cases.write_text(json.dumps(fixed_batch_inputs(), indent=2) + "\n")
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
        scope="native_sia_fixed_batch_goodput_speedup_components",
        protocol=PROTOCOL,
        upstream_commit=SIA_COMMIT,
        lock_sha256=hashlib.sha256(lock_bytes).hexdigest(),
        fixture_sha256=_digest(local),
        runner_sha256=_digest(Path(__file__)),
        cases_sha256=_digest(cases),
        command=command,
        source_before=before.model_dump(mode="json"),
        native_components_executed=False,
        full_scheduler_executed=False,
        mip_solver_executed=False,
        adapter_parity_verified=False,
        ready_for_paper_comparison=False,
        measured_learning_goodput=None,
        synthetic_model_inputs=True,
    )
    try:
        print(
            "Running native Sia fixed-batch/goodput components; no GPU or MIP solver.",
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
            raise RuntimeError("Sia fixture failed; inspect retained native.stderr")
        data = json.loads(output.read_bytes())
        rows = validate_batch_result(data)
        if Path(data["runtime"]["prefix"]).resolve() != binary.parent.parent.resolve():
            raise ValueError("native Python did not select the dedicated venv prefix")
        _imports(data, checkout)
        report.update(
            native_components_executed=True,
            hand_computed_oracles_passed=True,
            case_count=len(rows),
            runtime=data["runtime"],
            cases=rows,
            eligible_case_count=sum(
                r["common_fixed_work_batch_eligible"] for r in rows
            ),
        )
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        after = verify_baseline_source(spec, checkout)
        report["source_after"] = after.model_dump(mode="json")
        report["success"] = bool(
            report.get("hand_computed_oracles_passed") and after.source_integrity_passed
        )
        report["evidence_sha256"] = {
            p.name: _digest(p)
            for p in (output, directory / "native.stdout", directory / "native.stderr")
            if p.exists()
        }
        (directory / "execution.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["success"]:
        raise ValueError("Sia source changed during native execution")
    return report
