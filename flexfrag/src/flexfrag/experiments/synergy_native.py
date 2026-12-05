"""Run pinned Synergy allocation/progress components against declared oracles."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from flexfrag.experiments.upstream_baselines import (
    BaselineSourceLock,
    verify_baseline_source,
)

SYNERGY_COMMIT = "1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c"
PROTOCOL = "synergy-allocation-progress-v1"


def _job(
    identifier: int = 0, cpu: int = 2, memory: int = 100, total: int = 20
) -> dict[str, int]:
    return dict(id=identifier, cpu=cpu, memory=memory, total_iterations=total)


def _allocate(
    job: int = 0, *, fair: bool = False, tune: bool = False, time: int = 5
) -> dict[str, Any]:
    return dict(operation="allocate", job_id=job, fair=fair, tune=tune, time_s=time)


def fixture_inputs() -> dict[str, Any]:
    """Fixed synthetic inputs: no measured profiles, fitting or policy rankings."""
    return dict(
        protocol=PROTOCOL,
        cases=[
            dict(
                case_id="proportional-fair",
                jobs=[_job()],
                actions=[_allocate(fair=True)],
            ),
            dict(case_id="demand-speedup", jobs=[_job()], actions=[_allocate()]),
            dict(
                case_id="tune-direct-fit", jobs=[_job()], actions=[_allocate(tune=True)]
            ),
            dict(
                case_id="own-fair-fallback",
                jobs=[_job(cpu=10)],
                actions=[_allocate(tune=True)],
            ),
            dict(
                case_id="peer-fair-reallocation",
                jobs=[_job(cpu=6), _job(1, 4, 200)],
                actions=[_allocate(tune=True), _allocate(1, tune=True)],
            ),
            dict(
                case_id="integer-round-floor",
                jobs=[_job()],
                actions=[_allocate(fair=True, time=1)],
            ),
            dict(
                case_id="completion-clipping",
                jobs=[_job(total=3)],
                actions=[_allocate()],
            ),
            dict(
                case_id="two-short-rounds",
                jobs=[_job()],
                actions=[
                    _allocate(fair=True, time=1),
                    dict(operation="release", job_id=0),
                    _allocate(fair=True, time=1),
                ],
            ),
        ],
    )


def _state(
    allocation: list[int],
    iterations: int,
    *,
    identifier: int = 0,
    speedup: int = 2,
    time: int = 5,
    total: int = 20,
) -> dict[str, Any]:
    remaining = 2 * (total - iterations)
    return dict(
        id=identifier,
        allocation=allocation,
        iterations=iterations,
        attained_time_s=time,
        speedup=speedup,
        finished=iterations >= total,
        remaining_fair_s=remaining,
        remaining_speedup_s=remaining / speedup,
    )


def declared_oracles() -> dict[str, list[dict[str, Any]]]:
    """Hand-calculated reservations and integer progress, independent of upstream."""
    fair = [1, 4, 200, 100, 0]
    demand = [1, 2, 100, 50, 0]

    def snapshot(jobs: list[dict[str, Any]], free: list[int]) -> dict[str, Any]:
        return dict(jobs=jobs, available=free)

    fair_free = [1, 4, 200, 100, 40]
    demand_free = [1, 6, 300, 150, 40]
    return {
        "proportional-fair": [snapshot([_state(fair, 2)], fair_free)],
        "demand-speedup": [snapshot([_state(demand, 5)], demand_free)],
        "tune-direct-fit": [snapshot([_state(demand, 5)], demand_free)],
        "own-fair-fallback": [snapshot([_state(fair, 2, speedup=1)], fair_free)],
        "peer-fair-reallocation": [
            snapshot(
                [
                    _state([1, 6, 100, 50, 0], 5),
                    _state([0, 0, 0, 0, 0], 0, identifier=1, time=0),
                ],
                [1, 2, 300, 150, 40],
            ),
            snapshot(
                [
                    _state(fair, 2, speedup=1),
                    _state([1, 4, 200, 50, 0], 5, identifier=1),
                ],
                [0, 0, 0, 50, 40],
            ),
        ],
        "integer-round-floor": [snapshot([_state(fair, 0, time=1)], fair_free)],
        "completion-clipping": [snapshot([_state(demand, 3, total=3)], demand_free)],
        "two-short-rounds": [
            snapshot([_state(fair, 0, time=1)], fair_free),
            snapshot([_state([0, 0, 0, 0, 0], 0, time=1)], [2, 8, 400, 200, 40]),
            snapshot([_state(fair, 0, time=2)], fair_free),
        ],
    }


def validate_native_result(data: dict[str, Any]) -> list[dict[str, Any]]:
    if data.get("protocol") != PROTOCOL:
        raise ValueError("unexpected Synergy fixture protocol")
    rows = data.get("cases")
    expected = declared_oracles()
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("native Synergy fixture case count mismatch")
    observed = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"case_id", "states"}:
            raise ValueError("malformed native Synergy case")
        key = row["case_id"]
        if not isinstance(key, str) or key not in expected or key in observed:
            raise ValueError("duplicate or unexpected native Synergy case")
        observed[key] = row["states"]

    # Compare canonical JSON to reject booleans masquerading as numbers while
    # permitting the upstream's exact integer-valued float reservations.
    def canonical(value: Any) -> Any:
        if type(value) is float and value.is_integer():
            return int(value)
        if isinstance(value, list):
            return [canonical(item) for item in value]
        if isinstance(value, dict):
            return {key: canonical(item) for key, item in value.items()}
        return value

    if json.dumps(canonical(observed), sort_keys=True, allow_nan=False) != json.dumps(
        canonical(expected), sort_keys=True, allow_nan=False
    ):
        raise ValueError("native Synergy allocation/progress differs from oracles")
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
        raise ValueError("unexpected native fixture runtime/compatibility controls")
    return list(rows)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_imports(data: dict[str, Any], checkout: Path) -> None:
    modules = data["runtime"].get("native_modules")
    if not isinstance(modules, dict) or not {
        "resources.cluster",
        "resources.server",
        "resources.gpu",
        "jobs.job",
        "helpers.utils",
        "resources.rack",
        "resources.server_config",
    }.issubset(modules):
        raise ValueError("missing original native modules")
    for record in modules.values():
        relative = record["path"]
        path = checkout / relative
        if (
            not isinstance(relative, str)
            or not relative.startswith("simulator/")
            or not relative.endswith(".py")
            or not path.resolve().is_relative_to(checkout)
            or any(p.is_symlink() for p in (path, *path.parents) if p != checkout)
        ):
            raise ValueError("invalid imported native module path")
        committed = subprocess.check_output(
            ["git", "-C", str(checkout), "show", f"{SYNERGY_COMMIT}:{relative}"],
            timeout=30,
        )
        if record["sha256"] != hashlib.sha256(committed).hexdigest() or (
            _digest(path) != record["sha256"]
        ):
            raise ValueError("imported native module differs from pinned source")


def run_synergy_fixture(
    lock_path: Path,
    checkout: Path,
    fixture: Path,
    run_directory: Path,
    *,
    timeout_s: int = 120,
) -> dict[str, Any]:
    lock_bytes = lock_path.read_bytes()
    lock = BaselineSourceLock.model_validate_json(lock_bytes)
    spec = next(item for item in lock.baselines if item.baseline_id == "synergy")
    if spec.commit != SYNERGY_COMMIT:
        raise ValueError("fixture requires the reviewed Synergy commit")
    checkout = checkout.resolve(strict=True)
    before = verify_baseline_source(spec, checkout)
    if not before.source_integrity_passed:
        raise ValueError("Synergy source audit failed: " + "; ".join(before.errors))
    if sys.version_info[:2] != (3, 10):
        raise ValueError("native Synergy fixture requires Python 3.10")
    fixture_bytes = fixture.read_bytes()
    directory = run_directory.resolve()
    if directory.is_relative_to(checkout):
        raise ValueError("run directory must be outside the upstream checkout")
    directory.mkdir(parents=True, exist_ok=False)
    local_fixture = directory / "allocation_fixture.py"
    local_fixture.write_bytes(fixture_bytes)
    cases = directory / "cases.json"
    cases.write_text(json.dumps(fixture_inputs(), indent=2) + "\n")
    oracles = directory / "oracles.json"
    oracles.write_text(json.dumps(declared_oracles(), indent=2) + "\n")
    output = directory / "native-results.json"
    command = [
        sys.executable,
        "-I",
        "-B",
        str(local_fixture),
        "--checkout",
        str(checkout),
        "--cases",
        str(cases),
        "--output",
        str(output),
    ]
    report: dict[str, Any] = dict(
        success=False,
        protocol=PROTOCOL,
        scope="native_synergy_cluster_job_components_with_compatibility_controls",
        upstream_commit=spec.commit,
        lock_sha256=hashlib.sha256(lock_bytes).hexdigest(),
        fixture_sha256=_digest(local_fixture),
        runner_sha256=_digest(Path(__file__)),
        cases_sha256=_digest(cases),
        oracles_sha256=_digest(oracles),
        command=command,
        source_before=before.model_dump(mode="json"),
        native_components_executed=False,
        full_scheduler_executed=False,
        flexfrag_adapter_parity_verified=False,
        ready_for_comparison=False,
        synthetic_speedup_input=2,
        learning_goodput=None,
    )
    try:
        print(
            "Running native Synergy allocation/progress components; no GPU.", flush=True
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
            raise RuntimeError("native Synergy fixture failed; inspect native.stderr")
        data = json.loads(output.read_text())
        rows = validate_native_result(data)
        _verify_imports(data, checkout)
        report.update(
            native_components_executed=True,
            hand_computed_oracles_passed=True,
            case_count=len(rows),
            snapshot_count=sum(len(row["states"]) for row in rows),
            runtime=data["runtime"],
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
            path.name: _digest(path)
            for path in (
                output,
                directory / "native.stdout",
                directory / "native.stderr",
            )
            if path.exists()
        }
        (directory / "execution.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["success"]:
        raise ValueError("Synergy checkout changed during native execution")
    return report
