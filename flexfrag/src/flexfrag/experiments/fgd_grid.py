"""Frozen deterministic component grid; not a training-performance holdout."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from itertools import product
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from flexfrag.contracts import ContractModel, Identifier
from flexfrag.experiments.fgd_native import FGD_COMMIT, GO_VERSION
from flexfrag.experiments.upstream_baselines import (
    BaselineSourceLock,
    verify_baseline_source,
)
from flexfrag.policies.fgd_score import (
    FGDNode,
    FGDRequest,
    FGDTarget,
    fragmentation_milli,
    score_fgd_node,
)

PROTOCOL = "fgd-component-grid-v1"
CASE_COUNT = 2000
MARKER = "FLEXFRAG_FGD_GRID_ROW:"
PACKAGE = "github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/simulator/plugin"
TEST = "TestFlexFragFGDGrid"


class FGDGridCase(ContractModel):
    case_id: Identifier
    history_id: Identifier
    node: FGDNode
    request: FGDRequest
    history: tuple[FGDTarget, ...] = Field(min_length=1)


class FGDGridObservation(ContractModel):
    case_id: Identifier
    eligible: bool = Field(strict=True)
    score: int | None = Field(default=None, ge=0, le=100, strict=True)
    gpu_ids: str | None = None
    fragmentation_before_milli: float = Field(ge=0, allow_inf_nan=False)
    fragmentation_after_milli: float | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )

    @model_validator(mode="after")
    def complete_result(self) -> FGDGridObservation:
        fields = (self.score, self.gpu_ids, self.fragmentation_after_milli)
        if self.eligible:
            if any(v is None for v in fields) or not self.gpu_ids:
                raise ValueError(
                    "eligible native case needs score, devices and after-fragmentation"
                )
        elif any(v is not None for v in fields):
            raise ValueError("ineligible native case must not claim a helper result")
        return self


def generate_fgd_grid() -> tuple[FGDGridCase, ...]:
    """Inputs depend only on this protocol, never on port/native score outputs."""
    patterns = (
        (1000,),
        (500,),
        (250, 1000),
        (500, 1000),
        (1000, 500),
        (1000, 1000),
        (0, 1000, 500),
        (249, 500, 751, 1000),
        (0, 0),
        (1000, 1000, 1000, 1000),
    )
    requests = (
        (1000, 250, 1, "T4"),
        (1000, 500, 1, "T4"),
        (1000, 1000, 1, "T4"),
        (2000, 1000, 2, "T4"),
        (1000, 250, 1, ""),
    )
    histories = (
        ((1000, 500, 1, "", 1.0),),
        ((1000, 250, 1, "", 0.25), (2000, 1000, 1, "T4", 0.75)),
        ((500, 500, 1, "T4", 0.5), (1000, 1000, 2, "V100", 0.5)),
        ((1000, 249, 1, "", 0.1), (3000, 751, 1, "", 0.2), (1000, 1000, 2, "T4", 0.7)),
    )
    cases: list[FGDGridCase] = []
    for free, cpu, gpu_type, request, history_index in product(
        patterns, (0, 999, 1000, 1999, 4000), ("T4", "V100"), requests, range(4)
    ):
        targets = tuple(
            FGDTarget(
                request=FGDRequest(
                    cpu_millicores=c, gpu_milli=g, replicas=r, gpu_type=t
                ),
                probability=p,
            )
            for c, g, r, t, p in histories[history_index]
        )
        cases.append(
            FGDGridCase(
                case_id=f"grid-{len(cases):04d}",
                history_id=f"history-{history_index}",
                node=FGDNode(
                    node_id="node",
                    gpu_type=gpu_type,
                    free_cpu_millicores=cpu,
                    free_gpu_milli=free,
                ),
                request=FGDRequest(
                    cpu_millicores=request[0],
                    gpu_milli=request[1],
                    replicas=request[2],
                    gpu_type=request[3],
                ),
                history=targets,
            )
        )
    return tuple(cases)


def grid_bytes(cases: tuple[FGDGridCase, ...]) -> bytes:
    return json.dumps(
        dict(protocol_id=PROTOCOL, cases=[c.model_dump(mode="json") for c in cases]),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def parse_grid_output(
    output: str, cases: tuple[FGDGridCase, ...]
) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in output.splitlines() if line.strip()]
    if not all(isinstance(r, dict) for r in records):
        raise ValueError("Go JSON records must be objects")
    records = [r for r in records if r.get("Package") == PACKAGE]
    if not any(
        r.get("Action") == "pass" and r.get("Test") == TEST for r in records
    ) or not any(r.get("Action") == "pass" and "Test" not in r for r in records):
        raise ValueError("native grid test/package did not pass")
    combined = "".join(r.get("Output", "") for r in records if r.get("Test") == TEST)
    rows = [
        json.loads(line.split(MARKER, 1)[1])
        for line in combined.splitlines()
        if MARKER in line
    ]
    rows = [
        FGDGridObservation.model_validate(row).model_dump(exclude={"schema_version"})
        for row in rows
    ]
    if [r.get("case_id") for r in rows] != [c.case_id for c in cases]:
        raise ValueError("native grid case IDs/order/count differ from frozen inputs")
    return rows


def compare_grid(
    cases: tuple[FGDGridCase, ...], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    rows = [
        FGDGridObservation.model_validate(row).model_dump(exclude={"schema_version"})
        for row in rows
    ]
    if len(cases) != len(rows) or [c.case_id for c in cases] != [
        r.get("case_id") for r in rows
    ]:
        raise ValueError("grid observations do not cover the planned case sequence")
    mismatches = []
    feasible = 0
    for case, native in zip(cases, rows, strict=True):
        predicted = score_fgd_node(case.node, case.request, case.history)
        before = fragmentation_milli(case.node, case.history)
        native_eligible = native.get("eligible")
        if type(native_eligible) is not bool:
            raise ValueError("native eligibility must be a boolean")
        feasible += native_eligible
        matches = native_eligible == (predicted is not None)
        matches = matches and math.isclose(
            before, native["fragmentation_before_milli"], rel_tol=1e-12, abs_tol=1e-9
        )
        if predicted is None:
            matches = matches and all(
                native.get(k) is None
                for k in ("score", "gpu_ids", "fragmentation_after_milli")
            )
        else:
            matches = matches and (
                type(native.get("score")) is int
                and predicted.score == native["score"]
                and "-".join(str(i) for i in predicted.gpu_indices) == native["gpu_ids"]
                and math.isclose(
                    predicted.fragmentation_after_milli,
                    native["fragmentation_after_milli"],
                    rel_tol=1e-12,
                    abs_tol=1e-9,
                )
            )
        if not matches:
            mismatches.append(
                dict(
                    case_id=case.case_id,
                    native=native,
                    port=predicted.model_dump(mode="json") if predicted else None,
                    port_fragmentation_before_milli=before,
                )
            )
    return dict(
        case_count=len(cases),
        eligible_case_count=feasible,
        ineligible_case_count=len(cases) - feasible,
        matched_case_count=len(cases) - len(mismatches),
        mismatch_count=len(mismatches),
        mismatches=mismatches,
    )


def run_fgd_grid(
    lock_path: Path,
    checkout: Path,
    fixture: Path,
    go_binary: Path,
    run_directory: Path,
    *,
    timeout_s: int = 1200,
) -> dict[str, Any]:
    lock_raw = lock_path.read_bytes()
    spec = next(
        s
        for s in BaselineSourceLock.model_validate_json(lock_raw).baselines
        if s.baseline_id == "fgd"
    )
    if spec.commit != FGD_COMMIT:
        raise ValueError("grid requires the reviewed ATC23 commit")
    before = verify_baseline_source(spec, checkout)
    if not before.source_integrity_passed:
        raise ValueError("FGD source audit failed: " + "; ".join(before.errors))
    binary = go_binary.expanduser().resolve(strict=True)
    environment = {
        **os.environ,
        "GOMAXPROCS": "2",
        "CGO_ENABLED": "0",
        "GOPROXY": "off",
        "GOSUMDB": "off",
        "GOWORK": "off",
        "GOENV": "off",
        "GOFLAGS": "",
        "GOOS": "linux",
        "GOARCH": "amd64",
        "GOROOT": str(binary.parent.parent),
    }
    version = subprocess.check_output(
        [str(binary), "version"], env=environment, text=True, timeout=30
    ).strip()
    if version != GO_VERSION:
        raise ValueError("grid requires " + GO_VERSION)
    cases = generate_fgd_grid()
    inputs = grid_bytes(cases)
    fixture_raw = fixture.read_bytes()
    directory = run_directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    # Persist the frozen complete input set BEFORE any native or port evaluation.
    (directory / "cases.json").write_bytes(inputs)
    local = directory / "flexfrag_grid_test.go"
    local.write_bytes(fixture_raw)
    overlay = directory / "overlay.json"
    overlay.write_text(
        json.dumps(
            {
                "Replace": {
                    str(
                        checkout.resolve()
                        / "pkg/simulator/plugin/flexfrag_grid_test.go"
                    ): str(local)
                }
            }
        )
    )
    environment.update(
        GOCACHE=str(directory.parent / "fgd-go-build-cache"),
        GOPATH=str(directory / "go-path"),
        FLEXFRAG_FGD_GRID_INPUT=str(directory / "cases.json"),
    )
    command = [
        str(binary),
        "test",
        "-overlay",
        str(overlay),
        "-mod=vendor",
        "-p=1",
        "-vet=off",
        "-run",
        "^TestFlexFragFGDGrid$",
        "-count=1",
        "-json",
        "./pkg/simulator/plugin",
    ]
    report: dict[str, Any] = dict(
        success=False,
        scope=PROTOCOL,
        upstream_commit=spec.commit,
        go_version=version,
        lock_sha256=hashlib.sha256(lock_raw).hexdigest(),
        cases_sha256=hashlib.sha256(inputs).hexdigest(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        score_port_sha256=hashlib.sha256(
            Path(__file__).parents[1].joinpath("policies/fgd_score.py").read_bytes()
        ).hexdigest(),
        fixture_sha256=hashlib.sha256(fixture_raw).hexdigest(),
        compiler_binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        case_generation_depends_on_native_results=False,
        network_dependency_fetch_enabled=False,
        full_scheduler_parity_verified=False,
        ready_for_paper_comparison=False,
        command=command,
        source_before=before.model_dump(mode="json"),
    )
    try:
        print(
            f"Frozen grid: {len(cases)} cases; running native Go helper, no GPU.",
            flush=True,
        )
        with (
            (directory / "go-test.jsonl").open("w") as output,
            (directory / "go-test.stderr").open("w") as errors,
        ):
            result = subprocess.run(
                command,
                cwd=checkout.resolve(),
                env=environment,
                stdout=output,
                stderr=errors,
                timeout=timeout_s,
            )
        report["returncode"] = result.returncode
        if result.returncode:
            raise RuntimeError("native grid failed; inspect retained go-test logs")
        if (
            directory / "cases.json"
        ).read_bytes() != inputs or local.read_bytes() != fixture_raw:
            raise ValueError(
                "frozen grid inputs or overlay fixture changed during native execution"
            )
        rows = parse_grid_output((directory / "go-test.jsonl").read_text(), cases)
        (directory / "native-results.json").write_text(
            json.dumps(rows, indent=2) + "\n"
        )
        after = verify_baseline_source(spec, checkout)
        report["source_after"] = after.model_dump(mode="json")
        if not after.source_integrity_passed:
            raise ValueError("FGD source audit failed after grid execution")
        comparison = compare_grid(cases, rows)
        (directory / "parity.json").write_text(json.dumps(comparison, indent=2) + "\n")
        report.update({k: v for k, v in comparison.items() if k != "mismatches"})
        report["native_helper_executed_case_count"] = comparison["eligible_case_count"]
        report["success"] = comparison["mismatch_count"] == 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["artifact_sha256"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                directory / name
                for name in (
                    "cases.json",
                    "go-test.jsonl",
                    "go-test.stderr",
                    "native-results.json",
                    "parity.json",
                    "flexfrag_grid_test.go",
                    "overlay.json",
                )
            )
            if p.exists()
        }
        (directory / "execution.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
