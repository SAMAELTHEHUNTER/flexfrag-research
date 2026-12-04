"""Execute a small upstream Go helper fixture without modifying its checkout."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from flexfrag.experiments.upstream_baselines import (
    BaselineSourceLock,
    verify_baseline_source,
)

FGD_COMMIT = "aceb78941f089eb7f9380c03c472e4c2e78cdbc9"
GO_VERSION = "go version go1.20.14 linux/amd64"
MARKER = "FLEXFRAG_FGD_FIXTURE_JSON:"
ORACLES = {
    "preserve-large-slot": (50, "1"),
    "consume-unusable-fragment": (56, "0"),
    "equal-score-first-device": (50, "0"),
    "cpu-exhaustion": (22, "0"),
    "cpu-headroom": (50, "0"),
    "exclusive-two-devices": (50, "1-2"),
    "candidate-small-slot": (43, "0"),
    "candidate-large-slot": (50, "0"),
}


def parse_fgd_fixture(output: str) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in output.splitlines() if line.strip()]
    package = (
        "github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/simulator/plugin"
    )
    records = [r for r in records if r.get("Package") == package]
    test_passed = any(
        r.get("Action") == "pass" and r.get("Test") == "TestFlexFragFGDNative"
        for r in records
    )
    package_passed = any(r.get("Action") == "pass" and "Test" not in r for r in records)
    # test2json may split one log line across multiple Output records.
    combined = "".join(
        r.get("Output", "") for r in records if r.get("Test") == "TestFlexFragFGDNative"
    )
    marked = [
        line.split(MARKER, 1)[1].strip()
        for line in combined.splitlines()
        if MARKER in line
    ]
    if not test_passed or not package_passed or len(marked) != 1:
        raise ValueError(
            "native Go fixture did not produce one complete passing result"
        )
    rows = json.loads(marked[0])
    if not isinstance(rows, list) or len(rows) != len(ORACLES):
        raise ValueError("native fixture case count mismatch")
    observed = {}
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("case_id"), str)
            or type(row.get("score")) is not int
            or not isinstance(row.get("gpu_ids"), str)
        ):
            raise ValueError("malformed native fixture row")
        key = row["case_id"]
        if key in observed or key not in ORACLES:
            raise ValueError("duplicate or unexpected native fixture case")
        observed[key] = (row["score"], row["gpu_ids"])
    if observed != ORACLES:
        raise ValueError("native score/device result differs from the declared oracles")
    return list(rows)


def run_fgd_fixture(
    lock_path: Path,
    checkout: Path,
    fixture: Path,
    go_binary: Path,
    run_directory: Path,
    *,
    timeout_s: int = 1200,
) -> dict[str, Any]:
    lock_bytes = lock_path.read_bytes()
    lock = BaselineSourceLock.model_validate_json(lock_bytes)
    spec = next(item for item in lock.baselines if item.baseline_id == "fgd")
    if spec.commit != FGD_COMMIT:
        raise ValueError("native fixture requires the reviewed ATC23 commit")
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
        [str(binary), "version"], text=True, env=environment, timeout=30
    ).strip()
    if version != GO_VERSION:
        raise ValueError("fixture requires " + GO_VERSION)
    fixture_bytes = fixture.read_bytes()
    directory = run_directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    local_fixture = directory / "flexfrag_native_fixture_test.go"
    local_fixture.write_bytes(fixture_bytes)
    overlay = directory / "overlay.json"
    overlay.write_text(
        json.dumps(
            {
                "Replace": {
                    str(
                        checkout.resolve()
                        / "pkg/simulator/plugin/flexfrag_native_fixture_test.go"
                    ): str(local_fixture)
                }
            }
        )
    )
    environment.update(
        GOCACHE=str(directory.parent / "fgd-go-build-cache"),
        GOPATH=str(directory / "go-path"),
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
        "^TestFlexFragFGDNative$",
        "-count=1",
        "-json",
        "./pkg/simulator/plugin",
    ]
    report: dict[str, Any] = dict(
        success=False,
        scope="native_fgd_score_helper_fixture",
        upstream_commit=spec.commit,
        lock_sha256=hashlib.sha256(lock_bytes).hexdigest(),
        go_version=version,
        fixture_sha256=hashlib.sha256(fixture_bytes).hexdigest(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        compiler_binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        command=command,
        network_dependency_fetch_enabled=False,
        native_score_helper_executed=False,
        native_kubernetes_scheduler_executed=False,
        flexfrag_adapter_parity_verified=False,
        ready_for_comparison=False,
        source_before=before.model_dump(mode="json"),
    )
    try:
        print(
            "Compiling/running native FGD with vendored dependencies; no GPU.",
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
        if result.returncode != 0:
            raise RuntimeError(
                "Go fixture failed; inspect retained go-test.stderr and go-test.jsonl"
            )
        rows = parse_fgd_fixture((directory / "go-test.jsonl").read_text())
        after = verify_baseline_source(spec, checkout)
        report["source_after"] = after.model_dump(mode="json")
        if not after.source_integrity_passed:
            raise ValueError("upstream source audit failed after native execution")
        report.update(
            success=True,
            native_score_helper_executed=True,
            hand_computed_oracles_passed=True,
            cases=rows,
        )
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["log_sha256"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (directory / "go-test.jsonl", directory / "go-test.stderr")
            if p.exists()
        }
        (directory / "execution.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
