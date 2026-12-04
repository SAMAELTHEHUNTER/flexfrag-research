"""Synthetic log envelopes test the evidence reader; native execution is separate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from flexfrag.experiments.fgd_native import FGD_COMMIT, GO_VERSION, MARKER
from flexfrag.experiments.fgd_parity import verify_fgd_parity

PACKAGE = "github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/simulator/plugin"


def encoded(data: Any) -> bytes:
    return json.dumps(data).encode()


@pytest.fixture
def evidence(tmp_path: Path) -> tuple[Path, Path]:
    fixture = tmp_path / "fixture.go"
    fixture.write_text("synthetic fixture bytes")
    cases = [
        ("preserve-large-slot", [500, 1000], 4000, 250, 1, 50, "1", 0),
        ("consume-unusable-fragment", [250, 1000], 4000, 250, 1, 56, "0", 250),
        ("equal-score-first-device", [1000, 1000], 4000, 250, 1, 50, "0", 0),
        ("cpu-exhaustion", [1000, 500], 1000, 250, 1, 22, "0", 0),
        ("cpu-headroom", [1000, 500], 4000, 250, 1, 50, "0", 0),
        ("exclusive-two-devices", [500, 1000, 1000], 4000, 1000, 2, 50, "1-2", 0),
        ("candidate-small-slot", [500], 4000, 250, 1, 43, "0", 0),
        ("candidate-large-slot", [1000], 4000, 250, 1, 50, "0", 0),
    ]
    rows = [
        dict(
            case_id=k,
            free_gpu_milli=f,
            free_cpu_milli=c,
            request_gpu_milli=g,
            replicas=r,
            score=s,
            gpu_ids=ids,
            fragmentation_before_milli=before,
        )
        for k, f, c, g, r, s, ids, before in cases
    ]
    output = MARKER + json.dumps(rows) + "\n"
    logs = [
        dict(
            Package=PACKAGE,
            Test="TestFlexFragFGDNative",
            Action="output",
            Output=output,
        ),
        dict(Package=PACKAGE, Test="TestFlexFragFGDNative", Action="pass"),
        dict(Package=PACKAGE, Action="pass"),
    ]
    (tmp_path / "go-test.jsonl").write_text("\n".join(json.dumps(r) for r in logs))
    (tmp_path / "go-test.stderr").write_text("")
    source = dict(
        source_integrity_passed=True,
        expected_commit=FGD_COMMIT,
        observed_commit=FGD_COMMIT,
    )
    report = dict(
        success=True,
        scope="native_fgd_score_helper_fixture",
        native_score_helper_executed=True,
        upstream_commit=FGD_COMMIT,
        go_version=GO_VERSION,
        cases=rows,
        source_before=source,
        source_after=source,
        fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
        log_sha256={
            name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
            for name in ("go-test.jsonl", "go-test.stderr")
        },
    )
    (tmp_path / "execution.json").write_bytes(encoded(report))
    return tmp_path, fixture


def test_score_device_parity_is_explicitly_bounded(evidence: tuple[Path, Path]) -> None:
    report = verify_fgd_parity(*evidence)
    assert report["case_count"] == 8
    assert report["native_component_parity_verified"]
    assert not report["full_scheduler_parity_verified"]
    assert not report["ready_for_paper_comparison"]


@pytest.mark.parametrize("fault", ["log", "fixture", "source", "failure", "cases"])
def test_tampered_or_incomplete_evidence_is_rejected(
    evidence: tuple[Path, Path], fault: str
) -> None:
    root, fixture = evidence
    raw = json.loads((root / "execution.json").read_bytes())
    if fault == "log":
        (root / "go-test.stderr").write_text("altered")
    elif fault == "fixture":
        fixture.write_text("altered")
    elif fault == "source":
        raw["source_after"]["observed_commit"] = "0" * 40
    elif fault == "failure":
        raw["success"] = False
    else:
        raw["cases"][0]["free_cpu_milli"] = 0
    (root / "execution.json").write_bytes(encoded(raw))
    with pytest.raises(ValueError):
        verify_fgd_parity(root, fixture)
