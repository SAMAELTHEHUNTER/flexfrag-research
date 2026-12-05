"""Frozen inputs and independently specified small log envelopes; no Go in pytest."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from flexfrag.cli.probe_fgd_grid import main
from flexfrag.experiments.fgd_grid import (
    CASE_COUNT,
    MARKER,
    PACKAGE,
    TEST,
    FGDGridCase,
    FGDGridObservation,
    compare_grid,
    generate_fgd_grid,
    grid_bytes,
    parse_grid_output,
    run_fgd_grid,
)
from flexfrag.experiments.upstream_baselines import BaselineSourceCheck
from flexfrag.policies.fgd_score import FGDNode, FGDRequest, FGDTarget

LOCK = Path(__file__).resolve().parents[3] / "setup/upstream-baselines.lock.json"


def samples() -> tuple[tuple[FGDGridCase, ...], list[dict[str, Any]]]:
    history = (
        FGDTarget(
            request=FGDRequest(cpu_millicores=1000, gpu_milli=500, replicas=1),
            probability=1,
        ),
    )
    request = FGDRequest(cpu_millicores=1000, gpu_milli=250, replicas=1, gpu_type="T4")
    cases = tuple(
        FGDGridCase(
            case_id=key,
            history_id="single",
            node=FGDNode(
                node_id=key,
                free_cpu_millicores=cpu,
                free_gpu_milli=(1000,),
                gpu_type="T4",
            ),
            request=request,
            history=history,
        )
        for key, cpu in (("fits", 4000), ("cpu-short", 999))
    )
    # These are hand-computed, not emitted by the score port under test.
    rows = [
        dict(
            case_id="fits",
            eligible=True,
            score=50,
            gpu_ids="0",
            fragmentation_before_milli=0,
            fragmentation_after_milli=0,
        ),
        dict(
            case_id="cpu-short",
            eligible=False,
            score=None,
            gpu_ids=None,
            fragmentation_before_milli=1000,
            fragmentation_after_milli=None,
        ),
    ]
    return cases, rows


def envelope(rows: list[dict[str, Any]], *, split: bool = False) -> str:
    text = "".join("file.go:10: " + MARKER + json.dumps(row) + "\n" for row in rows)
    chunks = [text[i : i + 11] for i in range(0, len(text), 11)] if split else [text]
    records = [
        dict(Package=PACKAGE, Test=TEST, Action="output", Output=chunk)
        for chunk in chunks
    ]
    records += [
        dict(Package=PACKAGE, Test=TEST, Action="pass"),
        dict(Package=PACKAGE, Action="pass"),
    ]
    return "\n".join(json.dumps(r) for r in records)


def test_frozen_protocol_is_deterministic_complete_and_byte_pinned() -> None:
    cases = generate_fgd_grid()
    assert len(cases) == CASE_COUNT == 2000
    assert len({c.case_id for c in cases}) == 2000
    assert Counter(c.history_id for c in cases) == {
        f"history-{i}": 500 for i in range(4)
    }
    assert grid_bytes(cases) == grid_bytes(generate_fgd_grid())
    assert (
        hashlib.sha256(grid_bytes(cases)).hexdigest()
        == "41c6517106aea3083bdb3d6b18c9b03e28d2103568d1cda2a592596ba6e5b128"
    )
    assert {c.node.gpu_type for c in cases} == {"T4", "V100"}
    assert {c.request.replicas for c in cases} == {1, 2}


def test_input_generation_does_not_evaluate_the_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("case selection must not depend on score results")

    monkeypatch.setattr("flexfrag.experiments.fgd_grid.score_fgd_node", forbidden)
    assert len(generate_fgd_grid()) == 2000


@pytest.mark.parametrize("split", [False, True])
def test_chunked_native_lines_and_preconditions_reconcile(split: bool) -> None:
    cases, rows = samples()
    parsed = parse_grid_output(envelope(rows, split=split), cases)
    result = compare_grid(cases, parsed)
    assert result["matched_case_count"] == 2
    assert result["eligible_case_count"] == result["ineligible_case_count"] == 1
    assert result["mismatch_count"] == 0


@pytest.mark.parametrize(
    "fault", ["missing", "duplicate", "reordered", "package_failed", "test_failed"]
)
def test_partial_or_misordered_go_results_are_rejected(fault: str) -> None:
    cases, rows = samples()
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows[1] = rows[0]
    elif fault == "reordered":
        rows.reverse()
    output = envelope(rows)
    if fault == "package_failed":
        records = [json.loads(line) for line in output.splitlines()]
        records[-1]["Action"] = "fail"
        output = "\n".join(json.dumps(r) for r in records)
    elif fault == "test_failed":
        records = [json.loads(line) for line in output.splitlines()]
        records[-2]["Action"] = "fail"
        output = "\n".join(json.dumps(r) for r in records)
    with pytest.raises(ValueError):
        parse_grid_output(output, cases)


@pytest.mark.parametrize(
    "field",
    ["score", "gpu_ids", "fragmentation_before_milli", "fragmentation_after_milli"],
)
def test_mismatch_is_retained_and_not_reported_as_success(field: str) -> None:
    cases, rows = samples()
    rows[0][field] = "1" if field == "gpu_ids" else 49
    result = compare_grid(cases, rows)
    assert result["mismatch_count"] == 1
    assert result["mismatches"][0]["case_id"] == "fits"


def test_native_ineligible_case_cannot_claim_a_score() -> None:
    _, rows = samples()
    rows[1]["score"] = 0
    with pytest.raises(ValidationError, match="ineligible"):
        FGDGridObservation.model_validate(rows[1])


def test_source_preflight_failure_creates_no_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failed(*args: Any) -> BaselineSourceCheck:
        return BaselineSourceCheck(
            baseline_id="fgd",
            expected_commit="0" * 40,
            source_integrity_passed=False,
            verified_file_count=0,
            errors=("modified",),
        )

    monkeypatch.setattr("flexfrag.experiments.fgd_grid.verify_baseline_source", failed)
    destination = tmp_path / "not-created"
    with pytest.raises(ValueError, match="source audit failed"):
        run_fgd_grid(LOCK, tmp_path, tmp_path / "fixture", tmp_path / "go", destination)
    assert not destination.exists()


def test_cli_returns_failure_for_mismatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def mismatch(*args: Any) -> dict[str, Any]:
        return dict(
            success=False,
            matched_case_count=1999,
            case_count=2000,
            mismatch_count=1,
            eligible_case_count=536,
            ineligible_case_count=1464,
        )

    monkeypatch.setattr("flexfrag.cli.probe_fgd_grid.run_fgd_grid", mismatch)
    assert (
        main(
            [
                "--lock",
                "lock",
                "--checkout",
                "checkout",
                "--fixture",
                "fixture",
                "--go-binary",
                "go",
                "--run-directory",
                str(tmp_path / "run"),
            ]
        )
        == 1
    )
