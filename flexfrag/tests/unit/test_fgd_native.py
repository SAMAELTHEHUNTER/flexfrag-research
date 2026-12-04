from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from flexfrag.experiments.fgd_native import (
    MARKER,
    ORACLES,
    parse_fgd_fixture,
    run_fgd_fixture,
)
from flexfrag.experiments.upstream_baselines import BaselineSourceCheck

PACKAGE = "github.com/hkust-adsl/kubernetes-scheduler-simulator/pkg/simulator/plugin"
TEST = "TestFlexFragFGDNative"
LOCK = Path(__file__).resolve().parents[3] / "setup/upstream-baselines.lock.json"


def records() -> list[dict[str, Any]]:
    rows = [
        dict(case_id=key, score=value[0], gpu_ids=value[1])
        for key, value in ORACLES.items()
    ]
    return [
        dict(
            Package=PACKAGE,
            Test=TEST,
            Action="output",
            Output=MARKER + json.dumps(rows) + "\n",
        ),
        dict(Package=PACKAGE, Test=TEST, Action="pass"),
        dict(Package=PACKAGE, Action="pass"),
    ]


def encode(values: list[dict[str, Any]]) -> str:
    return "\n".join(json.dumps(value) for value in values)


def test_complete_native_result_matches_all_declared_oracles() -> None:
    rows = parse_fgd_fixture(encode(records()))
    assert len(rows) == 8
    assert {r["case_id"]: (r["score"], r["gpu_ids"]) for r in rows} == ORACLES


def test_go_output_chunks_can_split_marker_and_json() -> None:
    original = records()
    line = original[0]["Output"]
    chunks = [
        dict(
            Package=PACKAGE, Test=TEST, Action="output", Output=line[index : index + 13]
        )
        for index in range(0, len(line), 13)
    ]
    assert len(parse_fgd_fixture(encode(chunks + original[1:]))) == 8


@pytest.mark.parametrize(
    "fault",
    [
        "test_failed",
        "package_failed",
        "missing_case",
        "duplicate_case",
        "score",
        "device",
        "other_package",
        "duplicate_marker",
        "malformed_row",
    ],
)
def test_incomplete_or_wrong_native_results_are_rejected(fault: str) -> None:
    value = records()
    rows = json.loads(value[0]["Output"][len(MARKER) :])
    if fault == "test_failed":
        value[1]["Action"] = "fail"
    elif fault == "package_failed":
        value[2]["Action"] = "fail"
    elif fault == "other_package":
        for item in value:
            item["Package"] = "unrelated/package"
    elif fault == "duplicate_marker":
        value.insert(1, dict(value[0]))
    else:
        if fault == "missing_case":
            rows.pop()
        elif fault == "duplicate_case":
            rows[-1] = rows[0]
        elif fault == "score":
            rows[0]["score"] += 1
        elif fault == "device":
            rows[0]["gpu_ids"] = "99"
        else:
            rows[0] = {}
        value[0]["Output"] = MARKER + json.dumps(rows) + "\n"
    with pytest.raises(ValueError):
        parse_fgd_fixture(encode(value))


def test_failed_source_preflight_starts_no_compiler_and_creates_no_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failed(*args: Any) -> BaselineSourceCheck:
        return BaselineSourceCheck(
            baseline_id="fgd",
            expected_commit="0" * 40,
            verified_file_count=0,
            source_integrity_passed=False,
            errors=("modified source",),
        )

    monkeypatch.setattr(
        "flexfrag.experiments.fgd_native.verify_baseline_source", failed
    )
    destination = tmp_path / "not-created"
    with pytest.raises(ValueError, match="source audit failed"):
        run_fgd_fixture(
            LOCK, tmp_path, tmp_path / "fixture", tmp_path / "missing-go", destination
        )
    assert not destination.exists()
