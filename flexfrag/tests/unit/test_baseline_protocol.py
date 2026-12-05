from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

import flexfrag.experiments.baseline_protocol as module
from flexfrag.experiments.baseline_protocol import (
    BaselineProtocol,
    digest,
    execute_protocol,
)

ROOT = Path(__file__).resolve().parents[2]
Workspace = tuple[Path, Path, Path]
LOCK = ROOT.parent / "setup/baseline-protocol.lock.json"


@pytest.fixture
def workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "repo/flexfrag"
    shutil.copytree(
        ROOT / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copytree(ROOT / "examples", root / "examples")
    (root.parent / "setup").mkdir()
    shutil.copyfile(
        ROOT.parent / "setup/upstream-baselines.lock.json",
        root.parent / "setup/upstream-baselines.lock.json",
    )
    lock = root.parent / "setup/baseline-protocol.lock.json"
    shutil.copyfile(LOCK, lock)
    return root, lock, tmp_path / "output"


def test_frozen_protocol_runs_separate_identical_input_comparisons(
    workspace: Workspace,
) -> None:
    root, lock, output = workspace
    report = execute_protocol(lock, root, output)
    assert report["required_policy_runs"] == 42
    assert report["expected_cross_domain_rejections"] == 12
    assert report["aggregation"] is None and report["overall_ranking"] is None
    assert not report["paper_benchmark_ready"]
    assert not report["native_evidence_revalidated"]
    cases = json.loads((output / "report.json").read_text())["cases"]
    assert len(cases) == 6
    for case in cases:
        suite = json.loads((output / case["comparison"]).read_text())
        assert len(suite["scenarios"]) == 1
        assert suite["baseline_policy"] == "fifo"
        assert suite["policies"] == list(module.CONTROLS) + [case["adapter"]]
        assert digest(output / case["comparison"]) == case["comparison_sha256"]
        comparison = suite["scenarios"][0]
        for result in comparison["results"]:
            accounting = result["fixed_work_accounting"]
            assert accounting["observed_processed_samples"] + accounting[
                "remaining_processed_samples"
            ] == pytest.approx(accounting["target_processed_samples"])
            assert result["time_weighted_metrics"]["estimated_goodput_samples"] is None
        assert len(case["excluded_adapter_probes"]) == 2
        assert all(
            p["status"] == "expected_rejection" for p in case["excluded_adapter_probes"]
        )
    sia = json.loads((output / "sia-rigid-fixed-work-queue-truncated.json").read_text())
    comparison = sia["scenarios"][0]
    result = next(
        r for r in comparison["results"] if r["policy_name"] == "sia_rigid_adapter"
    )
    assert result["fixed_work_accounting"]["observed_processed_samples"] == 264
    assert result["fixed_work_accounting"]["remaining_processed_samples"] == 104
    delta = next(
        d for d in comparison["deltas"] if d["policy_name"] == "sia_rigid_adapter"
    )
    assert delta["mean_jct_s_delta"] is None  # completed job IDs differ from FIFO
    with pytest.raises(FileExistsError):
        execute_protocol(lock, root, output)


@pytest.mark.parametrize(
    "target,match",
    [
        ("src/flexfrag/policies/sia_rigid_core.py", "source digest"),
        ("../setup/upstream-baselines.lock.json", "upstream source lock"),
        ("examples/sia-rigid-fixed-work-queue-truncated.yaml", "scenario digest"),
    ],
)
def test_all_preflight_inputs_are_checked_before_any_outputs(
    workspace: Workspace,
    target: str,
    match: str,
) -> None:
    root, lock, output = workspace
    path = root / target
    path.write_text(path.read_text() + "\n# changed\n")
    with pytest.raises(ValueError, match=match):
        execute_protocol(lock, root, output)
    assert not output.exists()


@pytest.mark.parametrize(
    "change", ["duplicate", "missing", "traversal", "adapter", "ranking", "measured"]
)
def test_protocol_cannot_silently_change_membership_or_claims(change: str) -> None:
    data = json.loads(LOCK.read_text())
    if change == "duplicate":
        data["cases"].append(data["cases"][0])
    elif change == "missing":
        data["cases"].pop()
    elif change == "traversal":
        data["cases"][0]["scenario"] = "../outside.yaml"
    elif change == "adapter":
        data["cases"][0]["adapter"] = "synergy_tune_adapter"
    elif change == "ranking":
        data["aggregation"] = "mean_speedup"
    else:
        data["evidence_class"] = "physical_measurements"
    with pytest.raises(ValidationError):
        BaselineProtocol.model_validate(data)


def test_unexpected_exclusion_failure_is_not_counted_as_supported_rejection(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, lock, output = workspace

    def fail(*args: object, **kwargs: object) -> None:
        raise ValueError("unrelated regression")

    monkeypatch.setattr(module, "run_scenario", fail)
    with pytest.raises(ValueError, match="unexpected exclusion error"):
        execute_protocol(lock, root, output)
    assert not (output / "report.json").exists()


def test_new_cross_domain_acceptance_requires_protocol_review(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, lock, output = workspace
    monkeypatch.setattr(module, "run_scenario", lambda *args: None)
    with pytest.raises(ValueError, match="unexpected cross-domain acceptance"):
        execute_protocol(lock, root, output)
    assert not (output / "report.json").exists()


def test_required_policy_error_is_fatal_not_an_exclusion(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, lock, output = workspace

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("solver unavailable")

    monkeypatch.setattr(module, "run_comparison_suite", fail)
    with pytest.raises(RuntimeError, match="solver unavailable"):
        execute_protocol(lock, root, output)
    assert not (output / "report.json").exists()
