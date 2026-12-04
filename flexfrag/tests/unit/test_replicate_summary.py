import json
import math
from pathlib import Path

import pytest

from flexfrag.cli.experiment import load_scenario
from flexfrag.cli.replicates import main
from flexfrag.experiments import (
    ComparisonSuite,
    ExperimentScenario,
    ReplicateSummary,
    run_comparison_suite,
    summarize_replicates,
)

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "tiny-gpu.yaml"


def repeated_suite() -> ComparisonSuite:
    first = load_scenario(EXAMPLE)
    second_values = first.model_dump()
    second_values["scenario_id"] = "tiny-repeat-2"
    second_values["submissions"][0]["job"]["job_id"] = "repeat-job"
    second_values["submissions"][0]["job"]["configurations"][0][
        "predicted_goodput_samples_per_second"
    ] = 24.0
    second = ExperimentScenario.model_validate(second_values)
    return run_comparison_suite((first, second), ("fifo", "reference", "noop"))


def test_empirical_paired_spread_and_missing_jct() -> None:
    suite = repeated_suite()
    summary = summarize_replicates(suite, ("tiny-gpu", "tiny-repeat-2"))
    assert summary.baseline_policy == "fifo"
    assert [item.policy_name for item in summary.policies] == ["reference", "noop"]
    noop = summary.policies[1]
    spread = noop.estimated_goodput_samples_delta
    assert spread is not None
    assert spread.count == 2
    assert spread.mean == -280.0
    assert spread.sample_std == pytest.approx(math.sqrt(3200))
    assert spread.minimum == -320.0
    assert spread.maximum == -240.0
    assert noop.completed_job_count_delta.mean == -1.0
    assert noop.mean_jct_s_delta is None
    reference = summary.policies[0]
    assert reference.mean_jct_s_delta is not None
    assert reference.mean_jct_s_delta.sample_std == 0.0
    assert ReplicateSummary.model_validate_json(summary.model_dump_json()) == summary


def test_replicates_require_explicit_comparable_inputs() -> None:
    suite = repeated_suite()
    with pytest.raises(ValueError, match="at least two distinct"):
        summarize_replicates(suite, ("tiny-gpu", "tiny-gpu"))
    with pytest.raises(ValueError, match="unknown replicate scenario"):
        summarize_replicates(suite, ("tiny-gpu", "missing"))

    changed = suite.scenarios[1].scenario.model_dump()
    changed["horizon_s"] = 30.0
    other = ExperimentScenario.model_validate(changed)
    mismatched = run_comparison_suite(
        (suite.scenarios[0].scenario, other), ("fifo", "noop")
    )
    with pytest.raises(ValueError, match="same cluster, time horizon"):
        summarize_replicates(mismatched, ("tiny-gpu", "tiny-repeat-2"))


def test_replicate_cli_reads_comparison_and_writes_summary(
    tmp_path: Path,
) -> None:
    comparison = tmp_path / "comparison.json"
    comparison.write_text(repeated_suite().model_dump_json(), encoding="utf-8")
    output = tmp_path / "reports" / "spread.json"
    assert (
        main(
            [
                str(comparison),
                "--scenario-ids",
                "tiny-gpu",
                "tiny-repeat-2",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert ReplicateSummary.model_validate(payload).scenario_ids == (
        "tiny-gpu",
        "tiny-repeat-2",
    )
