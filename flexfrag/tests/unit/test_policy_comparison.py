import json
from pathlib import Path

import pytest

from flexfrag.cli.compare import main
from flexfrag.cli.experiment import load_scenario
from flexfrag.experiments import ComparisonSuite, run_comparison_suite

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def test_suite_preserves_inputs_and_computes_paired_differences() -> None:
    scenarios = (
        load_scenario(EXAMPLES / "tiny-gpu.yaml"),
        load_scenario(EXAMPLES / "heterogeneous-two-jobs.yaml"),
    )
    suite = run_comparison_suite(
        scenarios, ("fifo", "reference", "noop"), baseline_policy="fifo"
    )
    assert [case.scenario.scenario_id for case in suite.scenarios] == [
        "tiny-gpu", "heterogeneous-two-jobs",
    ]
    tiny = suite.scenarios[0]
    assert tiny.scenario == scenarios[0]
    assert [result.policy_name for result in tiny.results] == [
        "fifo", "reference", "noop",
    ]
    assert all(result.horizon_s == 20.0 for result in tiny.results)
    assert tiny.deltas[0].policy_name == "reference"
    assert tiny.deltas[0].estimated_goodput_samples_delta == 0.0
    assert tiny.deltas[0].mean_jct_s_delta == 0.0
    assert tiny.deltas[1].policy_name == "noop"
    assert tiny.deltas[1].estimated_goodput_samples_delta == -320.0
    assert tiny.deltas[1].completed_job_count_delta == -1
    assert tiny.deltas[1].mean_jct_s_delta is None
    assert ComparisonSuite.model_validate_json(suite.model_dump_json()) == suite


def test_suite_rejects_duplicate_or_missing_comparison_inputs() -> None:
    scenario = load_scenario(EXAMPLES / "tiny-gpu.yaml")
    with pytest.raises(ValueError, match="scenario IDs must be unique"):
        run_comparison_suite((scenario, scenario), ("fifo", "noop"))
    with pytest.raises(ValueError, match="policy names must be unique"):
        run_comparison_suite((scenario,), ("fifo", "fifo"))
    with pytest.raises(ValueError, match="baseline policy must be included"):
        run_comparison_suite((scenario,), ("reference",))


def test_cli_writes_self_contained_multi_scenario_json(tmp_path: Path) -> None:
    output = tmp_path / "comparison.json"
    assert main([
        str(EXAMPLES / "tiny-gpu.yaml"),
        str(EXAMPLES / "heterogeneous-two-jobs.yaml"),
        "--policies", "fifo", "noop",
        "--output", str(output),
    ]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    suite = ComparisonSuite.model_validate(payload)
    assert suite.policies == ("fifo", "noop")
    assert len(suite.scenarios) == 2
    assert suite.scenarios[0].deltas[0].estimated_goodput_samples_delta == -320
