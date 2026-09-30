import json
from pathlib import Path

import pytest

from flexfrag.cli.experiment import load_scenario, main
from flexfrag.experiments import (
    ExperimentResult,
    ExperimentScenario,
    run_scenario,
)


def test_cli_runs_same_yaml_scenario_with_both_policies(
    tmp_path: Path,
) -> None:
    scenario_file = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "tiny-gpu.yaml"
    )

    assert main([
        str(scenario_file),
        "--output-dir",
        str(tmp_path),
    ]) == 0

    outputs = {
        policy: json.loads(
            (tmp_path / f"tiny-gpu-{policy}.json").read_text(
                encoding="utf-8"
            )
        )
        for policy in ("reference", "noop")
    }
    reference = ExperimentResult.model_validate(
        outputs["reference"]["result"]
    )
    noop = ExperimentResult.model_validate(outputs["noop"]["result"])

    assert ExperimentScenario.model_validate(
        outputs["reference"]["scenario"]
    ) == ExperimentScenario.model_validate(
        outputs["noop"]["scenario"]
    )
    assert reference.time_weighted_metrics.duration_s == 20.0
    assert noop.time_weighted_metrics.duration_s == 20.0
    assert reference.job_completions.mean_jct_s == 10.0
    assert noop.job_completions.completed_job_count == 0
    assert reference.time_weighted_metrics.estimated_goodput_samples == 320.0
    assert noop.time_weighted_metrics.estimated_goodput_samples == 0.0


def test_heterogeneous_scenario_compares_joint_placement_with_fifo(
    tmp_path: Path,
) -> None:
    scenario_file = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "heterogeneous-two-jobs.yaml"
    )
    scenario = load_scenario(scenario_file)

    reference = run_scenario(scenario, "reference")
    fifo = run_scenario(scenario, "fifo")

    reference_at_one = next(
        record.decision
        for record in reference.history
        if record.timestamp_s == 1.0
    )
    fifo_at_one = next(
        record.decision
        for record in fifo.history
        if record.timestamp_s == 1.0
    )
    assert reference_at_one is not None
    assert fifo_at_one is not None
    assert {
        a.job_id: a.configuration_id for a in reference_at_one.allocations
    } == {
        "flexible": "flexible-t4",
        "specialized": "specialized-a100",
    }
    assert [a.job_id for a in fifo_at_one.allocations] == ["flexible"]
    assert fifo_at_one.allocations[0].configuration_id == "flexible-a100"
    assert reference.job_completions.mean_jct_s == pytest.approx(25.0)
    assert fifo.job_completions.mean_jct_s == pytest.approx(
        (100.0 / 3.0 + 100.0 / 10.0 + 100.0 / 3.0 - 1.0) / 2.0
    )

    assert main([
        str(scenario_file),
        "--output-dir",
        str(tmp_path),
        "--policy",
        "all",
    ]) == 0
    for policy in ("reference", "fifo", "noop"):
        payload = json.loads(
            (tmp_path / f"heterogeneous-two-jobs-{policy}.json").read_text()
        )
        assert (
            ExperimentResult.model_validate(payload["result"]).policy_name
            == policy
        )
        assert ExperimentScenario.model_validate(payload["scenario"]) == scenario
