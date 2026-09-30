import json
from pathlib import Path

from flexfrag.cli.experiment import main
from flexfrag.experiments import ExperimentResult, ExperimentScenario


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
