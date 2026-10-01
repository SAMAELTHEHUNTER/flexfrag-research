from pathlib import Path

import pytest
from pydantic import ValidationError

from flexfrag.cli.experiment import load_scenario
from flexfrag.cli.sensitivity import main
from flexfrag.experiments import SensitivityResult, run_weight_sweep

SCENARIO = Path(__file__).resolve().parents[2] / "examples" / "tiny-gpu.yaml"


def test_fragmentation_weight_ablation_uses_same_scenario() -> None:
    scenario = load_scenario(SCENARIO)
    sweep = run_weight_sweep(
        scenario, "reference", "fragmentation_weight", (0.0, 2.0)
    )

    assert sweep.scenario_id == "tiny-gpu"
    assert sweep.original_parameters == scenario.objective_parameters
    assert [point.value for point in sweep.points] == [0.0, 2.0]
    assert all(point.result.horizon_s == 20.0 for point in sweep.points)
    assert sweep.points[0].result.job_completions.completed_job_count == 1
    assert sweep.points[1].result.job_completions.completed_job_count == 0
    assert scenario.objective_parameters.fragmentation_weight == 0.5
    assert SensitivityResult.model_validate_json(sweep.model_dump_json()) == sweep


@pytest.mark.parametrize("value", [-1.0, float("inf"), float("nan")])
def test_sweep_rejects_invalid_weights(value: float) -> None:
    with pytest.raises(ValidationError):
        run_weight_sweep(
            load_scenario(SCENARIO), "reference", "pending_wait_weight", (value,)
        )


def test_sweep_rejects_duplicate_values() -> None:
    with pytest.raises(ValueError, match="distinct"):
        run_weight_sweep(
            load_scenario(SCENARIO), "reference", "transition_weight", (0.0, 0.0)
        )


def test_sensitivity_cli_writes_valid_result(tmp_path: Path) -> None:
    output = tmp_path / "sweeps" / "fragmentation.json"
    assert main([
        str(SCENARIO), "--output", str(output),
        "--weight", "fragmentation_weight",
        "--policy", "reference", "--value", "0", "--value", "2",
    ]) == 0
    summary = SensitivityResult.model_validate_json(output.read_text())
    assert [point.value for point in summary.points] == [0.0, 2.0]
