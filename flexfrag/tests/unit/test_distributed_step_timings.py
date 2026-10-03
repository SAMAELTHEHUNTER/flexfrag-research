from pathlib import Path

import pytest
from pydantic import ValidationError

from flexfrag.cli.experiment import load_scenario
from flexfrag.experiments import (
    DistributedStepObservation,
    ExperimentScenario,
    RackSpanObservation,
    run_scenario,
)
from flexfrag.experiments.profiles import calibrate_distributed_step_timings
from flexfrag.simulator.topology import predicted_placement_rates


def timing_scenario() -> ExperimentScenario:
    original = load_scenario(
        Path(__file__).resolve().parents[2] / "examples" / "tiny-gpu.yaml"
    )
    values = original.model_dump()
    nodes = values["initial_state"]["cluster"]["nodes"]
    values["initial_state"]["cluster"]["nodes"] += tuple(
        {
            **nodes[0],
            "node_id": f"node-{index}",
            "gpus": ({**nodes[0]["gpus"][0], "device_id": f"gpu-{index}"},),
        }
        for index in (2, 3)
    )
    job = values["submissions"][0]["job"]
    job["total_steps"] = 40
    job["min_replicas"] = 2
    job["max_replicas"] = 2
    job["configurations"][0]["replicas"] = 2
    job["configurations"][0]["gpu_milli_per_replica"] = 1000
    values["objective_parameters"]["fragmentation_weight"] = 0
    values["horizon_s"] = 20.0
    values["distributed_step_observations"] = (
        DistributedStepObservation(
            observation_id="timing-1",
            source="synthetic-test-run",
            job_id="job-1",
            configuration_id="three-quarters",
            targets=(("node-1", "gpu-1"), ("node-2", "gpu-2")),
            worker_step_s=(0.1, 0.2),
            collective_s=0.05,
            useful_samples_per_step=32,
        ),
    )
    return ExperimentScenario.model_validate(values)


@pytest.mark.parametrize("policy", ["reference", "bounded", "milp"])
def test_timing_selects_exact_placement_and_advances_progress(policy: str) -> None:
    scenario = timing_scenario()
    result = run_scenario(scenario, policy)  # type: ignore[arg-type]
    decision = result.history[0].decision
    assert decision is not None
    allocation = decision.allocations[0]
    assert {item.node_id for item in allocation.placements} == {
        "node-1", "node-2",
    }
    assert allocation.expected_throughput_steps_per_second == 4.0
    assert allocation.expected_goodput_samples_per_second == 128.0
    assert result.job_completions.mean_jct_s == 10.0
    assert result.time_weighted_metrics.estimated_goodput_samples == 1280.0


def test_calibration_averages_slowest_worker_before_inversion() -> None:
    scenario = timing_scenario()
    job = scenario.submissions[0].job
    first = scenario.distributed_step_observations[0]
    second = DistributedStepObservation.model_validate({
        **first.model_dump(),
        "observation_id": "timing-2",
        "worker_step_s": (0.15, 0.4),
    })
    calibrated = calibrate_distributed_step_timings(
        job, scenario.initial_state.cluster, (first, second)
    )
    estimate = calibrated.configurations[0].placement_timing_rates[0]
    assert estimate.slowest_worker_step_s == pytest.approx(0.3)
    assert estimate.collective_s == 0.05
    assert estimate.throughput_steps_per_second == pytest.approx(1 / 0.35)
    assert estimate.goodput_samples_per_second == pytest.approx(32 / 0.35)
    assert estimate.observation_count == 2
    assert estimate.sources == ("synthetic-test-run",)


def test_timing_rejects_missing_worker_and_unknown_device() -> None:
    scenario = timing_scenario()
    values = scenario.model_dump()
    values["distributed_step_observations"][0]["worker_step_s"] = (0.2,)
    with pytest.raises(ValidationError, match="requires every replica"):
        ExperimentScenario.model_validate(values)

    values = scenario.model_dump()
    values["distributed_step_observations"][0]["targets"] = (
        ("node-1", "gpu-1"), ("node-2", "missing")
    )
    with pytest.raises(ValidationError, match="unknown GPU device"):
        ExperimentScenario.model_validate(values)


def test_exact_device_timing_precedes_rack_span_rate() -> None:
    original = timing_scenario()
    scenario = ExperimentScenario.model_validate({
        **original.model_dump(),
        "rack_span_observations": (RackSpanObservation(
            observation_id="rack-rate",
            source="synthetic-test-run",
            job_id="job-1",
            configuration_id="three-quarters",
            distinct_racks=2,
            throughput_steps_per_second=0.5,
            goodput_samples_per_second=16,
        ),),
    })
    result = run_scenario(scenario, "reference")
    decision = result.history[0].decision
    assert decision is not None
    allocation = decision.allocations[0]
    assert {item.node_id for item in allocation.placements} == {
        "node-1", "node-2",
    }
    assert allocation.expected_throughput_steps_per_second == 4.0

    config = result.final_state.jobs[0].configurations[0]
    other = tuple(
        type(placement).model_validate({
            **placement.model_dump(),
            "node_id": "node-3" if placement.node_id == "node-2" else "node-1",
            "gpu_device_id": (
                "gpu-3" if placement.node_id == "node-2" else "gpu-1"
            ),
        })
        for placement in allocation.placements
    )
    assert predicted_placement_rates(
        scenario.initial_state.cluster, config, other
    ) == (0.5, 16.0)


def test_inconsistent_embedded_timing_rate_is_rejected() -> None:
    scenario = timing_scenario()
    job = calibrate_distributed_step_timings(
        scenario.submissions[0].job,
        scenario.initial_state.cluster,
        scenario.distributed_step_observations,
    )
    values = job.model_dump()
    values["configurations"][0]["placement_timing_rates"][0][
        "throughput_steps_per_second"
    ] = 3.0
    with pytest.raises(ValidationError, match="must match measured"):
        type(job).model_validate(values)
