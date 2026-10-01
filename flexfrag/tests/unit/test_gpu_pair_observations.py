from pathlib import Path

import pytest
from pydantic import ValidationError

from flexfrag.cli.experiment import load_scenario
from flexfrag.experiments import (
    ExperimentScenario,
    GPUPairObservation,
    GPUPairRateEstimate,
    summarize_gpu_pair_observations,
)

SCENARIO = Path(__file__).resolve().parents[2] / "examples" / "tiny-gpu.yaml"


def sample(observation_id: str, first_rate: float) -> GPUPairObservation:
    return GPUPairObservation(
        observation_id=observation_id,
        source="paired-gpu-run",
        first_job_id="job-a",
        first_configuration_id="three-quarters",
        second_job_id="job-b",
        second_configuration_id="three-quarters",
        gpu_type="a100",
        first_throughput_steps_per_second=first_rate,
        first_goodput_samples_per_second=first_rate * 32.0,
        second_throughput_steps_per_second=0.5,
        second_goodput_samples_per_second=16.0,
    )


def scenario_with_pair() -> ExperimentScenario:
    values = load_scenario(SCENARIO).model_dump()
    original = values["submissions"][0]
    original["job"]["job_id"] = "job-a"
    original["job"]["configurations"][0]["gpu_milli_per_replica"] = 500
    other = load_scenario(SCENARIO).submissions[0].model_dump()
    other["event_id"] = "submit-b"
    other["job"]["job_id"] = "job-b"
    other["job"]["configurations"][0]["gpu_milli_per_replica"] = 500
    values["submissions"] = (original, other)
    values["gpu_pair_observations"] = (sample("first", 0.75), sample("second", 1.25))
    return ExperimentScenario.model_validate(values)


def test_exact_gpu_pair_observations_aggregate_and_serialize() -> None:
    scenario = scenario_with_pair()
    estimate = summarize_gpu_pair_observations(scenario.gpu_pair_observations)
    assert estimate.observation_count == 2
    assert estimate.sources == ("paired-gpu-run",)
    assert estimate.first_throughput_steps_per_second == 1.0
    assert estimate.first_goodput_samples_per_second == 32.0
    assert estimate.second_goodput_samples_per_second == 16.0
    assert GPUPairRateEstimate.model_validate_json(
        estimate.model_dump_json()
    ) == estimate
    assert ExperimentScenario.model_validate_json(
        scenario.model_dump_json()
    ) == scenario


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("second_job_id", "unknown", "unknown job"),
        ("gpu_type", "t4", "types must match"),
        ("first_configuration_id", "missing", "unknown job"),
    ],
)
def test_pair_rejects_unmatched_job_configuration_or_gpu(
    field: str, value: str, message: str,
) -> None:
    values = scenario_with_pair().model_dump()
    values["gpu_pair_observations"][0][field] = value
    with pytest.raises(ValidationError, match=message):
        ExperimentScenario.model_validate(values)


def test_pair_rejects_impossible_share() -> None:
    values = scenario_with_pair().model_dump()
    values["submissions"][0]["job"]["configurations"][0][
        "gpu_milli_per_replica"
    ] = 750
    with pytest.raises(ValidationError, match="cannot share a device"):
        ExperimentScenario.model_validate(values)


def test_pair_rejects_reversed_ids_and_invalid_rates() -> None:
    with pytest.raises(ValidationError, match="distinct and sorted"):
        GPUPairObservation.model_validate({
            **sample("first", 1.0).model_dump(),
            "first_job_id": "job-b", "second_job_id": "job-a",
        })
    with pytest.raises(ValidationError):
        GPUPairObservation.model_validate({
            **sample("first", 1.0).model_dump(),
            "first_goodput_samples_per_second": float("nan"),
        })
    with pytest.raises(ValueError, match="same exact pair"):
        summarize_gpu_pair_observations((
            sample("first", 1.0),
            sample("second", 1.0).model_copy(update={"second_job_id": "job-c"}),
        ))


def running_pair_scenario() -> ExperimentScenario:
    scenario = scenario_with_pair()
    values = scenario.model_dump()
    values["gpu_pair_observations"] = (
        sample("first", 1.0).model_dump(),
    )
    values["submissions"] = ()
    state = values["initial_state"]
    state["jobs"] = tuple(item.job.model_dump() for item in scenario.submissions)
    state["job_states"] = tuple(
        {"job_id": item.job.job_id, "status": "running"}
        for item in scenario.submissions
    )
    state["active_allocations"] = tuple(
        {
            "allocation_id": f"allocation-{item.job.job_id}",
            "job_id": item.job.job_id,
            "configuration_id": "three-quarters",
            "timestamp_s": 0.0,
            "placements": ({
                "replica_index": 0, "node_id": "node-1",
                "gpu_device_id": "gpu-1", "cpu_millicores": 1000,
                "memory_mib": 1024, "gpu_milli": 500,
            },),
            "expected_throughput_steps_per_second": 1.0,
            "expected_goodput_samples_per_second": 32.0,
        }
        for item in scenario.submissions
    )
    # Keep the same observation schema; change the measured second job rate.
    values["horizon_s"] = 20.0
    return ExperimentScenario.model_validate(values)


def test_pair_rates_change_completion_progress_and_goodput() -> None:
    from flexfrag.experiments import run_scenario
    from flexfrag.policies import NoOpPolicy
    from flexfrag.policies.objective import score_decision_objective
    from flexfrag.simulator import SimulationState, advance_progress
    from flexfrag.simulator.completion import next_completion_timestamp
    from flexfrag.simulator.progress import ProgressAdvanceError

    scenario = running_pair_scenario()
    result = run_scenario(scenario, "noop")
    assert result.final_state.gpu_pair_rates[0].observation_count == 1
    assert [record.timestamp_s for record in result.history] == [0.0, 10.0, 15.0, 20.0]
    assert result.job_completions.completed_job_count == 2
    assert [job.job_completion_time_s for job in result.job_completions.jobs] == [
        10.0, 15.0,
    ]
    assert result.time_weighted_metrics.estimated_goodput_samples == 640.0

    initial = SimulationState.model_validate({
        **scenario.initial_state.model_dump(),
        "gpu_pair_rates": result.final_state.gpu_pair_rates,
    })
    assert next_completion_timestamp(initial) == 10.0
    at_ten = advance_progress(initial, 10.0)
    assert at_ten.job_state_by_id("job-b").completed_steps == 5.0
    with pytest.raises(ProgressAdvanceError, match="rate-change boundary"):
        advance_progress(initial, 11.0)
    decision = NoOpPolicy().schedule(initial.to_scheduling_round())
    score = score_decision_objective(
        initial, decision, scenario.demands, scenario.objective_parameters
    )
    assert score.weighted_goodput_samples_per_second == 48.0


def test_reference_policy_scores_measured_sharing_before_admission() -> None:
    from flexfrag.experiments import run_scenario

    original = scenario_with_pair()
    baseline_values = original.model_dump()
    baseline_values["gpu_pair_observations"] = ()
    baseline = run_scenario(
        ExperimentScenario.model_validate(baseline_values), "reference"
    )

    measured_values = original.model_dump()
    for observation in measured_values["gpu_pair_observations"]:
        observation["first_throughput_steps_per_second"] = 0.1
        observation["first_goodput_samples_per_second"] = 3.2
    measured = run_scenario(
        ExperimentScenario.model_validate(measured_values), "reference"
    )

    without_pair = baseline.history[0].decision
    with_pair = measured.history[0].decision
    assert without_pair is not None and with_pair is not None
    assert len(without_pair.allocations) == 2
    assert len(with_pair.allocations) == 1
    assert (
        measured.final_state.gpu_pair_rates[0].first_throughput_steps_per_second
        == 0.1
    )


def test_objective_changes_pair_rates_at_transition_end() -> None:
    from flexfrag.experiments import run_scenario
    from flexfrag.policies import NoOpPolicy
    from flexfrag.policies.objective import score_decision_objective
    from flexfrag.simulator import SimulationState

    scenario = running_pair_scenario()
    pair_rates = run_scenario(scenario, "noop").final_state.gpu_pair_rates
    values = scenario.initial_state.model_dump()
    values["gpu_pair_rates"] = pair_rates
    values["job_states"][1]["last_transition_time_s"] = 0.0
    values["job_states"][1]["transition_end_time_s"] = 5.0
    state = SimulationState.model_validate(values)

    score = score_decision_objective(
        state,
        NoOpPolicy().schedule(state.to_scheduling_round()),
        scenario.demands,
        scenario.objective_parameters,
    )

    assert score.weighted_goodput_samples_per_second == 40.0


def test_preemption_discards_stale_observed_rates() -> None:
    from flexfrag.contracts import SchedulingDecision
    from flexfrag.simulator import SimulationState, apply_decision

    values = running_pair_scenario().initial_state.model_dump()
    values["job_states"][1]["observed_throughput_steps_per_second"] = 0.5
    values["job_states"][1]["observed_goodput_samples_per_second"] = 16.0
    state = SimulationState.model_validate(values)
    decision = SchedulingDecision(
        decision_id="preempt-b",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        allocations=(state.active_allocations[0],),
        preempt_job_ids=("job-b",),
    )

    result = apply_decision(state, decision)
    preempted = result.job_state_by_id("job-b")
    assert preempted.observed_throughput_steps_per_second is None
    assert preempted.observed_goodput_samples_per_second is None
