from pathlib import Path

import pytest
from pydantic import ValidationError

from flexfrag.cli.experiment import load_scenario
from flexfrag.contracts import JobRuntimeState, ReplicaPlacement
from flexfrag.experiments import ExperimentScenario, RackSpanObservation, run_scenario
from flexfrag.simulator import SimulationState
from flexfrag.simulator.rates import effective_rates
from flexfrag.simulator.topology import predicted_placement_rates


def scenario_with_rack_measurements() -> ExperimentScenario:
    original = load_scenario(
        Path(__file__).resolve().parents[2] / "examples" / "tiny-gpu.yaml"
    )
    values = original.model_dump()
    nodes = values["initial_state"]["cluster"]["nodes"]
    nodes[0]["rack_id"] = "rack-a"
    values["initial_state"]["cluster"]["nodes"] += (
        {
            **nodes[0],
            "node_id": "node-2",
            "gpus": [{**nodes[0]["gpus"][0], "device_id": "gpu-2"}],
        },
        {
            **nodes[0],
            "node_id": "node-3",
            "rack_id": "rack-b",
            "gpus": [{**nodes[0]["gpus"][0], "device_id": "gpu-3"}],
        },
    )
    job = values["submissions"][0]["job"]
    job["total_steps"] = 40
    job["min_replicas"] = 2
    job["max_replicas"] = 2
    config = job["configurations"][0]
    config["replicas"] = 2
    config["gpu_milli_per_replica"] = 1000
    values["objective_parameters"]["fragmentation_weight"] = 0
    values["horizon_s"] = 20.0
    values["rack_span_observations"] = (
        RackSpanObservation(
            observation_id="same",
            source="rack-profile",
            job_id="job-1",
            configuration_id="three-quarters",
            distinct_racks=1,
            throughput_steps_per_second=1,
            goodput_samples_per_second=32,
        ),
        RackSpanObservation(
            observation_id="cross-1",
            source="rack-profile",
            job_id="job-1",
            configuration_id="three-quarters",
            distinct_racks=2,
            throughput_steps_per_second=3,
            goodput_samples_per_second=96,
        ),
        RackSpanObservation(
            observation_id="cross-2",
            source="rack-profile",
            job_id="job-1",
            configuration_id="three-quarters",
            distinct_racks=2,
            throughput_steps_per_second=5,
            goodput_samples_per_second=160,
        ),
    )
    return ExperimentScenario.model_validate(values)


@pytest.mark.parametrize("policy", ["reference", "bounded", "milp"])
def test_measured_rack_rates_affect_selection_and_progress(policy: str) -> None:
    scenario = scenario_with_rack_measurements()
    result = run_scenario(scenario, policy)  # type: ignore[arg-type]
    allocation = result.history[0].decision.allocations[0]  # type: ignore[union-attr]
    assert {placement.node_id for placement in allocation.placements} & {
        "node-3"
    }
    assert allocation.expected_throughput_steps_per_second == 4.0
    assert allocation.expected_goodput_samples_per_second == 128.0
    assert result.job_completions.mean_jct_s == 10.0
    assert result.time_weighted_metrics.estimated_goodput_samples == 1280.0
    estimates = result.final_state.jobs[0].configurations[0].rack_span_rates
    assert estimates[1].observation_count == 2
    assert estimates[1].sources == ("rack-profile",)


def test_invalid_rack_span_observations_fail_validation() -> None:
    scenario = scenario_with_rack_measurements()
    values = scenario.model_dump()
    values["rack_span_observations"][0]["distinct_racks"] = 3
    with pytest.raises(ValidationError, match="exceeds cluster rack count"):
        ExperimentScenario.model_validate(values)

    values = scenario.model_dump()
    values["submissions"][0]["job"]["configurations"][0][
        "max_distinct_racks"
    ] = 1
    with pytest.raises(ValidationError, match="exceeds configuration limit"):
        ExperimentScenario.model_validate(values)

    values = scenario.model_dump()
    values["rack_span_observations"][0]["observation_id"] = "cross-1"
    with pytest.raises(ValidationError, match="observation IDs"):
        ExperimentScenario.model_validate(values)


def test_scenario_checks_identified_observation_nodes() -> None:
    scenario = scenario_with_rack_measurements()
    values = scenario.model_dump()
    values["rack_span_observations"][1]["node_ids"] = (
        "node-1", "node-3"
    )
    assert ExperimentScenario.model_validate(values).rack_span_observations[1].node_ids

    values["rack_span_observations"][1]["node_ids"] = (
        "node-1", "node-2"
    )
    with pytest.raises(ValidationError, match="disagree with rack count"):
        ExperimentScenario.model_validate(values)


def test_unmeasured_span_retains_supplied_rate() -> None:
    scenario = scenario_with_rack_measurements()
    config = run_scenario(scenario, "reference").final_state.jobs[0].configurations[0]
    values = config.model_dump()
    values["rack_span_rates"] = values["rack_span_rates"][:1]
    only_same_rack = type(config).model_validate(values)
    cluster = scenario.initial_state.cluster
    cross_rack = tuple(
        ReplicaPlacement(
            replica_index=index,
            node_id=node_id,
            gpu_device_id=gpu_id,
            cpu_millicores=1000,
            memory_mib=1024,
            gpu_milli=1000,
        )
        for index, (node_id, gpu_id) in enumerate(
            (("node-1", "gpu-1"), ("node-3", "gpu-3"))
        )
    )
    assert predicted_placement_rates(cluster, only_same_rack, cross_rack) == (
        only_same_rack.predicted_throughput_steps_per_second,
        only_same_rack.predicted_goodput_samples_per_second,
    )


def test_runtime_observation_overrides_rack_measurement() -> None:
    result = run_scenario(scenario_with_rack_measurements(), "reference")
    decision = result.history[0].decision
    assert decision is not None
    observed = SimulationState(
        cluster=scenario_with_rack_measurements().initial_state.cluster,
        jobs=result.final_state.jobs,
        job_states=(JobRuntimeState(
            job_id="job-1",
            status="running",
            observed_throughput_steps_per_second=2.0,
            observed_goodput_samples_per_second=48.0,
        ),),
        active_allocations=decision.allocations,
    )
    assert effective_rates(observed, "job-1") == (2.0, 48.0)
