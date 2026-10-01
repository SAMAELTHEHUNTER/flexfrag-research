import pytest

from flexfrag.contracts import (
    ClusterSpec,
    GPUDeviceSpec,
    JobConfiguration,
    JobRuntimeState,
    JobSpec,
    NodeSpec,
)
from flexfrag.experiments import PruningComparison, compare_pareto_pruning
from flexfrag.metrics import FragmentationDemand
from flexfrag.policies.objective import ObjectiveParameters
from flexfrag.simulator import SimulationState


def configuration(
    configuration_id: str, gpu_milli: int, goodput: float,
) -> JobConfiguration:
    return JobConfiguration(
        configuration_id=configuration_id,
        gpu_type="a100",
        replicas=1,
        gpu_milli_per_replica=gpu_milli,
        cpu_millicores_per_replica=1000,
        memory_mib_per_replica=1024,
        global_batch_size=32,
        local_batch_size=32,
        predicted_throughput_steps_per_second=1.0,
        predicted_goodput_samples_per_second=goodput,
    )


def example() -> tuple[
    SimulationState, tuple[FragmentationDemand, ...], ObjectiveParameters,
]:
    small = configuration("small", 500, 32.0)
    larger = configuration("larger", 750, 31.0)
    job = JobSpec(
        job_id="job",
        application="training",
        submission_time_s=0.0,
        total_steps=100,
        configurations=(small, larger),
    )
    state = SimulationState(
        cluster=ClusterSpec(
            cluster_id="cluster",
            nodes=(NodeSpec(
                node_id="node",
                cpu_millicores=2000,
                memory_mib=4096,
                gpus=(GPUDeviceSpec(
                    device_id="gpu",
                    gpu_type="a100",
                    memory_mib=40960,
                ),),
            ),),
        ),
        jobs=(job,),
        job_states=(JobRuntimeState(job_id="job", status="pending"),),
    )
    demands = (FragmentationDemand(
        demand_id="future-large",
        configurations=(configuration("future", 750, 32.0),),
        weight=1.0,
    ),)
    parameters = ObjectiveParameters(
        horizon_s=10.0,
        goodput_reference_samples_per_second=32.0,
        fragmentation_reference_gpu_milli=250.0,
        transition_reference_s=10.0,
        fragmentation_weight=0.5,
        transition_weight=0.0,
    )
    return state, demands, parameters


def test_pruning_can_remove_fragmentation_optimum() -> None:
    state, demands, parameters = example()
    result = compare_pareto_pruning(state, demands, parameters)

    assert result.full_configuration_count == 2
    assert result.kept_configuration_count == 1
    assert result.full_decision_count == 3
    assert result.pruned_decision_count == 2
    assert result.full_best_decision.allocations[0].configuration_id == "larger"
    assert result.full_best_value == pytest.approx(0.46875)
    assert result.pruned_best_value == pytest.approx(0.0)
    assert result.objective_loss == pytest.approx(0.46875)
    assert PruningComparison.model_validate_json(result.model_dump_json()) == result


def test_comparison_reports_no_loss_without_pruning() -> None:
    state, demands, parameters = example()
    values = state.model_dump()
    values["jobs"][0]["configurations"] = (values["jobs"][0]["configurations"][0],)
    single = SimulationState.model_validate(values)

    result = compare_pareto_pruning(single, demands, parameters)
    assert result.full_decision_count == result.pruned_decision_count
    assert result.objective_loss == 0.0


def test_comparison_limits_small_instance_size() -> None:
    state, demands, parameters = example()
    with pytest.raises(ValueError, match="max_decisions"):
        compare_pareto_pruning(state, demands, parameters, max_decisions=2)
