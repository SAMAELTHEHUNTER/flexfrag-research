import pytest

from flexfrag.contracts import (
    Allocation,
    ClusterSpec,
    GPUDeviceSpec,
    JobConfiguration,
    JobRuntimeState,
    JobSpec,
    NodeSpec,
    ReplicaPlacement,
)
from flexfrag.metrics import (
    ClusterSnapshotMetrics,
    calculate_snapshot_metrics,
)
from flexfrag.simulator import SimulationState


def make_gpu_state(*, delayed: bool = False) -> SimulationState:
    cluster = ClusterSpec(
        cluster_id="cluster-1",
        nodes=(
            NodeSpec(
                node_id="node-1",
                cpu_millicores=4000,
                memory_mib=8192,
                gpus=(
                    GPUDeviceSpec(
                        device_id="gpu-1",
                        gpu_type="a100",
                        memory_mib=40960,
                    ),
                ),
            ),
        ),
    )
    job = JobSpec(
        job_id="job-1",
        application="training",
        submission_time_s=0.0,
        total_steps=100,
        configurations=(
            JobConfiguration(
                configuration_id="config-1",
                gpu_type="a100",
                replicas=1,
                gpu_milli_per_replica=500,
                cpu_millicores_per_replica=1000,
                memory_mib_per_replica=2048,
                global_batch_size=32,
                local_batch_size=32,
                predicted_throughput_steps_per_second=5.0,
                predicted_goodput_samples_per_second=160.0,
            ),
        ),
    )
    allocation = Allocation(
        allocation_id="allocation-1",
        job_id="job-1",
        configuration_id="config-1",
        timestamp_s=10.0,
        placements=(
            ReplicaPlacement(
                replica_index=0,
                node_id="node-1",
                gpu_device_id="gpu-1",
                cpu_millicores=1000,
                memory_mib=2048,
                gpu_milli=500,
            ),
        ),
        expected_throughput_steps_per_second=5.0,
        expected_goodput_samples_per_second=160.0,
    )

    return SimulationState(
        timestamp_s=10.0,
        cluster=cluster,
        jobs=(job,),
        job_states=(
            JobRuntimeState(
                job_id="job-1",
                status="running",
                last_transition_time_s=10.0 if delayed else None,
                transition_end_time_s=15.0 if delayed else None,
            ),
        ),
        active_allocations=(allocation,),
    )


def test_gpu_snapshot_reports_reserved_resource_ratios() -> None:
    metrics = calculate_snapshot_metrics(make_gpu_state())

    assert metrics.timestamp_s == 10.0
    assert metrics.running_job_count == 1
    assert metrics.transitioning_job_count == 0
    assert metrics.occupied_node_count == 1
    assert metrics.reserved_cpu_millicores == 1000
    assert metrics.cpu_allocation_ratio == 0.25
    assert metrics.reserved_memory_mib == 2048
    assert metrics.memory_allocation_ratio == 0.25
    assert metrics.reserved_gpu_milli == 500
    assert metrics.total_gpu_capacity_milli == 1000
    assert metrics.gpu_allocation_ratio == 0.5
    assert metrics.estimated_goodput_samples_per_second == 160.0

    restored = ClusterSnapshotMetrics.model_validate_json(
        metrics.model_dump_json()
    )
    assert restored == metrics


def test_transition_reserves_resources_without_goodput() -> None:
    metrics = calculate_snapshot_metrics(make_gpu_state(delayed=True))

    assert metrics.running_job_count == 1
    assert metrics.transitioning_job_count == 1
    assert metrics.gpu_allocation_ratio == 0.5
    assert metrics.cpu_allocation_ratio == 0.25
    assert metrics.estimated_goodput_samples_per_second == 0.0


def test_observed_goodput_overrides_prediction() -> None:
    values = make_gpu_state().model_dump()
    values["job_states"][0][
        "observed_goodput_samples_per_second"
    ] = 210.0
    state = SimulationState.model_validate(values)

    metrics = calculate_snapshot_metrics(state)

    assert metrics.estimated_goodput_samples_per_second == 210.0


def test_cpu_only_cluster_has_no_gpu_allocation_ratio() -> None:
    values = make_gpu_state().model_dump()
    values["cluster"]["nodes"][0]["gpus"] = []
    values["jobs"][0]["configurations"][0]["gpu_type"] = None
    values["jobs"][0]["configurations"][0]["gpu_milli_per_replica"] = 0
    values["active_allocations"][0]["placements"][0]["gpu_device_id"] = None
    values["active_allocations"][0]["placements"][0]["gpu_milli"] = 0
    state = SimulationState.model_validate(values)

    metrics = calculate_snapshot_metrics(state)

    assert metrics.total_gpu_capacity_milli == 0
    assert metrics.reserved_gpu_milli == 0
    assert metrics.gpu_allocation_ratio is None
    assert metrics.cpu_allocation_ratio == 0.25
    assert metrics.estimated_goodput_samples_per_second == 160.0


@pytest.mark.parametrize("observed_throughput", [None, 0.0])
def test_zero_throughput_has_no_estimated_goodput(
    observed_throughput: float | None,
) -> None:
    values = make_gpu_state().model_dump()
    values["active_allocations"][0][
        "expected_throughput_steps_per_second"
    ] = 0.0
    values["job_states"][0][
        "observed_throughput_steps_per_second"
    ] = observed_throughput
    state = SimulationState.model_validate(values)

    metrics = calculate_snapshot_metrics(state)

    assert metrics.estimated_goodput_samples_per_second == 0.0
    assert metrics.reserved_gpu_milli == 500
