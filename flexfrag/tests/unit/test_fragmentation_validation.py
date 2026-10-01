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
from flexfrag.experiments import (
    FragmentationValidationSummary,
    validate_fragmentation_against_holdout,
)
from flexfrag.simulator import SimulationState


def job(job_id: str, gpu_milli: int) -> JobSpec:
    return JobSpec(
        job_id=job_id,
        application="training",
        submission_time_s=0.0,
        total_steps=100,
        configurations=(JobConfiguration(
            configuration_id="gpu",
            gpu_type="a100",
            replicas=1,
            gpu_milli_per_replica=gpu_milli,
            cpu_millicores_per_replica=1000,
            memory_mib_per_replica=1024,
            global_batch_size=32,
            local_batch_size=32,
            predicted_throughput_steps_per_second=1.0,
            predicted_goodput_samples_per_second=32.0,
        ),),
    )


CLUSTER = ClusterSpec(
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
)


def state(reserved_gpu_milli: int) -> SimulationState:
    if reserved_gpu_milli == 0:
        return SimulationState(cluster=CLUSTER)
    running = job(f"running-{reserved_gpu_milli}", reserved_gpu_milli)
    return SimulationState(
        cluster=CLUSTER,
        jobs=(running,),
        job_states=(JobRuntimeState(job_id=running.job_id, status="running"),),
        active_allocations=(Allocation(
            allocation_id=f"allocation-{reserved_gpu_milli}",
            job_id=running.job_id,
            configuration_id="gpu",
            timestamp_s=0.0,
            placements=(ReplicaPlacement(
                replica_index=0,
                node_id="node",
                gpu_device_id="gpu",
                cpu_millicores=1000,
                memory_mib=1024,
                gpu_milli=reserved_gpu_milli,
            ),),
            expected_throughput_steps_per_second=1.0,
            expected_goodput_samples_per_second=32.0,
        ),),
    )


def test_held_out_gang_failure_tracks_fragmentation() -> None:
    result = validate_fragmentation_against_holdout(
        (state(0), state(500), state(750), state(1000)),
        (job("training", 500),),
        (job("holdout", 500),),
    )
    assert [point.predicted_fragmentation_ratio for point in result.points] == [
        0.0, 0.0, 1.0, None,
    ]
    assert [point.admission_failure_rate for point in result.points] == [
        0.0, 0.0, 1.0, 1.0,
    ]
    assert result.pearson_ratio_failure_correlation == pytest.approx(1.0)
    assert FragmentationValidationSummary.model_validate_json(
        result.model_dump_json()
    ) == result


def test_holdout_validation_rejects_leakage() -> None:
    with pytest.raises(ValueError, match="must be separate"):
        validate_fragmentation_against_holdout(
            (state(0),), (job("shared", 500),), (job("shared", 500),)
        )


def test_single_snapshot_has_no_correlation() -> None:
    result = validate_fragmentation_against_holdout(
        (state(750),), (job("training", 500),), (job("holdout", 500),)
    )
    assert result.points[0].failed_job_count == 1
    assert result.pearson_ratio_failure_correlation is None
