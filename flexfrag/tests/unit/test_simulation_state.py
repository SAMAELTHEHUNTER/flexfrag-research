import pytest
from pydantic import ValidationError

from flexfrag.contracts import (
    Allocation,
    ClusterSpec,
    JobConfiguration,
    JobRuntimeState,
    JobSpec,
    NodeSpec,
    ReplicaPlacement,
)
from flexfrag.simulator import SimulationState


def make_cluster() -> ClusterSpec:
    return ClusterSpec(
        cluster_id="cluster-1",
        nodes=(
            NodeSpec(
                node_id="node-1",
                cpu_millicores=8000,
                memory_mib=32768,
            ),
        ),
    )


def make_job(
    *,
    submission_time_s: float = 0.0,
) -> JobSpec:
    return JobSpec(
        job_id="job-1",
        application="cpu-workload",
        submission_time_s=submission_time_s,
        total_steps=1000,
        configurations=(
            JobConfiguration(
                configuration_id="cpu-1",
                gpu_type=None,
                replicas=1,
                gpu_milli_per_replica=0,
                cpu_millicores_per_replica=1000,
                memory_mib_per_replica=2048,
                global_batch_size=32,
                local_batch_size=32,
                predicted_throughput_steps_per_second=5.0,
                predicted_goodput_samples_per_second=160.0,
            ),
        ),
    )


def make_allocation() -> Allocation:
    return Allocation(
        allocation_id="allocation-1",
        job_id="job-1",
        configuration_id="cpu-1",
        timestamp_s=60.0,
        placements=(
            ReplicaPlacement(
                replica_index=0,
                node_id="node-1",
                gpu_device_id=None,
                cpu_millicores=1000,
                memory_mib=2048,
                gpu_milli=0,
            ),
        ),
        expected_throughput_steps_per_second=5.0,
        expected_goodput_samples_per_second=160.0,
    )


def test_empty_simulation_state_is_valid() -> None:
    state = SimulationState(cluster=make_cluster())

    assert state.timestamp_s == 0.0
    assert state.round_index == 0
    assert state.round_id == "round-000000"
    assert state.jobs == ()
    assert state.job_states == ()
    assert state.active_allocations == ()


def test_running_simulation_state_is_valid() -> None:
    job = make_job()
    job_state = JobRuntimeState(
        job_id=job.job_id,
        status="running",
        completed_steps=100.0,
    )
    allocation = make_allocation()

    state = SimulationState(
        timestamp_s=60.0,
        round_index=3,
        cluster=make_cluster(),
        jobs=(job,),
        job_states=(job_state,),
        active_allocations=(allocation,),
    )

    assert state.round_id == "round-000003"
    assert state.job_by_id("job-1") == job
    assert state.job_state_by_id("job-1") == job_state
    assert state.allocation_by_job_id("job-1") == allocation


def test_state_converts_to_equivalent_scheduling_round() -> None:
    job = make_job()
    state = SimulationState(
        timestamp_s=60.0,
        round_index=2,
        cluster=make_cluster(),
        jobs=(job,),
        job_states=(
            JobRuntimeState(
                job_id=job.job_id,
                status="pending",
            ),
        ),
    )

    scheduling_round = state.to_scheduling_round()

    assert scheduling_round.round_id == state.round_id
    assert scheduling_round.timestamp_s == state.timestamp_s
    assert scheduling_round.cluster == state.cluster
    assert scheduling_round.jobs == state.jobs
    assert scheduling_round.job_states == state.job_states
    assert scheduling_round.active_allocations == state.active_allocations


def test_simulation_state_is_immutable() -> None:
    state = SimulationState(cluster=make_cluster())

    with pytest.raises(ValidationError):
        state.timestamp_s = 1.0


def test_state_lookup_rejects_unknown_identifiers() -> None:
    state = SimulationState(cluster=make_cluster())

    with pytest.raises(KeyError, match="unknown simulation job ID"):
        state.job_by_id("missing")

    with pytest.raises(KeyError, match="unknown simulation job-state ID"):
        state.job_state_by_id("missing")

    with pytest.raises(KeyError, match="no active allocation"):
        state.allocation_by_job_id("missing")


def test_state_rejects_missing_job_state() -> None:
    with pytest.raises(
        ValidationError,
        match="exactly one state",
    ):
        SimulationState(
            cluster=make_cluster(),
            jobs=(make_job(),),
        )


def test_state_rejects_running_job_without_allocation() -> None:
    job = make_job()

    with pytest.raises(
        ValidationError,
        match="running jobs and active allocations must match",
    ):
        SimulationState(
            cluster=make_cluster(),
            jobs=(job,),
            job_states=(
                JobRuntimeState(
                    job_id=job.job_id,
                    status="running",
                ),
            ),
        )


def test_state_rejects_future_job_submission() -> None:
    job = make_job(submission_time_s=120.0)

    with pytest.raises(
        ValidationError,
        match="has not been submitted yet",
    ):
        SimulationState(
            timestamp_s=60.0,
            cluster=make_cluster(),
            jobs=(job,),
            job_states=(
                JobRuntimeState(
                    job_id=job.job_id,
                    status="pending",
                ),
            ),
        )


def test_state_json_round_trip() -> None:
    job = make_job()
    state = SimulationState(
        timestamp_s=60.0,
        round_index=4,
        cluster=make_cluster(),
        jobs=(job,),
        job_states=(
            JobRuntimeState(
                job_id=job.job_id,
                status="pending",
            ),
        ),
    )

    restored = SimulationState.model_validate_json(
        state.model_dump_json()
    )

    assert restored == state
