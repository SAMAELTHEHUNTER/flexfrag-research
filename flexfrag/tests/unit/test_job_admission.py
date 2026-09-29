import pytest

from flexfrag.contracts import (
    Allocation,
    ClusterSpec,
    JobConfiguration,
    JobRuntimeState,
    JobSpec,
    NodeSpec,
    ReplicaPlacement,
)
from flexfrag.simulator import (
    JobAdmissionError,
    JobSubmissionEvent,
    SimulationState,
    apply_job_submission,
)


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
    job_id: str,
    *,
    submission_time_s: float,
) -> JobSpec:
    return JobSpec(
        job_id=job_id,
        application="training-workload",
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


def make_event(
    job_id: str,
    *,
    timestamp_s: float,
    sequence: int = 0,
) -> JobSubmissionEvent:
    return JobSubmissionEvent(
        event_id=f"submit-{job_id}",
        timestamp_s=timestamp_s,
        sequence=sequence,
        job=make_job(
            job_id,
            submission_time_s=timestamp_s,
        ),
    )


def make_allocation(job_id: str) -> Allocation:
    return Allocation(
        allocation_id=f"allocation-{job_id}",
        job_id=job_id,
        configuration_id="cpu-1",
        timestamp_s=0.0,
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


def test_submission_admits_pending_job() -> None:
    state = SimulationState(
        timestamp_s=60.0,
        cluster=make_cluster(),
    )
    event = make_event(
        "job-1",
        timestamp_s=60.0,
    )

    next_state = apply_job_submission(state, event)
    job_state = next_state.job_state_by_id("job-1")

    assert next_state.job_by_id("job-1") == event.job
    assert job_state.status == "pending"
    assert job_state.last_transition_time_s == 60.0
    assert job_state.restart_count == 0
    assert job_state.migration_count == 0


def test_submission_does_not_modify_original_state() -> None:
    state = SimulationState(
        timestamp_s=60.0,
        cluster=make_cluster(),
    )
    original_json = state.model_dump_json()
    event = make_event(
        "job-1",
        timestamp_s=60.0,
    )

    apply_job_submission(state, event)

    assert state.model_dump_json() == original_json
    assert state.jobs == ()
    assert state.job_states == ()


def test_submission_preserves_round_and_timestamp() -> None:
    state = SimulationState(
        timestamp_s=60.0,
        round_index=4,
        cluster=make_cluster(),
    )

    next_state = apply_job_submission(
        state,
        make_event("job-1", timestamp_s=60.0),
    )

    assert next_state.timestamp_s == 60.0
    assert next_state.round_index == 4
    assert next_state.round_id == state.round_id


def test_submission_rejects_timestamp_mismatch() -> None:
    state = SimulationState(
        timestamp_s=60.0,
        cluster=make_cluster(),
    )
    event = make_event(
        "job-1",
        timestamp_s=120.0,
    )

    with pytest.raises(
        JobAdmissionError,
        match="does not match state timestamp",
    ):
        apply_job_submission(state, event)


def test_submission_rejects_duplicate_job() -> None:
    job = make_job(
        "job-1",
        submission_time_s=60.0,
    )
    state = SimulationState(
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
    event = JobSubmissionEvent(
        event_id="submit-job-1-again",
        timestamp_s=60.0,
        sequence=1,
        job=job,
    )

    with pytest.raises(
        JobAdmissionError,
        match="job already admitted",
    ):
        apply_job_submission(state, event)


def test_submission_preserves_running_jobs_and_allocations() -> None:
    running_job = make_job(
        "job-running",
        submission_time_s=0.0,
    )
    allocation = make_allocation(running_job.job_id)
    state = SimulationState(
        timestamp_s=60.0,
        round_index=2,
        cluster=make_cluster(),
        jobs=(running_job,),
        job_states=(
            JobRuntimeState(
                job_id=running_job.job_id,
                status="running",
            ),
        ),
        active_allocations=(allocation,),
    )

    next_state = apply_job_submission(
        state,
        make_event("job-new", timestamp_s=60.0),
    )

    assert next_state.active_allocations == (allocation,)
    assert (
        next_state.job_state_by_id("job-running").status
        == "running"
    )
    assert next_state.job_state_by_id("job-new").status == "pending"


def test_submitted_jobs_are_stored_in_canonical_order() -> None:
    job_b = make_job(
        "job-b",
        submission_time_s=0.0,
    )
    state = SimulationState(
        timestamp_s=60.0,
        cluster=make_cluster(),
        jobs=(job_b,),
        job_states=(
            JobRuntimeState(
                job_id=job_b.job_id,
                status="pending",
            ),
        ),
    )

    next_state = apply_job_submission(
        state,
        make_event("job-a", timestamp_s=60.0),
    )

    assert tuple(job.job_id for job in next_state.jobs) == (
        "job-a",
        "job-b",
    )
    assert tuple(
        job_state.job_id
        for job_state in next_state.job_states
    ) == ("job-a", "job-b")


def test_submission_transition_is_deterministic() -> None:
    state = SimulationState(
        timestamp_s=60.0,
        cluster=make_cluster(),
    )
    event = make_event(
        "job-1",
        timestamp_s=60.0,
    )

    first_result = apply_job_submission(state, event)
    second_result = apply_job_submission(state, event)

    assert first_result == second_result
