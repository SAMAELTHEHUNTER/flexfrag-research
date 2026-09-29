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
    EventProcessingError,
    JobSubmissionEvent,
    SimulationEngine,
    SimulationEvent,
    SimulationState,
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
    total_steps: int = 100,
) -> JobSpec:
    return JobSpec(
        job_id=job_id,
        application="training-workload",
        submission_time_s=submission_time_s,
        total_steps=total_steps,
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


def make_running_state(
    *,
    total_steps: int = 100,
    completed_steps: float = 0.0,
    expected_throughput: float = 5.0,
    observed_throughput: float | None = None,
) -> SimulationState:
    job = make_job(
        "job-running",
        submission_time_s=0.0,
        total_steps=total_steps,
    )
    allocation = Allocation(
        allocation_id="allocation-running",
        job_id=job.job_id,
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
        expected_throughput_steps_per_second=(
            expected_throughput
        ),
        expected_goodput_samples_per_second=160.0,
    )
    return SimulationState(
        timestamp_s=0.0,
        cluster=make_cluster(),
        jobs=(job,),
        job_states=(
            JobRuntimeState(
                job_id=job.job_id,
                status="running",
                completed_steps=completed_steps,
                observed_throughput_steps_per_second=(
                    observed_throughput
                ),
            ),
        ),
        active_allocations=(allocation,),
    )


def make_submission_event(
    *,
    timestamp_s: float,
) -> JobSubmissionEvent:
    job = make_job(
        "job-new",
        submission_time_s=timestamp_s,
    )
    return JobSubmissionEvent(
        event_id="submit-job-new",
        timestamp_s=timestamp_s,
        sequence=0,
        job=job,
    )


def test_external_event_before_completion_advances_progress() -> None:
    state = make_running_state(
        total_steps=100,
        expected_throughput=4.0,
    )
    event = make_submission_event(timestamp_s=10.0)
    engine = SimulationEngine(state, events=(event,))

    processed = engine.process_next_boundary()

    running_state = engine.state.job_state_by_id(
        "job-running"
    )

    assert processed == (event,)
    assert engine.now_s == 10.0
    assert running_state.status == "running"
    assert running_state.completed_steps == 40.0
    assert running_state.attained_service_s == 10.0
    assert engine.state.job_state_by_id("job-new").status == "pending"


def test_completion_boundary_occurs_before_later_event() -> None:
    state = make_running_state(
        total_steps=40,
        expected_throughput=10.0,
    )
    event = make_submission_event(timestamp_s=10.0)
    engine = SimulationEngine(state, events=(event,))

    first_boundary = engine.process_next_boundary()
    completed_state = engine.state.job_state_by_id(
        "job-running"
    )

    assert first_boundary == ()
    assert engine.now_s == 4.0
    assert completed_state.status == "completed"
    assert completed_state.completed_steps == 40.0
    assert completed_state.attained_service_s == 4.0
    assert completed_state.last_transition_time_s == 4.0
    assert engine.state.active_allocations == ()
    assert engine.pending_events == (event,)

    second_boundary = engine.process_next_boundary()

    assert second_boundary == (event,)
    assert engine.now_s == 10.0
    assert engine.state.job_state_by_id("job-new").status == "pending"


def test_completion_and_event_share_same_boundary() -> None:
    state = make_running_state(
        total_steps=100,
        expected_throughput=10.0,
    )
    event = make_submission_event(timestamp_s=10.0)
    engine = SimulationEngine(state, events=(event,))

    processed = engine.process_next_boundary()

    assert processed == (event,)
    assert engine.now_s == 10.0
    assert (
        engine.state.job_state_by_id("job-running").status
        == "completed"
    )
    assert engine.state.job_state_by_id("job-new").status == "pending"
    assert engine.state.active_allocations == ()


def test_completion_boundary_requires_no_external_event() -> None:
    state = make_running_state(
        total_steps=40,
        expected_throughput=10.0,
    )
    engine = SimulationEngine(state)

    assert not engine.has_pending_events
    assert engine.has_pending_work
    assert engine.next_boundary_timestamp_s == 4.0

    processed = engine.process_next_boundary()

    assert processed == ()
    assert engine.now_s == 4.0
    assert (
        engine.state.job_state_by_id("job-running").status
        == "completed"
    )
    assert not engine.has_pending_work


def test_engine_uses_observed_throughput() -> None:
    state = make_running_state(
        total_steps=100,
        expected_throughput=2.0,
        observed_throughput=6.0,
    )
    event = make_submission_event(timestamp_s=10.0)
    engine = SimulationEngine(state, events=(event,))

    engine.process_next_boundary()

    job_state = engine.state.job_state_by_id("job-running")

    assert job_state.completed_steps == 60.0
    assert job_state.attained_service_s == 10.0


def test_zero_throughput_has_no_internal_boundary() -> None:
    state = make_running_state(
        total_steps=100,
        expected_throughput=0.0,
    )
    engine = SimulationEngine(state)

    assert not engine.has_pending_events
    assert not engine.has_pending_work
    assert engine.next_boundary_timestamp_s is None

    with pytest.raises(
        IndexError,
        match="has no pending events",
    ):
        engine.process_next_boundary()


def test_already_finished_running_job_completes_now() -> None:
    state = make_running_state(
        total_steps=100,
        completed_steps=100.0,
        expected_throughput=5.0,
    )
    engine = SimulationEngine(state)

    assert engine.next_boundary_timestamp_s == 0.0

    processed = engine.process_next_boundary()

    assert processed == ()
    assert engine.now_s == 0.0
    assert (
        engine.state.job_state_by_id("job-running").status
        == "completed"
    )
    assert engine.state.active_allocations == ()
    assert not engine.has_pending_work


def test_failed_event_does_not_publish_progress() -> None:
    initial_state = make_running_state(
        total_steps=100,
        expected_throughput=4.0,
    )
    unsupported_event = SimulationEvent(
        event_id="unsupported-1",
        timestamp_s=10.0,
        sequence=0,
    )
    engine = SimulationEngine(
        initial_state,
        events=(unsupported_event,),
    )

    with pytest.raises(EventProcessingError):
        engine.process_next_boundary()

    assert engine.state == initial_state
    assert engine.now_s == 0.0
    assert (
        engine.state.job_state_by_id(
            "job-running"
        ).completed_steps
        == 0.0
    )
    assert engine.pending_events == (unsupported_event,)
