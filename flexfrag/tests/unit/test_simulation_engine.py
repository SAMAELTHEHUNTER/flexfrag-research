import pytest

from flexfrag.contracts import (
    ClusterSpec,
    JobConfiguration,
    JobSpec,
    NodeSpec,
)
from flexfrag.simulator import (
    EventProcessingError,
    EventSchedulingError,
    JobAdmissionError,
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


def make_state(
    *,
    timestamp_s: float = 0.0,
    round_index: int = 0,
) -> SimulationState:
    return SimulationState(
        timestamp_s=timestamp_s,
        round_index=round_index,
        cluster=make_cluster(),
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
    sequence: int,
    event_id: str | None = None,
) -> JobSubmissionEvent:
    return JobSubmissionEvent(
        event_id=event_id or f"submit-{job_id}",
        timestamp_s=timestamp_s,
        sequence=sequence,
        job=make_job(
            job_id,
            submission_time_s=timestamp_s,
        ),
    )


def test_engine_initializes_from_state() -> None:
    state = make_state(
        timestamp_s=5.0,
        round_index=2,
    )
    engine = SimulationEngine(state)

    assert engine.state == state
    assert engine.now_s == 5.0
    assert not engine.has_pending_events
    assert engine.pending_events == ()


def test_engine_schedules_events_in_deterministic_order() -> None:
    later = make_event(
        "job-later",
        timestamp_s=20.0,
        sequence=0,
    )
    earlier = make_event(
        "job-earlier",
        timestamp_s=10.0,
        sequence=1,
    )
    engine = SimulationEngine(make_state())

    engine.schedule_event(later)
    engine.schedule_event(earlier)

    assert engine.has_pending_events
    assert engine.pending_events == (earlier, later)


def test_engine_rejects_events_in_the_past() -> None:
    engine = SimulationEngine(
        make_state(timestamp_s=10.0)
    )
    past_event = make_event(
        "job-past",
        timestamp_s=5.0,
        sequence=0,
    )

    with pytest.raises(
        EventSchedulingError,
        match="before the current simulation time",
    ):
        engine.schedule_event(past_event)

    assert engine.pending_events == ()


def test_engine_rejects_processing_empty_queue() -> None:
    engine = SimulationEngine(make_state())

    with pytest.raises(
        IndexError,
        match="has no pending events",
    ):
        engine.process_next_event_batch()


def test_engine_advances_and_admits_job() -> None:
    event = make_event(
        "job-1",
        timestamp_s=10.0,
        sequence=0,
    )
    engine = SimulationEngine(
        make_state(),
        events=(event,),
    )

    processed = engine.process_next_event_batch()

    assert processed == (event,)
    assert engine.now_s == 10.0
    assert engine.state.timestamp_s == 10.0
    assert engine.state.job_by_id("job-1") == event.job
    assert (
        engine.state.job_state_by_id("job-1").status
        == "pending"
    )
    assert not engine.has_pending_events


def test_engine_processes_same_timestamp_as_one_batch() -> None:
    second = make_event(
        "job-b",
        timestamp_s=10.0,
        sequence=2,
    )
    first = make_event(
        "job-a",
        timestamp_s=10.0,
        sequence=1,
    )
    engine = SimulationEngine(
        make_state(),
        events=(second, first),
    )

    processed = engine.process_next_event_batch()

    assert processed == (first, second)
    assert tuple(job.job_id for job in engine.state.jobs) == (
        "job-a",
        "job-b",
    )
    assert not engine.has_pending_events


def test_engine_processes_only_earliest_timestamp() -> None:
    first = make_event(
        "job-1",
        timestamp_s=10.0,
        sequence=0,
    )
    second = make_event(
        "job-2",
        timestamp_s=20.0,
        sequence=1,
    )
    engine = SimulationEngine(
        make_state(),
        events=(second, first),
    )

    first_batch = engine.process_next_event_batch()

    assert first_batch == (first,)
    assert engine.now_s == 10.0
    assert engine.pending_events == (second,)

    second_batch = engine.process_next_event_batch()

    assert second_batch == (second,)
    assert engine.now_s == 20.0
    assert not engine.has_pending_events


def test_event_processing_preserves_round_index() -> None:
    event = make_event(
        "job-1",
        timestamp_s=10.0,
        sequence=0,
    )
    engine = SimulationEngine(
        make_state(round_index=7),
        events=(event,),
    )

    engine.process_next_event_batch()

    assert engine.state.round_index == 7
    assert engine.state.round_id == "round-000007"


def test_unsupported_event_failure_is_atomic() -> None:
    unsupported = SimulationEvent(
        event_id="unsupported-1",
        timestamp_s=10.0,
        sequence=0,
    )
    initial_state = make_state()
    engine = SimulationEngine(
        initial_state,
        events=(unsupported,),
    )

    with pytest.raises(
        EventProcessingError,
        match="unsupported simulation event type",
    ):
        engine.process_next_event_batch()

    assert engine.state == initial_state
    assert engine.now_s == 0.0
    assert engine.pending_events == (unsupported,)


def test_invalid_event_batch_failure_is_atomic() -> None:
    job = make_job(
        "job-1",
        submission_time_s=10.0,
    )
    first = JobSubmissionEvent(
        event_id="submit-job-1-first",
        timestamp_s=10.0,
        sequence=0,
        job=job,
    )
    duplicate = JobSubmissionEvent(
        event_id="submit-job-1-second",
        timestamp_s=10.0,
        sequence=1,
        job=job,
    )
    initial_state = make_state()
    engine = SimulationEngine(
        initial_state,
        events=(first, duplicate),
    )

    with pytest.raises(
        JobAdmissionError,
        match="job already admitted",
    ):
        engine.process_next_event_batch()

    assert engine.state == initial_state
    assert engine.now_s == 0.0
    assert engine.pending_events == (first, duplicate)


def test_identical_engines_are_deterministic() -> None:
    events = (
        make_event(
            "job-b",
            timestamp_s=20.0,
            sequence=1,
        ),
        make_event(
            "job-a",
            timestamp_s=10.0,
            sequence=0,
        ),
    )
    first_engine = SimulationEngine(
        make_state(),
        events=events,
    )
    second_engine = SimulationEngine(
        make_state(),
        events=events,
    )

    first_batches = (
        first_engine.process_next_event_batch(),
        first_engine.process_next_event_batch(),
    )
    second_batches = (
        second_engine.process_next_event_batch(),
        second_engine.process_next_event_batch(),
    )

    assert first_batches == second_batches
    assert first_engine.state == second_engine.state
    assert first_engine.now_s == second_engine.now_s
