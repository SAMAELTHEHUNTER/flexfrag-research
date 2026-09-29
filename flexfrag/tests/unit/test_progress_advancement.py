import math

import pytest

from flexfrag.contracts import (
    Allocation,
    ClusterSpec,
    JobConfiguration,
    JobRuntimeState,
    JobSpec,
    NodeSpec,
    ReplicaPlacement,
    SchedulingDecision,
    SchedulingRound,
)
from flexfrag.metrics import (
    JobCompletionSummary,
    TimeWeightedMetrics,
    summarize_job_completions,
    summarize_time_weighted_metrics,
)
from flexfrag.policies import NoOpPolicy
from flexfrag.simulator import (
    JobSubmissionEvent,
    ProgressAdvanceError,
    SimulationBoundaryRecord,
    SimulationEngine,
    SimulationState,
    advance_progress,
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
    *,
    total_steps: int = 100,
) -> JobSpec:
    return JobSpec(
        job_id="job-1",
        application="training-workload",
        submission_time_s=0.0,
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


def make_allocation(
    *,
    expected_throughput: float = 5.0,
) -> Allocation:
    return Allocation(
        allocation_id="allocation-1",
        job_id="job-1",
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


def make_running_state(
    *,
    timestamp_s: float = 0.0,
    round_index: int = 0,
    total_steps: int = 100,
    completed_steps: float = 0.0,
    attained_service_s: float = 0.0,
    expected_throughput: float = 5.0,
    observed_throughput: float | None = None,
) -> SimulationState:
    job = make_job(total_steps=total_steps)
    return SimulationState(
        timestamp_s=timestamp_s,
        round_index=round_index,
        cluster=make_cluster(),
        jobs=(job,),
        job_states=(
            JobRuntimeState(
                job_id=job.job_id,
                status="running",
                completed_steps=completed_steps,
                attained_service_s=attained_service_s,
                observed_throughput_steps_per_second=(
                    observed_throughput
                ),
            ),
        ),
        active_allocations=(
            make_allocation(
                expected_throughput=expected_throughput,
            ),
        ),
    )


def test_zero_duration_returns_original_state() -> None:
    state = make_running_state(timestamp_s=10.0)

    result = advance_progress(state, 10.0)

    assert result is state


def test_progress_rejects_backwards_time() -> None:
    state = make_running_state(timestamp_s=10.0)

    with pytest.raises(
        ProgressAdvanceError,
        match="cannot move backwards",
    ):
        advance_progress(state, 9.0)


@pytest.mark.parametrize(
    "invalid_timestamp",
    [math.inf, -math.inf, math.nan],
)
def test_progress_rejects_nonfinite_time(
    invalid_timestamp: float,
) -> None:
    state = make_running_state()

    with pytest.raises(
        ProgressAdvanceError,
        match="target timestamp must be finite",
    ):
        advance_progress(state, invalid_timestamp)


def test_pending_job_does_not_make_progress() -> None:
    job = make_job()
    state = SimulationState(
        timestamp_s=0.0,
        cluster=make_cluster(),
        jobs=(job,),
        job_states=(
            JobRuntimeState(
                job_id=job.job_id,
                status="pending",
            ),
        ),
    )

    result = advance_progress(state, 10.0)
    job_state = result.job_state_by_id("job-1")

    assert result.timestamp_s == 10.0
    assert job_state.status == "pending"
    assert job_state.completed_steps == 0.0
    assert job_state.attained_service_s == 0.0


def test_running_job_uses_expected_throughput() -> None:
    state = make_running_state(
        expected_throughput=4.0,
    )

    result = advance_progress(state, 10.0)
    job_state = result.job_state_by_id("job-1")

    assert job_state.status == "running"
    assert job_state.completed_steps == 40.0
    assert job_state.attained_service_s == 10.0
    assert result.active_allocations == state.active_allocations


def test_observed_throughput_overrides_expected_throughput() -> None:
    state = make_running_state(
        expected_throughput=2.0,
        observed_throughput=5.0,
    )

    result = advance_progress(state, 10.0)
    job_state = result.job_state_by_id("job-1")

    assert job_state.completed_steps == 50.0
    assert job_state.attained_service_s == 10.0


def test_zero_throughput_accumulates_service_without_progress() -> None:
    state = make_running_state(
        expected_throughput=0.0,
    )

    result = advance_progress(state, 10.0)
    job_state = result.job_state_by_id("job-1")

    assert job_state.status == "running"
    assert job_state.completed_steps == 0.0
    assert job_state.attained_service_s == 10.0
    assert result.active_allocations == state.active_allocations


def test_completion_uses_exact_completion_time() -> None:
    state = make_running_state(
        timestamp_s=10.0,
        total_steps=100,
        completed_steps=40.0,
        attained_service_s=3.0,
        expected_throughput=10.0,
    )

    result = advance_progress(state, 30.0)
    job_state = result.job_state_by_id("job-1")

    assert result.timestamp_s == 30.0
    assert job_state.status == "completed"
    assert job_state.completed_steps == 100.0
    assert job_state.attained_service_s == 9.0
    assert job_state.last_transition_time_s == 16.0
    assert result.active_allocations == ()


def test_progress_does_not_modify_original_state() -> None:
    state = make_running_state(
        expected_throughput=4.0,
    )
    original_json = state.model_dump_json()

    advance_progress(state, 10.0)

    assert state.model_dump_json() == original_json
    assert (
        state.job_state_by_id("job-1").completed_steps
        == 0.0
    )


def test_progress_preserves_round_index() -> None:
    state = make_running_state(
        round_index=7,
        expected_throughput=4.0,
    )

    result = advance_progress(state, 10.0)

    assert result.round_index == 7
    assert result.round_id == state.round_id


def test_progress_advancement_is_deterministic() -> None:
    state = make_running_state(
        completed_steps=10.0,
        expected_throughput=4.0,
    )

    first_result = advance_progress(state, 10.0)
    second_result = advance_progress(state, 10.0)

    assert first_result == second_result


def with_transition_delay(
    state: SimulationState,
    end_time_s: float,
) -> SimulationState:
    values = state.model_dump()
    values["job_states"][0].update(
        last_transition_time_s=0.0,
        transition_end_time_s=end_time_s,
    )
    return SimulationState.model_validate(values)


@pytest.mark.parametrize(
    ("target_s", "steps", "service_s"),
    [(5.0, 0.0, 0.0), (10.0, 0.0, 0.0), (15.0, 25.0, 5.0)],
)
def test_transition_delay_blocks_progress_and_service(
    target_s: float,
    steps: float,
    service_s: float,
) -> None:
    state = with_transition_delay(make_running_state(), 10.0)

    result = advance_progress(state, target_s)
    job_state = result.job_state_by_id("job-1")

    assert job_state.status == "running"
    assert job_state.completed_steps == steps
    assert job_state.attained_service_s == service_s
    assert result.active_allocations == state.active_allocations
    assert state.job_state_by_id("job-1").completed_steps == 0.0


def test_delayed_progress_is_independent_of_time_splitting() -> None:
    state = with_transition_delay(make_running_state(), 10.0)

    direct = advance_progress(state, 15.0)
    split = advance_progress(advance_progress(state, 5.0), 15.0)

    assert split == direct


def test_delayed_completion_records_exact_time_and_clears_delay() -> None:
    state = with_transition_delay(make_running_state(), 10.0)

    result = advance_progress(state, 40.0)
    job_state = result.job_state_by_id("job-1")

    assert job_state.status == "completed"
    assert job_state.completed_steps == 100.0
    assert job_state.attained_service_s == 20.0
    assert job_state.last_transition_time_s == 30.0
    assert job_state.transition_end_time_s is None
    assert result.active_allocations == ()


def test_zero_throughput_service_excludes_transition_delay() -> None:
    state = with_transition_delay(
        make_running_state(expected_throughput=0.0),
        10.0,
    )

    result = advance_progress(state, 15.0)
    job_state = result.job_state_by_id("job-1")

    assert job_state.completed_steps == 0.0
    assert job_state.attained_service_s == 5.0


def test_engine_uses_delayed_completion_boundary() -> None:
    state = with_transition_delay(make_running_state(), 10.0)
    engine = SimulationEngine(state)

    assert engine.next_boundary_timestamp_s == 10.0
    assert engine.has_pending_work

    engine.process_next_boundary()

    assert engine.now_s == 10.0
    assert engine.state.job_state_by_id("job-1").status == "running"
    assert engine.state.job_state_by_id("job-1").attained_service_s == 0.0
    resume_snapshot = engine.history[0].snapshot_metrics
    assert resume_snapshot is not None
    assert resume_snapshot.transitioning_job_count == 0
    assert resume_snapshot.estimated_goodput_samples_per_second == 160.0

    assert engine.next_boundary_timestamp_s == 30.0
    engine.process_next_boundary()

    assert engine.now_s == 30.0
    assert engine.state.job_state_by_id("job-1").status == "completed"
    assert engine.state.job_state_by_id("job-1").attained_service_s == 20.0
    assert not engine.has_pending_work


def make_history_submission(
    job_id: str,
    timestamp_s: float,
    sequence: int,
) -> JobSubmissionEvent:
    values = make_job().model_dump()
    values.update(
        job_id=job_id,
        submission_time_s=timestamp_s,
    )
    return JobSubmissionEvent(
        event_id=f"submit-{job_id}",
        timestamp_s=timestamp_s,
        sequence=sequence,
        job=JobSpec.model_validate(values),
    )


@pytest.mark.parametrize("with_policy", [False, True])
def test_engine_records_ordered_boundary_history(with_policy: bool) -> None:
    state = make_running_state(total_steps=25)
    events = (
        make_history_submission("job-2", 5.0, 0),
        make_history_submission("job-3", 10.0, 1),
    )
    engine = SimulationEngine(
        state,
        events=events,
        policy=NoOpPolicy() if with_policy else None,
    )

    assert engine.history == ()
    engine.process_next_boundary()

    first_snapshot = engine.history
    first = first_snapshot[0]
    assert first.boundary_index == 0
    assert first.timestamp_s == 5.0
    assert first.round_id == state.round_id
    assert first.processed_event_ids == ("submit-job-2",)
    assert first.submitted_job_ids == ("job-2",)
    assert first.completed_job_ids == ("job-1",)
    assert first.decision == engine.last_decision
    assert (first.decision is not None) == with_policy

    engine.process_next_boundary()

    assert len(first_snapshot) == 1
    assert len(engine.history) == 2
    second = engine.history[1]
    assert second.boundary_index == 1
    assert second.timestamp_s == 10.0
    assert second.processed_event_ids == ("submit-job-3",)
    assert second.submitted_job_ids == ("job-3",)
    assert second.completed_job_ids == ()
    assert second.decision == engine.last_decision
    assert not engine.has_pending_work

    for record in engine.history:
        restored = SimulationBoundaryRecord.model_validate_json(
            record.model_dump_json()
        )
        assert restored == record


class FailingHistoryPolicy(NoOpPolicy):
    def schedule(
        self,
        scheduling_round: SchedulingRound,
    ) -> SchedulingDecision:
        raise ValueError("intentional history test failure")


def test_failed_boundary_does_not_change_history_or_engine() -> None:
    state = make_running_state(total_steps=25)
    event = make_history_submission("job-2", 5.0, 0)
    engine = SimulationEngine(
        state,
        events=(event,),
        policy=FailingHistoryPolicy(),
    )
    original_state_json = engine.state.model_dump_json()
    original_events = engine.pending_events

    with pytest.raises(ValueError, match="intentional history test failure"):
        engine.process_next_boundary()

    assert engine.history == ()
    assert engine.now_s == 0.0
    assert engine.state.model_dump_json() == original_state_json
    assert engine.pending_events == original_events
    assert engine.last_decision is None


def test_completion_only_history_is_deterministic() -> None:
    state = make_running_state(total_steps=25)
    first_engine = SimulationEngine(state)
    second_engine = SimulationEngine(state)

    first_engine.process_next_boundary()
    second_engine.process_next_boundary()

    assert first_engine.history == second_engine.history
    record = first_engine.history[0]
    assert record.timestamp_s == 5.0
    assert record.processed_event_ids == ()
    assert record.submitted_job_ids == ()
    assert record.completed_job_ids == ("job-1",)
    assert record.decision is None

    original_history = first_engine.history
    with pytest.raises(IndexError):
        first_engine.process_next_boundary()
    assert first_engine.history == original_history


def test_zero_throughput_transition_end_is_processed() -> None:
    state = with_transition_delay(
        make_running_state(expected_throughput=0.0),
        10.0,
    )
    engine = SimulationEngine(state)

    assert engine.has_pending_work
    assert engine.next_boundary_timestamp_s == 10.0

    engine.process_next_boundary()

    assert engine.now_s == 10.0
    assert engine.state.job_state_by_id("job-1").status == "running"
    assert engine.state.job_state_by_id("job-1").attained_service_s == 0.0
    assert engine.history[0].completed_job_ids == ()
    assert engine.next_boundary_timestamp_s is None
    assert not engine.has_pending_work


def test_time_weighted_metrics_span_delay_and_training() -> None:
    state = with_transition_delay(make_running_state(), 10.0)
    engine = SimulationEngine(state)

    engine.process_next_boundary()
    engine.process_next_boundary()

    summary = summarize_time_weighted_metrics(
        engine.initial_snapshot_metrics,
        engine.history,
    )

    assert summary.start_time_s == 0.0
    assert summary.end_time_s == 30.0
    assert summary.duration_s == 30.0
    assert summary.cpu_millicore_seconds == 30000.0
    assert summary.memory_mib_seconds == 61440.0
    assert summary.gpu_milli_seconds == 0.0
    assert summary.estimated_goodput_samples == 3200.0
    assert summary.average_estimated_goodput_samples_per_second == (
        pytest.approx(3200.0 / 30.0)
    )
    assert summary.cpu_allocation_ratio == 0.125
    assert summary.memory_allocation_ratio == 0.0625
    assert summary.gpu_allocation_ratio is None

    restored = TimeWeightedMetrics.model_validate_json(
        summary.model_dump_json()
    )
    assert restored == summary


def test_empty_history_has_zero_duration() -> None:
    engine = SimulationEngine(make_running_state())

    summary = summarize_time_weighted_metrics(
        engine.initial_snapshot_metrics,
        engine.history,
    )

    assert summary.duration_s == 0.0
    assert summary.cpu_millicore_seconds == 0.0
    assert summary.estimated_goodput_samples == 0.0
    assert summary.average_estimated_goodput_samples_per_second is None
    assert summary.cpu_allocation_ratio is None


def test_zero_throughput_delay_reserves_resources_without_goodput() -> None:
    state = with_transition_delay(
        make_running_state(expected_throughput=0.0),
        10.0,
    )
    engine = SimulationEngine(state)
    engine.process_next_boundary()

    summary = summarize_time_weighted_metrics(
        engine.initial_snapshot_metrics,
        engine.history,
    )

    assert summary.duration_s == 10.0
    assert summary.cpu_millicore_seconds == 10000.0
    assert summary.memory_mib_seconds == 20480.0
    assert summary.estimated_goodput_samples == 0.0
    assert summary.average_estimated_goodput_samples_per_second == 0.0
    assert summary.cpu_allocation_ratio == 0.125


def test_delayed_job_completion_metrics_use_actual_finish_time() -> None:
    state = with_transition_delay(make_running_state(), 10.0)
    engine = SimulationEngine(state)

    engine.process_next_boundary()
    engine.process_next_boundary()
    summary = summarize_job_completions(engine.state, engine.history)

    assert summary.completed_job_count == 1
    job = summary.jobs[0]
    assert job.job_id == "job-1"
    assert job.submission_time_s == 0.0
    assert job.completion_time_s == 30.0
    assert job.job_completion_time_s == 30.0
    assert job.attained_service_s == 20.0
    assert summary.mean_jct_s == 30.0
    assert summary.median_jct_s == 30.0
    assert summary.p95_jct_s == 30.0
    assert summary.p99_jct_s == 30.0

    restored = JobCompletionSummary.model_validate_json(
        summary.model_dump_json()
    )
    assert restored == summary


def test_two_job_completion_summary_and_percentiles() -> None:
    values = make_running_state(total_steps=25).model_dump()

    second_job = make_job(total_steps=50).model_dump()
    second_job["job_id"] = "job-2"
    second_state = JobRuntimeState(
        job_id="job-2",
        status="running",
    ).model_dump()
    second_allocation = make_allocation().model_dump()
    second_allocation["allocation_id"] = "allocation-2"
    second_allocation["job_id"] = "job-2"

    values["jobs"] = [*values["jobs"], second_job]
    values["job_states"] = [*values["job_states"], second_state]
    values["active_allocations"] = [
        *values["active_allocations"],
        second_allocation,
    ]
    state = SimulationState.model_validate(values)
    engine = SimulationEngine(state)

    assert engine.next_boundary_timestamp_s == 5.0
    engine.process_next_boundary()
    assert engine.next_boundary_timestamp_s == 10.0
    engine.process_next_boundary()

    summary = summarize_job_completions(engine.state, engine.history)

    assert summary.completed_job_count == 2
    assert [job.job_id for job in summary.jobs] == ["job-1", "job-2"]
    assert [job.job_completion_time_s for job in summary.jobs] == [
        5.0,
        10.0,
    ]
    assert summary.mean_jct_s == 7.5
    assert summary.median_jct_s == 7.5
    assert summary.p95_jct_s == pytest.approx(9.75)
    assert summary.p99_jct_s == pytest.approx(9.95)


def test_no_completed_jobs_have_no_jct_statistics() -> None:
    engine = SimulationEngine(make_running_state())

    summary = summarize_job_completions(engine.state, engine.history)

    assert summary.completed_job_count == 0
    assert summary.jobs == ()
    assert summary.mean_jct_s is None
    assert summary.median_jct_s is None
    assert summary.p95_jct_s is None
    assert summary.p99_jct_s is None
