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
)
from flexfrag.simulator import (
    ProgressAdvanceError,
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
    from flexfrag.simulator.engine import SimulationEngine

    state = with_transition_delay(make_running_state(), 10.0)
    engine = SimulationEngine(state)

    assert engine.next_boundary_timestamp_s == 30.0
    assert engine.has_pending_work

    engine.process_next_boundary()

    assert engine.now_s == 30.0
    assert engine.state.job_state_by_id("job-1").status == "completed"
    assert engine.state.job_state_by_id("job-1").attained_service_s == 20.0
    assert not engine.has_pending_work
