import pytest

from flexfrag.contracts import (
    Allocation,
    ClusterSpec,
    JobConfiguration,
    JobRuntimeState,
    JobSpec,
    JobStatus,
    NodeSpec,
    ReplicaPlacement,
)
from flexfrag.simulator import (
    SimulationState,
    effective_throughput,
    next_completion_timestamp,
    predict_job_completion_timestamp,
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
    total_steps: int = 100,
) -> JobSpec:
    return JobSpec(
        job_id=job_id,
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
    job_id: str,
    *,
    throughput: float,
) -> Allocation:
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
        expected_throughput_steps_per_second=throughput,
        expected_goodput_samples_per_second=160.0,
    )


def make_single_job_state(
    *,
    timestamp_s: float = 0.0,
    status: JobStatus = "running",
    total_steps: int = 100,
    completed_steps: float = 0.0,
    expected_throughput: float = 5.0,
    observed_throughput: float | None = None,
) -> SimulationState:
    job = make_job(
        "job-1",
        total_steps=total_steps,
    )
    job_state = JobRuntimeState(
        job_id=job.job_id,
        status=status,
        completed_steps=completed_steps,
        observed_throughput_steps_per_second=(
            observed_throughput
        ),
    )
    allocations = (
        (
            make_allocation(
                job.job_id,
                throughput=expected_throughput,
            ),
        )
        if status == "running"
        else ()
    )

    return SimulationState(
        timestamp_s=timestamp_s,
        cluster=make_cluster(),
        jobs=(job,),
        job_states=(job_state,),
        active_allocations=allocations,
    )


def test_effective_throughput_uses_expected_value() -> None:
    state = make_single_job_state(
        expected_throughput=4.0,
    )
    job_state = state.job_state_by_id("job-1")
    allocation = state.allocation_by_job_id("job-1")

    assert effective_throughput(job_state, allocation) == 4.0


def test_effective_throughput_prefers_observed_value() -> None:
    state = make_single_job_state(
        expected_throughput=4.0,
        observed_throughput=7.0,
    )
    job_state = state.job_state_by_id("job-1")
    allocation = state.allocation_by_job_id("job-1")

    assert effective_throughput(job_state, allocation) == 7.0


def test_predicts_completion_from_remaining_work() -> None:
    state = make_single_job_state(
        timestamp_s=20.0,
        total_steps=100,
        completed_steps=40.0,
        expected_throughput=10.0,
    )

    completion_time = predict_job_completion_timestamp(
        state,
        "job-1",
    )

    assert completion_time == 26.0


def test_observed_throughput_changes_prediction() -> None:
    state = make_single_job_state(
        timestamp_s=20.0,
        total_steps=100,
        completed_steps=40.0,
        expected_throughput=2.0,
        observed_throughput=12.0,
    )

    completion_time = predict_job_completion_timestamp(
        state,
        "job-1",
    )

    assert completion_time == 25.0


def test_zero_throughput_has_no_predicted_completion() -> None:
    state = make_single_job_state(
        expected_throughput=0.0,
    )

    assert (
        predict_job_completion_timestamp(state, "job-1")
        is None
    )
    assert next_completion_timestamp(state) is None


def test_nonrunning_job_has_no_predicted_completion() -> None:
    state = make_single_job_state(status="pending")

    assert (
        predict_job_completion_timestamp(state, "job-1")
        is None
    )
    assert next_completion_timestamp(state) is None


def test_running_job_with_finished_work_completes_now() -> None:
    state = make_single_job_state(
        timestamp_s=20.0,
        total_steps=100,
        completed_steps=100.0,
    )

    assert (
        predict_job_completion_timestamp(state, "job-1")
        == 20.0
    )


def test_next_completion_returns_earliest_running_job() -> None:
    job_a = make_job("job-a")
    job_b = make_job("job-b")
    state = SimulationState(
        timestamp_s=0.0,
        cluster=make_cluster(),
        jobs=(job_a, job_b),
        job_states=(
            JobRuntimeState(
                job_id="job-a",
                status="running",
            ),
            JobRuntimeState(
                job_id="job-b",
                status="running",
            ),
        ),
        active_allocations=(
            make_allocation(
                "job-a",
                throughput=10.0,
            ),
            make_allocation(
                "job-b",
                throughput=20.0,
            ),
        ),
    )

    assert next_completion_timestamp(state) == 5.0


def test_unknown_job_prediction_raises_key_error() -> None:
    state = make_single_job_state(status="pending")

    with pytest.raises(
        KeyError,
        match="unknown simulation job ID",
    ):
        predict_job_completion_timestamp(
            state,
            "missing",
        )


@pytest.mark.parametrize(
    ("timestamp_s", "expected_completion_s"),
    [(0.0, 30.0), (5.0, 30.0), (10.0, 30.0), (20.0, 40.0)],
)
def test_completion_prediction_accounts_for_transition_delay(
    timestamp_s: float,
    expected_completion_s: float,
) -> None:
    values = make_single_job_state(timestamp_s=timestamp_s).model_dump()
    values["job_states"][0].update(
        last_transition_time_s=0.0,
        transition_end_time_s=10.0,
    )
    state = SimulationState.model_validate(values)

    assert (
        predict_job_completion_timestamp(state, "job-1")
        == expected_completion_s
    )
    assert next_completion_timestamp(state) == expected_completion_s


def test_delayed_job_with_zero_throughput_has_no_completion() -> None:
    values = make_single_job_state(expected_throughput=0.0).model_dump()
    values["job_states"][0].update(
        last_transition_time_s=0.0,
        transition_end_time_s=10.0,
    )
    state = SimulationState.model_validate(values)

    assert predict_job_completion_timestamp(state, "job-1") is None
    assert next_completion_timestamp(state) is None
