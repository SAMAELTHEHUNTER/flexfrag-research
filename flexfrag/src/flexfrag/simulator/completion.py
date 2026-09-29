from __future__ import annotations

from flexfrag.contracts import Allocation, JobRuntimeState
from flexfrag.simulator.state import SimulationState


def effective_throughput(
    job_state: JobRuntimeState,
    allocation: Allocation,
) -> float:
    """Return the throughput currently used to advance one job."""

    if (
        job_state.observed_throughput_steps_per_second
        is not None
    ):
        return job_state.observed_throughput_steps_per_second

    return allocation.expected_throughput_steps_per_second


def predict_job_completion_timestamp(
    state: SimulationState,
    job_id: str,
) -> float | None:
    """Predict one running job's completion timestamp."""

    job = state.job_by_id(job_id)
    job_state = state.job_state_by_id(job_id)

    if job_state.status != "running":
        return None

    allocation = state.allocation_by_job_id(job_id)
    throughput = effective_throughput(
        job_state,
        allocation,
    )
    remaining_steps = (
        float(job.total_steps) - job_state.completed_steps
    )

    if remaining_steps <= 0:
        return state.timestamp_s

    if throughput <= 0:
        return None

    training_start_s = max(
        state.timestamp_s,
        job_state.transition_end_time_s
        if job_state.transition_end_time_s is not None
        else state.timestamp_s,
    )
    return training_start_s + remaining_steps / throughput


def next_completion_timestamp(
    state: SimulationState,
) -> float | None:
    """Return the earliest predicted running-job completion."""

    completion_timestamps = tuple(
        completion_timestamp
        for job_state in state.job_states
        if (
            completion_timestamp
            := predict_job_completion_timestamp(
                state,
                job_state.job_id,
            )
        )
        is not None
    )

    if not completion_timestamps:
        return None

    return min(completion_timestamps)
