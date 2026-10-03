from __future__ import annotations

import math

from flexfrag.contracts import JobRuntimeState
from flexfrag.simulator.completion import next_completion_timestamp
from flexfrag.simulator.rates import effective_rates
from flexfrag.simulator.state import SimulationState


class ProgressAdvanceError(ValueError):
    """Raised when simulation progress cannot be advanced."""


def _updated_job_state(
    job_state: JobRuntimeState,
    **changes: object,
) -> JobRuntimeState:
    values = job_state.model_dump()
    values.update(changes)
    return JobRuntimeState.model_validate(values)


def advance_progress(
    state: SimulationState,
    target_timestamp_s: float,
) -> SimulationState:
    """Advance running-job progress to a target simulation time."""

    target_time = float(target_timestamp_s)

    if not math.isfinite(target_time):
        raise ProgressAdvanceError(
            "target timestamp must be finite"
        )
    if target_time < state.timestamp_s:
        raise ProgressAdvanceError(
            "progress cannot move backwards in time"
        )

    if state.gpu_pair_rates and target_time > state.timestamp_s:
        boundaries = [
            end_time
            for job_state in state.job_states
            if job_state.status == "running"
            for end_time in (job_state.transition_end_time_s,)
            if end_time is not None and end_time > state.timestamp_s
        ]
        completion_time = next_completion_timestamp(state)
        if completion_time is not None:
            boundaries.append(completion_time)
        if boundaries and target_time > min(boundaries):
            raise ProgressAdvanceError(
                "GPU pair progress must stop at the next rate-change boundary"
            )

    elapsed_s = target_time - state.timestamp_s
    jobs_by_id = {
        job.job_id: job
        for job in state.jobs
    }

    has_finished_running_job = any(
        job_state.status == "running"
        and job_state.completed_steps
        >= float(jobs_by_id[job_state.job_id].total_steps)
        for job_state in state.job_states
    )

    if elapsed_s == 0 and not has_finished_running_job:
        return state

    completed_job_ids: set[str] = set()
    next_job_states: list[JobRuntimeState] = []

    for job_state in state.job_states:
        if job_state.status != "running":
            next_job_states.append(job_state)
            continue

        job = jobs_by_id[job_state.job_id]
        throughput, _ = effective_rates(state, job.job_id)
        remaining_steps = (
            float(job.total_steps) - job_state.completed_steps
        )

        if remaining_steps <= 0:
            completed_job_ids.add(job.job_id)
            next_job_states.append(
                _updated_job_state(
                    job_state,
                    status="completed",
                    completed_steps=float(job.total_steps),
                    last_transition_time_s=state.timestamp_s,
                    transition_end_time_s=None,
                    safe_iteration_time_s=None,
                )
            )
            continue

        active_start_s = max(
            state.timestamp_s,
            job_state.transition_end_time_s
            if job_state.transition_end_time_s is not None
            else state.timestamp_s,
        )
        active_duration_s = max(0.0, target_time - active_start_s)
        potential_progress = throughput * active_duration_s

        if throughput > 0 and potential_progress >= remaining_steps:
            completion_duration_s = remaining_steps / throughput
            completion_time_s = active_start_s + completion_duration_s
            completed_job_ids.add(job.job_id)
            next_job_states.append(
                _updated_job_state(
                    job_state,
                    status="completed",
                    completed_steps=float(job.total_steps),
                    attained_service_s=(
                        job_state.attained_service_s
                        + completion_duration_s
                    ),
                    last_transition_time_s=completion_time_s,
                    transition_end_time_s=None,
                    safe_iteration_time_s=None,
                )
            )
            continue

        next_job_states.append(
            _updated_job_state(
                job_state,
                completed_steps=(
                    job_state.completed_steps
                    + potential_progress
                ),
                attained_service_s=(
                    job_state.attained_service_s + active_duration_s
                ),
            )
        )

    next_allocations = tuple(
        allocation
        for allocation in state.active_allocations
        if allocation.job_id not in completed_job_ids
    )

    return SimulationState(
        timestamp_s=target_time,
        round_index=state.round_index,
        cluster=state.cluster,
        jobs=state.jobs,
        job_states=tuple(next_job_states),
        active_allocations=next_allocations,
        gpu_pair_rates=state.gpu_pair_rates,
    )
