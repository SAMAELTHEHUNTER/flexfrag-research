from __future__ import annotations

from flexfrag.contracts import JobRuntimeState
from flexfrag.simulator.events import JobSubmissionEvent
from flexfrag.simulator.state import SimulationState


class JobAdmissionError(ValueError):
    """Raised when a job cannot be admitted into simulator state."""


def apply_job_submission(
    state: SimulationState,
    event: JobSubmissionEvent,
) -> SimulationState:
    """Admit one submitted job and return a new immutable snapshot."""

    if event.timestamp_s != state.timestamp_s:
        raise JobAdmissionError(
            f"submission event timestamp {event.timestamp_s} "
            f"does not match state timestamp {state.timestamp_s}"
        )

    if any(job.job_id == event.job.job_id for job in state.jobs):
        raise JobAdmissionError(f"job already admitted: {event.job.job_id}")

    next_jobs = tuple(
        sorted(
            (*state.jobs, event.job),
            key=lambda job: job.job_id,
        )
    )
    next_job_states = tuple(
        sorted(
            (
                *state.job_states,
                JobRuntimeState(
                    job_id=event.job.job_id,
                    status="pending",
                    last_transition_time_s=state.timestamp_s,
                ),
            ),
            key=lambda job_state: job_state.job_id,
        )
    )

    return SimulationState(
        timestamp_s=state.timestamp_s,
        round_index=state.round_index,
        evaluation_mode=state.evaluation_mode,
        cluster=state.cluster,
        jobs=next_jobs,
        job_states=next_job_states,
        active_allocations=state.active_allocations,
        gpu_pair_rates=state.gpu_pair_rates,
    )
