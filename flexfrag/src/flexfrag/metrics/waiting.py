from __future__ import annotations

from collections.abc import Sequence
from statistics import mean
from typing import TYPE_CHECKING

from pydantic import Field

from flexfrag.contracts import ContractModel, Identifier

if TYPE_CHECKING:
    from flexfrag.simulator.history import SimulationBoundaryRecord
    from flexfrag.simulator.state import SimulationState


class JobPendingTime(ContractModel):
    """Time observed in the pending state during an experiment."""

    job_id: Identifier
    observed_pending_s: float = Field(ge=0)
    completed_at_horizon: bool


class PendingTimeSummary(ContractModel):
    """Pending time for every admitted job, including unfinished jobs."""

    start_time_s: float = Field(ge=0)
    end_time_s: float = Field(ge=0)
    jobs: tuple[JobPendingTime, ...] = ()
    mean_observed_pending_s: float | None = Field(default=None, ge=0)
    p99_observed_pending_s: float | None = Field(default=None, ge=0)


def summarize_pending_times(
    initial_state: SimulationState,
    final_state: SimulationState,
    history: Sequence[SimulationBoundaryRecord],
) -> PendingTimeSummary:
    """Integrate each pending interval between recorded boundaries.

    Wait before the initial snapshot is excluded. A still-pending job
    contributes wait until the last recorded boundary (the run horizon).
    """
    if final_state.timestamp_s < initial_state.timestamp_s:
        raise ValueError("final state precedes the initial state")
    statuses = {
        state.job_id: state.status for state in initial_state.job_states
    }
    pending_seconds = {job_id: 0.0 for job_id in statuses}
    previous_time_s = initial_state.timestamp_s

    for index, record in enumerate(history):
        if record.boundary_index != index:
            raise ValueError("boundary indices must be contiguous")
        if record.timestamp_s < previous_time_s:
            raise ValueError("boundary history must be ordered in time")

        elapsed_s = record.timestamp_s - previous_time_s
        for job_id, status in statuses.items():
            if status == "pending":
                pending_seconds[job_id] += elapsed_s

        for job_id in record.submitted_job_ids:
            if job_id in statuses:
                raise ValueError(f"job {job_id!r} submitted more than once")
            job = final_state.job_by_id(job_id)
            if job.submission_time_s != record.timestamp_s:
                raise ValueError("submission time differs from boundary")
            statuses[job_id] = "pending"
            pending_seconds[job_id] = 0.0

        for job_id in record.completed_job_ids:
            if statuses.get(job_id) != "running":
                raise ValueError("completed job was not running")
            statuses[job_id] = "completed"

        if record.decision is not None:
            for job_id in record.decision.preempt_job_ids:
                if statuses.get(job_id) != "running":
                    raise ValueError("preempted job was not running")
                statuses[job_id] = "pending"
            for allocation in record.decision.allocations:
                if statuses.get(allocation.job_id) not in {
                    "running", "pending"
                }:
                    raise ValueError("allocated job is not schedulable")
                statuses[allocation.job_id] = "running"

        previous_time_s = record.timestamp_s

    if previous_time_s != final_state.timestamp_s:
        raise ValueError("history does not end at the final state")
    final_statuses = {
        state.job_id: state.status for state in final_state.job_states
    }
    if statuses != final_statuses:
        raise ValueError("history job statuses differ from final state")

    results = tuple(
        JobPendingTime(
            job_id=job_id,
            observed_pending_s=pending_seconds[job_id],
            completed_at_horizon=status == "completed",
        )
        for job_id, status in sorted(statuses.items())
    )
    if not results:
        return PendingTimeSummary(
            start_time_s=initial_state.timestamp_s,
            end_time_s=final_state.timestamp_s,
        )

    ordered = sorted(job.observed_pending_s for job in results)
    p99_position = (len(ordered) - 1) * 0.99
    lower = int(p99_position)
    upper = min(lower + 1, len(ordered) - 1)
    p99 = ordered[lower] + (p99_position - lower) * (
        ordered[upper] - ordered[lower]
    )
    return PendingTimeSummary(
        start_time_s=initial_state.timestamp_s,
        end_time_s=final_state.timestamp_s,
        jobs=results,
        mean_observed_pending_s=mean(ordered),
        p99_observed_pending_s=p99,
    )
