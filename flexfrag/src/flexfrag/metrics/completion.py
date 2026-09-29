from __future__ import annotations

from collections.abc import Sequence
from statistics import mean, median
from typing import TYPE_CHECKING

from pydantic import Field

from flexfrag.contracts import ContractModel, Identifier

if TYPE_CHECKING:
    from flexfrag.simulator.history import SimulationBoundaryRecord
    from flexfrag.simulator.state import SimulationState


class JobCompletionMetrics(ContractModel):
    """Observed completion and elapsed time for one finished job."""

    job_id: Identifier
    submission_time_s: float = Field(ge=0)
    completion_time_s: float = Field(ge=0)
    job_completion_time_s: float = Field(ge=0)
    attained_service_s: float = Field(ge=0)
    restart_count: int = Field(ge=0)
    migration_count: int = Field(ge=0)


class JobCompletionSummary(ContractModel):
    """Completion-time statistics for jobs finished during this run."""

    jobs: tuple[JobCompletionMetrics, ...] = ()
    mean_jct_s: float | None = Field(default=None, ge=0)
    median_jct_s: float | None = Field(default=None, ge=0)
    p95_jct_s: float | None = Field(default=None, ge=0)
    p99_jct_s: float | None = Field(default=None, ge=0)

    @property
    def completed_job_count(self) -> int:
        return len(self.jobs)


def _percentile(values: Sequence[float], probability: float) -> float:
    """Linear interpolation between sorted observations."""

    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + fraction * (
        ordered[upper] - ordered[lower]
    )


def summarize_job_completions(
    state: SimulationState,
    history: Sequence[SimulationBoundaryRecord],
) -> JobCompletionSummary:
    """Summarize jobs recorded as completed at simulation boundaries."""

    completion_times: dict[str, float] = {}
    for record in history:
        for job_id in record.completed_job_ids:
            if job_id in completion_times:
                raise ValueError(f"job {job_id!r} completed more than once")
            completion_times[job_id] = record.timestamp_s

    results: list[JobCompletionMetrics] = []
    for job_id, completion_time_s in completion_times.items():
        job = state.job_by_id(job_id)
        job_state = state.job_state_by_id(job_id)
        if job_state.status != "completed":
            raise ValueError(f"completed job {job_id!r} has invalid final state")
        if completion_time_s < job.submission_time_s:
            raise ValueError(
                f"job {job_id!r} completed before submission"
            )
        if job_state.last_transition_time_s != completion_time_s:
            raise ValueError(
                f"job {job_id!r} completion time differs from final state"
            )

        results.append(
            JobCompletionMetrics(
                job_id=job_id,
                submission_time_s=job.submission_time_s,
                completion_time_s=completion_time_s,
                job_completion_time_s=(
                    completion_time_s - job.submission_time_s
                ),
                attained_service_s=job_state.attained_service_s,
                restart_count=job_state.restart_count,
                migration_count=job_state.migration_count,
            )
        )

    results.sort(key=lambda result: (result.completion_time_s, result.job_id))
    if not results:
        return JobCompletionSummary()

    durations = [result.job_completion_time_s for result in results]
    return JobCompletionSummary(
        jobs=tuple(results),
        mean_jct_s=mean(durations),
        median_jct_s=median(durations),
        p95_jct_s=_percentile(durations, 0.95),
        p99_jct_s=_percentile(durations, 0.99),
    )
