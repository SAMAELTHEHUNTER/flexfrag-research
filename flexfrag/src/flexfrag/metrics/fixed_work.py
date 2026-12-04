"""Conservation of declared work, including jobs unfinished at the horizon."""

from __future__ import annotations

import math

from pydantic import Field, model_validator

from flexfrag.contracts import ContractModel, Identifier
from flexfrag.contracts.performance import validate_job_mode
from flexfrag.contracts.scheduling import JobStatus
from flexfrag.simulator.state import SimulationState


class JobFixedWorkAccounting(ContractModel):
    job_id: Identifier
    status: JobStatus
    effective_batch_size: int = Field(gt=0)
    target_steps: int = Field(gt=0)
    initial_completed_steps: float = Field(ge=0, allow_inf_nan=False)
    final_completed_steps: float = Field(ge=0, allow_inf_nan=False)
    remaining_steps: float = Field(ge=0, allow_inf_nan=False)
    observed_processed_samples: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def conserve_work(self) -> JobFixedWorkAccounting:
        if not (
            self.initial_completed_steps
            <= self.final_completed_steps
            <= self.target_steps
        ):
            raise ValueError("fixed-work progress must be monotone and bounded")
        if not math.isclose(
            self.remaining_steps + self.final_completed_steps,
            self.target_steps,
            rel_tol=1e-9,
            abs_tol=1e-6,
        ):
            raise ValueError("remaining and completed steps disagree with target")
        expected = (
            self.final_completed_steps - self.initial_completed_steps
        ) * self.effective_batch_size
        if not math.isclose(
            self.observed_processed_samples, expected, rel_tol=1e-9, abs_tol=1e-6
        ):
            raise ValueError("observed samples disagree with progress and batch")
        if self.status == "completed" and self.remaining_steps != 0:
            raise ValueError("completed job has remaining work")
        return self


class FixedWorkAccounting(ContractModel):
    """Work of all jobs admitted by the horizon, not just the completed cohort."""

    jobs: tuple[JobFixedWorkAccounting, ...]
    completed_job_count: int = Field(ge=0)
    unfinished_job_count: int = Field(ge=0)
    target_processed_samples: float = Field(ge=0, allow_inf_nan=False)
    initial_processed_samples: float = Field(ge=0, allow_inf_nan=False)
    observed_processed_samples: float = Field(ge=0, allow_inf_nan=False)
    remaining_processed_samples: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def reconcile_totals(self) -> FixedWorkAccounting:
        if len({job.job_id for job in self.jobs}) != len(self.jobs):
            raise ValueError("duplicate fixed-work job ID")
        completed = sum(job.status == "completed" for job in self.jobs)
        if (self.completed_job_count, self.unfinished_job_count) != (
            completed,
            len(self.jobs) - completed,
        ):
            raise ValueError("fixed-work job counts disagree with rows")
        expected = {
            "target_processed_samples": sum(
                j.target_steps * j.effective_batch_size for j in self.jobs
            ),
            "initial_processed_samples": sum(
                j.initial_completed_steps * j.effective_batch_size for j in self.jobs
            ),
            "observed_processed_samples": sum(
                j.observed_processed_samples for j in self.jobs
            ),
            "remaining_processed_samples": sum(
                j.remaining_steps * j.effective_batch_size for j in self.jobs
            ),
        }
        for name, value in expected.items():
            if not math.isclose(getattr(self, name), value, rel_tol=1e-9, abs_tol=1e-6):
                raise ValueError(
                    "fixed-work aggregate disagrees with job rows: " + name
                )
        return self


def summarize_fixed_work(
    initial: SimulationState, final: SimulationState
) -> FixedWorkAccounting:
    if initial.evaluation_mode != "fixed_work" or final.evaluation_mode != "fixed_work":
        raise ValueError("work accounting requires fixed_work states")
    if final.timestamp_s < initial.timestamp_s:
        raise ValueError("final state precedes initial state")
    initial_jobs = {job.job_id: job for job in initial.jobs}
    final_ids = {job.job_id for job in final.jobs}
    if not set(initial_jobs) <= final_ids:
        raise ValueError("initial job disappeared from final state")
    rows = []
    for job in sorted(final.jobs, key=lambda item: item.job_id):
        validate_job_mode(job, "fixed_work")
        if job.job_id in initial_jobs and job != initial_jobs[job.job_id]:
            raise ValueError("fixed-work job definition changed during experiment")
        before = (
            initial.job_state_by_id(job.job_id).completed_steps
            if job.job_id in initial_jobs
            else 0.0
        )
        after = final.job_state_by_id(job.job_id)
        batch = job.configurations[0].effective_batch_size
        rows.append(
            JobFixedWorkAccounting(
                job_id=job.job_id,
                status=after.status,
                effective_batch_size=batch,
                target_steps=job.total_steps,
                initial_completed_steps=before,
                final_completed_steps=after.completed_steps,
                remaining_steps=job.total_steps - after.completed_steps,
                observed_processed_samples=(after.completed_steps - before) * batch,
            )
        )
    completed = sum(row.status == "completed" for row in rows)
    return FixedWorkAccounting(
        jobs=tuple(rows),
        completed_job_count=completed,
        unfinished_job_count=len(rows) - completed,
        target_processed_samples=sum(
            r.target_steps * r.effective_batch_size for r in rows
        ),
        initial_processed_samples=sum(
            r.initial_completed_steps * r.effective_batch_size for r in rows
        ),
        observed_processed_samples=sum(r.observed_processed_samples for r in rows),
        remaining_processed_samples=sum(
            r.remaining_steps * r.effective_batch_size for r in rows
        ),
    )
