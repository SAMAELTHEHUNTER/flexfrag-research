from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, model_validator

from flexfrag.contracts.allocation import Allocation
from flexfrag.contracts.cluster import (
    AttributeValue,
    ClusterSpec,
    ContractModel,
    Identifier,
)
from flexfrag.contracts.interference import GPUPairRateEstimate
from flexfrag.contracts.validation import validate_active_allocations
from flexfrag.contracts.workload import JobSpec

JobStatus = Literal["pending", "running", "completed", "failed"]


class JobRuntimeState(ContractModel):
    """Observed mutable state of one job at a scheduling round."""

    job_id: Identifier
    status: JobStatus
    completed_steps: float = Field(default=0.0, ge=0)
    attained_service_s: float = Field(default=0.0, ge=0)
    observed_throughput_steps_per_second: float | None = Field(
        default=None,
        ge=0,
    )
    observed_goodput_samples_per_second: float | None = Field(
        default=None,
        ge=0,
    )
    observed_interference: float = Field(default=0.0, ge=0)
    restart_count: int = Field(default=0, ge=0)
    migration_count: int = Field(default=0, ge=0)
    last_transition_time_s: float | None = Field(default=None, ge=0)
    transition_end_time_s: float | None = Field(default=None, ge=0)
    safe_iteration_time_s: float | None = Field(default=None, ge=0)
    attributes: dict[str, AttributeValue] = Field(default_factory=dict)


class SchedulingRound(ContractModel):
    """Complete normalized input supplied to a scheduling policy."""

    round_id: Identifier
    timestamp_s: float = Field(ge=0)
    cluster: ClusterSpec
    jobs: tuple[JobSpec, ...] = ()
    job_states: tuple[JobRuntimeState, ...] = ()
    active_allocations: tuple[Allocation, ...] = ()
    gpu_pair_rates: tuple[GPUPairRateEstimate, ...] = ()
    attributes: dict[str, AttributeValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_round_state(self) -> SchedulingRound:
        job_ids = [job.job_id for job in self.jobs]
        if len(job_ids) != len(set(job_ids)):
            raise ValueError("scheduling round contains duplicate job IDs")

        state_ids = [state.job_id for state in self.job_states]
        if len(state_ids) != len(set(state_ids)):
            raise ValueError(
                "scheduling round contains duplicate job-state IDs"
            )

        if set(job_ids) != set(state_ids):
            raise ValueError(
                "every scheduling-round job must have exactly one state"
            )

        jobs_by_id = {job.job_id: job for job in self.jobs}
        validate_active_allocations(
            self.active_allocations,
            jobs_by_id,
            self.cluster,
        )

        allocated_job_ids = {
            allocation.job_id
            for allocation in self.active_allocations
        }
        running_job_ids = {
            state.job_id
            for state in self.job_states
            if state.status == "running"
        }

        if allocated_job_ids != running_job_ids:
            raise ValueError(
                "running jobs and active allocations must match"
            )

        for job in self.jobs:
            if job.submission_time_s > self.timestamp_s:
                raise ValueError(
                    f"job {job.job_id!r} has not been submitted yet"
                )

            state = next(
                state
                for state in self.job_states
                if state.job_id == job.job_id
            )
            if state.completed_steps > job.total_steps:
                raise ValueError(
                    f"job {job.job_id!r} exceeds its total work"
                )

            if (
                state.last_transition_time_s is not None
                and state.last_transition_time_s > self.timestamp_s
            ):
                raise ValueError(
                    f"job {job.job_id!r} has a future transition time"
                )

            if state.transition_end_time_s is not None:
                if state.status != "running":
                    raise ValueError(
                        f"job {job.job_id!r} has a transition delay "
                        "while it is not running"
                    )
                if state.last_transition_time_s is None:
                    raise ValueError(
                        f"job {job.job_id!r} has a transition delay "
                        "without a transition start time"
                    )
                if (
                    state.transition_end_time_s
                    < state.last_transition_time_s
                ):
                    raise ValueError(
                        f"job {job.job_id!r} has a transition end "
                        "before its transition start"
                    )

            if state.safe_iteration_time_s is not None:
                if state.status != "running":
                    raise ValueError(
                        f"job {job.job_id!r} has a safe iteration "
                        "while it is not running"
                    )
                if state.safe_iteration_time_s > self.timestamp_s:
                    raise ValueError(
                        f"job {job.job_id!r} has a future safe iteration"
                    )

        return self


class SchedulingDecision(ContractModel):
    """Normalized output returned by a scheduling policy."""

    decision_id: Identifier
    round_id: Identifier
    timestamp_s: float = Field(ge=0)
    allocations: tuple[Allocation, ...] = ()
    preempt_job_ids: tuple[Identifier, ...] = ()
    pending_job_ids: tuple[Identifier, ...] = ()
    objective_components: dict[str, float] = Field(default_factory=dict)
    diagnostics: dict[str, AttributeValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_decision(self) -> SchedulingDecision:
        allocation_ids = [
            allocation.allocation_id for allocation in self.allocations
        ]
        if len(allocation_ids) != len(set(allocation_ids)):
            raise ValueError(
                "scheduling decision contains duplicate allocation IDs"
            )

        allocated_job_ids = [
            allocation.job_id for allocation in self.allocations
        ]
        if len(allocated_job_ids) != len(set(allocated_job_ids)):
            raise ValueError(
                "scheduling decision allocates a job more than once"
            )

        if len(self.preempt_job_ids) != len(set(self.preempt_job_ids)):
            raise ValueError(
                "scheduling decision contains duplicate preemptions"
            )

        if len(self.pending_job_ids) != len(set(self.pending_job_ids)):
            raise ValueError(
                "scheduling decision contains duplicate pending jobs"
            )

        allocated = set(allocated_job_ids)
        preempted = set(self.preempt_job_ids)
        pending = set(self.pending_job_ids)

        if allocated & preempted:
            raise ValueError(
                "a job cannot be both allocated and preempted"
            )
        if allocated & pending:
            raise ValueError(
                "a job cannot be both allocated and pending"
            )
        if preempted & pending:
            raise ValueError(
                "a job cannot be both preempted and pending"
            )

        for name, value in self.objective_components.items():
            if not name.strip():
                raise ValueError(
                    "objective component names cannot be empty"
                )
            if not math.isfinite(value):
                raise ValueError(
                    f"objective component {name!r} must be finite"
                )

        return self
