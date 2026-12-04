from __future__ import annotations

from pydantic import Field, model_validator

from flexfrag.contracts import (
    Allocation,
    ClusterSpec,
    ContractModel,
    GPUPairRateEstimate,
    JobRuntimeState,
    JobSpec,
    SchedulingRound,
)
from flexfrag.contracts.performance import EvaluationMode


class SimulationState(ContractModel):
    """Immutable validated snapshot of the complete simulation state."""

    evaluation_mode: EvaluationMode = "learning_goodput"
    timestamp_s: float = Field(default=0.0, ge=0)
    round_index: int = Field(default=0, ge=0)
    cluster: ClusterSpec
    jobs: tuple[JobSpec, ...] = ()
    job_states: tuple[JobRuntimeState, ...] = ()
    active_allocations: tuple[Allocation, ...] = ()
    gpu_pair_rates: tuple[GPUPairRateEstimate, ...] = ()

    @property
    def round_id(self) -> str:
        return f"round-{self.round_index:06d}"

    @model_validator(mode="after")
    def validate_snapshot(self) -> SimulationState:
        self.to_scheduling_round()
        return self

    def to_scheduling_round(self) -> SchedulingRound:
        return SchedulingRound(
            evaluation_mode=self.evaluation_mode,
            round_id=self.round_id,
            timestamp_s=self.timestamp_s,
            cluster=self.cluster,
            jobs=self.jobs,
            job_states=self.job_states,
            active_allocations=self.active_allocations,
            gpu_pair_rates=self.gpu_pair_rates,
        )

    def job_by_id(self, job_id: str) -> JobSpec:
        for job in self.jobs:
            if job.job_id == job_id:
                return job
        raise KeyError(f"unknown simulation job ID: {job_id}")

    def job_state_by_id(self, job_id: str) -> JobRuntimeState:
        for job_state in self.job_states:
            if job_state.job_id == job_id:
                return job_state
        raise KeyError(f"unknown simulation job-state ID: {job_id}")

    def allocation_by_job_id(self, job_id: str) -> Allocation:
        for allocation in self.active_allocations:
            if allocation.job_id == job_id:
                return allocation
        raise KeyError(f"job has no active allocation: {job_id}")
