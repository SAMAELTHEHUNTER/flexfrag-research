from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import Field, model_validator

from flexfrag.contracts import ContractModel
from flexfrag.contracts.performance import EvaluationMode

if TYPE_CHECKING:
    from flexfrag.simulator.state import SimulationState


class ClusterSnapshotMetrics(ContractModel):
    """Resource reservations and estimated goodput at one simulation time."""

    evaluation_mode: EvaluationMode = "learning_goodput"
    estimated_processed_samples_per_second: float | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    timestamp_s: float = Field(ge=0)
    running_job_count: int = Field(ge=0)
    transitioning_job_count: int = Field(ge=0)
    occupied_node_count: int = Field(ge=0)
    reserved_cpu_millicores: int = Field(ge=0)
    total_cpu_millicores: int = Field(ge=0)
    reserved_memory_mib: int = Field(ge=0)
    total_memory_mib: int = Field(ge=0)
    reserved_gpu_milli: int = Field(ge=0)
    total_gpu_capacity_milli: int = Field(ge=0)
    estimated_goodput_samples_per_second: float | None = Field(ge=0)

    @model_validator(mode="after")
    def validate_metric_mode(self) -> ClusterSnapshotMetrics:
        if (
            self.evaluation_mode == "fixed_work"
            and self.estimated_processed_samples_per_second is None
        ):
            raise ValueError("fixed_work snapshot requires a processed-sample rate")
        if (self.evaluation_mode == "fixed_work") != (
            self.estimated_goodput_samples_per_second is None
        ):
            raise ValueError("metric goodput availability must match evaluation mode")
        return self

    @property
    def cpu_allocation_ratio(self) -> float | None:
        if self.total_cpu_millicores == 0:
            return None
        return self.reserved_cpu_millicores / self.total_cpu_millicores

    @property
    def memory_allocation_ratio(self) -> float | None:
        if self.total_memory_mib == 0:
            return None
        return self.reserved_memory_mib / self.total_memory_mib

    @property
    def gpu_allocation_ratio(self) -> float | None:
        if self.total_gpu_capacity_milli == 0:
            return None
        return self.reserved_gpu_milli / self.total_gpu_capacity_milli


def calculate_snapshot_metrics(
    state: SimulationState,
) -> ClusterSnapshotMetrics:
    """Calculate reservations and current estimated goodput."""
    from flexfrag.simulator.rates import effective_rates

    occupied_node_ids = {
        placement.node_id
        for allocation in state.active_allocations
        for placement in allocation.placements
    }

    transitioning_job_count = 0
    estimated_goodput: float | None = (
        None if state.evaluation_mode == "fixed_work" else 0.0
    )
    processed_rate = 0.0

    for job_state in state.job_states:
        if job_state.status != "running":
            continue

        if (
            job_state.transition_end_time_s is not None
            and job_state.transition_end_time_s > state.timestamp_s
        ):
            transitioning_job_count += 1
            continue

        throughput, goodput = effective_rates(state, job_state.job_id)
        if throughput == 0:
            continue

        allocation = state.allocation_by_job_id(job_state.job_id)
        config = state.job_by_id(job_state.job_id).configuration_by_id(
            allocation.configuration_id
        )
        processed_rate += throughput * config.effective_batch_size
        if estimated_goodput is not None:
            if goodput is None:
                raise ValueError("learning_goodput snapshot requires an estimate")
            estimated_goodput += goodput

    return ClusterSnapshotMetrics(
        evaluation_mode=state.evaluation_mode,
        estimated_processed_samples_per_second=processed_rate,
        timestamp_s=state.timestamp_s,
        running_job_count=len(state.active_allocations),
        transitioning_job_count=transitioning_job_count,
        occupied_node_count=len(occupied_node_ids),
        reserved_cpu_millicores=sum(
            allocation.total_cpu_millicores for allocation in state.active_allocations
        ),
        total_cpu_millicores=state.cluster.total_cpu_millicores,
        reserved_memory_mib=sum(
            allocation.total_memory_mib for allocation in state.active_allocations
        ),
        total_memory_mib=state.cluster.total_memory_mib,
        reserved_gpu_milli=sum(
            allocation.total_gpu_milli for allocation in state.active_allocations
        ),
        total_gpu_capacity_milli=state.cluster.total_gpu_capacity_milli,
        estimated_goodput_samples_per_second=estimated_goodput,
    )
