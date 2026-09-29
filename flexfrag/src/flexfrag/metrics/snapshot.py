from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import Field

from flexfrag.contracts import ContractModel

if TYPE_CHECKING:
    from flexfrag.simulator.state import SimulationState


class ClusterSnapshotMetrics(ContractModel):
    """Resource reservations and estimated goodput at one simulation time."""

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
    estimated_goodput_samples_per_second: float = Field(ge=0)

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

    allocations_by_job = {
        allocation.job_id: allocation
        for allocation in state.active_allocations
    }
    occupied_node_ids = {
        placement.node_id
        for allocation in state.active_allocations
        for placement in allocation.placements
    }

    transitioning_job_count = 0
    estimated_goodput = 0.0

    for job_state in state.job_states:
        if job_state.status != "running":
            continue

        allocation = allocations_by_job[job_state.job_id]
        if (
            job_state.transition_end_time_s is not None
            and job_state.transition_end_time_s > state.timestamp_s
        ):
            transitioning_job_count += 1
            continue

        if (
            job_state.observed_throughput_steps_per_second == 0
            or (
                job_state.observed_throughput_steps_per_second is None
                and allocation.expected_throughput_steps_per_second == 0
            )
        ):
            continue

        estimated_goodput += (
            job_state.observed_goodput_samples_per_second
            if job_state.observed_goodput_samples_per_second is not None
            else allocation.expected_goodput_samples_per_second
        )

    return ClusterSnapshotMetrics(
        timestamp_s=state.timestamp_s,
        running_job_count=len(state.active_allocations),
        transitioning_job_count=transitioning_job_count,
        occupied_node_count=len(occupied_node_ids),
        reserved_cpu_millicores=sum(
            allocation.total_cpu_millicores
            for allocation in state.active_allocations
        ),
        total_cpu_millicores=state.cluster.total_cpu_millicores,
        reserved_memory_mib=sum(
            allocation.total_memory_mib
            for allocation in state.active_allocations
        ),
        total_memory_mib=state.cluster.total_memory_mib,
        reserved_gpu_milli=sum(
            allocation.total_gpu_milli
            for allocation in state.active_allocations
        ),
        total_gpu_capacity_milli=state.cluster.total_gpu_capacity_milli,
        estimated_goodput_samples_per_second=estimated_goodput,
    )
