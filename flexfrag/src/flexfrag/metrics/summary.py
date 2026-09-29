from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from pydantic import Field

from flexfrag.contracts import ContractModel
from flexfrag.metrics.snapshot import ClusterSnapshotMetrics

if TYPE_CHECKING:
    from flexfrag.simulator.history import SimulationBoundaryRecord


class TimeWeightedMetrics(ContractModel):
    """Resource reservations and estimated goodput integrated over time."""

    start_time_s: float = Field(ge=0)
    end_time_s: float = Field(ge=0)
    duration_s: float = Field(ge=0)
    cpu_millicore_seconds: float = Field(ge=0)
    memory_mib_seconds: float = Field(ge=0)
    gpu_milli_seconds: float = Field(ge=0)
    estimated_goodput_samples: float = Field(ge=0)
    total_cpu_millicores: int = Field(ge=0)
    total_memory_mib: int = Field(ge=0)
    total_gpu_capacity_milli: int = Field(ge=0)

    @property
    def average_estimated_goodput_samples_per_second(self) -> float | None:
        if self.duration_s == 0:
            return None
        return self.estimated_goodput_samples / self.duration_s

    @property
    def cpu_allocation_ratio(self) -> float | None:
        if self.duration_s == 0 or self.total_cpu_millicores == 0:
            return None
        return self.cpu_millicore_seconds / (
            self.total_cpu_millicores * self.duration_s
        )

    @property
    def memory_allocation_ratio(self) -> float | None:
        if self.duration_s == 0 or self.total_memory_mib == 0:
            return None
        return self.memory_mib_seconds / (
            self.total_memory_mib * self.duration_s
        )

    @property
    def gpu_allocation_ratio(self) -> float | None:
        if self.duration_s == 0 or self.total_gpu_capacity_milli == 0:
            return None
        return self.gpu_milli_seconds / (
            self.total_gpu_capacity_milli * self.duration_s
        )


def summarize_time_weighted_metrics(
    initial_snapshot: ClusterSnapshotMetrics,
    history: Sequence[SimulationBoundaryRecord],
) -> TimeWeightedMetrics:
    """Integrate snapshots over successive successful boundaries."""

    previous = initial_snapshot
    cpu_seconds = 0.0
    memory_seconds = 0.0
    gpu_seconds = 0.0
    estimated_samples = 0.0

    for index, record in enumerate(history):
        if record.boundary_index != index:
            raise ValueError("boundary history indices must be contiguous")
        if record.timestamp_s < previous.timestamp_s:
            raise ValueError("boundary history must be ordered in time")

        current = record.snapshot_metrics
        if current is None:
            raise ValueError("every boundary must have snapshot metrics")
        if (
            current.total_cpu_millicores != initial_snapshot.total_cpu_millicores
            or current.total_memory_mib != initial_snapshot.total_memory_mib
            or current.total_gpu_capacity_milli
            != initial_snapshot.total_gpu_capacity_milli
        ):
            raise ValueError("cluster capacity changed during the run")

        elapsed_s = record.timestamp_s - previous.timestamp_s
        cpu_seconds += previous.reserved_cpu_millicores * elapsed_s
        memory_seconds += previous.reserved_memory_mib * elapsed_s
        gpu_seconds += previous.reserved_gpu_milli * elapsed_s
        estimated_samples += (
            previous.estimated_goodput_samples_per_second * elapsed_s
        )
        previous = current

    return TimeWeightedMetrics(
        start_time_s=initial_snapshot.timestamp_s,
        end_time_s=previous.timestamp_s,
        duration_s=previous.timestamp_s - initial_snapshot.timestamp_s,
        cpu_millicore_seconds=cpu_seconds,
        memory_mib_seconds=memory_seconds,
        gpu_milli_seconds=gpu_seconds,
        estimated_goodput_samples=estimated_samples,
        total_cpu_millicores=initial_snapshot.total_cpu_millicores,
        total_memory_mib=initial_snapshot.total_memory_mib,
        total_gpu_capacity_milli=initial_snapshot.total_gpu_capacity_milli,
    )
