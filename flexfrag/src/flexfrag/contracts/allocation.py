from __future__ import annotations

from typing import Annotated

from pydantic import Field, model_validator

from flexfrag.contracts.cluster import (
    AttributeValue,
    ContractModel,
    Identifier,
)


class ReplicaPlacement(ContractModel):
    """Resources reserved for one replica on one cluster node."""

    replica_index: int = Field(ge=0)
    node_id: Identifier
    gpu_device_id: Identifier | None = None
    cpu_millicores: int = Field(ge=0)
    memory_mib: int = Field(ge=0)
    gpu_milli: int = Field(default=0, ge=0, le=1000)
    attributes: dict[str, AttributeValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_gpu_device_reference(self) -> ReplicaPlacement:
        if self.gpu_milli == 0 and self.gpu_device_id is not None:
            raise ValueError(
                "CPU-only placement cannot specify a GPU device"
            )
        if self.gpu_milli > 0 and self.gpu_device_id is None:
            raise ValueError(
                "GPU placement must specify a GPU device"
            )
        return self


class Allocation(ContractModel):
    """One selected job configuration and its replica placements."""

    allocation_id: Identifier
    job_id: Identifier
    configuration_id: Identifier
    timestamp_s: float = Field(ge=0)
    placements: Annotated[
        tuple[ReplicaPlacement, ...],
        Field(min_length=1),
    ]
    expected_throughput_steps_per_second: float = Field(ge=0)
    expected_goodput_samples_per_second: float = Field(ge=0)
    migration_cost_s: float = Field(default=0.0, ge=0)
    restart_cost_s: float = Field(default=0.0, ge=0)
    generation: int = Field(default=0, ge=0)
    attributes: dict[str, AttributeValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_replica_indices(self) -> Allocation:
        replica_indices = [
            placement.replica_index for placement in self.placements
        ]

        if len(replica_indices) != len(set(replica_indices)):
            raise ValueError(
                f"allocation {self.allocation_id!r} contains duplicate "
                "replica indices"
            )

        expected_indices = set(range(len(self.placements)))
        if set(replica_indices) != expected_indices:
            raise ValueError(
                "replica indices must be contiguous and start at zero"
            )

        return self

    @property
    def replica_count(self) -> int:
        return len(self.placements)

    @property
    def total_cpu_millicores(self) -> int:
        return sum(
            placement.cpu_millicores for placement in self.placements
        )

    @property
    def total_memory_mib(self) -> int:
        return sum(placement.memory_mib for placement in self.placements)

    @property
    def total_gpu_milli(self) -> int:
        return sum(placement.gpu_milli for placement in self.placements)

    @property
    def total_transition_cost_s(self) -> float:
        return self.migration_cost_s + self.restart_cost_s
