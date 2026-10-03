from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

AttributeValue = str | int | float | bool | None
Identifier = Annotated[str, Field(min_length=1)]


class ContractModel(BaseModel):
    """Common configuration for immutable normalized contracts."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    schema_version: Literal["0.1"] = "0.1"


class GPUDeviceSpec(ContractModel):
    """One independently allocatable physical GPU device."""

    device_id: Identifier
    gpu_type: Identifier
    memory_mib: int = Field(gt=0)
    capacity_milli: int = Field(default=1000, ge=1, le=1000)
    attributes: dict[str, AttributeValue] = Field(default_factory=dict)


class NodeSpec(ContractModel):
    """Allocatable resources belonging to one cluster node."""

    node_id: Identifier
    rack_id: Identifier | None = None
    cpu_millicores: int = Field(ge=0)
    memory_mib: int = Field(ge=0)
    gpus: tuple[GPUDeviceSpec, ...] = ()
    attributes: dict[str, AttributeValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_unique_gpu_device_ids(self) -> NodeSpec:
        device_ids = [gpu.device_id for gpu in self.gpus]
        if len(device_ids) != len(set(device_ids)):
            raise ValueError(
                f"node {self.node_id!r} contains duplicate GPU device IDs"
            )
        return self

    @property
    def gpu_count(self) -> int:
        return len(self.gpus)

    @property
    def total_gpu_capacity_milli(self) -> int:
        return sum(gpu.capacity_milli for gpu in self.gpus)


def rack_group_key(node: NodeSpec) -> tuple[str, str]:
    """Treat a node without rack metadata as its own unknown rack."""
    if node.rack_id is None:
        return ("node", node.node_id)
    return ("rack", node.rack_id)


class ClusterSpec(ContractModel):
    """Complete immutable cluster description."""

    cluster_id: Identifier
    nodes: Annotated[tuple[NodeSpec, ...], Field(min_length=1)]
    attributes: dict[str, AttributeValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_unique_node_ids(self) -> ClusterSpec:
        node_ids = [node.node_id for node in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("cluster contains duplicate node IDs")
        return self

    @property
    def total_cpu_millicores(self) -> int:
        return sum(node.cpu_millicores for node in self.nodes)

    @property
    def total_memory_mib(self) -> int:
        return sum(node.memory_mib for node in self.nodes)

    @property
    def gpu_count(self) -> int:
        return sum(node.gpu_count for node in self.nodes)

    @property
    def total_gpu_capacity_milli(self) -> int:
        return sum(node.total_gpu_capacity_milli for node in self.nodes)

    def node_by_id(self, node_id: str) -> NodeSpec:
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        raise KeyError(f"unknown node ID: {node_id}")
