"""Normalized contracts shared by adapters, policies, and the simulator."""

from flexfrag.contracts.allocation import Allocation, ReplicaPlacement
from flexfrag.contracts.cluster import (
    AttributeValue,
    ClusterSpec,
    ContractModel,
    GPUDeviceSpec,
    Identifier,
    NodeSpec,
)
from flexfrag.contracts.workload import JobConfiguration, JobSpec

__all__ = [
    "Allocation",
    "AttributeValue",
    "ClusterSpec",
    "ContractModel",
    "GPUDeviceSpec",
    "Identifier",
    "JobConfiguration",
    "JobSpec",
    "NodeSpec",
    "ReplicaPlacement",
]
