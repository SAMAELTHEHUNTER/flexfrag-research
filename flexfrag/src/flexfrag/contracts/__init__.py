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
from flexfrag.contracts.validation import (
    AllocationValidationError,
    find_gpu_device,
    validate_active_allocations,
    validate_allocation,
)
from flexfrag.contracts.workload import JobConfiguration, JobSpec

__all__ = [
    "Allocation",
    "AllocationValidationError",
    "AttributeValue",
    "ClusterSpec",
    "ContractModel",
    "GPUDeviceSpec",
    "Identifier",
    "JobConfiguration",
    "JobSpec",
    "NodeSpec",
    "ReplicaPlacement",
    "find_gpu_device",
    "validate_active_allocations",
    "validate_allocation",
]
