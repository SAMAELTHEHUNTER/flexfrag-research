from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping

from flexfrag.contracts.allocation import Allocation
from flexfrag.contracts.cluster import (
    ClusterSpec,
    GPUDeviceSpec,
    NodeSpec,
    rack_group_key,
)
from flexfrag.contracts.workload import JobSpec


class AllocationValidationError(ValueError):
    """Raised when allocations are inconsistent or infeasible."""


def find_gpu_device(
    node: NodeSpec,
    device_id: str,
) -> GPUDeviceSpec | None:
    for gpu in node.gpus:
        if gpu.device_id == device_id:
            return gpu
    return None


def validate_allocation(
    allocation: Allocation,
    job: JobSpec,
    cluster: ClusterSpec,
) -> None:
    """Validate one allocation against its job and cluster contracts."""

    if allocation.job_id != job.job_id:
        raise AllocationValidationError(
            f"allocation job {allocation.job_id!r} does not match "
            f"job contract {job.job_id!r}"
        )

    try:
        configuration = job.configuration_by_id(
            allocation.configuration_id
        )
    except KeyError as error:
        raise AllocationValidationError(str(error)) from error

    if allocation.replica_count != configuration.replicas:
        raise AllocationValidationError(
            f"allocation has {allocation.replica_count} replicas, "
            f"but configuration requires {configuration.replicas}"
        )

    cpu_by_node: defaultdict[str, int] = defaultdict(int)
    memory_by_node: defaultdict[str, int] = defaultdict(int)
    gpu_by_device: defaultdict[tuple[str, str], int] = defaultdict(int)
    gpu_memory_by_device: defaultdict[tuple[str, str], int] = defaultdict(int)
    occupied_racks: set[tuple[str, str]] = set()

    for placement in allocation.placements:
        try:
            node = cluster.node_by_id(placement.node_id)
        except KeyError as error:
            raise AllocationValidationError(str(error)) from error

        occupied_racks.add(rack_group_key(node))

        if (
            placement.cpu_millicores
            != configuration.cpu_millicores_per_replica
        ):
            raise AllocationValidationError(
                f"replica {placement.replica_index} CPU reservation "
                "does not match its configuration"
            )

        if (
            placement.memory_mib
            != configuration.memory_mib_per_replica
        ):
            raise AllocationValidationError(
                f"replica {placement.replica_index} memory reservation "
                "does not match its configuration"
            )

        if (
            placement.gpu_milli
            != configuration.gpu_milli_per_replica
        ):
            raise AllocationValidationError(
                f"replica {placement.replica_index} GPU reservation "
                "does not match its configuration"
            )

        cpu_by_node[node.node_id] += placement.cpu_millicores
        memory_by_node[node.node_id] += placement.memory_mib

        if placement.gpu_device_id is not None:
            gpu = find_gpu_device(node, placement.gpu_device_id)
            if gpu is None:
                raise AllocationValidationError(
                    f"unknown GPU device {placement.gpu_device_id!r} "
                    f"on node {node.node_id!r}"
                )

            if gpu.gpu_type != configuration.gpu_type:
                raise AllocationValidationError(
                    f"GPU device {gpu.device_id!r} has type "
                    f"{gpu.gpu_type!r}, but configuration requires "
                    f"{configuration.gpu_type!r}"
                )

            device_key = (node.node_id, gpu.device_id)
            gpu_by_device[device_key] += placement.gpu_milli
            gpu_memory_by_device[device_key] += (
                configuration.gpu_memory_mib_per_replica
            )

    if (
        configuration.max_distinct_racks is not None
        and len(occupied_racks) > configuration.max_distinct_racks
    ):
        raise AllocationValidationError(
            "allocation exceeds configuration rack span"
        )

    for node_id, reserved_cpu in cpu_by_node.items():
        node = cluster.node_by_id(node_id)
        if reserved_cpu > node.cpu_millicores:
            raise AllocationValidationError(
                f"CPU capacity exceeded on node {node_id!r}"
            )

    for node_id, reserved_memory in memory_by_node.items():
        node = cluster.node_by_id(node_id)
        if reserved_memory > node.memory_mib:
            raise AllocationValidationError(
                f"memory capacity exceeded on node {node_id!r}"
            )

    for (node_id, device_id), reserved_gpu in gpu_by_device.items():
        node = cluster.node_by_id(node_id)
        gpu = find_gpu_device(node, device_id)
        if gpu is None:
            raise AllocationValidationError(
                f"unknown GPU device {device_id!r} "
                f"on node {node_id!r}"
            )
        if reserved_gpu > gpu.capacity_milli:
            raise AllocationValidationError(
                f"GPU capacity exceeded on device {device_id!r} "
                f"of node {node_id!r}"
            )
        if gpu_memory_by_device[(node_id, device_id)] > gpu.memory_mib:
            raise AllocationValidationError(
                f"GPU memory capacity exceeded on device {device_id!r} "
                f"of node {node_id!r}"
            )


def validate_active_allocations(
    allocations: Iterable[Allocation],
    jobs: Mapping[str, JobSpec],
    cluster: ClusterSpec,
) -> None:
    """Validate all active allocations and their combined capacity."""

    allocation_ids: set[str] = set()
    allocated_job_ids: set[str] = set()
    cpu_by_node: defaultdict[str, int] = defaultdict(int)
    memory_by_node: defaultdict[str, int] = defaultdict(int)
    gpu_by_device: defaultdict[tuple[str, str], int] = defaultdict(int)
    gpu_memory_by_device: defaultdict[tuple[str, str], int] = defaultdict(int)

    for allocation in allocations:
        if allocation.allocation_id in allocation_ids:
            raise AllocationValidationError(
                f"duplicate allocation ID: {allocation.allocation_id}"
            )
        allocation_ids.add(allocation.allocation_id)

        if allocation.job_id in allocated_job_ids:
            raise AllocationValidationError(
                f"job {allocation.job_id!r} has multiple active allocations"
            )
        allocated_job_ids.add(allocation.job_id)

        job = jobs.get(allocation.job_id)
        if job is None:
            raise AllocationValidationError(
                f"unknown allocated job ID: {allocation.job_id}"
            )

        validate_allocation(allocation, job, cluster)
        configuration = job.configuration_by_id(allocation.configuration_id)

        for placement in allocation.placements:
            cpu_by_node[placement.node_id] += placement.cpu_millicores
            memory_by_node[placement.node_id] += placement.memory_mib

            if placement.gpu_device_id is not None:
                device_key = (
                    placement.node_id,
                    placement.gpu_device_id,
                )
                gpu_by_device[device_key] += placement.gpu_milli
                gpu_memory_by_device[device_key] += (
                    configuration.gpu_memory_mib_per_replica
                )

    for node_id, reserved_cpu in cpu_by_node.items():
        node = cluster.node_by_id(node_id)
        if reserved_cpu > node.cpu_millicores:
            raise AllocationValidationError(
                f"combined CPU capacity exceeded on node {node_id!r}"
            )

    for node_id, reserved_memory in memory_by_node.items():
        node = cluster.node_by_id(node_id)
        if reserved_memory > node.memory_mib:
            raise AllocationValidationError(
                f"combined memory capacity exceeded on node {node_id!r}"
            )

    for (node_id, device_id), reserved_gpu in gpu_by_device.items():
        node = cluster.node_by_id(node_id)
        gpu = find_gpu_device(node, device_id)
        if gpu is None:
            raise AllocationValidationError(
                f"unknown GPU device {device_id!r} "
                f"on node {node_id!r}"
            )
        if reserved_gpu > gpu.capacity_milli:
            raise AllocationValidationError(
                f"combined GPU capacity exceeded on device "
                f"{device_id!r} of node {node_id!r}"
            )
        if gpu_memory_by_device[(node_id, device_id)] > gpu.memory_mib:
            raise AllocationValidationError(
                "combined GPU memory capacity exceeded on device "
                f"{device_id!r} of node {node_id!r}"
            )
