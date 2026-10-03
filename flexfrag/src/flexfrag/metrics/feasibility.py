from __future__ import annotations

from typing import TYPE_CHECKING

from flexfrag.contracts import JobConfiguration
from flexfrag.contracts.cluster import rack_group_key

if TYPE_CHECKING:
    from flexfrag.simulator import SimulationState

GPUKey = tuple[str, str]


def can_place_configuration(
    state: SimulationState,
    configuration: JobConfiguration,
    *,
    required_gpu: GPUKey | None = None,
) -> bool:
    """Check whether all replicas fit in the currently free resources.

    If required_gpu is given, at least one replica must use that device.
    This exact search is intended for small reference instances.
    """
    if required_gpu is not None and configuration.gpu_milli_per_replica == 0:
        return False

    nodes = state.cluster.nodes
    free_cpu = [node.cpu_millicores for node in nodes]
    free_memory = [node.memory_mib for node in nodes]
    free_gpu: dict[tuple[int, int], int] = {
        (node_index, gpu_index): gpu.capacity_milli
        for node_index, node in enumerate(nodes)
        for gpu_index, gpu in enumerate(node.gpus)
    }
    free_gpu_memory: dict[tuple[int, int], int] = {
        (node_index, gpu_index): gpu.memory_mib
        for node_index, node in enumerate(nodes)
        for gpu_index, gpu in enumerate(node.gpus)
    }
    node_indices = {
        node.node_id: index for index, node in enumerate(nodes)
    }
    gpu_indices = {
        (node.node_id, gpu.device_id): gpu_index
        for node in nodes
        for gpu_index, gpu in enumerate(node.gpus)
    }

    for allocation in state.active_allocations:
        running_configuration = state.job_by_id(
            allocation.job_id
        ).configuration_by_id(allocation.configuration_id)
        for placement in allocation.placements:
            node_index = node_indices[placement.node_id]
            free_cpu[node_index] -= placement.cpu_millicores
            free_memory[node_index] -= placement.memory_mib
            if placement.gpu_device_id is not None:
                gpu_index = gpu_indices[
                    (placement.node_id, placement.gpu_device_id)
                ]
                free_gpu[(node_index, gpu_index)] -= placement.gpu_milli
                free_gpu_memory[(node_index, gpu_index)] -= (
                    running_configuration.gpu_memory_mib_per_replica
                )

    options: list[tuple[int, int | None]] = []
    for node_index, node in enumerate(nodes):
        if configuration.gpu_milli_per_replica == 0:
            options.append((node_index, None))
            continue
        for gpu_index, gpu in enumerate(node.gpus):
            if gpu.gpu_type == configuration.gpu_type:
                options.append((node_index, gpu_index))

    if required_gpu is not None and not any(
        (
            nodes[node_index].node_id,
            nodes[node_index].gpus[gpu_index].device_id,
        ) == required_gpu
        for node_index, gpu_index in options
        if gpu_index is not None
    ):
        return False

    cpu_request = configuration.cpu_millicores_per_replica
    memory_request = configuration.memory_mib_per_replica
    gpu_request = configuration.gpu_milli_per_replica
    gpu_memory_request = configuration.gpu_memory_mib_per_replica
    selected_racks: set[tuple[str, str]] = set()

    def search(
        placed: int,
        first_option: int,
        used_required_gpu: bool,
    ) -> bool:
        if placed == configuration.replicas:
            return required_gpu is None or used_required_gpu

        # Replicas are identical: consider placements in sorted order.
        for option_index in range(first_option, len(options)):
            node_index, gpu_index = options[option_index]
            rack_key = rack_group_key(nodes[node_index])
            new_rack = rack_key not in selected_racks
            if (
                new_rack
                and configuration.max_distinct_racks is not None
                and len(selected_racks) >= configuration.max_distinct_racks
            ):
                continue
            if (
                free_cpu[node_index] < cpu_request
                or free_memory[node_index] < memory_request
            ):
                continue
            if (
                gpu_index is not None
                and free_gpu[(node_index, gpu_index)] < gpu_request
            ):
                continue
            if (
                gpu_index is not None
                and free_gpu_memory[(node_index, gpu_index)]
                < gpu_memory_request
            ):
                continue

            free_cpu[node_index] -= cpu_request
            free_memory[node_index] -= memory_request
            if new_rack:
                selected_racks.add(rack_key)
            if gpu_index is not None:
                free_gpu[(node_index, gpu_index)] -= gpu_request
                free_gpu_memory[(node_index, gpu_index)] -= gpu_memory_request

            uses_required_gpu = (
                gpu_index is not None
                and (
                    nodes[node_index].node_id,
                    nodes[node_index].gpus[gpu_index].device_id,
                ) == required_gpu
            )
            found = search(
                placed + 1,
                option_index,
                used_required_gpu or uses_required_gpu,
            )

            free_cpu[node_index] += cpu_request
            free_memory[node_index] += memory_request
            if new_rack:
                selected_racks.remove(rack_key)
            if gpu_index is not None:
                free_gpu[(node_index, gpu_index)] += gpu_request
                free_gpu_memory[(node_index, gpu_index)] += gpu_memory_request

            if found:
                return True

        return False

    return search(0, 0, False)
