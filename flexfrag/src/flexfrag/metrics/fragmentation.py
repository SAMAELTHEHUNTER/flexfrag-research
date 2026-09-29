from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated

from pydantic import Field

from flexfrag.contracts import ContractModel, Identifier, JobConfiguration
from flexfrag.metrics.feasibility import can_place_configuration

if TYPE_CHECKING:
    from flexfrag.simulator import SimulationState


class FragmentationDemand(ContractModel):
    """One likely future job and its alternative configurations."""

    demand_id: Identifier
    configurations: Annotated[
        tuple[JobConfiguration, ...],
        Field(min_length=1),
    ]
    weight: float = Field(gt=0, allow_inf_nan=False)


class FragmentationMetrics(ContractModel):
    """Expected free GPU capacity unusable by the target workload."""

    free_gpu_milli: int = Field(ge=0)
    expected_unusable_gpu_milli: float = Field(
        ge=0,
        allow_inf_nan=False,
    )
    fragmentation_ratio: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )


def calculate_fragmentation_metrics(
    state: SimulationState,
    demands: Sequence[FragmentationDemand],
) -> FragmentationMetrics:
    """Score free GPUs against a weighted future-demand sample.

    This exact placement-based calculation is for small reference
    instances; it can be expensive for large clusters and gangs.
    """
    if not demands:
        raise ValueError("fragmentation demands cannot be empty")

    total_weight = math.fsum(demand.weight for demand in demands)
    if not math.isfinite(total_weight):
        raise ValueError("total demand weight must be finite")

    free_by_gpu = {
        (node.node_id, gpu.device_id): gpu.capacity_milli
        for node in state.cluster.nodes
        for gpu in node.gpus
    }
    for allocation in state.active_allocations:
        for placement in allocation.placements:
            if placement.gpu_device_id is not None:
                free_by_gpu[
                    (placement.node_id, placement.gpu_device_id)
                ] -= placement.gpu_milli

    free_total = sum(free_by_gpu.values())
    expected_unusable = math.fsum(
        demand.weight * sum(
            free_milli
            for gpu_key, free_milli in free_by_gpu.items()
            if free_milli > 0
            and not any(
                can_place_configuration(
                    state,
                    configuration,
                    required_gpu=gpu_key,
                )
                for configuration in demand.configurations
            )
        )
        for demand in demands
    ) / total_weight

    return FragmentationMetrics(
        free_gpu_milli=free_total,
        expected_unusable_gpu_milli=expected_unusable,
        fragmentation_ratio=(
            expected_unusable / free_total if free_total else None
        ),
    )
