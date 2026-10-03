from __future__ import annotations

from collections.abc import Sequence

from flexfrag.contracts.allocation import ReplicaPlacement
from flexfrag.contracts.cluster import ClusterSpec, rack_group_key
from flexfrag.contracts.workload import JobConfiguration


def predicted_placement_rates(
    cluster: ClusterSpec,
    configuration: JobConfiguration,
    placements: Sequence[ReplicaPlacement],
    *,
    fallback: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Use a measured aggregate rate for the exact rack count if supplied.

    A rack count without observations keeps its supplied configuration rate.
    The measurements are assumed applicable to other feasible placements
    with the same rack count; they do not encode a network bandwidth model.
    """
    distinct_racks = len({
        rack_group_key(cluster.node_by_id(item.node_id))
        for item in placements
    })
    for estimate in configuration.rack_span_rates:
        if estimate.distinct_racks == distinct_racks:
            return (
                estimate.throughput_steps_per_second,
                estimate.goodput_samples_per_second,
            )
    return fallback if fallback is not None else (
        configuration.predicted_throughput_steps_per_second,
        configuration.predicted_goodput_samples_per_second,
    )
