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
    fallback: tuple[float, float | None] | None = None,
) -> tuple[float, float | None]:
    """Use exact measured device timing, then measured rack-count rates.

    A rack count without observations keeps its supplied configuration rate.
    The measurements are assumed applicable to other feasible placements
    with the same rack count; they do not encode a network bandwidth model.
    """
    targets = tuple(
        sorted(
            ((item.node_id, item.gpu_device_id) for item in placements),
            key=lambda item: (item[0], item[1] or ""),
        )
    )
    for estimate in configuration.placement_timing_rates:
        if estimate.targets == targets:
            return (
                estimate.throughput_steps_per_second,
                estimate.goodput_samples_per_second,
            )
    distinct_racks = len(
        {rack_group_key(cluster.node_by_id(item.node_id)) for item in placements}
    )
    for span_estimate in configuration.rack_span_rates:
        if span_estimate.distinct_racks == distinct_racks:
            return (
                span_estimate.throughput_steps_per_second,
                span_estimate.goodput_samples_per_second,
            )
    return (
        fallback
        if fallback is not None
        else (
            configuration.predicted_throughput_steps_per_second,
            configuration.predicted_goodput_samples_per_second,
        )
    )
