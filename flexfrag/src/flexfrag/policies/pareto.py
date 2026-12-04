from __future__ import annotations

from collections.abc import Sequence

from flexfrag.contracts import JobConfiguration
from flexfrag.contracts.performance import EvaluationMode, configuration_reward


def pareto_configurations(
    configurations: Sequence[JobConfiguration],
    *,
    evaluation_mode: EvaluationMode = "learning_goodput",
    current_configuration_id: str | None = None,
) -> tuple[JobConfiguration, ...]:
    """Keep performance/resource Pareto candidates in their original order.

    Compare only like GPU types, replica counts and global batch sizes.
    Keep the running configuration even when dominated: changing it has a
    transition cost. Pruning reduces heuristic search; it does not prove
    optimality for the full fragmentation-aware objective.
    """

    def dominates(a: JobConfiguration, b: JobConfiguration) -> bool:
        if (
            a.gpu_type != b.gpu_type
            or a.replicas != b.replicas
            or a.global_batch_size != b.global_batch_size
            or a.max_distinct_racks != b.max_distinct_racks
            or a.rack_span_rates != b.rack_span_rates
            or a.placement_timing_rates != b.placement_timing_rates
        ):
            return False

        no_worse = (
            a.total_gpu_milli <= b.total_gpu_milli
            and a.total_cpu_millicores <= b.total_cpu_millicores
            and a.total_memory_mib <= b.total_memory_mib
            and a.gpu_memory_mib_per_replica <= b.gpu_memory_mib_per_replica
            and configuration_reward(a, evaluation_mode)
            >= configuration_reward(b, evaluation_mode)
            and a.predicted_throughput_steps_per_second
            >= b.predicted_throughput_steps_per_second
            and a.prediction_uncertainty <= b.prediction_uncertainty
            and a.interference_sensitivity <= b.interference_sensitivity
        )
        return no_worse and (
            a.total_gpu_milli < b.total_gpu_milli
            or a.total_cpu_millicores < b.total_cpu_millicores
            or a.total_memory_mib < b.total_memory_mib
            or a.gpu_memory_mib_per_replica < b.gpu_memory_mib_per_replica
            or configuration_reward(a, evaluation_mode)
            > configuration_reward(b, evaluation_mode)
            or a.predicted_throughput_steps_per_second
            > b.predicted_throughput_steps_per_second
            or a.prediction_uncertainty < b.prediction_uncertainty
            or a.interference_sensitivity < b.interference_sensitivity
        )

    return tuple(
        configuration
        for configuration in configurations
        if configuration.configuration_id == current_configuration_id
        or not any(
            other.configuration_id != configuration.configuration_id
            and dominates(other, configuration)
            for other in configurations
        )
    )
