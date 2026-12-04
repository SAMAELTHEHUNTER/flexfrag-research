from __future__ import annotations

import math
from collections import defaultdict

from flexfrag.contracts import JobConfiguration, JobSpec
from flexfrag.contracts.performance import (
    EvaluationMode,
    configuration_reward,
    validate_job_mode,
)


def select_profiled_candidates(
    job: JobSpec,
    *,
    evaluation_mode: EvaluationMode = "learning_goodput",
    current_configuration_id: str | None = None,
    saturation_fraction: float = 0.95,
    max_intermediate_levels: int = 1,
) -> tuple[JobConfiguration, ...]:
    """Select measured minimum, near-saturation, peak and intermediate levels.

    Levels are total requested GPU milli, grouped by GPU type and global
    batch size. Preserve every measured CPU/memory variant at a chosen
    level and always retain the active configuration. No rate is interpolated.
    Unprofiled jobs retain their complete supplied configuration list.
    """
    if not math.isfinite(saturation_fraction) or not 0 < saturation_fraction <= 1:
        raise ValueError("saturation_fraction must be finite in (0, 1]")
    if type(max_intermediate_levels) is not int or max_intermediate_levels < 0:
        raise ValueError("max_intermediate_levels must be a nonnegative integer")
    if current_configuration_id is not None:
        job.configuration_by_id(current_configuration_id)

    validate_job_mode(job, evaluation_mode)
    measured = [
        isinstance(count := config.attributes.get("profile_observation_count"), int)
        and not isinstance(count, bool)
        and count > 0
        for config in job.configurations
    ]
    if not any(measured):
        return job.configurations
    if not all(measured):
        raise ValueError("profiled candidate selection requires every configuration")

    groups: dict[tuple[str | None, int], list[JobConfiguration]] = defaultdict(list)
    for configuration in job.configurations:
        groups[(configuration.gpu_type, configuration.global_batch_size)].append(
            configuration
        )

    selected_ids: set[str] = set()
    for configurations in groups.values():
        levels: dict[int, list[JobConfiguration]] = defaultdict(list)
        for configuration in configurations:
            levels[configuration.total_gpu_milli].append(configuration)
        ordered = sorted(levels)
        peak = max(
            configurations,
            key=lambda item: (
                configuration_reward(item, evaluation_mode),
                -item.total_gpu_milli,
            ),
        )
        threshold = saturation_fraction * configuration_reward(peak, evaluation_mode)
        saturation_level = next(
            level
            for level in ordered
            if max(
                configuration_reward(item, evaluation_mode) for item in levels[level]
            )
            >= threshold
        )
        saturation_index = ordered.index(saturation_level)
        intermediate = ordered[1:saturation_index]
        chosen_levels = {ordered[0], saturation_level, peak.total_gpu_milli}
        for number in range(1, min(max_intermediate_levels, len(intermediate)) + 1):
            position = (
                number
                * (len(intermediate) + 1)
                // (min(max_intermediate_levels, len(intermediate)) + 1)
                - 1
            )
            chosen_levels.add(intermediate[max(0, position)])
        selected_ids.update(
            item.configuration_id for level in chosen_levels for item in levels[level]
        )

    if current_configuration_id is not None:
        selected_ids.add(current_configuration_id)
    return tuple(
        configuration
        for configuration in job.configurations
        if configuration.configuration_id in selected_ids
    )
