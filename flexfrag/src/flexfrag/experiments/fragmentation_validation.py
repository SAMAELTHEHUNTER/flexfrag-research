from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import Field

from flexfrag.contracts import ContractModel, JobSpec
from flexfrag.metrics import (
    calculate_fragmentation_metrics,
    demands_from_history,
)
from flexfrag.metrics.feasibility import can_place_configuration
from flexfrag.simulator import SimulationState


class FragmentationValidationPoint(ContractModel):
    """One cluster snapshot scored against a separate arrival sample."""

    state_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    free_gpu_milli: int = Field(ge=0)
    predicted_unusable_gpu_milli: float = Field(ge=0, allow_inf_nan=False)
    predicted_fragmentation_ratio: float | None = Field(default=None, ge=0, le=1)
    holdout_job_count: int = Field(ge=1)
    failed_job_count: int = Field(ge=0)
    admission_failure_rate: float = Field(ge=0, le=1)


class FragmentationValidationSummary(ContractModel):
    """Paired predictions and observed placement failures across snapshots."""

    points: tuple[FragmentationValidationPoint, ...]
    pearson_ratio_failure_correlation: float | None = Field(
        default=None, ge=-1, le=1, allow_inf_nan=False
    )


def _correlation(points: Sequence[FragmentationValidationPoint]) -> float | None:
    pairs = [
        (point.predicted_fragmentation_ratio, point.admission_failure_rate)
        for point in points
        if point.predicted_fragmentation_ratio is not None
    ]
    if len(pairs) < 2:
        return None
    x_mean = math.fsum(x for x, _ in pairs) / len(pairs)
    y_mean = math.fsum(y for _, y in pairs) / len(pairs)
    x_offsets = [x - x_mean for x, _ in pairs]
    y_offsets = [y - y_mean for _, y in pairs]
    x_square = math.fsum(x * x for x in x_offsets)
    y_square = math.fsum(y * y for y in y_offsets)
    if x_square == 0 or y_square == 0:
        return None
    value = math.fsum(
        x * y for x, y in zip(x_offsets, y_offsets, strict=True)
    ) / math.sqrt(x_square * y_square)
    return max(-1.0, min(1.0, value))


def validate_fragmentation_against_holdout(
    states: Sequence[SimulationState],
    training_jobs: Sequence[JobSpec],
    holdout_jobs: Sequence[JobSpec],
) -> FragmentationValidationSummary:
    """Compare training-derived GPU fragmentation with holdout gang failures.

    Each held-out job is placed independently against the same snapshot,
    without preempting running jobs. The correlation is descriptive; CPU and
    memory capacity can also cause a failure. This exact check targets small
    reference instances, not a large-cluster admission-time guarantee.
    """
    if not states:
        raise ValueError("at least one cluster snapshot is required")
    if not holdout_jobs:
        raise ValueError("holdout jobs cannot be empty")
    training = demands_from_history(training_jobs)
    training_ids = {job.job_id for job in training_jobs}
    holdout_ids = [job.job_id for job in holdout_jobs]
    if len(holdout_ids) != len(set(holdout_ids)):
        raise ValueError("holdout job IDs must be unique")
    if training_ids & set(holdout_ids):
        raise ValueError("training and holdout jobs must be separate")
    if any(
        any(
            configuration.gpu_milli_per_replica == 0
            for configuration in job.configurations
        )
        for job in holdout_jobs
    ):
        raise ValueError("holdout jobs must have GPU configurations")

    cluster = states[0].cluster
    points: list[FragmentationValidationPoint] = []
    for index, state in enumerate(states):
        if state.cluster != cluster:
            raise ValueError("cluster specification changed between snapshots")
        admitted_ids = {job.job_id for job in state.jobs}
        if admitted_ids & (training_ids | set(holdout_ids)):
            raise ValueError("training and holdout jobs must be outside snapshots")
        fragmentation = calculate_fragmentation_metrics(state, training)
        failures = sum(
            not any(
                can_place_configuration(state, configuration)
                for configuration in job.configurations
            )
            for job in holdout_jobs
        )
        points.append(FragmentationValidationPoint(
            state_index=index,
            timestamp_s=state.timestamp_s,
            free_gpu_milli=fragmentation.free_gpu_milli,
            predicted_unusable_gpu_milli=(
                fragmentation.expected_unusable_gpu_milli
            ),
            predicted_fragmentation_ratio=fragmentation.fragmentation_ratio,
            holdout_job_count=len(holdout_jobs),
            failed_job_count=failures,
            admission_failure_rate=failures / len(holdout_jobs),
        ))

    return FragmentationValidationSummary(
        points=tuple(points),
        pearson_ratio_failure_correlation=_correlation(points),
    )
