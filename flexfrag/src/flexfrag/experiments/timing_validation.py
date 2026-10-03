from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Annotated

from pydantic import Field, model_validator

from flexfrag.contracts import ClusterSpec, ContractModel, Identifier, JobSpec
from flexfrag.experiments.profiles import (
    DistributedStepObservation,
    calibrate_distributed_step_timings,
)


class PlacementRateObservation(ContractModel):
    """Independent aggregate-rate measurement on exact replica devices."""

    observation_id: Identifier
    source: Identifier
    job_id: Identifier
    configuration_id: Identifier
    targets: Annotated[
        tuple[tuple[Identifier, Identifier | None], ...],
        Field(min_length=1),
    ]
    throughput_steps_per_second: float = Field(ge=0, allow_inf_nan=False)
    goodput_samples_per_second: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_rates(self) -> PlacementRateObservation:
        if (
            self.throughput_steps_per_second == 0
            and self.goodput_samples_per_second > 0
        ):
            raise ValueError("positive goodput requires positive throughput")
        return self


class DistributedTimingValidationPoint(ContractModel):
    """Predicted rate and a held-out aggregate observation."""

    observation_id: Identifier
    source: Identifier
    job_id: Identifier
    configuration_id: Identifier
    targets: tuple[tuple[Identifier, Identifier | None], ...]
    training_observation_count: int = Field(ge=1)
    predicted_throughput_steps_per_second: float = Field(ge=0)
    observed_throughput_steps_per_second: float = Field(ge=0)
    predicted_goodput_samples_per_second: float = Field(ge=0)
    observed_goodput_samples_per_second: float = Field(ge=0)
    absolute_throughput_error: float = Field(ge=0)
    absolute_goodput_error: float = Field(ge=0)


class DistributedTimingValidationSummary(ContractModel):
    """Exact-placement aggregate-rate errors on separate observations."""

    training_observation_count: int = Field(ge=1)
    holdout_observation_count: int = Field(ge=1)
    points: tuple[DistributedTimingValidationPoint, ...]
    mean_absolute_throughput_error: float = Field(ge=0, allow_inf_nan=False)
    mean_absolute_goodput_error: float = Field(ge=0, allow_inf_nan=False)


def validate_distributed_timing_against_holdout(
    job: JobSpec,
    cluster: ClusterSpec,
    training: Sequence[DistributedStepObservation],
    holdout: Sequence[PlacementRateObservation],
) -> DistributedTimingValidationSummary:
    """Compare timing-based rates to independently supplied aggregate rates.

    Each holdout record must match a trained exact device placement. IDs
    cannot be reused across the supplied sets. The caller is responsible
    for obtaining genuinely independent measurements.
    """
    if not training or not holdout:
        raise ValueError("training and holdout observations cannot be empty")
    training_ids = [item.observation_id for item in training]
    holdout_ids = [item.observation_id for item in holdout]
    if (
        len(set(training_ids)) != len(training_ids)
        or len(set(holdout_ids)) != len(holdout_ids)
        or set(training_ids) & set(holdout_ids)
    ):
        raise ValueError("training and holdout observation IDs must be distinct")

    calibrated = calibrate_distributed_step_timings(job, cluster, training)
    points = []
    for observed in holdout:
        if observed.job_id != job.job_id:
            raise ValueError("holdout rate belongs to another job")
        configuration = calibrated.configuration_by_id(
            observed.configuration_id
        )
        targets = tuple(sorted(
            observed.targets, key=lambda target: (target[0], target[1] or "")
        ))
        estimate = next(
            (
                candidate
                for candidate in configuration.placement_timing_rates
                if candidate.targets == targets
            ),
            None,
        )
        if estimate is None:
            raise ValueError("holdout device placement needs training timing")
        points.append(DistributedTimingValidationPoint(
            observation_id=observed.observation_id,
            source=observed.source,
            job_id=observed.job_id,
            configuration_id=observed.configuration_id,
            targets=targets,
            training_observation_count=estimate.observation_count,
            predicted_throughput_steps_per_second=(
                estimate.throughput_steps_per_second
            ),
            observed_throughput_steps_per_second=(
                observed.throughput_steps_per_second
            ),
            predicted_goodput_samples_per_second=(
                estimate.goodput_samples_per_second
            ),
            observed_goodput_samples_per_second=(
                observed.goodput_samples_per_second
            ),
            absolute_throughput_error=abs(
                estimate.throughput_steps_per_second
                - observed.throughput_steps_per_second
            ),
            absolute_goodput_error=abs(
                estimate.goodput_samples_per_second
                - observed.goodput_samples_per_second
            ),
        ))

    mean_throughput_error = math.fsum(
        point.absolute_throughput_error for point in points
    ) / len(points)
    mean_goodput_error = math.fsum(
        point.absolute_goodput_error for point in points
    ) / len(points)
    if not math.isfinite(mean_throughput_error) or not math.isfinite(
        mean_goodput_error
    ):
        raise ValueError("aggregated holdout errors must be finite")
    return DistributedTimingValidationSummary(
        training_observation_count=len(training),
        holdout_observation_count=len(holdout),
        points=tuple(points),
        mean_absolute_throughput_error=mean_throughput_error,
        mean_absolute_goodput_error=mean_goodput_error,
    )
