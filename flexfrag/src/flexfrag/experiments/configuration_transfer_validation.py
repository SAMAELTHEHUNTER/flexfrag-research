from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import Field

from flexfrag.contracts import ContractModel, Identifier, JobSpec
from flexfrag.experiments.performance_model import (
    CpuProfilePrediction,
    ProfileRates,
    UnsupportedCpuProfileError,
    UnsupportedCpuReason,
    configuration_resource_key,
    fit_cpu_profile_model,
    observation_configuration,
)
from flexfrag.experiments.profiles import ConfigurationObservation


class CpuTransferValidationPoint(ContractModel):
    observation_id: Identifier
    source: Identifier
    configuration_id: Identifier
    prediction: CpuProfilePrediction
    observed_rates: ProfileRates
    absolute_throughput_error: float = Field(ge=0, allow_inf_nan=False)
    absolute_goodput_error: float = Field(ge=0, allow_inf_nan=False)
    baseline_absolute_throughput_error: float = Field(ge=0, allow_inf_nan=False)
    baseline_absolute_goodput_error: float = Field(ge=0, allow_inf_nan=False)


class UnsupportedCpuTransferPoint(ContractModel):
    observation_id: Identifier
    source: Identifier
    configuration_id: Identifier
    reason: UnsupportedCpuReason


class CpuTransferValidationSummary(ContractModel):
    """Coverage and descriptive errors on resource-disjoint held-out settings."""

    job_id: Identifier
    training_observation_count: int = Field(ge=1)
    training_configuration_count: int = Field(ge=1)
    holdout_observation_count: int = Field(ge=1)
    holdout_configuration_count: int = Field(ge=1)
    evaluated_observation_count: int = Field(ge=0)
    observation_coverage: float = Field(ge=0, le=1, allow_inf_nan=False)
    points: tuple[CpuTransferValidationPoint, ...]
    unsupported_points: tuple[UnsupportedCpuTransferPoint, ...]
    mean_absolute_throughput_error: float | None = Field(ge=0, allow_inf_nan=False)
    mean_absolute_goodput_error: float | None = Field(ge=0, allow_inf_nan=False)
    baseline_mean_absolute_throughput_error: float | None = Field(
        ge=0,
        allow_inf_nan=False,
    )
    baseline_mean_absolute_goodput_error: float | None = Field(
        ge=0,
        allow_inf_nan=False,
    )


def validate_cpu_profiles_against_holdout(
    job: JobSpec,
    training: Sequence[ConfigurationObservation],
    holdout: Sequence[ConfigurationObservation],
) -> CpuTransferValidationSummary:
    """Fit a CPU model without seeing holdout rates or reusing resource settings.

    IDs alone cannot establish a configuration-disjoint split: a renamed
    configuration with the same declared resource settings is also rejected.
    Unsupported holdouts remain in coverage counts and get no invented rate.
    Model and nearest-observed-CPU baseline errors use the same covered cohort.
    """
    if not training or not holdout:
        raise ValueError("training and holdout observations cannot be empty")
    training_ids = [item.observation_id for item in training]
    holdout_ids = [item.observation_id for item in holdout]
    if (
        len(training_ids) != len(set(training_ids))
        or len(holdout_ids) != len(set(holdout_ids))
        or set(training_ids) & set(holdout_ids)
    ):
        raise ValueError("training and holdout observation IDs must be distinct")
    training_keys = {
        configuration_resource_key(observation_configuration(job, item))
        for item in training
    }
    for item in holdout:
        key = configuration_resource_key(observation_configuration(job, item))
        if key in training_keys:
            raise ValueError(
                "training and holdout resource configurations must be disjoint"
            )

    model = fit_cpu_profile_model(job, training)
    points = []
    unsupported = []
    for observed in holdout:
        try:
            prediction = model.predict(observed.configuration_id)
        except UnsupportedCpuProfileError as error:
            unsupported.append(
                UnsupportedCpuTransferPoint(
                    observation_id=observed.observation_id,
                    source=observed.source,
                    configuration_id=observed.configuration_id,
                    reason=error.reason,
                )
            )
            continue
        baseline = prediction.nearest_cpu_baseline_rates
        points.append(
            CpuTransferValidationPoint(
                observation_id=observed.observation_id,
                source=observed.source,
                configuration_id=observed.configuration_id,
                prediction=prediction,
                observed_rates=ProfileRates(
                    throughput_steps_per_second=observed.throughput_steps_per_second,
                    goodput_samples_per_second=observed.goodput_samples_per_second,
                ),
                absolute_throughput_error=abs(
                    prediction.rates.throughput_steps_per_second
                    - observed.throughput_steps_per_second
                ),
                absolute_goodput_error=abs(
                    prediction.rates.goodput_samples_per_second
                    - observed.goodput_samples_per_second
                ),
                baseline_absolute_throughput_error=abs(
                    baseline.throughput_steps_per_second
                    - observed.throughput_steps_per_second
                ),
                baseline_absolute_goodput_error=abs(
                    baseline.goodput_samples_per_second
                    - observed.goodput_samples_per_second
                ),
            )
        )

    def mean(attribute: str) -> float | None:
        if not points:
            return None
        return math.fsum(getattr(point, attribute) / len(points) for point in points)

    return CpuTransferValidationSummary(
        job_id=job.job_id,
        training_observation_count=len(training),
        training_configuration_count=len({o.configuration_id for o in training}),
        holdout_observation_count=len(holdout),
        holdout_configuration_count=len({o.configuration_id for o in holdout}),
        evaluated_observation_count=len(points),
        observation_coverage=len(points) / len(holdout),
        points=tuple(points),
        unsupported_points=tuple(unsupported),
        mean_absolute_throughput_error=mean("absolute_throughput_error"),
        mean_absolute_goodput_error=mean("absolute_goodput_error"),
        baseline_mean_absolute_throughput_error=mean(
            "baseline_absolute_throughput_error"
        ),
        baseline_mean_absolute_goodput_error=mean("baseline_absolute_goodput_error"),
    )
