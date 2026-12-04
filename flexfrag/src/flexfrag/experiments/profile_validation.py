from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import Field

from flexfrag.contracts import ContractModel, Identifier, JobSpec
from flexfrag.contracts.performance import require_goodput
from flexfrag.experiments.profiles import (
    ConfigurationObservation,
    calibrate_submitted_job,
)


class ConfigurationValidationPoint(ContractModel):
    """Exact-configuration training estimate versus a held-out run."""

    observation_id: Identifier
    source: Identifier
    configuration_id: Identifier
    training_observation_count: int = Field(ge=1)
    predicted_throughput_steps_per_second: float = Field(ge=0)
    observed_throughput_steps_per_second: float = Field(ge=0)
    predicted_goodput_samples_per_second: float = Field(ge=0)
    observed_goodput_samples_per_second: float = Field(ge=0)
    absolute_throughput_error: float = Field(ge=0)
    absolute_goodput_error: float = Field(ge=0)


class ConfigurationValidationSummary(ContractModel):
    """Descriptive error for supplied exact configurations and held-out runs."""

    job_id: Identifier
    training_observation_count: int = Field(ge=1)
    holdout_observation_count: int = Field(ge=1)
    points: tuple[ConfigurationValidationPoint, ...]
    mean_absolute_throughput_error: float = Field(ge=0, allow_inf_nan=False)
    mean_absolute_goodput_error: float = Field(ge=0, allow_inf_nan=False)


def validate_configuration_profiles_against_holdout(
    job: JobSpec,
    training: Sequence[ConfigurationObservation],
    holdout: Sequence[ConfigurationObservation],
) -> ConfigurationValidationSummary:
    """Compare trained exact rates to separately supplied observations.

    Each configuration needs a training observation. Distinct observation
    IDs prevent direct reuse, but cannot prove independent measurements.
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

    calibrated = calibrate_submitted_job(job, training)
    points = []
    for observed in holdout:
        if observed.job_id != job.job_id:
            raise ValueError("holdout observation belongs to another job")
        try:
            configuration = calibrated.configuration_by_id(observed.configuration_id)
        except KeyError as error:
            raise ValueError("holdout configuration is unknown") from error
        count = configuration.attributes.get("profile_observation_count")
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError("holdout configuration lacks training observations")
        points.append(
            ConfigurationValidationPoint(
                observation_id=observed.observation_id,
                source=observed.source,
                configuration_id=observed.configuration_id,
                training_observation_count=count,
                predicted_throughput_steps_per_second=(
                    configuration.predicted_throughput_steps_per_second
                ),
                observed_throughput_steps_per_second=(
                    observed.throughput_steps_per_second
                ),
                predicted_goodput_samples_per_second=(
                    require_goodput(configuration.predicted_goodput_samples_per_second)
                ),
                observed_goodput_samples_per_second=(
                    observed.goodput_samples_per_second
                ),
                absolute_throughput_error=abs(
                    configuration.predicted_throughput_steps_per_second
                    - observed.throughput_steps_per_second
                ),
                absolute_goodput_error=abs(
                    require_goodput(configuration.predicted_goodput_samples_per_second)
                    - observed.goodput_samples_per_second
                ),
            )
        )

    throughput_error = math.fsum(
        point.absolute_throughput_error for point in points
    ) / len(points)
    goodput_error = math.fsum(point.absolute_goodput_error for point in points) / len(
        points
    )
    if not math.isfinite(throughput_error) or not math.isfinite(goodput_error):
        raise ValueError("aggregated holdout errors must be finite")
    return ConfigurationValidationSummary(
        job_id=job.job_id,
        training_observation_count=len(training),
        holdout_observation_count=len(holdout),
        points=tuple(points),
        mean_absolute_throughput_error=throughput_error,
        mean_absolute_goodput_error=goodput_error,
    )
