from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import Field, model_validator

from flexfrag.contracts import ContractModel, Identifier


class GPUPairObservation(ContractModel):
    """Measured rates for two exact job configurations sharing one GPU.

    Job IDs must be in ascending order so rate fields cannot be swapped
    accidentally when several observations are aggregated.
    """

    observation_id: Identifier
    source: Identifier
    first_job_id: Identifier
    first_configuration_id: Identifier
    second_job_id: Identifier
    second_configuration_id: Identifier
    gpu_type: Identifier
    first_throughput_steps_per_second: float = Field(ge=0, allow_inf_nan=False)
    first_goodput_samples_per_second: float = Field(ge=0, allow_inf_nan=False)
    second_throughput_steps_per_second: float = Field(ge=0, allow_inf_nan=False)
    second_goodput_samples_per_second: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_job_order(self) -> GPUPairObservation:
        if self.first_job_id >= self.second_job_id:
            raise ValueError("pair job IDs must be distinct and sorted")
        return self


class GPUPairRateEstimate(ContractModel):
    """Arithmetic sample means for one exact measured co-location pair."""

    first_job_id: Identifier
    first_configuration_id: Identifier
    second_job_id: Identifier
    second_configuration_id: Identifier
    gpu_type: Identifier
    observation_count: int = Field(ge=1)
    sources: tuple[Identifier, ...]
    first_throughput_steps_per_second: float = Field(ge=0, allow_inf_nan=False)
    first_goodput_samples_per_second: float = Field(ge=0, allow_inf_nan=False)
    second_throughput_steps_per_second: float = Field(ge=0, allow_inf_nan=False)
    second_goodput_samples_per_second: float = Field(ge=0, allow_inf_nan=False)


def summarize_gpu_pair_observations(
    observations: Sequence[GPUPairObservation],
) -> GPUPairRateEstimate:
    """Aggregate repeated observations of exactly the same GPU pair."""
    if not observations:
        raise ValueError("at least one GPU pair observation is required")
    first = observations[0]
    key = (
        first.first_job_id, first.first_configuration_id,
        first.second_job_id, first.second_configuration_id, first.gpu_type,
    )
    if any(
        (
            item.first_job_id, item.first_configuration_id,
            item.second_job_id, item.second_configuration_id, item.gpu_type,
        ) != key
        for item in observations
    ):
        raise ValueError("GPU pair observations must have the same exact pair")
    if len({item.observation_id for item in observations}) != len(observations):
        raise ValueError("GPU pair observation IDs must be unique")

    def mean(field_name: str) -> float:
        rate = math.fsum(getattr(item, field_name) for item in observations)
        rate /= len(observations)
        if not math.isfinite(rate):
            raise ValueError("aggregated GPU pair rate must be finite")
        return rate

    return GPUPairRateEstimate(
        first_job_id=first.first_job_id,
        first_configuration_id=first.first_configuration_id,
        second_job_id=first.second_job_id,
        second_configuration_id=first.second_configuration_id,
        gpu_type=first.gpu_type,
        observation_count=len(observations),
        sources=tuple(sorted({item.source for item in observations})),
        first_throughput_steps_per_second=mean(
            "first_throughput_steps_per_second"
        ),
        first_goodput_samples_per_second=mean(
            "first_goodput_samples_per_second"
        ),
        second_throughput_steps_per_second=mean(
            "second_throughput_steps_per_second"
        ),
        second_goodput_samples_per_second=mean(
            "second_goodput_samples_per_second"
        ),
    )
