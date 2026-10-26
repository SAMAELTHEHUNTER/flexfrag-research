from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import Field, model_validator

from flexfrag.contracts import ContractModel, Identifier, JobConfiguration, JobSpec
from flexfrag.experiments.profiles import ConfigurationObservation


class CpuProfileDomain(ContractModel):
    """Fixed resource settings within which only CPU allocation may vary."""

    gpu_type: Identifier | None
    replicas: int
    max_distinct_racks: int | None
    gpu_milli_per_replica: int
    gpu_memory_mib_per_replica: int
    memory_mib_per_replica: int
    global_batch_size: int
    local_batch_size: int
    accumulation_steps: int

    @classmethod
    def from_configuration(cls, configuration: JobConfiguration) -> CpuProfileDomain:
        return cls.model_validate(
            {
                field: getattr(configuration, field)
                for field in cls.model_fields
                if field != "schema_version"
            }
        )


class ProfileRates(ContractModel):
    """Throughput and useful progress supplied or predicted separately."""

    throughput_steps_per_second: float = Field(ge=0, allow_inf_nan=False)
    goodput_samples_per_second: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_rates(self) -> ProfileRates:
        if (
            self.throughput_steps_per_second == 0
            and self.goodput_samples_per_second > 0
        ):
            raise ValueError("positive goodput requires positive throughput")
        return self


class CpuProfileAnchor(ContractModel):
    """Mean of training observations at one exact CPU/resource setting."""

    domain: CpuProfileDomain
    cpu_millicores_per_replica: int = Field(ge=0)
    rates: ProfileRates
    training_configuration_ids: tuple[Identifier, ...]
    training_observation_ids: tuple[Identifier, ...]
    sources: tuple[Identifier, ...]


class CpuProfilePrediction(ContractModel):
    """Interpolation provenance; this is not a confidence interval."""

    configuration_id: Identifier
    cpu_millicores_per_replica: int = Field(ge=0)
    method: Literal["observed_cpu_setting", "linear_cpu_interpolation"]
    rates: ProfileRates
    nearest_cpu_baseline_rates: ProfileRates
    lower_anchor: CpuProfileAnchor
    upper_anchor: CpuProfileAnchor
    upper_weight: float = Field(ge=0, le=1, allow_inf_nan=False)


UnsupportedCpuReason = Literal[
    "cpu_only_configuration",
    "placement_specific_rates",
    "unobserved_domain",
    "insufficient_cpu_points",
    "outside_observed_cpu_range",
    "opaque_configuration_attributes",
]


class UnsupportedCpuProfileError(ValueError):
    def __init__(self, reason: UnsupportedCpuReason) -> None:
        self.reason = reason
        super().__init__(reason)


def configuration_resource_key(
    configuration: JobConfiguration,
) -> tuple[CpuProfileDomain, int]:
    """Identify resource settings independently of names and supplied predictions."""
    return (
        CpuProfileDomain.from_configuration(configuration),
        configuration.cpu_millicores_per_replica,
    )


def observation_configuration(
    job: JobSpec,
    observation: ConfigurationObservation,
) -> JobConfiguration:
    if observation.job_id != job.job_id:
        raise ValueError("profile observation belongs to another job")
    try:
        return job.configuration_by_id(observation.configuration_id)
    except KeyError as error:
        raise ValueError("profile configuration is unknown") from error


def _check_supported_configuration(configuration: JobConfiguration) -> None:
    if configuration.gpu_milli_per_replica == 0:
        raise UnsupportedCpuProfileError("cpu_only_configuration")
    if configuration.rack_span_rates or configuration.placement_timing_rates:
        raise UnsupportedCpuProfileError("placement_specific_rates")
    if configuration.attributes:
        raise UnsupportedCpuProfileError("opaque_configuration_attributes")


@dataclass(frozen=True)
class CpuProfileModel:
    """Piecewise linear CPU-rate estimate within measured resource domains.

    The caller must keep measurement conditions comparable and use sufficient
    fixed memory. This class does not collect data or certify that assumption.
    It never reads supplied configuration predictions or interpolates GPU share,
    batch, memory, replica count or topology. It does not modify a scheduler.
    """

    job: JobSpec
    anchors: tuple[CpuProfileAnchor, ...]

    def predict(self, configuration_id: str) -> CpuProfilePrediction:
        configuration = self.job.configuration_by_id(configuration_id)
        _check_supported_configuration(configuration)
        domain, cpu = configuration_resource_key(configuration)
        anchors = tuple(a for a in self.anchors if a.domain == domain)
        if not anchors:
            raise UnsupportedCpuProfileError("unobserved_domain")
        exact = next((a for a in anchors if a.cpu_millicores_per_replica == cpu), None)
        if exact is not None:
            lower = upper = exact
            weight = 0.0
        else:
            if len(anchors) < 2:
                raise UnsupportedCpuProfileError("insufficient_cpu_points")
            below = [a for a in anchors if a.cpu_millicores_per_replica < cpu]
            above = [a for a in anchors if a.cpu_millicores_per_replica > cpu]
            if not below or not above:
                raise UnsupportedCpuProfileError("outside_observed_cpu_range")
            lower, upper = below[-1], above[0]
            weight = (cpu - lower.cpu_millicores_per_replica) / (
                upper.cpu_millicores_per_replica - lower.cpu_millicores_per_replica
            )

        nearest = min(
            (lower, upper),
            key=lambda a: (
                abs(a.cpu_millicores_per_replica - cpu),
                a.cpu_millicores_per_replica,
            ),
        )
        return CpuProfilePrediction(
            configuration_id=configuration_id,
            cpu_millicores_per_replica=cpu,
            method=(
                "observed_cpu_setting"
                if exact is not None
                else "linear_cpu_interpolation"
            ),
            rates=ProfileRates(
                throughput_steps_per_second=(
                    (1 - weight) * lower.rates.throughput_steps_per_second
                    + weight * upper.rates.throughput_steps_per_second
                ),
                goodput_samples_per_second=(
                    (1 - weight) * lower.rates.goodput_samples_per_second
                    + weight * upper.rates.goodput_samples_per_second
                ),
            ),
            nearest_cpu_baseline_rates=nearest.rates,
            lower_anchor=lower,
            upper_anchor=upper,
            upper_weight=weight,
        )


def fit_cpu_profile_model(
    job: JobSpec,
    training: Sequence[ConfigurationObservation],
) -> CpuProfileModel:
    """Fit only supplied training records; partial configuration coverage is allowed.

    This is a separate diagnostic path. The existing exact calibration path
    continues to require observations for every supplied configuration.
    """
    if not training:
        raise ValueError("training observations cannot be empty")
    identifiers = [item.observation_id for item in training]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("training observation IDs must be distinct")
    groups: dict[tuple[CpuProfileDomain, int], list[ConfigurationObservation]] = (
        defaultdict(list)
    )
    for item in sorted(training, key=lambda o: o.observation_id):
        configuration = observation_configuration(job, item)
        _check_supported_configuration(configuration)
        groups[configuration_resource_key(configuration)].append(item)

    anchors = []
    for (domain, cpu), observations in sorted(
        groups.items(), key=lambda item: (item[0][0].model_dump_json(), item[0][1])
    ):
        count = len(observations)
        anchors.append(
            CpuProfileAnchor(
                domain=domain,
                cpu_millicores_per_replica=cpu,
                rates=ProfileRates(
                    throughput_steps_per_second=math.fsum(
                        item.throughput_steps_per_second / count
                        for item in observations
                    ),
                    goodput_samples_per_second=math.fsum(
                        item.goodput_samples_per_second / count for item in observations
                    ),
                ),
                training_configuration_ids=tuple(
                    sorted({item.configuration_id for item in observations})
                ),
                training_observation_ids=tuple(o.observation_id for o in observations),
                sources=tuple(sorted({item.source for item in observations})),
            )
        )
    return CpuProfileModel(job=job, anchors=tuple(anchors))
