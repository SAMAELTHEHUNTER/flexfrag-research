from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from pydantic import Field

from flexfrag.contracts import ContractModel, Identifier, JobSpec
from flexfrag.contracts.workload import RackSpanRateEstimate


class ConfigurationObservation(ContractModel):
    """One measured training rate for an exact job configuration.

    The source names the run or dataset. Observations are supplied by
    the experimenter; this contract does not verify how they were measured.
    """

    observation_id: Identifier
    source: Identifier
    job_id: Identifier
    configuration_id: Identifier
    throughput_steps_per_second: float = Field(ge=0, allow_inf_nan=False)
    goodput_samples_per_second: float = Field(ge=0, allow_inf_nan=False)


class RackSpanObservation(ContractModel):
    """Supplied measurement of aggregate rates for a job and rack count."""

    observation_id: Identifier
    source: Identifier
    job_id: Identifier
    configuration_id: Identifier
    distinct_racks: int = Field(ge=1)
    node_ids: tuple[Identifier, ...] = ()
    throughput_steps_per_second: float = Field(ge=0, allow_inf_nan=False)
    goodput_samples_per_second: float = Field(ge=0, allow_inf_nan=False)


def calibrate_rack_span_rates(
    job: JobSpec,
    observations: Sequence[RackSpanObservation],
) -> JobSpec:
    """Average supplied observations by configuration and rack count."""
    samples: dict[tuple[str, int], list[RackSpanObservation]] = defaultdict(list)
    for item in observations:
        if item.job_id != job.job_id:
            raise ValueError("rack-span observation belongs to another job")
        configuration = job.configuration_by_id(item.configuration_id)
        if item.distinct_racks > configuration.replicas or (
            configuration.max_distinct_racks is not None
            and item.distinct_racks > configuration.max_distinct_racks
        ):
            raise ValueError("rack-span observation exceeds configuration limit")
        samples[(item.configuration_id, item.distinct_racks)].append(item)

    if not samples:
        return job
    configurations = []
    for configuration in job.configurations:
        estimates = list(configuration.rack_span_rates)
        known_spans = {item.distinct_racks for item in estimates}
        for (configuration_id, span), group in sorted(samples.items()):
            if configuration_id != configuration.configuration_id:
                continue
            if span in known_spans:
                raise ValueError("rack-span estimate has two conflicting sources")
            count = len(group)
            throughput = math.fsum(
                item.throughput_steps_per_second for item in group
            ) / count
            goodput = math.fsum(
                item.goodput_samples_per_second for item in group
            ) / count
            estimates.append(RackSpanRateEstimate(
                distinct_racks=span,
                throughput_steps_per_second=throughput,
                goodput_samples_per_second=goodput,
                observation_count=count,
                sources=tuple(sorted({item.source for item in group})),
            ))
        configurations.append(type(configuration).model_validate({
            **configuration.model_dump(),
            "rack_span_rates": tuple(estimates),
        }))
    return JobSpec.model_validate({
        **job.model_dump(), "configurations": tuple(configurations)
    })


def calibrate_submitted_job(
    job: JobSpec,
    observations: Sequence[ConfigurationObservation],
) -> JobSpec:
    """Use per-configuration sample means without extrapolating rates.

    When a job has observations, every one of its configurations must
    have at least one. Unmeasured jobs retain their supplied estimates.
    """
    samples: dict[str, list[ConfigurationObservation]] = defaultdict(list)
    for observation in observations:
        if observation.job_id != job.job_id:
            raise ValueError("profile observation belongs to another job")
        samples[observation.configuration_id].append(observation)

    if not samples:
        return job

    known_ids = {item.configuration_id for item in job.configurations}
    if set(samples) != known_ids:
        raise ValueError(
            f"job {job.job_id!r} requires observations for every "
            "configuration, with no unknown configurations"
        )

    configurations = []
    for configuration in job.configurations:
        measured = samples[configuration.configuration_id]
        count = len(measured)
        throughput = math.fsum(
            item.throughput_steps_per_second for item in measured
        ) / count
        goodput = math.fsum(
            item.goodput_samples_per_second for item in measured
        ) / count
        if not math.isfinite(throughput) or not math.isfinite(goodput):
            raise ValueError("aggregated profile rates must be finite")
        configurations.append(
            type(configuration).model_validate(
                {
                    **configuration.model_dump(),
                    "predicted_throughput_steps_per_second": throughput,
                    "predicted_goodput_samples_per_second": goodput,
                    "attributes": {
                        **{
                            key: value
                            for key, value in configuration.attributes.items()
                            if key not in (
                                "profile_goodput_min_samples_per_second",
                                "profile_goodput_max_samples_per_second",
                            )
                        },
                        "profile_observation_count": count,
                        "profile_sources": ",".join(
                            sorted({item.source for item in measured})
                        ),
                        **(
                            {
                                "profile_goodput_min_samples_per_second": min(
                                    item.goodput_samples_per_second
                                    for item in measured
                                ),
                                "profile_goodput_max_samples_per_second": max(
                                    item.goodput_samples_per_second
                                    for item in measured
                                ),
                            }
                            if count >= 2
                            else {}
                        ),
                    },
                }
            )
        )

    return JobSpec.model_validate(
        {**job.model_dump(), "configurations": tuple(configurations)}
    )
