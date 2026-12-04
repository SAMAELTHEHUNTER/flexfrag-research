"""Explicit throughput-only calibration for declared fixed-work configurations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from statistics import mean

from pydantic import Field

from flexfrag.contracts import ContractModel, Identifier, JobConfiguration, JobSpec
from flexfrag.contracts.performance import validate_job_mode


class FixedWorkObservation(ContractModel):
    observation_id: Identifier
    job_id: Identifier
    configuration_id: Identifier
    throughput_steps_per_second: float = Field(ge=0, allow_inf_nan=False)
    source: Identifier


def calibrate_fixed_work_job(
    job: JobSpec, observations: Sequence[FixedWorkObservation]
) -> JobSpec:
    validate_job_mode(job, "fixed_work")
    groups: dict[str, list[FixedWorkObservation]] = defaultdict(list)
    ids: set[str] = set()
    for observation in observations:
        if observation.observation_id in ids or observation.job_id != job.job_id:
            raise ValueError(
                "fixed-work observation IDs must be unique and match the job"
            )
        ids.add(observation.observation_id)
        try:
            job.configuration_by_id(observation.configuration_id)
        except KeyError as error:
            raise ValueError("unknown fixed-work profile configuration") from error
        groups[observation.configuration_id].append(observation)
    if groups and set(groups) != {
        config.configuration_id for config in job.configurations
    }:
        raise ValueError(
            "fixed-work calibration requires observations for every configuration"
        )
    configs = []
    for config in job.configurations:
        items = groups.get(config.configuration_id, [])
        if not items:
            configs.append(config)
            continue
        if config.rack_span_rates or config.placement_timing_rates:
            raise ValueError(
                "fixed-work calibration cannot mix configuration and placement profiles"
            )
        rates = [item.throughput_steps_per_second for item in items]
        attributes = {
            key: value
            for key, value in config.attributes.items()
            if key
            not in (
                "profile_goodput_min_samples_per_second",
                "profile_goodput_max_samples_per_second",
            )
        }
        configs.append(
            JobConfiguration.model_validate(
                {
                    **config.model_dump(),
                    "predicted_throughput_steps_per_second": mean(rates),
                    "predicted_goodput_samples_per_second": None,
                    "attributes": {
                        **attributes,
                        "profile_observation_count": len(items),
                        "profile_sources": ";".join(
                            sorted({item.source for item in items})
                        ),
                        "profile_observation_ids": ";".join(
                            sorted(item.observation_id for item in items)
                        ),
                        "profile_throughput_min_steps_per_second": min(rates),
                        "profile_throughput_max_steps_per_second": max(rates),
                        "profile_evaluation_mode": "fixed_work",
                    },
                }
            )
        )
    return JobSpec.model_validate(
        {**job.model_dump(), "configurations": tuple(configs)}
    )
