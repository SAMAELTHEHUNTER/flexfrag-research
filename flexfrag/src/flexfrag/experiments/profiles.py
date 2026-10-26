from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Annotated

from pydantic import Field, model_validator

from flexfrag.contracts import (
    Allocation,
    ClusterSpec,
    ContractModel,
    Identifier,
    JobSpec,
    ReplicaPlacement,
)
from flexfrag.contracts.validation import validate_allocation
from flexfrag.contracts.workload import (
    PlacementTimingRateEstimate,
    RackSpanRateEstimate,
)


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

    @model_validator(mode="after")
    def validate_rates(self) -> ConfigurationObservation:
        if (
            self.throughput_steps_per_second == 0
            and self.goodput_samples_per_second > 0
        ):
            raise ValueError("positive goodput requires positive throughput")
        return self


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


class DistributedStepObservation(ContractModel):
    """Supplied worker and collective timing for one exact placement."""

    observation_id: Identifier
    source: Identifier
    job_id: Identifier
    configuration_id: Identifier
    targets: Annotated[
        tuple[tuple[Identifier, Identifier | None], ...],
        Field(min_length=1),
    ]
    worker_step_s: Annotated[tuple[float, ...], Field(min_length=1)]
    collective_s: float = Field(ge=0, allow_inf_nan=False)
    useful_samples_per_step: float = Field(ge=0, allow_inf_nan=False)

    @property
    def slowest_worker_step_s(self) -> float:
        return max(self.worker_step_s)


def calibrate_distributed_step_timings(
    job: JobSpec,
    cluster: ClusterSpec,
    observations: Sequence[DistributedStepObservation],
) -> JobSpec:
    """Fit exact-placement rates from measured worker and collective times.

    The step duration is mean(max(worker times)) plus mean(collective time).
    No timing is inferred for unobserved node/device combinations.
    """
    groups: dict[
        tuple[str, tuple[tuple[str, str | None], ...]],
        list[DistributedStepObservation],
    ] = defaultdict(list)
    for item in observations:
        if item.job_id != job.job_id:
            raise ValueError("distributed timing belongs to another job")
        configuration = job.configuration_by_id(item.configuration_id)
        if len(item.targets) != configuration.replicas or (
            len(item.worker_step_s) != configuration.replicas
        ):
            raise ValueError("distributed timing requires every replica")
        if any(not math.isfinite(value) or value <= 0 for value in item.worker_step_s):
            raise ValueError("worker step times must be finite and positive")
        if item.useful_samples_per_step > configuration.global_batch_size:
            raise ValueError("useful samples exceed global batch size")
        placements = tuple(
            ReplicaPlacement(
                replica_index=index,
                node_id=node_id,
                gpu_device_id=device_id,
                cpu_millicores=configuration.cpu_millicores_per_replica,
                memory_mib=configuration.memory_mib_per_replica,
                gpu_milli=configuration.gpu_milli_per_replica,
            )
            for index, (node_id, device_id) in enumerate(item.targets)
        )
        validate_allocation(
            Allocation(
                allocation_id="timing-profile-check",
                job_id=job.job_id,
                configuration_id=configuration.configuration_id,
                timestamp_s=0.0,
                placements=placements,
                expected_throughput_steps_per_second=(
                    configuration.predicted_throughput_steps_per_second
                ),
                expected_goodput_samples_per_second=(
                    configuration.predicted_goodput_samples_per_second
                ),
            ),
            job,
            cluster,
        )
        targets = tuple(sorted(
            item.targets, key=lambda target: (target[0], target[1] or "")
        ))
        groups[(configuration.configuration_id, targets)].append(item)

    if not groups:
        return job
    configurations = []
    for configuration in job.configurations:
        estimates = list(configuration.placement_timing_rates)
        known = {item.targets for item in estimates}
        for (configuration_id, targets), samples in groups.items():
            if configuration_id != configuration.configuration_id:
                continue
            if targets in known:
                raise ValueError("placement timing has two conflicting sources")
            count = len(samples)
            slowest = math.fsum(
                sample.slowest_worker_step_s for sample in samples
            ) / count
            collective = math.fsum(
                sample.collective_s for sample in samples
            ) / count
            useful = math.fsum(
                sample.useful_samples_per_step for sample in samples
            ) / count
            duration = slowest + collective
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("aggregated step duration must be finite and positive")
            throughput = 1.0 / duration
            goodput = useful / duration
            estimates.append(PlacementTimingRateEstimate(
                targets=targets,
                slowest_worker_step_s=slowest,
                collective_s=collective,
                useful_samples_per_step=useful,
                throughput_steps_per_second=throughput,
                goodput_samples_per_second=goodput,
                observation_count=count,
                sources=tuple(sorted({sample.source for sample in samples})),
            ))
        configurations.append(type(configuration).model_validate({
            **configuration.model_dump(),
            "placement_timing_rates": tuple(estimates),
        }))
    return JobSpec.model_validate({
        **job.model_dump(), "configurations": tuple(configurations),
    })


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
