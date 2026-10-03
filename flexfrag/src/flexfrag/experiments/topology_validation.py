from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import Field

from flexfrag.contracts import ClusterSpec, ContractModel, Identifier, JobSpec
from flexfrag.contracts.cluster import rack_group_key
from flexfrag.experiments.profiles import (
    RackSpanObservation,
    calibrate_rack_span_rates,
)


class RackSpanValidationPoint(ContractModel):
    """One rate prediction compared with an unseen observation."""

    observation_id: Identifier
    source: Identifier
    job_id: Identifier
    configuration_id: Identifier
    distinct_racks: int = Field(ge=1)
    node_ids: tuple[Identifier, ...] = ()
    predicted_throughput_steps_per_second: float = Field(ge=0)
    observed_throughput_steps_per_second: float = Field(ge=0)
    predicted_goodput_samples_per_second: float = Field(ge=0)
    observed_goodput_samples_per_second: float = Field(ge=0)
    absolute_throughput_error: float = Field(ge=0)
    absolute_goodput_error: float = Field(ge=0)


class RackSpanValidationSummary(ContractModel):
    """Errors on observations excluded from rate calibration."""

    training_observation_count: int = Field(ge=1)
    holdout_observation_count: int = Field(ge=1)
    points: tuple[RackSpanValidationPoint, ...]
    distinct_placement_transfer: bool = False
    mean_absolute_throughput_error: float = Field(ge=0)
    mean_absolute_goodput_error: float = Field(ge=0)


def validate_rack_span_rates_against_holdout(
    job: JobSpec,
    training: Sequence[RackSpanObservation],
    holdout: Sequence[RackSpanObservation],
) -> RackSpanValidationSummary:
    """Calibrate on training runs and compare exact rack counts on holdout.

    This evaluates repeated observations for a rack count, not transfer to
    different nodes or a physical communication model. The caller supplies
    the split; distinct IDs prevent accidental reuse of one record.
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

    calibrated = calibrate_rack_span_rates(job, training)
    points = []
    for observation in holdout:
        if observation.job_id != job.job_id:
            raise ValueError("holdout observation belongs to another job")
        configuration = calibrated.configuration_by_id(
            observation.configuration_id
        )
        estimate = next(
            (
                item for item in configuration.rack_span_rates
                if item.distinct_racks == observation.distinct_racks
            ),
            None,
        )
        if estimate is None:
            raise ValueError(
                "holdout configuration and rack count need training observations"
            )
        points.append(RackSpanValidationPoint(
            observation_id=observation.observation_id,
            source=observation.source,
            job_id=observation.job_id,
            configuration_id=observation.configuration_id,
            distinct_racks=observation.distinct_racks,
            node_ids=observation.node_ids,
            predicted_throughput_steps_per_second=(
                estimate.throughput_steps_per_second
            ),
            observed_throughput_steps_per_second=(
                observation.throughput_steps_per_second
            ),
            predicted_goodput_samples_per_second=(
                estimate.goodput_samples_per_second
            ),
            observed_goodput_samples_per_second=(
                observation.goodput_samples_per_second
            ),
            absolute_throughput_error=abs(
                estimate.throughput_steps_per_second
                - observation.throughput_steps_per_second
            ),
            absolute_goodput_error=abs(
                estimate.goodput_samples_per_second
                - observation.goodput_samples_per_second
            ),
        ))
    mean_throughput = math.fsum(
        point.absolute_throughput_error for point in points
    ) / len(points)
    mean_goodput = math.fsum(
        point.absolute_goodput_error for point in points
    ) / len(points)
    if not math.isfinite(mean_throughput) or not math.isfinite(mean_goodput):
        raise ValueError("aggregated holdout errors must be finite")
    return RackSpanValidationSummary(
        training_observation_count=len(training),
        holdout_observation_count=len(holdout),
        points=tuple(points),
        mean_absolute_throughput_error=mean_throughput,
        mean_absolute_goodput_error=mean_goodput,
    )


def validate_rack_span_transfer_against_holdout(
    cluster: ClusterSpec,
    job: JobSpec,
    training: Sequence[RackSpanObservation],
    holdout: Sequence[RackSpanObservation],
) -> RackSpanValidationSummary:
    """Measure rack-count prediction error on different node placements.

    Every record must identify the replica nodes. Training and holdout
    placements for a configuration and rack count must be distinct, even
    when replica order differs. This checks supplied observations only.
    """
    for observation in (*training, *holdout):
        configuration = job.configuration_by_id(observation.configuration_id)
        if observation.job_id != job.job_id:
            raise ValueError("rack-span observation belongs to another job")
        if len(observation.node_ids) != configuration.replicas:
            raise ValueError("transfer validation requires one node per replica")
        try:
            racks = {
                rack_group_key(cluster.node_by_id(node_id))
                for node_id in observation.node_ids
            }
        except KeyError as error:
            raise ValueError(
                "transfer observation references an unknown node"
            ) from error
        if len(racks) != observation.distinct_racks:
            raise ValueError(
                "transfer observation node IDs disagree with rack count"
            )

    training_placements = {
        (item.configuration_id, item.distinct_racks, tuple(sorted(item.node_ids)))
        for item in training
    }
    if any(
        (item.configuration_id, item.distinct_racks, tuple(sorted(item.node_ids)))
        in training_placements
        for item in holdout
    ):
        raise ValueError("holdout node placement must differ from training")

    summary = validate_rack_span_rates_against_holdout(job, training, holdout)
    return RackSpanValidationSummary.model_validate({
        **summary.model_dump(),
        "distinct_placement_transfer": True,
    })
