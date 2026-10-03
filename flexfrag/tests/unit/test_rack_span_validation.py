import pytest

from flexfrag.contracts import (
    ClusterSpec,
    GPUDeviceSpec,
    JobConfiguration,
    JobSpec,
    NodeSpec,
)
from flexfrag.experiments import (
    RackSpanObservation,
    RackSpanValidationSummary,
    validate_rack_span_rates_against_holdout,
    validate_rack_span_transfer_against_holdout,
)


def job() -> JobSpec:
    return JobSpec(
        job_id="training-job",
        application="training",
        submission_time_s=0.0,
        total_steps=100,
        min_replicas=2,
        max_replicas=2,
        configurations=(JobConfiguration(
            configuration_id="two-gpus",
            gpu_type="a100",
            replicas=2,
            gpu_milli_per_replica=1000,
            cpu_millicores_per_replica=1000,
            memory_mib_per_replica=1024,
            global_batch_size=32,
            local_batch_size=16,
            predicted_throughput_steps_per_second=1.0,
            predicted_goodput_samples_per_second=32.0,
        ),),
    )


def observation(
    observation_id: str,
    *,
    span: int = 2,
    throughput: float = 4.0,
    goodput: float = 128.0,
    source: str = "run",
    nodes: tuple[str, ...] = (),
) -> RackSpanObservation:
    return RackSpanObservation(
        observation_id=observation_id,
        source=source,
        job_id="training-job",
        configuration_id="two-gpus",
        distinct_racks=span,
        node_ids=nodes,
        throughput_steps_per_second=throughput,
        goodput_samples_per_second=goodput,
    )


def test_holdout_errors_use_only_training_means() -> None:
    result = validate_rack_span_rates_against_holdout(
        job(),
        (
            observation("train-1", throughput=2, goodput=64),
            observation("train-2", throughput=4, goodput=128),
        ),
        (
            observation("test-1", throughput=5, goodput=160),
            observation("test-2", throughput=3, goodput=96),
        ),
    )
    assert result.training_observation_count == 2
    assert result.holdout_observation_count == 2
    assert [point.predicted_throughput_steps_per_second for point in result.points] == [
        3.0, 3.0,
    ]
    assert result.mean_absolute_throughput_error == 1.0
    assert result.mean_absolute_goodput_error == 32.0
    assert RackSpanValidationSummary.model_validate_json(
        result.model_dump_json()
    ) == result


def test_holdout_requires_measured_matching_span() -> None:
    with pytest.raises(ValueError, match="need training observations"):
        validate_rack_span_rates_against_holdout(
            job(),
            (observation("train", span=1),),
            (observation("test", span=2),),
        )


def test_holdout_rejects_reused_observation_id() -> None:
    with pytest.raises(ValueError, match="IDs must be distinct"):
        validate_rack_span_rates_against_holdout(
            job(),
            (observation("same"),),
            (observation("same"),),
        )


def test_holdout_keeps_zero_observed_rates_finite() -> None:
    result = validate_rack_span_rates_against_holdout(
        job(),
        (observation("train"),),
        (observation("test", throughput=0, goodput=0),),
    )
    assert result.mean_absolute_throughput_error == 4.0
    assert result.mean_absolute_goodput_error == 128.0


def three_rack_cluster() -> ClusterSpec:
    return ClusterSpec(
        cluster_id="cluster",
        nodes=tuple(
            NodeSpec(
                node_id=f"node-{index}",
                rack_id=f"rack-{index}",
                cpu_millicores=2000,
                memory_mib=4096,
                gpus=(GPUDeviceSpec(
                    device_id=f"gpu-{index}",
                    gpu_type="a100",
                    memory_mib=40960,
                ),),
            )
            for index in (1, 2, 3)
        ),
    )


def test_transfer_validation_uses_distinct_placement_same_rack_count() -> None:
    result = validate_rack_span_transfer_against_holdout(
        three_rack_cluster(),
        job(),
        (observation("train", nodes=("node-1", "node-2")),),
        (observation(
            "test", nodes=("node-1", "node-3"),
            throughput=3, goodput=96,
        ),),
    )
    assert result.distinct_placement_transfer
    assert result.points[0].node_ids == ("node-1", "node-3")
    assert result.mean_absolute_throughput_error == 1.0
    assert result.mean_absolute_goodput_error == 32.0
    assert RackSpanValidationSummary.model_validate_json(
        result.model_dump_json()
    ) == result


def test_transfer_rejects_reordered_training_placement() -> None:
    with pytest.raises(ValueError, match="must differ"):
        validate_rack_span_transfer_against_holdout(
            three_rack_cluster(),
            job(),
            (observation("train", nodes=("node-1", "node-2")),),
            (observation("test", nodes=("node-2", "node-1")),),
        )


@pytest.mark.parametrize(
    ("nodes", "message"),
    [
        ((), "one node per replica"),
        (("node-1", "missing"), "unknown node"),
        (("node-1", "node-1"), "disagree with rack count"),
    ],
)
def test_transfer_rejects_inconsistent_topology(
    nodes: tuple[str, ...], message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_rack_span_transfer_against_holdout(
            three_rack_cluster(),
            job(),
            (observation("train", nodes=("node-1", "node-2")),),
            (observation("test", nodes=nodes),),
        )
