import pytest
from pydantic import ValidationError

from flexfrag.contracts import (
    ClusterSpec,
    GPUDeviceSpec,
    JobConfiguration,
    JobSpec,
    NodeSpec,
)
from flexfrag.experiments import (
    DistributedStepObservation,
    DistributedTimingValidationSummary,
    PlacementRateObservation,
    validate_distributed_timing_against_holdout,
)


def inputs() -> tuple[
    JobSpec, ClusterSpec, DistributedStepObservation, PlacementRateObservation
]:
    job = JobSpec(
        job_id="job",
        application="training",
        submission_time_s=0.0,
        total_steps=100,
        min_replicas=2,
        max_replicas=2,
        configurations=(JobConfiguration(
            configuration_id="two",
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
    cluster = ClusterSpec(
        cluster_id="cluster",
        nodes=tuple(NodeSpec(
            node_id=f"node-{index}",
            rack_id=f"rack-{index}",
            cpu_millicores=2000,
            memory_mib=4096,
            gpus=(GPUDeviceSpec(
                device_id=f"gpu-{index}",
                gpu_type="a100",
                memory_mib=40960,
            ),),
        ) for index in (1, 2)),
    )
    targets = (("node-1", "gpu-1"), ("node-2", "gpu-2"))
    timing = DistributedStepObservation(
        observation_id="training-run",
        source="timing-measurement",
        job_id="job",
        configuration_id="two",
        targets=targets,
        worker_step_s=(0.1, 0.2),
        collective_s=0.05,
        useful_samples_per_step=32,
    )
    holdout = PlacementRateObservation(
        observation_id="held-out-run",
        source="aggregate-measurement",
        job_id="job",
        configuration_id="two",
        targets=tuple(reversed(targets)),
        throughput_steps_per_second=3.0,
        goodput_samples_per_second=100.0,
    )
    return job, cluster, timing, holdout


def test_independent_aggregate_rate_reports_timing_model_error() -> None:
    job, cluster, timing, holdout = inputs()
    result = validate_distributed_timing_against_holdout(
        job, cluster, (timing,), (holdout,)
    )
    assert result.training_observation_count == 1
    assert result.holdout_observation_count == 1
    assert result.points[0].targets == tuple(reversed(holdout.targets))
    assert result.points[0].training_observation_count == 1
    assert result.points[0].predicted_throughput_steps_per_second == 4.0
    assert result.points[0].predicted_goodput_samples_per_second == 128.0
    assert result.mean_absolute_throughput_error == 1.0
    assert result.mean_absolute_goodput_error == 28.0
    assert DistributedTimingValidationSummary.model_validate_json(
        result.model_dump_json()
    ) == result


def test_independent_rate_rejects_leakage_and_untrained_device() -> None:
    job, cluster, timing, holdout = inputs()
    with pytest.raises(ValueError, match="IDs must be distinct"):
        duplicate = PlacementRateObservation.model_validate({
            **holdout.model_dump(), "observation_id": timing.observation_id,
        })
        validate_distributed_timing_against_holdout(
            job, cluster, (timing,), (duplicate,)
        )
    missing = PlacementRateObservation.model_validate({
        **holdout.model_dump(),
        "targets": (("node-1", "gpu-1"), ("node-1", "gpu-1")),
    })
    with pytest.raises(ValueError, match="needs training timing"):
        validate_distributed_timing_against_holdout(
            job, cluster, (timing,), (missing,)
        )


def test_positive_goodput_requires_nonzero_throughput() -> None:
    _, _, _, holdout = inputs()
    with pytest.raises(ValidationError, match="positive goodput requires"):
        PlacementRateObservation.model_validate({
            **holdout.model_dump(), "throughput_steps_per_second": 0.0,
        })
