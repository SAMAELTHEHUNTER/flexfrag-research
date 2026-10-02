import pytest
from pydantic import ValidationError

from flexfrag.contracts import JobConfiguration, JobSpec


def make_configuration(
    configuration_id: str = "a100-1",
    *,
    gpu_type: str | None = "a100",
    replicas: int = 1,
    gpu_milli_per_replica: int = 1000,
) -> JobConfiguration:
    return JobConfiguration(
        configuration_id=configuration_id,
        gpu_type=gpu_type,
        replicas=replicas,
        gpu_milli_per_replica=gpu_milli_per_replica,
        cpu_millicores_per_replica=4000,
        memory_mib_per_replica=16384,
        global_batch_size=128 * replicas,
        local_batch_size=128,
        predicted_throughput_steps_per_second=10.5,
        predicted_goodput_samples_per_second=1200.0,
        prediction_uncertainty=0.1,
        interference_sensitivity=0.2,
    )


def make_job(
    configurations: tuple[JobConfiguration, ...] | None = None,
    *,
    min_replicas: int = 1,
    max_replicas: int = 4,
    submission_time_s: float = 10.0,
    deadline_s: float | None = 1000.0,
) -> JobSpec:
    if configurations is None:
        configurations = (make_configuration(),)

    return JobSpec(
        job_id="job-1",
        application="bert",
        submission_time_s=submission_time_s,
        total_steps=10000,
        min_replicas=min_replicas,
        max_replicas=max_replicas,
        priority=1,
        fairness_weight=1.5,
        interference_class="memory-sensitive",
        deadline_s=deadline_s,
        configurations=configurations,
    )


def test_configuration_resource_totals() -> None:
    configuration = make_configuration(replicas=2)

    assert configuration.total_cpu_millicores == 8000
    assert configuration.total_memory_mib == 32768
    assert configuration.total_gpu_milli == 2000
    assert configuration.effective_batch_size == 256


def test_batch_preserving_job_accepts_replica_and_accumulation_changes() -> None:
    first = make_configuration("one-replica")
    second = make_configuration("two-replica", replicas=2).model_copy(
        update={"global_batch_size": 128, "local_batch_size": 64}
    )
    accumulated = make_configuration("accumulated").model_copy(
        update={
            "global_batch_size": 128,
            "local_batch_size": 64,
            "accumulation_steps": 1,
        }
    )
    job = make_job(configurations=(first, second, accumulated))
    values = job.model_dump()
    values["preserve_effective_batch"] = True
    preserved = JobSpec.model_validate(values)

    assert [
        config.effective_batch_size for config in preserved.configurations
    ] == [128, 128, 128]
    assert JobSpec.model_validate_json(preserved.model_dump_json()) == preserved


@pytest.mark.parametrize(
    ("local_batch", "global_batch"),
    [(128, 128), (64, 256)],
)
def test_batch_preserving_job_rejects_mismatch(
    local_batch: int,
    global_batch: int,
) -> None:
    first = make_configuration("one-replica")
    second = make_configuration("two-replica", replicas=2).model_copy(
        update={
            "local_batch_size": local_batch,
            "global_batch_size": global_batch,
        }
    )
    values = make_job(configurations=(first, second)).model_dump()
    values["preserve_effective_batch"] = True
    with pytest.raises(
        ValidationError, match="one effective global batch size"
    ):
        JobSpec.model_validate(values)


def test_job_supports_heterogeneous_configurations() -> None:
    job = make_job(
        configurations=(
            make_configuration("a100-1", gpu_type="a100"),
            make_configuration(
                "rtx-2",
                gpu_type="rtx",
                replicas=2,
                gpu_milli_per_replica=500,
            ),
        )
    )

    assert len(job.configurations) == 2
    assert job.configuration_by_id("rtx-2").gpu_type == "rtx"


def test_cpu_only_configuration_is_valid() -> None:
    configuration = make_configuration(
        "cpu-only",
        gpu_type=None,
        gpu_milli_per_replica=0,
    )

    assert configuration.gpu_type is None
    assert configuration.total_gpu_milli == 0


def test_cpu_only_configuration_rejects_gpu_memory_request() -> None:
    values = make_configuration(
        "cpu-only", gpu_type=None, gpu_milli_per_replica=0
    ).model_dump()
    values["gpu_memory_mib_per_replica"] = 1024
    with pytest.raises(ValidationError, match="cannot request GPU memory"):
        JobConfiguration.model_validate(values)


def test_zero_gpu_request_rejects_gpu_type() -> None:
    with pytest.raises(ValidationError, match="CPU-only"):
        make_configuration(
            gpu_type="a100",
            gpu_milli_per_replica=0,
        )


def test_gpu_request_requires_gpu_type() -> None:
    with pytest.raises(ValidationError, match="must specify a GPU type"):
        make_configuration(
            gpu_type=None,
            gpu_milli_per_replica=1000,
        )


def test_job_rejects_duplicate_configuration_ids() -> None:
    configurations = (
        make_configuration("duplicate"),
        make_configuration("duplicate", gpu_type="rtx"),
    )

    with pytest.raises(ValidationError, match="duplicate configuration IDs"):
        make_job(configurations=configurations)


def test_job_rejects_invalid_replica_limits() -> None:
    with pytest.raises(
        ValidationError,
        match="minimum replicas cannot exceed maximum replicas",
    ):
        make_job(min_replicas=3, max_replicas=2)


def test_job_rejects_configuration_outside_replica_limits() -> None:
    configuration = make_configuration(replicas=3)

    with pytest.raises(
        ValidationError,
        match="replicas outside the job limits",
    ):
        make_job(
            configurations=(configuration,),
            min_replicas=1,
            max_replicas=2,
        )


def test_job_rejects_deadline_before_submission() -> None:
    with pytest.raises(
        ValidationError,
        match="deadline must be later than submission time",
    ):
        make_job(
            submission_time_s=100.0,
            deadline_s=100.0,
        )


def test_job_requires_at_least_one_configuration() -> None:
    with pytest.raises(ValidationError):
        make_job(configurations=())


def test_unknown_configuration_lookup_raises_key_error() -> None:
    job = make_job()

    with pytest.raises(KeyError, match="unknown configuration ID"):
        job.configuration_by_id("missing")


def test_job_json_round_trip() -> None:
    job = make_job(
        configurations=(
            make_configuration("a100-1"),
            make_configuration(
                "rtx-2",
                gpu_type="rtx",
                replicas=2,
                gpu_milli_per_replica=500,
            ),
        )
    )

    restored = JobSpec.model_validate_json(job.model_dump_json())

    assert restored == job
