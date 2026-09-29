import pytest
from pydantic import ValidationError

from flexfrag.contracts import JobConfiguration, JobSpec
from flexfrag.simulator import JobSubmissionEvent, SimulationEvent


def make_job(
    *,
    submission_time_s: float = 120.0,
) -> JobSpec:
    return JobSpec(
        job_id="job-1",
        application="training-workload",
        submission_time_s=submission_time_s,
        total_steps=1000,
        configurations=(
            JobConfiguration(
                configuration_id="cpu-1",
                gpu_type=None,
                replicas=1,
                gpu_milli_per_replica=0,
                cpu_millicores_per_replica=1000,
                memory_mib_per_replica=2048,
                global_batch_size=32,
                local_batch_size=32,
                predicted_throughput_steps_per_second=5.0,
                predicted_goodput_samples_per_second=160.0,
            ),
        ),
    )


def test_submission_event_is_a_simulation_event() -> None:
    job = make_job()
    event = JobSubmissionEvent(
        event_id="submit-job-1",
        timestamp_s=120.0,
        sequence=3,
        job=job,
    )

    assert isinstance(event, SimulationEvent)
    assert event.kind == "job_submission"
    assert event.event_id == "submit-job-1"
    assert event.timestamp_s == job.submission_time_s
    assert event.sequence == 3
    assert event.job == job


def test_submission_event_rejects_timestamp_mismatch() -> None:
    job = make_job(submission_time_s=120.0)

    with pytest.raises(
        ValidationError,
        match="timestamp must match job submission time",
    ):
        JobSubmissionEvent(
            event_id="submit-job-1",
            timestamp_s=60.0,
            sequence=0,
            job=job,
        )


def test_submission_event_rejects_negative_timestamp() -> None:
    job = make_job(submission_time_s=0.0)

    with pytest.raises(ValidationError):
        JobSubmissionEvent(
            event_id="submit-job-1",
            timestamp_s=-1.0,
            sequence=0,
            job=job,
        )


def test_submission_event_rejects_negative_sequence() -> None:
    job = make_job()

    with pytest.raises(ValidationError):
        JobSubmissionEvent(
            event_id="submit-job-1",
            timestamp_s=job.submission_time_s,
            sequence=-1,
            job=job,
        )


def test_submission_event_is_immutable() -> None:
    job = make_job()
    event = JobSubmissionEvent(
        event_id="submit-job-1",
        timestamp_s=job.submission_time_s,
        sequence=0,
        job=job,
    )

    with pytest.raises(ValidationError):
        event.sequence = 1


def test_submission_event_json_round_trip() -> None:
    job = make_job()
    event = JobSubmissionEvent(
        event_id="submit-job-1",
        timestamp_s=job.submission_time_s,
        sequence=0,
        job=job,
    )

    restored = JobSubmissionEvent.model_validate_json(
        event.model_dump_json()
    )

    assert restored == event


def test_identical_submission_events_are_deterministic() -> None:
    job = make_job()
    first_event = JobSubmissionEvent(
        event_id="submit-job-1",
        timestamp_s=job.submission_time_s,
        sequence=0,
        job=job,
    )
    second_event = JobSubmissionEvent(
        event_id="submit-job-1",
        timestamp_s=job.submission_time_s,
        sequence=0,
        job=job,
    )

    assert first_event == second_event
    assert first_event.model_dump_json() == second_event.model_dump_json()
