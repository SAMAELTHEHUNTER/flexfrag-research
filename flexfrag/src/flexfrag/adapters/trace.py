from __future__ import annotations

import json
from pathlib import Path

from flexfrag.contracts import JobSpec
from flexfrag.experiments.scenario import ExperimentScenario
from flexfrag.simulator import JobSubmissionEvent


def load_job_trace(path: Path) -> tuple[JobSpec, ...]:
    """Read JSONL records containing complete normalized JobSpec objects."""
    jobs: list[JobSpec] = []
    seen: set[str] = set()
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            job = JobSpec.model_validate(json.loads(line))
        except ValueError as error:
            raise ValueError(
                f"{path}:{line_number}: invalid job record: {error}"
            ) from error
        if job.job_id in seen:
            raise ValueError(
                f"{path}:{line_number}: duplicate job ID {job.job_id!r}"
            )
        if jobs and job.submission_time_s < jobs[-1].submission_time_s:
            raise ValueError(
                f"{path}:{line_number}: trace must be ordered by submission time"
            )
        seen.add(job.job_id)
        jobs.append(job)
    if not jobs:
        raise ValueError(f"{path}: trace contains no jobs")
    return tuple(jobs)


def scenario_from_traces(
    template: ExperimentScenario,
    history: tuple[JobSpec, ...],
    evaluation: tuple[JobSpec, ...],
    *,
    history_source: str,
) -> ExperimentScenario:
    """Build a comparison scenario from disjoint trace partitions."""
    if template.submissions or template.initial_state.jobs:
        raise ValueError("trace template must not contain evaluation jobs")
    if (
        template.profiles
        or template.fixed_work_profiles
        or template.rack_span_observations
        or template.distributed_step_observations
        or template.gpu_pair_observations
    ):
        raise ValueError("trace template cannot contain job-specific observations")
    if template.historical_demand_jobs:
        raise ValueError("trace template must not contain historical jobs")
    if not history or not evaluation:
        raise ValueError("both trace partitions must contain jobs")
    submissions = tuple(
        JobSubmissionEvent(
            event_id=f"trace-submission-{index}",
            timestamp_s=job.submission_time_s,
            sequence=index,
            job=job,
        )
        for index, job in enumerate(evaluation)
    )
    return ExperimentScenario.model_validate(
        {
            **template.model_dump(),
            "submissions": submissions,
            "demands": (),
            "historical_demand_jobs": history,
            "historical_demand_source": history_source,
        }
    )
