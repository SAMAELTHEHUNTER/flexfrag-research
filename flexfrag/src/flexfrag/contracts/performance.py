"""Explicit evaluation modes; throughput never supplies learning efficiency."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from flexfrag.contracts.workload import JobConfiguration, JobSpec

EvaluationMode = Literal["learning_goodput", "fixed_work"]


def require_goodput(value: float | None) -> float:
    if value is None:
        raise ValueError("learning_goodput mode requires an explicit goodput estimate")
    return value


def configuration_reward(
    configuration: JobConfiguration, mode: EvaluationMode
) -> float:
    if mode == "fixed_work":
        if configuration.effective_batch_size != configuration.global_batch_size:
            raise ValueError("fixed_work requires the actual effective global batch")
        return (
            configuration.predicted_throughput_steps_per_second
            * configuration.effective_batch_size
        )
    return require_goodput(configuration.predicted_goodput_samples_per_second)


def validate_job_mode(job: JobSpec, mode: EvaluationMode) -> None:
    if mode == "fixed_work" and not job.preserve_effective_batch:
        raise ValueError("fixed_work requires preserve_effective_batch=True")
    for configuration in job.configurations:
        configuration_reward(configuration, mode)
