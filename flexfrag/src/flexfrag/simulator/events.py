from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from flexfrag.contracts import ContractModel, Identifier, JobSpec


class SimulationEvent(ContractModel):
    """Base contract for an event scheduled in simulation time."""

    event_id: Identifier
    timestamp_s: float = Field(ge=0)
    sequence: int = Field(ge=0)


class JobSubmissionEvent(SimulationEvent):
    """Admit one workload when its submission time is reached."""

    kind: Literal["job_submission"] = "job_submission"
    job: JobSpec

    @model_validator(mode="after")
    def validate_submission_timestamp(self) -> JobSubmissionEvent:
        if self.timestamp_s != self.job.submission_time_s:
            raise ValueError(
                "submission-event timestamp must match job submission time"
            )
        return self
