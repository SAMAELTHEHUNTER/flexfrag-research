from __future__ import annotations

from pydantic import Field, model_validator

from flexfrag.contracts import (
    ContractModel,
    Identifier,
    SchedulingDecision,
)
from flexfrag.metrics import ClusterSnapshotMetrics


class SimulationBoundaryRecord(ContractModel):
    """Record of one successfully processed simulation boundary."""

    boundary_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    round_id: Identifier
    processed_event_ids: tuple[Identifier, ...] = ()
    submitted_job_ids: tuple[Identifier, ...] = ()
    completed_job_ids: tuple[Identifier, ...] = ()
    decision: SchedulingDecision | None = None
    snapshot_metrics: ClusterSnapshotMetrics | None = None

    @model_validator(mode="after")
    def validate_boundary_record(self) -> SimulationBoundaryRecord:
        for name, identifiers in (
            ("processed_event_ids", self.processed_event_ids),
            ("submitted_job_ids", self.submitted_job_ids),
            ("completed_job_ids", self.completed_job_ids),
        ):
            if len(identifiers) != len(set(identifiers)):
                raise ValueError(f"{name} contains duplicate IDs")

        if (
            self.snapshot_metrics is not None
            and self.snapshot_metrics.timestamp_s != self.timestamp_s
        ):
            raise ValueError("snapshot time does not match boundary time")

        if self.decision is not None:
            if self.decision.round_id != self.round_id:
                raise ValueError("decision round does not match boundary round")
            if self.decision.timestamp_s != self.timestamp_s:
                raise ValueError("decision time does not match boundary time")

        return self
