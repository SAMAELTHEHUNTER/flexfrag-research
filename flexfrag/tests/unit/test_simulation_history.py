import pytest
from pydantic import ValidationError

from flexfrag.contracts import SchedulingDecision
from flexfrag.simulator.history import SimulationBoundaryRecord


def test_boundary_record_json_round_trip() -> None:
    record = SimulationBoundaryRecord(
        boundary_index=0,
        timestamp_s=60.0,
        round_id="round-000001",
        processed_event_ids=("submission-1",),
        submitted_job_ids=("job-1",),
        completed_job_ids=("job-2",),
        decision=SchedulingDecision(
            decision_id="decision-1",
            round_id="round-000001",
            timestamp_s=60.0,
            pending_job_ids=("job-1",),
        ),
    )

    restored = SimulationBoundaryRecord.model_validate_json(
        record.model_dump_json()
    )

    assert restored == record


def test_completion_only_boundary_is_valid() -> None:
    record = SimulationBoundaryRecord(
        boundary_index=0,
        timestamp_s=20.0,
        round_id="round-000000",
        completed_job_ids=("job-1",),
    )

    assert record.processed_event_ids == ()
    assert record.decision is None


@pytest.mark.parametrize(
    "field",
    ["processed_event_ids", "submitted_job_ids", "completed_job_ids"],
)
def test_boundary_rejects_duplicate_ids(field: str) -> None:
    with pytest.raises(ValidationError, match="duplicate IDs"):
        SimulationBoundaryRecord.model_validate(
            {
                "boundary_index": 0,
                "timestamp_s": 60.0,
                "round_id": "round-000001",
                field: ["duplicate", "duplicate"],
            }
        )


@pytest.mark.parametrize(
    ("round_id", "timestamp_s", "message"),
    [
        ("wrong-round", 60.0, "decision round"),
        ("round-000001", 61.0, "decision time"),
    ],
)
def test_boundary_rejects_mismatched_decision(
    round_id: str,
    timestamp_s: float,
    message: str,
) -> None:
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id=round_id,
        timestamp_s=timestamp_s,
    )

    with pytest.raises(ValidationError, match=message):
        SimulationBoundaryRecord(
            boundary_index=0,
            timestamp_s=60.0,
            round_id="round-000001",
            decision=decision,
        )


def test_boundary_rejects_snapshot_at_different_time() -> None:
    from flexfrag.metrics import ClusterSnapshotMetrics

    snapshot = ClusterSnapshotMetrics(
        timestamp_s=61.0,
        running_job_count=0,
        transitioning_job_count=0,
        occupied_node_count=0,
        reserved_cpu_millicores=0,
        total_cpu_millicores=0,
        reserved_memory_mib=0,
        total_memory_mib=0,
        reserved_gpu_milli=0,
        total_gpu_capacity_milli=0,
        estimated_goodput_samples_per_second=0.0,
    )

    with pytest.raises(ValidationError, match="snapshot time"):
        SimulationBoundaryRecord(
            boundary_index=0,
            timestamp_s=60.0,
            round_id="round-000001",
            snapshot_metrics=snapshot,
        )
