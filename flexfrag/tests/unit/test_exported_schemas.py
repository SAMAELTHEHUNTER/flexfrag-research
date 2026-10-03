"""Keep public schema fields aligned with the validated contracts."""

import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from flexfrag.contracts import (
    Allocation,
    ClusterSpec,
    JobSpec,
    SchedulingDecision,
    SchedulingRound,
)
from flexfrag.simulator.events import JobSubmissionEvent


@pytest.mark.parametrize(
    ("name", "model"),
    [
        ("cluster", ClusterSpec),
        ("allocation", Allocation),
        ("workload", JobSpec),
        ("scheduling-round", SchedulingRound),
        ("scheduling-decision", SchedulingDecision),
        ("job-submission-event", JobSubmissionEvent),
    ],
)
def test_checked_in_schema_has_current_contract_fields(
    name: str,
    model: type[BaseModel],
) -> None:
    path = Path(__file__).resolve().parents[2] / "schemas" / f"{name}-v0.1.json"
    exported = json.loads(path.read_text(encoding="utf-8"))
    generated = model.model_json_schema()

    assert set(exported.get("$defs", {})) == set(generated.get("$defs", {}))
    for stored, current in (
        (exported, generated),
        *(
            (exported["$defs"][key], generated["$defs"][key])
            for key in generated.get("$defs", {})
        ),
    ):
        assert set(stored.get("properties", {})) == set(
            current.get("properties", {})
        )
        assert set(stored.get("required", ())) == set(
            current.get("required", ())
        )
