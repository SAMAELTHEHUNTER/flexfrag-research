from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

from flexfrag.experiments.synergy_allocation_grid import (
    GRID_CASES_SHA256,
    allocation_grid_inputs,
    reconcile_allocations,
)
from flexfrag.experiments.synergy_native import declared_oracles, fixture_inputs
from flexfrag.policies.synergy_allocation import (
    CAPACITY,
    SingleGPUJob,
    SingleServerSynergyPlan,
    replay_allocation_cases,
)


def test_original_hand_computed_oracles_include_resources_and_progress() -> None:
    rows = replay_allocation_cases(fixture_inputs())
    assert {row["case_id"]: row["states"] for row in rows} == declared_oracles()


def test_peer_choice_is_computed_from_resources_with_arbitrary_job_ids() -> None:
    plan = SingleServerSynergyPlan(
        [
            SingleGPUJob(157, 6, 100),
            SingleGPUJob(893, 4, 200),
        ]
    )
    plan.allocate(157, 5, fair=False, tune=True)
    assert plan.snapshot()["jobs"][0]["allocation"] == [1, 6, 100, 50, 0]
    plan.allocate(893, 5, fair=False, tune=True)
    snapshot = plan.snapshot()
    assert snapshot["available"] == [0, 0, 0, 50, 40]
    first, second = snapshot["jobs"]
    assert first["allocation"] == [1, 4, 200, 100, 0]
    assert first["iterations"] == 2
    assert first["attained_time_s"] == 5
    assert second["iterations"] == 5
    assert plan.decisions[-1]["branch"] == "peer_fair"
    assert plan.decisions[-1]["adjusted_peer_ids"] == [157]


def test_own_fair_switch_can_raise_memory_while_reducing_cpu() -> None:
    plan = SingleServerSynergyPlan([SingleGPUJob(0, 10, 100)])
    plan.allocate(0, 5, fair=False, tune=True)
    job = plan.snapshot()["jobs"][0]
    assert job["allocation"] == [1, 4, 200, 100, 0]
    assert job["speedup"] == 1
    assert job["iterations"] == 2
    assert plan.decisions[-1]["branch"] == "own_fair"


def test_tune_explicit_demand_overrides_fair_resource_vector() -> None:
    fair = SingleServerSynergyPlan([SingleGPUJob(0, 6, 100)])
    tuned = SingleServerSynergyPlan([SingleGPUJob(0, 6, 100)])
    fair.allocate(0, 5, fair=True, tune=False)
    tuned.allocate(0, 5, fair=True, tune=True)
    assert fair.snapshot()["jobs"][0]["allocation"] == [1, 4, 200, 100, 0]
    assert tuned.snapshot()["jobs"][0]["allocation"] == [1, 6, 100, 50, 0]
    assert tuned.snapshot()["jobs"][0]["iterations"] == 2


def test_non_tune_infeasibility_keeps_resources_and_progress_unchanged() -> None:
    plan = SingleServerSynergyPlan([SingleGPUJob(0, 10, 100)])
    before = plan.snapshot()
    assert plan.allocate(0, 5, fair=False, tune=False) is False
    assert plan.snapshot() == before


def test_gpu_exhaustion_and_incremental_allocation_fail_without_partial_changes() -> (
    None
):
    plan = SingleServerSynergyPlan([SingleGPUJob(i, 2, 100) for i in range(3)])
    plan.allocate(0, 5, fair=False, tune=True)
    plan.allocate(1, 5, fair=False, tune=True)
    before = plan.snapshot()
    with pytest.raises(ValueError, match="free GPU"):
        plan.allocate(2, 5, fair=False, tune=True)
    assert plan.snapshot() == before
    with pytest.raises(ValueError, match="incremental"):
        plan.allocate(0, 5, fair=False, tune=True)
    assert plan.snapshot() == before


def test_peer_round_must_match_and_tune_after_release_is_outside_domain() -> None:
    plan = SingleServerSynergyPlan([SingleGPUJob(0, 6, 100), SingleGPUJob(1, 4, 200)])
    plan.allocate(0, 5, fair=False, tune=True)
    before = plan.snapshot()
    with pytest.raises(ValueError, match="same speculative round"):
        plan.allocate(1, 6, fair=False, tune=True)
    assert plan.snapshot() == before
    plan.release(0)
    with pytest.raises(ValueError, match="scheduler lifecycle"):
        plan.allocate(1, 5, fair=False, tune=True)
    with pytest.raises(ValueError, match="unallocated"):
        plan.release(0)


@pytest.mark.parametrize("value", [-1, 0, float("nan"), float("inf"), True])
def test_invalid_demands_are_rejected(value: float) -> None:
    with pytest.raises(ValueError):
        SingleGPUJob(0, value, 100)
    with pytest.raises(ValueError):
        SingleGPUJob(0, 2, value)


def test_frozen_grid_shape_and_hash_are_pinned() -> None:
    inputs = allocation_grid_inputs()
    assert len(inputs["cases"]) == 476
    assert len({c["case_id"] for c in inputs["cases"]}) == 476
    assert hashlib.sha256(
        (json.dumps(inputs, indent=2) + "\n").encode()
    ).hexdigest() == (GRID_CASES_SHA256)


def test_grid_reservations_reconcile_with_server_capacities_at_every_snapshot() -> None:
    rows = replay_allocation_cases(allocation_grid_inputs())
    branches: set[str] = set()
    for row in rows:
        branches.update(d["branch"] for d in row["decisions"])
        for snapshot in row["states"]:
            for i, capacity in enumerate(CAPACITY):
                assert snapshot["available"][i] >= 0
                assert (
                    snapshot["available"][i]
                    + sum(job["allocation"][i] for job in snapshot["jobs"])
                    == capacity
                )
            assert all(0 <= j["iterations"] <= 20 for j in snapshot["jobs"])
    assert branches == {
        "direct_demand",
        "proportional_fair",
        "own_fair",
        "peer_fair",
        "own_and_peer_fair",
    }


def reference_observations() -> dict[str, Any]:
    return dict(
        protocol=fixture_inputs()["protocol"],
        cases=[
            dict(case_id=key, states=value) for key, value in declared_oracles().items()
        ],
    )


@pytest.mark.parametrize(
    "mutation",
    ["allocation", "progress", "available", "order", "boolean", "count", "protocol"],
)
def test_native_resource_or_progress_mismatch_cannot_pass(mutation: str) -> None:
    native = reference_observations()
    if mutation == "allocation":
        native["cases"][0]["states"][0]["jobs"][0]["allocation"][1] = 3
    elif mutation == "progress":
        native["cases"][0]["states"][0]["jobs"][0]["iterations"] = 1
    elif mutation == "available":
        native["cases"][0]["states"][0]["available"][0] = 0
    elif mutation == "order":
        native["cases"].reverse()
    elif mutation == "boolean":
        native["cases"][0]["states"][0]["jobs"][0]["allocation"][0] = True
    elif mutation == "count":
        native["cases"].pop()
    else:
        native["protocol"] = "other"
    with pytest.raises(ValueError):
        reconcile_allocations(fixture_inputs(), native)
