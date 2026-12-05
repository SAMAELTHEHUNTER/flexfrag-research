from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from flexfrag.cli.experiment import load_scenario
from flexfrag.contracts import Allocation, JobRuntimeState, JobSpec, ReplicaPlacement
from flexfrag.experiments.comparison import PolicyName, run_comparison_suite
from flexfrag.experiments.runner import run_experiment
from flexfrag.experiments.scenario import ExperimentScenario, run_scenario
from flexfrag.experiments.sia_rigid_oracles import (
    exhaustive_rigid_oracle,
    rigid_mip_inputs,
)
from flexfrag.policies.sia_rigid import SiaRigidAdapterPolicy
from flexfrag.policies.sia_rigid_core import RigidDemand, coefficient_cents, solve_rigid
from flexfrag.simulator import SimulationState
from flexfrag.simulator.events import SafeIterationEvent

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / "examples/sia-rigid-fixed-work-queue.yaml"
TRUNCATED = ROOT / "examples/sia-rigid-fixed-work-queue-truncated.yaml"
RECORDED = ROOT / "tests/fixtures/sia-rigid-recorded-cases.json"


def test_decision_port_matches_recorded_native_values_and_optimum_sets() -> None:
    rows = json.loads(RECORDED.read_bytes())["cases"]
    for case, observed in zip(rigid_mip_inputs()["cases"], rows, strict=True):
        types = list(case["cluster_nodes"])
        jobs = tuple(
            RigidDemand(
                j["name"],
                j["gpus"],
                tuple(j["ratios"]),
                j["age"],
                j["attained_service"],
                j["num_restarts"],
                types.index(j["previous"]) if j["previous"] else None,
                j["scaling_underway"],
            )
            for j in case["jobs"]
        )
        capacities = tuple(4 * count for count in case["cluster_nodes"].values())
        result = solve_rigid(jobs, (capacities[0], capacities[1]), p=case["p"])
        assert result.objective == pytest.approx(observed["objective"])
        assert [x if x is not None else -1 for x in result.choices] in (
            exhaustive_rigid_oracle(case)["optimal_choices"]
        )


def test_cent_quantization_clipping_and_invalid_domain() -> None:
    assert coefficient_cents(RigidDemand("a", 1, (1, 2.675)), 1) == (100, 268)
    assert coefficient_cents(RigidDemand("a", 1, (1, 100000)), 1) == (100, 300000)
    with pytest.raises(ValueError):
        RigidDemand("a", 1, (0, 1))
    with pytest.raises(ValueError):
        RigidDemand("a", 1, (1, 2), locked=True)
    with pytest.raises(ValueError):
        solve_rigid(tuple(RigidDemand(str(i), 1, (1, 2)) for i in range(4)), (4, 4))
    with pytest.raises(ValueError):
        solve_rigid((RigidDemand("a", 1, (1, 2)),), (8, 8))


def test_full_and_truncated_independent_fixed_work_oracles() -> None:
    result = run_scenario(load_scenario(FULL), "sia_rigid_adapter")
    assert {j.job_id: j.completion_time_s for j in result.job_completions.jobs} == {
        "a": 1.5,
        "b": 4,
        "c": 4.5,
    }
    assert result.job_completions.mean_jct_s == pytest.approx(10 / 3)
    assert result.fixed_work_accounting is not None
    assert result.fixed_work_accounting.observed_processed_samples == 368
    assert result.fixed_work_accounting.remaining_processed_samples == 0
    assert result.time_weighted_metrics.estimated_goodput_samples is None
    short = run_scenario(load_scenario(TRUNCATED), "sia_rigid_adapter")
    assert {j.job_id for j in short.job_completions.jobs} == {"a"}
    assert short.job_completions.mean_jct_s == 1.5
    assert short.fixed_work_accounting is not None
    assert short.fixed_work_accounting.observed_processed_samples == 264
    assert short.fixed_work_accounting.remaining_processed_samples == 104


def test_shared_comparison_conserves_same_work_and_masks_different_jct_cohorts() -> (
    None
):
    policies: tuple[PolicyName, ...] = (
        "fifo",
        "sia_rigid_adapter",
        "reference",
        "bounded",
        "milp",
        "best_fit",
        "noop",
    )
    suite = run_comparison_suite(
        [load_scenario(FULL), load_scenario(TRUNCATED)], policies
    )
    for result in suite.scenarios[0].results:
        assert result.fixed_work_accounting is not None
        assert result.fixed_work_accounting.target_processed_samples == 368
        assert result.fixed_work_accounting.observed_processed_samples == (
            0 if result.policy_name == "noop" else 368
        )
        assert result.time_weighted_metrics.estimated_goodput_samples is None
    delta = next(
        d for d in suite.scenarios[1].deltas if d.policy_name == "sia_rigid_adapter"
    )
    assert delta.mean_jct_s_delta is None  # FIFO completed b; adapter completed a.


def test_safe_type_migration_preserves_checkpoint_work_and_device_counters() -> None:
    scenario = load_scenario(FULL)
    assert scenario.sia_rigid_adapter_settings is not None
    raw_job = scenario.submissions[0].job.model_dump()
    raw_job.update(job_id="d", min_replicas=1, max_replicas=1)
    for config in raw_job["configurations"]:
        config.update(replicas=1, local_batch_size=32)
    job = JobSpec.model_validate(raw_job)
    slow = job.configurations[0]
    allocation = Allocation(
        allocation_id="seed",
        job_id="d",
        configuration_id=slow.configuration_id,
        timestamp_s=0,
        placements=(
            ReplicaPlacement(
                replica_index=0,
                node_id="slow-node",
                gpu_device_id="slow-gpu-0",
                cpu_millicores=1000,
                memory_mib=100,
                gpu_milli=1000,
            ),
        ),
        expected_throughput_steps_per_second=1,
        expected_goodput_samples_per_second=None,
    )
    values = scenario.initial_state.model_dump()
    values.update(
        timestamp_s=2,
        jobs=(job,),
        active_allocations=(allocation,),
        job_states=(
            JobRuntimeState(
                job_id="d",
                status="running",
                completed_steps=2,
                attained_service_s=2,
                last_transition_time_s=0,
            ),
        ),
    )
    state = SimulationState.model_validate(values)
    policy = SiaRigidAdapterPolicy(scenario.sia_rigid_adapter_settings)
    held = run_experiment(state, (), policy, scenario.resolved_demands, horizon_s=8)
    assert held.job_completions.mean_jct_s == 6
    event = SafeIterationEvent(
        event_id="d-safe", timestamp_s=2, sequence=10, job_id="d", completed_steps=2
    )
    moved = run_experiment(
        state, (event,), policy, scenario.resolved_demands, horizon_s=8
    )
    assert moved.job_completions.mean_jct_s == 3
    assert moved.job_completions.jobs[0].restart_count == 1
    assert moved.job_completions.jobs[0].migration_count == 1
    assert moved.fixed_work_accounting is not None
    assert moved.fixed_work_accounting.initial_processed_samples == 64
    assert moved.fixed_work_accounting.observed_processed_samples == 128
    assert moved.fixed_work_accounting.remaining_processed_samples == 0


@pytest.mark.parametrize(
    "mutation",
    [
        "missing-type",
        "zero-rate",
        "cpu",
        "memory",
        "sharing",
        "vram",
        "elastic",
        "batch",
        "extra-type",
    ],
)
def test_unsupported_catalog_or_cluster_is_rejected(mutation: str) -> None:
    raw = load_scenario(FULL).model_dump()
    job = raw["submissions"][0]["job"]
    config = job["configurations"][0]
    if mutation == "missing-type":
        job["configurations"] = (config,)
    elif mutation == "zero-rate":
        config["predicted_throughput_steps_per_second"] = 0
    elif mutation == "cpu":
        config["cpu_millicores_per_replica"] = 2000
    elif mutation == "memory":
        raw["initial_state"]["cluster"]["nodes"][0]["memory_mib"] = 401
    elif mutation == "sharing":
        config["gpu_milli_per_replica"] = 500
    elif mutation == "vram":
        config["gpu_memory_mib_per_replica"] = 1
    elif mutation == "elastic":
        job["min_replicas"] = 1
    elif mutation == "batch":
        config["local_batch_size"] = 7
    else:
        config["gpu_type"] = "other"
    with pytest.raises((ValueError, ValidationError)):
        ExperimentScenario.model_validate(raw)


@pytest.mark.parametrize(
    "field,value",
    [
        ("restart_cost_s", 1),
        ("migration_cost_s", 1),
        ("max_pending_wait_s", 1),
        ("recent_demand_window_s", 1),
    ],
)
def test_adapter_rejects_nonzero_transition_or_fairness_settings(
    field: str, value: Any
) -> None:
    raw = load_scenario(FULL).model_dump()
    raw[field] = value
    with pytest.raises(ValueError, match="transition/fairness/history"):
        run_scenario(ExperimentScenario.model_validate(raw), "sia_rigid_adapter")


def test_diagnostics_link_the_decision_port_without_measured_learning_claims() -> None:
    result = run_scenario(load_scenario(FULL), "sia_rigid_adapter")
    decision = next(h.decision for h in result.history if h.decision is not None)
    assert decision is not None
    assert (
        decision.diagnostics["decision_port_sha256"]
        == hashlib.sha256(
            (ROOT / "src/flexfrag/policies/sia_rigid_core.py").read_bytes()
        ).hexdigest()
    )
    assert decision.diagnostics["full_native_scheduler_parity"] is False
    assert decision.diagnostics["physical_performance_validated"] is False


def test_two_node_gang_mapping_enforces_proportional_cpu_and_memory() -> None:
    raw = load_scenario(FULL).model_dump()
    second = dict(raw["initial_state"]["cluster"]["nodes"][0])
    second["node_id"] = "slow-node-2"
    raw["initial_state"]["cluster"]["nodes"] = (
        *raw["initial_state"]["cluster"]["nodes"],
        second,
    )
    raw["submissions"] = (raw["submissions"][0],)
    job = raw["submissions"][0]["job"]
    job.update(min_replicas=8, max_replicas=8)
    for config in job["configurations"]:
        config.update(replicas=8, global_batch_size=64, local_batch_size=8)
    result = run_scenario(ExperimentScenario.model_validate(raw), "sia_rigid_adapter")
    decision = next(h.decision for h in result.history if h.decision is not None)
    assert decision is not None
    allocation = decision.allocations[0]
    assert len(allocation.placements) == 8
    assert {p.node_id for p in allocation.placements} == {"slow-node", "slow-node-2"}
    assert result.time_weighted_metrics.estimated_processed_samples == 384


def test_explicit_settings_and_rates_are_required() -> None:
    raw = load_scenario(FULL).model_dump()
    raw["sia_rigid_adapter_settings"] = None
    with pytest.raises(ValueError, match="explicit scenario settings"):
        run_scenario(ExperimentScenario.model_validate(raw), "sia_rigid_adapter")
    raw = load_scenario(FULL).model_dump()
    del raw["submissions"][0]["job"]["configurations"][0][
        "predicted_throughput_steps_per_second"
    ]
    with pytest.raises(ValidationError):
        ExperimentScenario.model_validate(raw)
