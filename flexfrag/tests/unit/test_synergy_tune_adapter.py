from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from flexfrag.cli.experiment import load_scenario
from flexfrag.experiments.comparison import PolicyName, run_comparison_suite
from flexfrag.experiments.runner import run_experiment
from flexfrag.experiments.scenario import ExperimentScenario, run_scenario
from flexfrag.policies.synergy_tune import SynergyTuneAdapterPolicy
from flexfrag.simulator.events import SafeIterationEvent

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
FULL = EXAMPLES / "synergy-fixed-work-queue.yaml"
TRUNCATED = EXAMPLES / "synergy-fixed-work-queue-truncated.yaml"


def test_shared_full_queue_matches_independent_work_jct_and_wait_oracles() -> None:
    result = run_scenario(load_scenario(FULL), "synergy_tune_adapter")
    assert result.job_completions.completed_job_count == 3
    assert {j.job_id: j.completion_time_s for j in result.job_completions.jobs} == {
        "a": 6,
        "b": 2,
        "c": 8,
    }
    assert result.job_completions.mean_jct_s == pytest.approx(16 / 3)
    accounting = result.fixed_work_accounting
    assert accounting is not None
    assert accounting.target_processed_samples == 368
    assert accounting.observed_processed_samples == 368
    assert accounting.remaining_processed_samples == 0
    assert result.time_weighted_metrics.estimated_processed_samples == 368
    assert result.time_weighted_metrics.estimated_goodput_samples is None
    assert all(
        j.migration_count == j.restart_count == 0 for j in result.job_completions.jobs
    )
    at_two = next(h for h in result.history if h.timestamp_s == 2)
    assert at_two.decision is not None
    assert at_two.decision.diagnostics["unsafe_change_deferred"] is True
    assert [a.job_id for a in at_two.decision.allocations] == ["a"]
    assert at_two.decision.pending_job_ids == ("c",)


def test_truncated_queue_keeps_unfinished_work_and_completed_only_jct() -> None:
    result = run_scenario(load_scenario(TRUNCATED), "synergy_tune_adapter")
    assert {j.job_id for j in result.job_completions.jobs} == {"b"}
    assert result.job_completions.mean_jct_s == 2
    assert result.fixed_work_accounting is not None
    assert result.fixed_work_accounting.observed_processed_samples == 224
    assert result.fixed_work_accounting.remaining_processed_samples == 144
    assert result.time_weighted_metrics.estimated_goodput_samples is None


def test_valid_safe_iteration_allows_tuning_without_undoing_executed_work() -> None:
    scenario = load_scenario(FULL)
    assert scenario.synergy_adapter_settings is not None
    event = SafeIterationEvent(
        event_id="a-safe-at-two",
        timestamp_s=2,
        sequence=10,
        job_id="a",
        completed_steps=2,
    )
    result = run_experiment(
        scenario.initial_state,
        (*scenario.submissions, event),
        SynergyTuneAdapterPolicy(scenario.synergy_adapter_settings),
        scenario.resolved_demands,
        horizon_s=12,
    )
    assert {j.job_id: j.completion_time_s for j in result.job_completions.jobs} == {
        "a": 4,
        "b": 2,
        "c": 4,
    }
    a = next(j for j in result.job_completions.jobs if j.job_id == "a")
    assert a.restart_count == 1
    assert a.migration_count == 0
    assert result.time_weighted_metrics.estimated_processed_samples == 368
    at_two = next(h for h in result.history if h.timestamp_s == 2)
    assert at_two.decision is not None
    assert at_two.decision.diagnostics["unsafe_change_deferred"] is False
    assert {a.job_id for a in at_two.decision.allocations} == {"a", "c"}


def test_supplied_fair_rate_is_used_without_synthetic_speedup_inference() -> None:
    raw = load_scenario(TRUNCATED).model_dump()
    raw["submissions"][0]["job"]["configurations"][1][
        "predicted_throughput_steps_per_second"
    ] = 0.4
    result = run_scenario(
        ExperimentScenario.model_validate(raw), "synergy_tune_adapter"
    )
    a = next(j for j in result.final_state.job_states if j.job_id == "a")
    assert a.completed_steps == pytest.approx(1.2)
    assert result.time_weighted_metrics.estimated_processed_samples == pytest.approx(
        166.4
    )
    assert result.time_weighted_metrics.estimated_goodput_samples is None


def test_common_comparison_conserves_same_per_job_work_for_each_policy() -> None:
    policies: tuple[PolicyName, ...] = (
        "fifo",
        "synergy_tune_adapter",
        "reference",
        "bounded",
        "milp",
        "best_fit",
        "noop",
    )
    suite = run_comparison_suite([load_scenario(FULL)], policies)
    for result in suite.scenarios[0].results:
        assert result.fixed_work_accounting is not None
        assert result.fixed_work_accounting.target_processed_samples == 368
        assert result.time_weighted_metrics.estimated_goodput_samples is None
        if result.policy_name == "noop":
            assert result.fixed_work_accounting.observed_processed_samples == 0
            assert result.job_completions.mean_jct_s is None
        else:
            assert result.fixed_work_accounting.observed_processed_samples == 368
            assert result.job_completions.completed_job_count == 3


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_fair",
        "ambiguous",
        "memory_scale",
        "cpu_shape",
        "gpu_share",
        "vram",
        "local_batch",
        "preferred_id",
        "gpu_type",
        "two_servers",
        "priority",
    ],
)
def test_unsupported_catalog_or_domain_is_rejected(mutation: str) -> None:
    raw = load_scenario(FULL).model_dump()
    job = raw["submissions"][0]["job"]
    config = job["configurations"][0]
    if mutation == "missing_fair":
        job["configurations"] = (config,)
    elif mutation == "ambiguous":
        duplicate = dict(config)
        duplicate["configuration_id"] = "duplicate"
        job["configurations"] = (*job["configurations"], duplicate)
    elif mutation == "memory_scale":
        raw["synergy_adapter_settings"]["native_memory_unit_mib"] = 2
    elif mutation == "cpu_shape":
        config["cpu_millicores_per_replica"] = 6500
    elif mutation == "gpu_share":
        config["gpu_milli_per_replica"] = 500
    elif mutation == "vram":
        config["gpu_memory_mib_per_replica"] = 1
    elif mutation == "local_batch":
        config["local_batch_size"] = 16
        config["accumulation_steps"] = 1
    elif mutation == "preferred_id":
        raw["synergy_adapter_settings"]["preferred_configuration_ids"]["a"] = "missing"
    elif mutation == "gpu_type":
        config["gpu_type"] = "other"
    elif mutation == "priority":
        job["priority"] = 1
    else:
        node = dict(raw["initial_state"]["cluster"]["nodes"][0])
        node["node_id"] = "other"
        raw["initial_state"]["cluster"]["nodes"] = (
            *raw["initial_state"]["cluster"]["nodes"],
            node,
        )
    with pytest.raises((ValueError, ValidationError)):
        ExperimentScenario.model_validate(raw)


@pytest.mark.parametrize(
    "field,value",
    [
        ("restart_cost_s", 1),
        ("migration_cost_s", 1),
        ("max_pending_wait_s", 2),
        ("recent_demand_window_s", 2),
    ],
)
def test_scenario_transition_or_fairness_settings_fail_for_adapter(
    field: str,
    value: Any,
) -> None:
    raw = load_scenario(FULL).model_dump()
    raw[field] = value
    with pytest.raises(ValueError, match="transition/fairness/history"):
        run_scenario(ExperimentScenario.model_validate(raw), "synergy_tune_adapter")


def test_explicit_settings_and_memory_scale_are_required() -> None:
    raw = load_scenario(FULL).model_dump()
    raw["synergy_adapter_settings"] = None
    with pytest.raises(ValueError, match="explicit scenario settings"):
        run_scenario(ExperimentScenario.model_validate(raw), "synergy_tune_adapter")
    raw = load_scenario(FULL).model_dump()
    del raw["synergy_adapter_settings"]["native_memory_unit_mib"]
    with pytest.raises(ValidationError):
        ExperimentScenario.model_validate(raw)


def test_explicit_memory_scale_changes_resource_units_without_changing_work() -> None:
    raw = load_scenario(FULL).model_dump()
    raw["synergy_adapter_settings"]["native_memory_unit_mib"] = 2
    raw["initial_state"]["cluster"]["nodes"][0]["memory_mib"] *= 2
    for event in raw["submissions"]:
        for config in event["job"]["configurations"]:
            config["memory_mib_per_replica"] *= 2
    for demand in raw["demands"]:
        for config in demand["configurations"]:
            config["memory_mib_per_replica"] *= 2
    result = run_scenario(
        ExperimentScenario.model_validate(raw), "synergy_tune_adapter"
    )
    assert result.time_weighted_metrics.estimated_processed_samples == 368
    assert result.job_completions.mean_jct_s == pytest.approx(16 / 3)


def test_no_configuration_rate_can_be_omitted() -> None:
    raw = load_scenario(FULL).model_dump()
    del raw["submissions"][0]["job"]["configurations"][1][
        "predicted_throughput_steps_per_second"
    ]
    with pytest.raises(ValidationError):
        ExperimentScenario.model_validate(raw)
