from __future__ import annotations

from pathlib import Path

import pytest

from flexfrag.cli.experiment import load_scenario
from flexfrag.experiments.scenario import ExperimentScenario, run_scenario
from flexfrag.experiments.synergy_progress_parity import ADAPTATION_CONTRACT
from flexfrag.policies.synergy_progress import SynergyRoundProgress


def test_fair_progress_ignores_speedup_and_clips_at_integer_rounds() -> None:
    state = SynergyRoundProgress(20, 2)
    fair = state.allocate_round(5, fair=True, speedup=2)
    demand = state.allocate_round(5, fair=False, speedup=2)
    assert state.executed_iterations == 0
    assert fair.executed_iterations == 2
    assert demand.executed_iterations == 5
    assert fair.attained_time_s == demand.attained_time_s == 5
    assert fair.snapshot(0)["remaining_speedup_s"] == 18


def test_peer_rollback_recomputes_same_round_without_double_time() -> None:
    before = SynergyRoundProgress(20, 2).allocate_round(5, fair=False, speedup=2)
    after = before.rollback_round().allocate_round(5, fair=True, speedup=1)
    assert before.executed_iterations == 5
    assert after.executed_iterations == 2
    assert after.attained_time_s == 5
    assert after.speedup == 1
    with pytest.raises(ValueError, match="no active round"):
        before.rollback_round().rollback_round()


def test_release_keeps_progress_and_disallows_stale_rollback() -> None:
    state = SynergyRoundProgress(20, 2).allocate_round(5, fair=False, speedup=2)
    released = state.release()
    assert released.executed_iterations == 5
    assert released.attained_time_s == 5
    with pytest.raises(ValueError, match="no active round"):
        released.rollback_round()


def test_zero_length_round_adds_no_work_and_no_time() -> None:
    state = SynergyRoundProgress(20, 2).allocate_round(0, fair=True, speedup=2)
    assert state.executed_iterations == 0
    assert state.attained_time_s == 0


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True])
def test_invalid_duration_fails_without_mutating_progress(value: float) -> None:
    state = SynergyRoundProgress(20, 2)
    with pytest.raises(ValueError):
        state.allocate_round(value, fair=False, speedup=2)
    assert state.executed_iterations == 0


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True])
def test_invalid_speedup_cannot_create_work(value: float) -> None:
    with pytest.raises(ValueError):
        SynergyRoundProgress(20, 2).allocate_round(5, fair=False, speedup=value)


@pytest.mark.parametrize(
    "total,executed", [(0, 0), (1.5, 0), (True, 0), (2, 3), (2, -1)]
)
def test_progress_bounds_and_integral_budget_are_required(
    total: int,
    executed: int,
) -> None:
    with pytest.raises(ValueError):
        SynergyRoundProgress(total, 2, executed_iterations=executed)


def common_scenario(*, total: int, rate: float, horizon: float) -> ExperimentScenario:
    path = Path(__file__).resolve().parents[2] / "examples/tiny-fixed-work.yaml"
    raw = load_scenario(path).model_dump()
    raw["horizon_s"] = horizon
    job = raw["submissions"][0]["job"]
    job["total_steps"] = total
    job["configurations"][0]["predicted_throughput_steps_per_second"] = rate
    return ExperimentScenario.model_validate(raw)


def test_actual_common_engine_preserves_fractional_progress_across_rounds() -> None:
    # Native: two 1s fair rounds with release, no fractional carry -> zero.
    port = SynergyRoundProgress(20, 2).allocate_round(1, fair=True, speedup=2)
    port = port.release().allocate_round(1, fair=True, speedup=2)
    assert port.executed_iterations == 0
    assert port.attained_time_s == 2
    # The common engine continuously integrates the same 0.5 steps/s rate.
    result = run_scenario(common_scenario(total=20, rate=0.5, horizon=2), "fifo")
    assert result.final_state.job_states[0].completed_steps == 1
    assert result.job_completions.completed_job_count == 0
    assert result.time_weighted_metrics.estimated_processed_samples == 32
    assert result.time_weighted_metrics.estimated_goodput_samples is None


def test_actual_common_engine_completion_is_not_native_attained_round_time() -> None:
    port = SynergyRoundProgress(3, 2).allocate_round(5, fair=False, speedup=2)
    assert port.executed_iterations == 3
    assert port.attained_time_s == 5
    result = run_scenario(common_scenario(total=3, rate=1, horizon=5), "fifo")
    assert result.job_completions.mean_jct_s == 3
    assert result.time_weighted_metrics.estimated_processed_samples == 96
    assert result.time_weighted_metrics.estimated_goodput_samples is None


def test_contract_does_not_promote_progress_to_scheduler_or_learning_results() -> None:
    for key in (
        "common_policy_available",
        "allocation_parity_verified",
        "full_scheduler_parity_verified",
        "ready_for_paper_comparison",
        "native_attained_time_is_jct",
        "native_round_progress_may_be_loaded_into_common_runner",
        "planning_may_rewrite_already_executed_work",
        "missing_rate_may_be_inferred_from_synthetic_speedup",
        "implicit_memory_unit_conversion_allowed",
    ):
        assert ADAPTATION_CONTRACT[key] is False
    assert ADAPTATION_CONTRACT["learning_goodput"] is None
