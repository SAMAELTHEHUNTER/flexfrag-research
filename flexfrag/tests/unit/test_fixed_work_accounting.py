"""Hand-computed multi-job oracles, independent of scheduler objective scores."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from flexfrag.adapters.trace import scenario_from_traces
from flexfrag.cli.experiment import load_scenario
from flexfrag.contracts import JobRuntimeState
from flexfrag.experiments.comparison import PolicyName, run_comparison_suite
from flexfrag.experiments.runner import ExperimentResult, run_experiment
from flexfrag.experiments.scenario import ExperimentScenario, run_scenario
from flexfrag.metrics.fixed_work import FixedWorkAccounting, summarize_fixed_work
from flexfrag.policies import FIFOPolicy, NoOpPolicy
from flexfrag.simulator import SimulationState
from flexfrag.simulator.transition import apply_decision

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
POLICIES = ("fifo", "reference", "bounded", "milp", "best_fit")


@pytest.mark.parametrize("policy", POLICIES)
def test_three_job_queue_matches_hand_computed_completion_and_wait(
    policy: PolicyName,
) -> None:
    result = run_scenario(load_scenario(EXAMPLES / "fixed-work-queue.yaml"), policy)
    accounting = result.fixed_work_accounting
    assert accounting is not None
    assert accounting.completed_job_count == 3
    assert accounting.unfinished_job_count == 0
    assert accounting.target_processed_samples == 544
    assert accounting.initial_processed_samples == 0
    assert accounting.observed_processed_samples == 544
    assert accounting.remaining_processed_samples == 0
    completed = {j.job_id: j for j in result.job_completions.jobs}
    assert {key: j.completion_time_s for key, j in completed.items()} == {
        "a": 10,
        "b": 14,
        "c": 17,
    }
    assert {key: j.job_completion_time_s for key, j in completed.items()} == {
        "a": 10,
        "b": 12,
        "c": 7,
    }
    assert result.job_completions.mean_jct_s == pytest.approx(29 / 3)
    assert result.pending_times is not None
    assert {j.job_id: j.observed_pending_s for j in result.pending_times.jobs} == {
        "a": 0,
        "b": 8,
        "c": 4,
    }
    assert result.time_weighted_metrics.estimated_processed_samples == 544
    assert result.time_weighted_metrics.estimated_goodput_samples is None
    assert ExperimentResult.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize("policy", POLICIES)
def test_truncated_queue_reports_all_work_without_inventing_unfinished_jct(
    policy: PolicyName,
) -> None:
    result = run_scenario(
        load_scenario(EXAMPLES / "fixed-work-queue-truncated.yaml"), policy
    )
    accounting = result.fixed_work_accounting
    assert accounting is not None
    assert (accounting.completed_job_count, accounting.unfinished_job_count) == (1, 2)
    assert accounting.observed_processed_samples == 384
    assert accounting.remaining_processed_samples == 160
    assert accounting.target_processed_samples == 544
    assert {j.job_id: j.final_completed_steps for j in accounting.jobs} == {
        "a": 10,
        "b": 2,
        "c": 0,
    }
    assert [j.job_id for j in result.job_completions.jobs] == ["a"]
    assert result.job_completions.mean_jct_s == 10
    assert result.pending_times is not None
    assert {j.job_id: j.observed_pending_s for j in result.pending_times.jobs} == {
        "a": 0,
        "b": 8,
        "c": 2,
    }


def test_noop_preserves_unfinished_work_and_paired_jct_is_unavailable() -> None:
    scenario = load_scenario(EXAMPLES / "fixed-work-queue-truncated.yaml")
    suite = run_comparison_suite([scenario], ["fifo", "noop"])
    noop = suite.scenarios[0].results[1]
    accounting = noop.fixed_work_accounting
    assert accounting is not None
    assert accounting.unfinished_job_count == 3
    assert accounting.observed_processed_samples == 0
    assert accounting.remaining_processed_samples == 544
    assert noop.job_completions.mean_jct_s is None
    assert suite.scenarios[0].deltas[0].mean_jct_s_delta is None
    assert suite.scenarios[0].deltas[0].estimated_processed_samples_delta == -384
    assert noop.pending_times is not None
    assert {j.job_id: j.observed_pending_s for j in noop.pending_times.jobs} == {
        "a": 12,
        "b": 10,
        "c": 2,
    }


@pytest.mark.parametrize("horizon", [6, 8, 12])
def test_initial_progress_is_not_counted_as_new_work(horizon: int) -> None:
    scenario = load_scenario(EXAMPLES / "tiny-fixed-work.yaml")
    job = scenario.submissions[0].job
    state = SimulationState(
        evaluation_mode="fixed_work",
        timestamp_s=5,
        cluster=scenario.initial_state.cluster,
        jobs=(job,),
        job_states=(
            JobRuntimeState(job_id=job.job_id, status="pending", completed_steps=4),
        ),
    )
    result = run_experiment(
        state, (), FIFOPolicy(), scenario.demands, horizon_s=horizon
    )
    accounting = result.fixed_work_accounting
    assert accounting is not None
    new_steps = min(horizon - 5, 6)
    assert accounting.initial_processed_samples == 128
    assert accounting.observed_processed_samples == new_steps * 32
    assert accounting.remaining_processed_samples == (6 - new_steps) * 32
    assert accounting.target_processed_samples == 320
    assert result.time_weighted_metrics.estimated_processed_samples == new_steps * 32


def test_each_job_uses_its_own_preserved_batch() -> None:
    raw = load_scenario(EXAMPLES / "fixed-work-queue.yaml").model_dump()
    for event, batch in zip(raw["submissions"], (32, 16, 64), strict=True):
        for config in event["job"]["configurations"]:
            config.update(global_batch_size=batch, local_batch_size=batch)
    result = run_scenario(ExperimentScenario.model_validate(raw), "fifo")
    accounting = result.fixed_work_accounting
    assert accounting is not None
    assert accounting.observed_processed_samples == 10 * 32 + 4 * 16 + 3 * 64
    assert accounting.remaining_processed_samples == 0


def test_transition_delay_is_not_counted_as_processed_work() -> None:
    scenario = load_scenario(EXAMPLES / "tiny-fixed-work.yaml")
    job = scenario.submissions[0].job
    state = SimulationState(
        evaluation_mode="fixed_work",
        cluster=scenario.initial_state.cluster,
        jobs=(job,),
        job_states=(JobRuntimeState(job_id=job.job_id, status="pending"),),
    )
    policy = FIFOPolicy()
    running = apply_decision(state, policy.schedule(state.to_scheduling_round()))
    raw = running.model_dump()
    raw["job_states"][0]["transition_end_time_s"] = 4
    state = SimulationState.model_validate(raw)
    result = run_experiment(state, (), policy, scenario.demands, horizon_s=12)
    accounting = result.fixed_work_accounting
    assert accounting is not None
    assert accounting.observed_processed_samples == 8 * 32
    assert accounting.remaining_processed_samples == 2 * 32
    assert result.job_completions.completed_job_count == 0


def test_empty_fixed_work_experiment_has_zero_work() -> None:
    scenario = load_scenario(EXAMPLES / "tiny-fixed-work.yaml")
    result = run_experiment(
        scenario.initial_state, (), NoOpPolicy(), scenario.demands, horizon_s=2
    )
    accounting = result.fixed_work_accounting
    assert accounting is not None
    assert accounting.jobs == ()
    assert (
        accounting.target_processed_samples
        == accounting.remaining_processed_samples
        == 0
    )


def test_legacy_and_older_reports_do_not_fabricate_accounting() -> None:
    result = run_scenario(load_scenario(EXAMPLES / "tiny-gpu.yaml"), "fifo")
    assert result.fixed_work_accounting is None
    raw = result.model_dump()
    raw.pop("fixed_work_accounting")
    assert ExperimentResult.model_validate(raw).fixed_work_accounting is None
    with pytest.raises(ValueError, match="requires fixed_work"):
        summarize_fixed_work(result.final_state, result.final_state)


@pytest.mark.parametrize(
    "fault", ["aggregate", "progress", "counts", "completed_remaining"]
)
def test_serialized_accounting_rejects_broken_conservation(fault: str) -> None:
    result = run_scenario(load_scenario(EXAMPLES / "fixed-work-queue.yaml"), "fifo")
    assert result.fixed_work_accounting is not None
    raw = result.fixed_work_accounting.model_dump()
    if fault == "aggregate":
        raw["observed_processed_samples"] += 1
    elif fault == "counts":
        raw["unfinished_job_count"] += 1
    elif fault == "progress":
        raw["jobs"][0]["initial_completed_steps"] = 20
    else:
        raw["jobs"][0]["remaining_steps"] = 1
    with pytest.raises(ValidationError):
        FixedWorkAccounting.model_validate(raw)


def test_fixed_work_trace_uses_same_work_and_history_partition() -> None:
    scenario = load_scenario(EXAMPLES / "fixed-work-queue.yaml")
    raw: dict[str, Any] = scenario.model_dump()
    raw["submissions"] = ()
    template = ExperimentScenario.model_validate(raw)
    history_job = scenario.submissions[0].job.model_copy(
        update={"job_id": "history-only"}
    )
    traced = scenario_from_traces(
        template,
        (history_job,),
        tuple(e.job for e in scenario.submissions),
        history_source="synthetic-history",
    )
    result = run_scenario(traced, "fifo")
    accounting = result.fixed_work_accounting
    assert accounting is not None
    assert {j.job_id for j in accounting.jobs} == {"a", "b", "c"}
    assert accounting.target_processed_samples == 544
