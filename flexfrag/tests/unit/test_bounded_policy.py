from pathlib import Path

import pytest

from flexfrag.cli.experiment import load_scenario, main
from flexfrag.contracts import JobConfiguration, JobRuntimeState, JobSpec
from flexfrag.experiments import ExperimentScenario, run_experiment, run_scenario
from flexfrag.policies import BoundedCandidatePolicy, ReferencePolicy
from flexfrag.policies.pareto import pareto_configurations
from flexfrag.simulator import (
    SimulationState,
    advance_progress,
    apply_decision,
    apply_job_submission,
)
from flexfrag.simulator.decision import validate_decision_against_state


def example(name: str) -> ExperimentScenario:
    return load_scenario(
        Path(__file__).resolve().parents[2] / "examples" / name
    )


def test_bounded_policy_makes_joint_placement_and_recovers_fast_gpu() -> None:
    scenario = example("heterogeneous-two-jobs.yaml")
    bounded = run_scenario(scenario, "bounded")
    reference = run_scenario(scenario, "reference")

    decisions = {
        record.timestamp_s: record.decision
        for record in bounded.history
        if record.decision is not None
    }
    assert {
        allocation.job_id: allocation.configuration_id
        for allocation in decisions[1.0].allocations
    } == {
        "flexible": "flexible-t4",
        "specialized": "specialized-a100",
    }
    assert decisions[11.0].allocations[0].configuration_id == "flexible-a100"
    assert bounded.job_completions.mean_jct_s == reference.job_completions.mean_jct_s
    for decision in decisions.values():
        probes = decision.diagnostics["placement_probes"]
        evaluations = decision.diagnostics["objective_evaluations"]
        assert isinstance(probes, int) and 0 <= probes <= 256
        assert isinstance(evaluations, int) and 1 <= evaluations <= 64


def test_search_limits_bound_work_and_keep_decision_feasible() -> None:
    scenario = example("heterogeneous-two-jobs.yaml")
    state = apply_job_submission(scenario.initial_state, scenario.submissions[0])
    policy = BoundedCandidatePolicy(
        scenario.demands,
        scenario.objective_parameters,
        max_placement_probes=1,
        max_objective_evaluations=1,
    )
    decision = policy.schedule(state.to_scheduling_round())

    assert "flexible" in decision.pending_job_ids
    assert decision.diagnostics["placement_probes"] == 0
    assert decision.diagnostics["objective_evaluations"] == 1
    validate_decision_against_state(decision, state)


@pytest.mark.parametrize(
    "limit", [0, -1, True, 1.5]
)
def test_bounded_policy_rejects_invalid_search_limits(limit: object) -> None:
    scenario = example("tiny-gpu.yaml")
    with pytest.raises(ValueError, match="positive integer"):
        BoundedCandidatePolicy(
            scenario.demands,
            scenario.objective_parameters,
            max_placement_probes=limit,  # type: ignore[arg-type]
        )


def test_cli_accepts_bounded_policy(tmp_path: Path) -> None:
    path = Path(__file__).resolve().parents[2] / "examples" / "tiny-gpu.yaml"
    assert main([str(path), "--output-dir", str(tmp_path), "--policy", "bounded"]) == 0
    assert (tmp_path / "tiny-gpu-bounded.json").is_file()


def test_bounded_policy_serves_overdue_job_at_engine_deadline() -> None:
    scenario = example("tiny-gpu.yaml")
    first = apply_job_submission(
        scenario.initial_state, scenario.submissions[0]
    )
    first_decision = ReferencePolicy(
        scenario.demands, scenario.objective_parameters
    ).schedule(first.to_scheduling_round())
    running = advance_progress(apply_decision(first, first_decision), 4.0)
    values = running.model_dump()
    waiting = scenario.submissions[0].job.model_dump()
    waiting["job_id"] = "job-2"
    values["jobs"] += (waiting,)
    values["job_states"] += (
        JobRuntimeState(
            job_id="job-2", status="pending", last_transition_time_s=0.0
        ).model_dump(),
    )
    state = SimulationState.model_validate(values)
    policy = BoundedCandidatePolicy(
        scenario.demands,
        scenario.objective_parameters,
        max_pending_wait_s=5.0,
    )

    result = run_experiment(
        state, (), policy, scenario.demands, horizon_s=7.0
    )
    assert [record.timestamp_s for record in result.history] == [4.0, 5.0, 7.0]
    deadline_decision = result.history[1].decision
    assert deadline_decision is not None
    assert deadline_decision.preempt_job_ids == ("job-1",)
    assert [a.job_id for a in deadline_decision.allocations] == ["job-2"]
    assert deadline_decision.diagnostics["served_overdue_jobs"] == 1


def test_pareto_prunes_like_resource_configs_but_keeps_current() -> None:
    scenario = example("tiny-gpu.yaml")
    original = scenario.submissions[0].job.configurations[0]
    worse = JobConfiguration.model_validate(
        {
            **original.model_dump(),
            "configuration_id": "worse",
            "cpu_millicores_per_replica": 1500,
            "predicted_goodput_samples_per_second": 16.0,
        }
    )
    other_type = JobConfiguration.model_validate(
        {
            **original.model_dump(),
            "configuration_id": "other-type",
            "gpu_type": "t4",
        }
    )
    candidates = (worse, original, other_type)
    assert pareto_configurations(candidates) == (original, other_type)
    assert pareto_configurations(
        candidates, current_configuration_id="worse"
    ) == candidates


def test_bounded_search_records_pruned_configuration_count() -> None:
    scenario = example("tiny-gpu.yaml")
    event = scenario.submissions[0]
    original = event.job.configurations[0]
    worse = JobConfiguration.model_validate(
        {
            **original.model_dump(),
            "configuration_id": "worse",
            "cpu_millicores_per_replica": 1500,
            "predicted_goodput_samples_per_second": 16.0,
        }
    )
    job = JobSpec.model_validate(
        {
            **event.job.model_dump(),
            "configurations": (worse, original),
        }
    )
    state = apply_job_submission(
        scenario.initial_state,
        event.model_copy(update={"job": job}),
    )
    decision = BoundedCandidatePolicy(
        scenario.demands, scenario.objective_parameters
    ).schedule(state.to_scheduling_round())
    assert decision.diagnostics["pruned_configurations"] == 1
    assert decision.allocations[0].configuration_id == original.configuration_id
    validate_decision_against_state(decision, state)


def test_time_cutoff_returns_valid_incumbent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = example("tiny-gpu.yaml")
    state = apply_job_submission(
        scenario.initial_state, scenario.submissions[0]
    )
    ticks = iter((0.0,))
    monkeypatch.setattr(
        "flexfrag.policies.bounded.perf_counter",
        lambda: next(ticks, 2.0),
    )
    decision = BoundedCandidatePolicy(
        scenario.demands,
        scenario.objective_parameters,
        max_decision_time_s=1.0,
    ).schedule(state.to_scheduling_round())

    assert decision.diagnostics["time_budget_exhausted"] is True
    assert decision.diagnostics["objective_evaluations"] == 1
    assert decision.pending_job_ids == ("job-1",)
    validate_decision_against_state(decision, state)


@pytest.mark.parametrize("limit", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_time_limit_is_rejected(limit: float) -> None:
    scenario = example("tiny-gpu.yaml")
    with pytest.raises(ValueError, match="finite and positive"):
        BoundedCandidatePolicy(
            scenario.demands,
            scenario.objective_parameters,
            max_decision_time_s=limit,
        )


def test_minimum_residence_blocks_early_migration() -> None:
    scenario = example("heterogeneous-two-jobs.yaml")
    first = apply_job_submission(
        scenario.initial_state, scenario.submissions[0]
    )
    first_decision = ReferencePolicy(
        scenario.demands, scenario.objective_parameters,
        restart_cost_s=scenario.restart_cost_s,
        migration_cost_s=scenario.migration_cost_s,
    ).schedule(first.to_scheduling_round())
    state = apply_job_submission(
        advance_progress(apply_decision(first, first_decision), 1.0),
        scenario.submissions[1],
    )
    policy = BoundedCandidatePolicy(
        scenario.demands,
        scenario.objective_parameters,
        min_residence_s=5.0,
    )
    decision = policy.schedule(state.to_scheduling_round())
    assert len(decision.allocations) == 1
    assert decision.allocations[0].configuration_id == "flexible-a100"
    assert decision.pending_job_ids == ("specialized",)
    validate_decision_against_state(decision, state)


@pytest.mark.parametrize(
    "duration", [-1.0, float("inf"), float("nan")]
)
def test_invalid_minimum_residence_is_rejected(duration: float) -> None:
    scenario = example("tiny-gpu.yaml")
    with pytest.raises(ValueError, match="finite and nonnegative"):
        BoundedCandidatePolicy(
            scenario.demands,
            scenario.objective_parameters,
            min_residence_s=duration,
        )
