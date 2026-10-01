from pathlib import Path

import pytest

from flexfrag.cli.experiment import load_scenario, main
from flexfrag.contracts import JobConfiguration, JobSpec
from flexfrag.experiments import ExperimentScenario, run_scenario
from flexfrag.policies import BoundedCandidatePolicy
from flexfrag.policies.pareto import pareto_configurations
from flexfrag.simulator import apply_job_submission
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


def test_scenario_rejects_unsupported_pending_wait_threshold() -> None:
    scenario = example("tiny-gpu.yaml")
    values = scenario.model_dump()
    values["max_pending_wait_s"] = 10.0
    with pytest.raises(ValueError, match="does not enforce"):
        run_scenario(ExperimentScenario.model_validate(values), "bounded")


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
