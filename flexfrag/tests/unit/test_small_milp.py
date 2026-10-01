from pathlib import Path

import pytest

pytest.importorskip("pulp")

from flexfrag.cli.experiment import load_scenario, main
from flexfrag.experiments import run_scenario
from flexfrag.policies import ReferencePolicy
from flexfrag.policies.milp import SmallMilpResult, solve_small_milp
from flexfrag.policies.objective import score_decision_objective
from flexfrag.simulator import (
    advance_progress,
    apply_decision,
    apply_job_submission,
)
from flexfrag.simulator.decision import validate_decision_against_state

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def test_milp_matches_exhaustive_reference_with_fragmentation() -> None:
    scenario = load_scenario(EXAMPLES / "tiny-gpu.yaml")
    state = apply_job_submission(
        scenario.initial_state, scenario.submissions[0]
    )
    reference = ReferencePolicy(
        scenario.demands, scenario.objective_parameters
    ).schedule(state.to_scheduling_round())
    result = solve_small_milp(
        state, scenario.demands, scenario.objective_parameters
    )

    expected = score_decision_objective(
        state, reference, scenario.demands, scenario.objective_parameters
    )
    assert result.objective_value == pytest.approx(expected.value)
    assert result.decision.allocations[0].configuration_id == (
        reference.allocations[0].configuration_id
    )
    assert result.option_count >= 1
    validate_decision_against_state(result.decision, state)
    assert SmallMilpResult.model_validate_json(result.model_dump_json()) == result


def test_milp_joint_choice_and_migration_constraint() -> None:
    scenario = load_scenario(EXAMPLES / "heterogeneous-two-jobs.yaml")
    first = apply_job_submission(
        scenario.initial_state, scenario.submissions[0]
    )
    first_decision = ReferencePolicy(
        scenario.demands,
        scenario.objective_parameters,
        restart_cost_s=scenario.restart_cost_s,
        migration_cost_s=scenario.migration_cost_s,
    ).schedule(first.to_scheduling_round())
    state = apply_job_submission(
        advance_progress(apply_decision(first, first_decision), 1.0),
        scenario.submissions[1],
    )
    unconstrained = solve_small_milp(
        state, scenario.demands, scenario.objective_parameters,
        restart_cost_s=scenario.restart_cost_s,
        migration_cost_s=scenario.migration_cost_s,
    )
    assert {
        a.job_id: a.configuration_id for a in unconstrained.decision.allocations
    } == {
        "flexible": "flexible-t4",
        "specialized": "specialized-a100",
    }
    assert apply_decision(state, unconstrained.decision).job_state_by_id(
        "flexible"
    ).migration_count == 1

    limited = solve_small_milp(
        state, scenario.demands, scenario.objective_parameters,
        restart_cost_s=scenario.restart_cost_s,
        migration_cost_s=scenario.migration_cost_s,
        max_simultaneous_migrations=0,
    )
    assert limited.objective_value <= unconstrained.objective_value
    next_state = apply_decision(state, limited.decision)
    assert all(
        next_state.job_state_by_id(old.job_id).migration_count
        == old.migration_count
        for old in state.job_states
    )
    validate_decision_against_state(limited.decision, state)


def test_milp_rejects_oversized_enumeration() -> None:
    scenario = load_scenario(EXAMPLES / "tiny-gpu.yaml")
    state = apply_job_submission(
        scenario.initial_state, scenario.submissions[0]
    )
    with pytest.raises(ValueError, match="exceeds max_decisions"):
        solve_small_milp(
            state, scenario.demands, scenario.objective_parameters,
            max_decisions=1,
        )


def test_cli_runs_milp_reference_on_tiny_scenario(tmp_path: Path) -> None:
    scenario_file = EXAMPLES / "tiny-gpu.yaml"
    scenario = load_scenario(scenario_file)
    milp_result = run_scenario(scenario, "milp")
    exhaustive = run_scenario(scenario, "reference")

    assert milp_result.job_completions.mean_jct_s == (
        exhaustive.job_completions.mean_jct_s
    )
    assert milp_result.history[0].decision is not None
    assert milp_result.history[0].decision.diagnostics["policy"] == "milp"
    assert main([
        str(scenario_file), "--output-dir", str(tmp_path),
        "--policy", "milp",
    ]) == 0
    assert (tmp_path / "tiny-gpu-milp.json").is_file()
