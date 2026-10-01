from pathlib import Path

import pytest

pytest.importorskip("pulp")

from flexfrag.cli.experiment import load_scenario
from flexfrag.experiments import (
    BoundedOracleComparison,
    compare_bounded_to_oracle,
)
from flexfrag.simulator import apply_job_submission
from flexfrag.simulator.decision import validate_decision_against_state

SCENARIO = Path(__file__).resolve().parents[2] / "examples" / "tiny-gpu.yaml"


def test_search_budget_exposes_and_closes_small_oracle_gap() -> None:
    scenario = load_scenario(SCENARIO)
    state = apply_job_submission(scenario.initial_state, scenario.submissions[0])
    limited = compare_bounded_to_oracle(
        state, scenario.demands, scenario.objective_parameters,
        max_placement_probes=1, max_objective_evaluations=1,
    )
    expanded = compare_bounded_to_oracle(
        state, scenario.demands, scenario.objective_parameters,
    )

    assert limited.round_id == state.round_id
    assert limited.bounded_objective_evaluations == 1
    assert limited.bounded_placement_probes == 0
    assert limited.bounded_value == pytest.approx(0.0)
    assert limited.oracle_value == pytest.approx(0.5)
    assert limited.absolute_gap == pytest.approx(0.5)
    assert limited.oracle_feasible_decision_count >= 2
    assert expanded.absolute_gap == pytest.approx(0.0)
    for comparison in (limited, expanded):
        validate_decision_against_state(comparison.bounded_decision, state)
        validate_decision_against_state(comparison.oracle_decision, state)
    assert BoundedOracleComparison.model_validate_json(
        limited.model_dump_json()
    ) == limited
    assert state.job_state_by_id("job-1").status == "pending"


def test_oracle_gap_respects_enumeration_limit() -> None:
    scenario = load_scenario(SCENARIO)
    state = apply_job_submission(scenario.initial_state, scenario.submissions[0])
    with pytest.raises(ValueError, match="exceeds max_decisions"):
        compare_bounded_to_oracle(
            state, scenario.demands, scenario.objective_parameters,
            max_decisions=1,
        )
