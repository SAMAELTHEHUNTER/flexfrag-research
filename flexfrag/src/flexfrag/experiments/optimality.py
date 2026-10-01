from __future__ import annotations

from collections.abc import Sequence

from pydantic import Field

from flexfrag.contracts import ContractModel, SchedulingDecision
from flexfrag.metrics import FragmentationDemand
from flexfrag.policies import BoundedCandidatePolicy
from flexfrag.policies.milp import solve_small_milp
from flexfrag.policies.objective import (
    ObjectiveParameters,
    score_decision_objective,
)
from flexfrag.simulator import SimulationState


class BoundedOracleComparison(ContractModel):
    """One shared-state comparison under the same simulator objective."""

    round_id: str
    timestamp_s: float = Field(ge=0)
    bounded_decision: SchedulingDecision
    oracle_decision: SchedulingDecision
    bounded_value: float = Field(allow_inf_nan=False)
    oracle_value: float = Field(allow_inf_nan=False)
    absolute_gap: float = Field(ge=0, allow_inf_nan=False)
    oracle_feasible_decision_count: int = Field(ge=1)
    bounded_objective_evaluations: int = Field(ge=1)
    bounded_placement_probes: int = Field(ge=0)


def compare_bounded_to_oracle(
    state: SimulationState,
    demands: Sequence[FragmentationDemand],
    parameters: ObjectiveParameters,
    *,
    restart_cost_s: float = 0.0,
    migration_cost_s: float = 0.0,
    max_placement_probes: int = 256,
    max_objective_evaluations: int = 64,
    max_placements_per_configuration: int = 2,
    max_decisions: int = 1000,
) -> BoundedOracleComparison:
    """Report the absolute bounded-policy gap on one small scheduling state.

    The MILP enumerates complete decisions and optimizes the same objective.
    This is an upper bound for the heuristic's search; it does not model
    extra heuristic fairness/residence restrictions or cluster-scale cost.
    """
    bounded = BoundedCandidatePolicy(
        demands,
        parameters,
        restart_cost_s=restart_cost_s,
        migration_cost_s=migration_cost_s,
        max_placement_probes=max_placement_probes,
        max_objective_evaluations=max_objective_evaluations,
        max_placements_per_configuration=max_placements_per_configuration,
    ).schedule(state.to_scheduling_round())
    oracle = solve_small_milp(
        state,
        demands,
        parameters,
        restart_cost_s=restart_cost_s,
        migration_cost_s=migration_cost_s,
        max_decisions=max_decisions,
    )
    bounded_value = score_decision_objective(
        state, bounded, demands, parameters
    ).value
    difference = oracle.objective_value - bounded_value
    if difference < -1e-8:
        raise ValueError("bounded objective exceeds enumerated oracle")
    evaluations = bounded.diagnostics["objective_evaluations"]
    probes = bounded.diagnostics["placement_probes"]
    if not isinstance(evaluations, int) or not isinstance(probes, int):
        raise ValueError("bounded decision lacks search diagnostics")
    return BoundedOracleComparison(
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        bounded_decision=bounded,
        oracle_decision=oracle.decision,
        bounded_value=bounded_value,
        oracle_value=oracle.objective_value,
        absolute_gap=max(0.0, difference),
        oracle_feasible_decision_count=oracle.feasible_decision_count,
        bounded_objective_evaluations=evaluations,
        bounded_placement_probes=probes,
    )
