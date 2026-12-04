from __future__ import annotations

from collections.abc import Sequence

from pydantic import Field

from flexfrag.contracts import ContractModel, JobSpec, SchedulingDecision
from flexfrag.metrics import FragmentationDemand
from flexfrag.policies.decisions import enumerate_feasible_decisions
from flexfrag.policies.objective import (
    ObjectiveParameters,
    score_decision_objective,
)
from flexfrag.policies.pareto import pareto_configurations
from flexfrag.simulator import SimulationState


class PruningComparison(ContractModel):
    """Difference between full and Pareto-pruned exact decision searches."""

    round_id: str
    full_decision_count: int = Field(ge=1)
    pruned_decision_count: int = Field(ge=1)
    full_configuration_count: int = Field(ge=0)
    kept_configuration_count: int = Field(ge=0)
    full_best_value: float = Field(allow_inf_nan=False)
    pruned_best_value: float = Field(allow_inf_nan=False)
    objective_loss: float = Field(ge=0, allow_inf_nan=False)
    full_best_decision: SchedulingDecision
    pruned_best_decision: SchedulingDecision


def compare_pareto_pruning(
    state: SimulationState,
    demands: Sequence[FragmentationDemand],
    parameters: ObjectiveParameters,
    *,
    restart_cost_s: float = 0.0,
    migration_cost_s: float = 0.0,
    max_decisions: int = 1000,
) -> PruningComparison:
    """Measure pruning loss against exhaustive search on one small state.

    Retain the active configuration of every running job. All scores use
    the same demand and objective parameters. Decision enumeration itself
    can be expensive and is only appropriate for small research instances.
    """
    if type(max_decisions) is not int or max_decisions < 1:
        raise ValueError("max_decisions must be a positive integer")
    if not demands:
        raise ValueError("fragmentation demands cannot be empty")

    previous = {
        allocation.job_id: allocation.configuration_id
        for allocation in state.active_allocations
    }
    pruned_jobs = tuple(
        JobSpec.model_validate(
            {
                **job.model_dump(),
                "configurations": pareto_configurations(
                    job.configurations,
                    evaluation_mode=state.evaluation_mode,
                    current_configuration_id=previous.get(job.job_id),
                ),
            }
        )
        for job in state.jobs
    )
    pruned_state = SimulationState.model_validate(
        {
            **state.model_dump(),
            "jobs": pruned_jobs,
        }
    )

    def best(
        candidate_state: SimulationState,
    ) -> tuple[int, SchedulingDecision, float]:
        decisions = enumerate_feasible_decisions(
            candidate_state.to_scheduling_round(),
            restart_cost_s=restart_cost_s,
            migration_cost_s=migration_cost_s,
        )
        if len(decisions) > max_decisions:
            raise ValueError("pruning comparison exceeds max_decisions")
        if not decisions:
            raise ValueError("no feasible decision")
        selected = max(
            decisions,
            key=lambda decision: score_decision_objective(
                candidate_state, decision, demands, parameters
            ).value,
        )
        return (
            len(decisions),
            selected,
            score_decision_objective(
                candidate_state, selected, demands, parameters
            ).value,
        )

    full_count, full_decision, full_value = best(state)
    pruned_count, pruned_decision, pruned_value = best(pruned_state)
    loss = full_value - pruned_value
    if loss < -1e-8:
        raise ValueError("pruned search exceeds full search")

    return PruningComparison(
        round_id=state.round_id,
        full_decision_count=full_count,
        pruned_decision_count=pruned_count,
        full_configuration_count=sum(len(job.configurations) for job in state.jobs),
        kept_configuration_count=sum(len(job.configurations) for job in pruned_jobs),
        full_best_value=full_value,
        pruned_best_value=pruned_value,
        objective_loss=max(0.0, loss),
        full_best_decision=full_decision,
        pruned_best_decision=pruned_decision,
    )
