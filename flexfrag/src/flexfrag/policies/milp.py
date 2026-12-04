from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import Field

from flexfrag.contracts import (
    Allocation,
    ContractModel,
    SchedulingDecision,
    SchedulingRound,
)
from flexfrag.metrics import FragmentationDemand, demands_from_recent_arrivals
from flexfrag.policies.decisions import enumerate_feasible_decisions
from flexfrag.policies.objective import (
    ObjectiveParameters,
    score_decision_objective,
)
from flexfrag.simulator.state import SimulationState
from flexfrag.simulator.transition import apply_decision


class SmallMilpResult(ContractModel):
    """Optimal decision within the enumerated small-instance search space."""

    decision: SchedulingDecision
    objective_value: float = Field(allow_inf_nan=False)
    feasible_decision_count: int = Field(ge=1)
    option_count: int = Field(ge=0)


OptionKey = tuple[str, str, tuple[tuple[int, str, str | None], ...]]


def _option_key(allocation: Allocation) -> OptionKey:
    return (
        allocation.job_id,
        allocation.configuration_id,
        tuple(
            (p.replica_index, p.node_id, p.gpu_device_id) for p in allocation.placements
        ),
    )


def solve_small_milp(
    state: SimulationState,
    demands: Sequence[FragmentationDemand],
    parameters: ObjectiveParameters,
    *,
    restart_cost_s: float = 0.0,
    migration_cost_s: float = 0.0,
    max_simultaneous_migrations: int | None = None,
    max_decisions: int = 1000,
) -> SmallMilpResult:
    """Solve an exact binary model over enumerated complete decisions.

    x[j,c,p] chooses a job configuration and complete gang placement. A
    binary y[d] links these options to each complete decision, allowing
    exact, non-additive fragmentation scores. This enumerative formulation
    is only a correctness reference for small instances; generating the
    decisions can be exponential and has no online time bound.
    """
    try:
        import pulp  # type: ignore[import-untyped]
    except ImportError as error:
        raise RuntimeError(
            "small-instance MILP requires PuLP==2.9.0; rebuild the Docker image"
        ) from error

    if type(max_decisions) is not int or max_decisions < 1:
        raise ValueError("max_decisions must be a positive integer")
    if max_simultaneous_migrations is not None and (
        type(max_simultaneous_migrations) is not int or max_simultaneous_migrations < 0
    ):
        raise ValueError("max_simultaneous_migrations must be nonnegative")
    if not demands:
        raise ValueError("fragmentation demands cannot be empty")
    for name, cost in (
        ("restart_cost_s", restart_cost_s),
        ("migration_cost_s", migration_cost_s),
    ):
        if not math.isfinite(cost) or cost < 0:
            raise ValueError(f"{name} must be finite and nonnegative")

    decisions = enumerate_feasible_decisions(
        state.to_scheduling_round(),
        restart_cost_s=restart_cost_s,
        migration_cost_s=migration_cost_s,
    )
    if len(decisions) > max_decisions:
        raise ValueError("small-instance MILP exceeds max_decisions")
    if not decisions:
        raise ValueError("no feasible scheduling decision")

    options = {
        _option_key(allocation): allocation
        for decision in decisions
        for allocation in decision.allocations
    }
    model = pulp.LpProblem("flexfrag_small_reference", pulp.LpMaximize)
    x = {
        key: pulp.LpVariable(f"x_{index}", cat="Binary")
        for index, key in enumerate(options)
    }
    y = [pulp.LpVariable(f"y_{index}", cat="Binary") for index in range(len(decisions))]
    model += pulp.lpSum(y) == 1, "choose_complete_decision"
    for index, key in enumerate(options):
        model += (
            x[key]
            == pulp.lpSum(
                y[i]
                for i, decision in enumerate(decisions)
                if any(_option_key(a) == key for a in decision.allocations)
            ),
            f"link_option_{index}",
        )

    for job in state.jobs:
        model += (
            pulp.lpSum(x[key] for key in options if key[0] == job.job_id) <= 1,
            f"one_option_{job.job_id}",
        )

    for node in state.cluster.nodes:
        model += (
            pulp.lpSum(
                x[key]
                * sum(
                    p.cpu_millicores
                    for p in allocation.placements
                    if p.node_id == node.node_id
                )
                for key, allocation in options.items()
            )
            <= node.cpu_millicores,
            f"cpu_{node.node_id}",
        )
        model += (
            pulp.lpSum(
                x[key]
                * sum(
                    p.memory_mib
                    for p in allocation.placements
                    if p.node_id == node.node_id
                )
                for key, allocation in options.items()
            )
            <= node.memory_mib,
            f"memory_{node.node_id}",
        )
        for gpu in node.gpus:
            model += (
                pulp.lpSum(
                    x[key]
                    * sum(
                        p.gpu_milli
                        for p in allocation.placements
                        if p.node_id == node.node_id
                        and p.gpu_device_id == gpu.device_id
                    )
                    for key, allocation in options.items()
                )
                <= gpu.capacity_milli,
                f"share_{node.node_id}_{gpu.device_id}",
            )
            model += (
                pulp.lpSum(
                    x[key]
                    * sum(
                        state.job_by_id(allocation.job_id)
                        .configuration_by_id(allocation.configuration_id)
                        .gpu_memory_mib_per_replica
                        for p in allocation.placements
                        if p.node_id == node.node_id
                        and p.gpu_device_id == gpu.device_id
                    )
                    for key, allocation in options.items()
                )
                <= gpu.memory_mib,
                f"gpu_memory_{node.node_id}_{gpu.device_id}",
            )

    scores = [
        score_decision_objective(state, decision, demands, parameters).value
        for decision in decisions
    ]
    migrations = [
        sum(
            after.migration_count - before.migration_count
            for before in state.job_states
            for after in (next_state.job_state_by_id(before.job_id),)
        )
        for next_state in (apply_decision(state, decision) for decision in decisions)
    ]
    if max_simultaneous_migrations is not None:
        model += (
            pulp.lpSum(y[i] * migrations[i] for i in range(len(decisions)))
            <= max_simultaneous_migrations,
            "migration_limit",
        )
    model += (
        pulp.lpSum(y[i] * scores[i] for i in range(len(decisions))),
        "exact_decision_objective",
    )

    solver = pulp.PULP_CBC_CMD(msg=False)
    if not solver.available():
        raise RuntimeError("CBC solver is unavailable")
    status = model.solve(solver)
    if status != pulp.LpStatusOptimal:
        raise RuntimeError(f"small-instance MILP status: {pulp.LpStatus[status]}")
    selected = [i for i, variable in enumerate(y) if variable.value() > 0.5]
    if len(selected) != 1:
        raise RuntimeError("MILP did not select exactly one decision")
    index = selected[0]
    return SmallMilpResult(
        decision=decisions[index],
        objective_value=scores[index],
        feasible_decision_count=len(decisions),
        option_count=len(options),
    )


class SmallMilpPolicy:
    """Use the enumerative MILP as a small-scenario scheduling policy."""

    def __init__(
        self,
        demands: Sequence[FragmentationDemand],
        parameters: ObjectiveParameters,
        *,
        restart_cost_s: float = 0.0,
        migration_cost_s: float = 0.0,
        max_simultaneous_migrations: int | None = None,
        max_decisions: int = 1000,
        recent_demand_window_s: float | None = None,
    ) -> None:
        self._demands = tuple(demands)
        self._parameters = parameters
        self._restart_cost_s = restart_cost_s
        self._migration_cost_s = migration_cost_s
        self._max_simultaneous_migrations = max_simultaneous_migrations
        self._max_decisions = max_decisions
        if recent_demand_window_s is not None and (
            not math.isfinite(recent_demand_window_s) or recent_demand_window_s <= 0
        ):
            raise ValueError("recent demand window must be finite and positive")
        self._recent_demand_window_s = recent_demand_window_s

    @property
    def name(self) -> str:
        return "milp"

    def schedule(self, scheduling_round: SchedulingRound) -> SchedulingDecision:
        demands = (
            demands_from_recent_arrivals(
                scheduling_round,
                self._demands,
                window_s=self._recent_demand_window_s,
            )
            if self._recent_demand_window_s is not None
            else self._demands
        )
        score_state = SimulationState(
            timestamp_s=scheduling_round.timestamp_s,
            evaluation_mode=scheduling_round.evaluation_mode,
            cluster=scheduling_round.cluster,
            jobs=scheduling_round.jobs,
            job_states=scheduling_round.job_states,
            active_allocations=scheduling_round.active_allocations,
            gpu_pair_rates=scheduling_round.gpu_pair_rates,
        )
        result = solve_small_milp(
            score_state,
            demands,
            self._parameters,
            restart_cost_s=self._restart_cost_s,
            migration_cost_s=self._migration_cost_s,
            max_simultaneous_migrations=self._max_simultaneous_migrations,
            max_decisions=self._max_decisions,
        )
        return SchedulingDecision.model_validate(
            {
                **result.decision.model_dump(),
                "round_id": scheduling_round.round_id,
                "objective_components": {"value": result.objective_value},
                "diagnostics": {
                    "policy": self.name,
                    "feasible_decision_count": result.feasible_decision_count,
                    "option_count": result.option_count,
                    "demand_count": len(demands),
                },
            }
        )
