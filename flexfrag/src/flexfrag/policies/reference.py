from __future__ import annotations

import math
from collections.abc import Sequence

from flexfrag.contracts import SchedulingDecision, SchedulingRound
from flexfrag.metrics import FragmentationDemand, demands_from_recent_arrivals
from flexfrag.policies.decisions import enumerate_feasible_decisions
from flexfrag.policies.fairness import retain_fair_decisions
from flexfrag.policies.objective import (
    ObjectiveParameters,
    score_decision_objective,
)
from flexfrag.simulator.state import SimulationState


class ReferencePolicy:
    """Exhaustive scheduling policy for small research instances."""

    def __init__(
        self,
        demands: Sequence[FragmentationDemand],
        parameters: ObjectiveParameters,
        *,
        max_pending_wait_s: float | None = None,
        restart_cost_s: float = 0.0,
        migration_cost_s: float = 0.0,
        recent_demand_window_s: float | None = None,
    ) -> None:
        if not demands:
            raise ValueError("fragmentation demands cannot be empty")

        if max_pending_wait_s is not None and (
            not math.isfinite(max_pending_wait_s)
            or max_pending_wait_s <= 0
        ):
            raise ValueError(
                "max_pending_wait_s must be finite and positive"
            )

        for name, cost in (
            ("restart_cost_s", restart_cost_s),
            ("migration_cost_s", migration_cost_s),
        ):
            if not math.isfinite(cost) or cost < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

        self._demands = tuple(demands)
        self._parameters = parameters
        self._max_pending_wait_s = max_pending_wait_s
        self._restart_cost_s = restart_cost_s
        self._migration_cost_s = migration_cost_s
        if recent_demand_window_s is not None and (
            not math.isfinite(recent_demand_window_s)
            or recent_demand_window_s <= 0
        ):
            raise ValueError("recent demand window must be finite and positive")
        self._recent_demand_window_s = recent_demand_window_s

    @property
    def name(self) -> str:
        return "reference"

    @property
    def max_pending_wait_s(self) -> float | None:
        return self._max_pending_wait_s

    def schedule(
        self,
        scheduling_round: SchedulingRound,
    ) -> SchedulingDecision:
        demands = (
            demands_from_recent_arrivals(
                scheduling_round,
                self._demands,
                window_s=self._recent_demand_window_s,
            )
            if self._recent_demand_window_s is not None
            else self._demands
        )
        candidates = enumerate_feasible_decisions(
            scheduling_round,
            restart_cost_s=self._restart_cost_s,
            migration_cost_s=self._migration_cost_s,
        )
        eligible = (
            retain_fair_decisions(
                scheduling_round,
                candidates,
                max_pending_wait_s=self._max_pending_wait_s,
            )
            if self._max_pending_wait_s is not None
            else candidates
        )
        if not eligible:
            raise ValueError("no feasible scheduling decision")

        # SimulationState gives the existing objective and transition
        # functions a validated view of this scheduling round. Its
        # generated round ID is used only while scoring candidates.
        score_state = SimulationState(
            timestamp_s=scheduling_round.timestamp_s,
            cluster=scheduling_round.cluster,
            jobs=scheduling_round.jobs,
            job_states=scheduling_round.job_states,
            active_allocations=scheduling_round.active_allocations,
            gpu_pair_rates=scheduling_round.gpu_pair_rates,
        )

        def score(candidate: SchedulingDecision) -> float:
            scoring_decision = SchedulingDecision.model_validate(
                {
                    **candidate.model_dump(),
                    "round_id": score_state.round_id,
                }
            )
            return score_decision_objective(
                score_state,
                scoring_decision,
                demands,
                self._parameters,
            ).value

        selected = max(eligible, key=score)
        selected_score = score_decision_objective(
            score_state,
            SchedulingDecision.model_validate(
                {
                    **selected.model_dump(),
                    "round_id": score_state.round_id,
                }
            ),
            demands,
            self._parameters,
        )

        return SchedulingDecision.model_validate(
            {
                **selected.model_dump(),
                "objective_components": {
                    "weighted_goodput_samples_per_second": (
                        selected_score.weighted_goodput_samples_per_second
                    ),
                    "delta_unusable_gpu_milli": (
                        selected_score.delta_unusable_gpu_milli
                    ),
                    "new_transition_delay_s": (
                        selected_score.new_transition_delay_s
                    ),
                    "served_pending_wait_weighted_s": (
                        selected_score.served_pending_wait_weighted_s
                    ),
                    "value": selected_score.value,
                },
                "diagnostics": {
                    "policy": self.name,
                    "candidate_count": len(candidates),
                    "fair_candidate_count": len(eligible),
                    "demand_count": len(demands),
                },
            }
        )
