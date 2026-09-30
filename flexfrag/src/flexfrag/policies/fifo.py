from __future__ import annotations

import math

from flexfrag.contracts import SchedulingDecision, SchedulingRound
from flexfrag.policies.decisions import enumerate_feasible_decisions


class FIFOPolicy:
    """Keep running jobs and admit pending jobs in submission order.

    This small-instance baseline uses exhaustive feasible decisions.
    It does not preempt a running job to admit a pending one. A younger
    pending job may backfill when an older job cannot fit.
    """

    def __init__(
        self,
        *,
        restart_cost_s: float = 0.0,
        migration_cost_s: float = 0.0,
    ) -> None:
        for name, cost in (
            ("restart_cost_s", restart_cost_s),
            ("migration_cost_s", migration_cost_s),
        ):
            if not math.isfinite(cost) or cost < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        self._restart_cost_s = restart_cost_s
        self._migration_cost_s = migration_cost_s

    @property
    def name(self) -> str:
        return "fifo"

    def schedule(
        self,
        scheduling_round: SchedulingRound,
    ) -> SchedulingDecision:
        decisions = enumerate_feasible_decisions(
            scheduling_round,
            restart_cost_s=self._restart_cost_s,
            migration_cost_s=self._migration_cost_s,
        )
        previous = {
            allocation.job_id: allocation
            for allocation in scheduling_round.active_allocations
        }
        pending = tuple(
            job.job_id
            for job in sorted(
                scheduling_round.jobs,
                key=lambda job: (job.submission_time_s, job.job_id),
            )
            if next(
                state.status
                for state in scheduling_round.job_states
                if state.job_id == job.job_id
            ) == "pending"
        )

        eligible = tuple(
            decision
            for decision in decisions
            if all(
                next(
                    (
                        allocation
                        for allocation in decision.allocations
                        if allocation.job_id == job_id
                    ),
                    None,
                ) == allocation
                for job_id, allocation in previous.items()
            )
        )
        if not eligible:
            raise ValueError("no decision preserves running allocations")

        def admitted_in_order(
            decision: SchedulingDecision,
        ) -> tuple[bool, ...]:
            allocated_ids = {
                allocation.job_id for allocation in decision.allocations
            }
            return tuple(job_id in allocated_ids for job_id in pending)

        selected = max(eligible, key=admitted_in_order)
        return SchedulingDecision.model_validate(
            {
                **selected.model_dump(),
                "diagnostics": {
                    "policy": self.name,
                    "candidate_count": len(decisions),
                },
            }
        )
