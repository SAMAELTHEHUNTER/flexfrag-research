from __future__ import annotations

from flexfrag.contracts import SchedulingDecision, SchedulingRound


class NoOpPolicy:
    """Retain running allocations and leave pending jobs unscheduled."""

    @property
    def name(self) -> str:
        return "noop"

    def schedule(
        self,
        scheduling_round: SchedulingRound,
    ) -> SchedulingDecision:
        pending_job_ids = tuple(
            sorted(
                state.job_id
                for state in scheduling_round.job_states
                if state.status == "pending"
            )
        )

        return SchedulingDecision(
            decision_id=f"{scheduling_round.round_id}:{self.name}",
            round_id=scheduling_round.round_id,
            timestamp_s=scheduling_round.timestamp_s,
            allocations=scheduling_round.active_allocations,
            pending_job_ids=pending_job_ids,
            objective_components={
                "allocated_jobs": float(
                    len(scheduling_round.active_allocations)
                ),
                "pending_jobs": float(len(pending_job_ids)),
            },
            diagnostics={"policy": self.name},
        )
