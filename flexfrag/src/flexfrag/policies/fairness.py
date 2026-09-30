from __future__ import annotations

import math
from collections.abc import Sequence

from flexfrag.contracts import SchedulingDecision, SchedulingRound


def pending_since_s(
    scheduling_round: SchedulingRound,
    job_id: str,
) -> float:
    """Return when the job entered its current pending interval."""
    states = {
        state.job_id: state
        for state in scheduling_round.job_states
    }
    jobs = {job.job_id: job for job in scheduling_round.jobs}
    state = states.get(job_id)
    job = jobs.get(job_id)
    if state is None or job is None or state.status != "pending":
        raise ValueError(f"job {job_id!r} is not pending")

    since_s = max(
        job.submission_time_s,
        (
            state.last_transition_time_s
            if state.last_transition_time_s is not None
            else job.submission_time_s
        ),
    )
    return since_s


def pending_wait_s(
    scheduling_round: SchedulingRound,
    job_id: str,
) -> float:
    """Return time spent in the job's current pending interval."""
    return (
        scheduling_round.timestamp_s
        - pending_since_s(scheduling_round, job_id)
    )


def retain_fair_decisions(
    scheduling_round: SchedulingRound,
    decisions: Sequence[SchedulingDecision],
    *,
    max_pending_wait_s: float,
) -> tuple[SchedulingDecision, ...]:
    """Keep candidates serving overdue jobs while preserving running jobs.

    Input decisions must be complete, feasible decisions for this round.
    """
    if (
        not math.isfinite(max_pending_wait_s)
        or max_pending_wait_s <= 0
    ):
        raise ValueError(
            "max_pending_wait_s must be finite and positive"
        )

    for decision in decisions:
        if (
            decision.round_id != scheduling_round.round_id
            or decision.timestamp_s != scheduling_round.timestamp_s
        ):
            raise ValueError("candidate belongs to a different round")

    pending_waits = {
        state.job_id: pending_wait_s(
            scheduling_round, state.job_id
        )
        for state in scheduling_round.job_states
        if state.status == "pending"
    }
    overdue = {
        job_id: wait_s
        for job_id, wait_s in pending_waits.items()
        if wait_s >= max_pending_wait_s
    }
    running_ids = {
        state.job_id
        for state in scheduling_round.job_states
        if state.status == "running"
    }

    def fairness_key(
        decision: SchedulingDecision,
    ) -> tuple[int, float, int]:
        allocated = {
            allocation.job_id for allocation in decision.allocations
        }
        served_overdue = allocated & overdue.keys()
        return (
            len(served_overdue),
            math.fsum(overdue[job_id] for job_id in served_overdue),
            len(allocated & running_ids),
        )

    if not decisions:
        return ()

    best_key = max(fairness_key(decision) for decision in decisions)
    return tuple(
        decision
        for decision in decisions
        if fairness_key(decision) == best_key
    )
