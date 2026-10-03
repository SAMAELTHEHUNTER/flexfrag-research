from __future__ import annotations

from flexfrag.contracts import (
    SchedulingDecision,
    validate_active_allocations,
)
from flexfrag.simulator.state import SimulationState


class DecisionValidationError(ValueError):
    """Raised when a policy decision is invalid for a simulator state."""


def validate_decision_against_state(
    decision: SchedulingDecision,
    state: SimulationState,
) -> None:
    """Validate a scheduling decision against one immutable state."""

    if decision.round_id != state.round_id:
        raise DecisionValidationError(
            f"decision round {decision.round_id!r} does not match "
            f"state round {state.round_id!r}"
        )

    if decision.timestamp_s != state.timestamp_s:
        raise DecisionValidationError(
            f"decision timestamp {decision.timestamp_s} does not match "
            f"state timestamp {state.timestamp_s}"
        )

    jobs_by_id = {job.job_id: job for job in state.jobs}

    try:
        validate_active_allocations(
            decision.allocations,
            jobs_by_id,
            state.cluster,
        )
    except ValueError as error:
        raise DecisionValidationError(str(error)) from error

    states_by_id = {
        job_state.job_id: job_state
        for job_state in state.job_states
    }

    allocated_job_ids = {
        allocation.job_id for allocation in decision.allocations
    }
    preempted_job_ids = set(decision.preempt_job_ids)
    pending_job_ids = set(decision.pending_job_ids)

    action_job_ids = (
        allocated_job_ids
        | preempted_job_ids
        | pending_job_ids
    )
    known_job_ids = set(jobs_by_id)

    unknown_job_ids = action_job_ids - known_job_ids
    if unknown_job_ids:
        unknown_jobs = ", ".join(sorted(unknown_job_ids))
        raise DecisionValidationError(
            f"decision references unknown jobs: {unknown_jobs}"
        )

    schedulable_job_ids = {
        job_id
        for job_id, job_state in states_by_id.items()
        if job_state.status in {"pending", "running"}
    }

    if action_job_ids != schedulable_job_ids:
        missing_job_ids = schedulable_job_ids - action_job_ids
        unexpected_job_ids = action_job_ids - schedulable_job_ids

        details: list[str] = []
        if missing_job_ids:
            details.append(
                "missing actions for "
                + ", ".join(sorted(missing_job_ids))
            )
        if unexpected_job_ids:
            details.append(
                "actions for non-schedulable jobs "
                + ", ".join(sorted(unexpected_job_ids))
            )

        raise DecisionValidationError(
            "decision does not cover the schedulable job set: "
            + "; ".join(details)
        )

    running_job_ids = {
        job_id
        for job_id, job_state in states_by_id.items()
        if job_state.status == "running"
    }
    previous_by_job = {
        allocation.job_id: allocation
        for allocation in state.active_allocations
    }
    next_by_job = {
        allocation.job_id: allocation
        for allocation in decision.allocations
    }
    for job_id in running_job_ids:
        job = jobs_by_id[job_id]
        if not job.preserve_effective_batch:
            continue
        previous = previous_by_job[job_id]
        current = next_by_job.get(job_id)
        changed = (
            current is None
            or current.configuration_id != previous.configuration_id
            or current.placements != previous.placements
        )
        if (
            changed
            and states_by_id[job_id].safe_iteration_time_s
            != state.timestamp_s
        ):
            raise DecisionValidationError(
                f"job {job_id!r} requires a safe iteration event "
                "before preemption or reconfiguration"
            )
    pending_state_job_ids = {
        job_id
        for job_id, job_state in states_by_id.items()
        if job_state.status == "pending"
    }

    invalid_preemptions = preempted_job_ids - running_job_ids
    if invalid_preemptions:
        raise DecisionValidationError(
            "only running jobs can be preempted: "
            + ", ".join(sorted(invalid_preemptions))
        )

    invalid_pending_actions = pending_job_ids - pending_state_job_ids
    if invalid_pending_actions:
        raise DecisionValidationError(
            "only already-pending jobs can remain pending: "
            + ", ".join(sorted(invalid_pending_actions))
        )
