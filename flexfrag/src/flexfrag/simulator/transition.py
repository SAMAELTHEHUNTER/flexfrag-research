from __future__ import annotations

from flexfrag.contracts import (
    Allocation,
    JobRuntimeState,
    SchedulingDecision,
)
from flexfrag.simulator.decision import (
    validate_decision_against_state,
)
from flexfrag.simulator.state import SimulationState


def _allocation_changed(
    previous: Allocation,
    current: Allocation,
) -> bool:
    return (
        previous.configuration_id != current.configuration_id
        or previous.placements != current.placements
    )


def _placement_targets(
    allocation: Allocation,
) -> tuple[tuple[int, str, str | None], ...]:
    return tuple(
        (
            placement.replica_index,
            placement.node_id,
            placement.gpu_device_id,
        )
        for placement in allocation.placements
    )


def _updated_runtime_state(
    job_state: JobRuntimeState,
    *,
    status: str,
    timestamp_s: float,
    restart_increment: int = 0,
    migration_increment: int = 0,
    record_transition: bool,
) -> JobRuntimeState:
    values = job_state.model_dump()
    values.update(
        {
            "status": status,
            "restart_count": (
                job_state.restart_count + restart_increment
            ),
            "migration_count": (
                job_state.migration_count + migration_increment
            ),
            "last_transition_time_s": (
                timestamp_s
                if record_transition
                else job_state.last_transition_time_s
            ),
        }
    )
    return JobRuntimeState.model_validate(values)


def apply_decision(
    state: SimulationState,
    decision: SchedulingDecision,
) -> SimulationState:
    """Apply one validated decision and return the next snapshot."""

    validate_decision_against_state(decision, state)

    previous_allocations = {
        allocation.job_id: allocation
        for allocation in state.active_allocations
    }
    next_allocations = {
        allocation.job_id: allocation
        for allocation in decision.allocations
    }
    preempted_job_ids = set(decision.preempt_job_ids)

    next_job_states: list[JobRuntimeState] = []

    for job_state in state.job_states:
        job_id = job_state.job_id

        if job_state.status in {"completed", "failed"}:
            next_job_states.append(job_state)
            continue

        next_allocation = next_allocations.get(job_id)
        if next_allocation is not None:
            previous_allocation = previous_allocations.get(job_id)
            status_changed = job_state.status != "running"
            allocation_changed = (
                previous_allocation is not None
                and _allocation_changed(
                    previous_allocation,
                    next_allocation,
                )
            )

            restart_increment = int(allocation_changed)
            migration_increment = 0

            if (
                allocation_changed
                and previous_allocation is not None
                and _placement_targets(previous_allocation)
                != _placement_targets(next_allocation)
            ):
                migration_increment = 1

            next_job_states.append(
                _updated_runtime_state(
                    job_state,
                    status="running",
                    timestamp_s=state.timestamp_s,
                    restart_increment=restart_increment,
                    migration_increment=migration_increment,
                    record_transition=(
                        status_changed or allocation_changed
                    ),
                )
            )
            continue

        if job_id in preempted_job_ids:
            next_job_states.append(
                _updated_runtime_state(
                    job_state,
                    status="pending",
                    timestamp_s=state.timestamp_s,
                    restart_increment=1,
                    record_transition=True,
                )
            )
            continue

        next_job_states.append(job_state)

    canonical_allocations = tuple(
        sorted(
            decision.allocations,
            key=lambda allocation: allocation.job_id,
        )
    )

    return SimulationState(
        timestamp_s=state.timestamp_s,
        round_index=state.round_index + 1,
        cluster=state.cluster,
        jobs=state.jobs,
        job_states=tuple(next_job_states),
        active_allocations=canonical_allocations,
    )
