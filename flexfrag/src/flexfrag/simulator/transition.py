from __future__ import annotations

import math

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
    transition_end_time_s: float | None = None,
    clear_observations: bool = False,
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
            "transition_end_time_s": (
                transition_end_time_s
                if record_transition
                else job_state.transition_end_time_s
            ),
        }
    )
    if clear_observations:
        values["observed_throughput_steps_per_second"] = None
        values["observed_goodput_samples_per_second"] = None
    if record_transition:
        values["safe_iteration_time_s"] = None
    return JobRuntimeState.model_validate(values)


def apply_decision(
    state: SimulationState,
    decision: SchedulingDecision,
    *,
    restart_delay_s: float | None = None,
    migration_delay_s: float | None = None,
) -> SimulationState:
    """Apply a decision using allocation costs or explicit overrides."""

    for name, delay in (
        ("restart_delay_s", restart_delay_s),
        ("migration_delay_s", migration_delay_s),
    ):
        if delay is not None and (not math.isfinite(delay) or delay < 0):
            raise ValueError(f"{name} must be finite and nonnegative")

    if (
        restart_delay_s is not None
        and migration_delay_s is not None
        and not math.isfinite(restart_delay_s + migration_delay_s)
    ):
        raise ValueError("combined transition delay must be finite")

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

            needs_restart = allocation_changed or (
                status_changed and job_state.restart_count > 0
            )
            selected_restart_cost_s = (
                next_allocation.restart_cost_s
                if restart_delay_s is None
                else restart_delay_s
            )
            selected_migration_cost_s = (
                next_allocation.migration_cost_s
                if migration_delay_s is None
                else migration_delay_s
            )
            delay_s = (
                selected_restart_cost_s * int(needs_restart)
                + selected_migration_cost_s * migration_increment
            )
            if not math.isfinite(delay_s):
                raise ValueError("combined transition delay must be finite")
            transition_end_time_s = (
                state.timestamp_s + delay_s
                if delay_s > 0
                else None
            )
            if (
                transition_end_time_s is not None
                and not math.isfinite(transition_end_time_s)
            ):
                raise ValueError("transition end time must be finite")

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
                    transition_end_time_s=transition_end_time_s,
                    clear_observations=status_changed or allocation_changed,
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
                    clear_observations=True,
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
        gpu_pair_rates=state.gpu_pair_rates,
    )
