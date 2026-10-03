from __future__ import annotations

import math
from itertools import product

from flexfrag.contracts import (
    Allocation,
    SchedulingDecision,
    SchedulingRound,
)
from flexfrag.contracts.validation import (
    AllocationValidationError,
    validate_active_allocations,
)
from flexfrag.policies.placements import enumerate_feasible_placements


def enumerate_feasible_decisions(
    scheduling_round: SchedulingRound,
    *,
    restart_cost_s: float = 0.0,
    migration_cost_s: float = 0.0,
) -> tuple[SchedulingDecision, ...]:
    """Enumerate complete decisions for a small scheduling round.

    This exhaustive reference search is not intended for large clusters.
    New allocations use the supplied transition-cost estimates.
    """
    for name, cost in (
        ("restart_cost_s", restart_cost_s),
        ("migration_cost_s", migration_cost_s),
    ):
        if not math.isfinite(cost) or cost < 0:
            raise ValueError(f"{name} must be finite and nonnegative")

    states_by_id = {
        state.job_id: state for state in scheduling_round.job_states
    }
    previous_by_job = {
        allocation.job_id: allocation
        for allocation in scheduling_round.active_allocations
    }
    running_ids = frozenset(previous_by_job)
    existing_ids = {
        allocation.allocation_id
        for allocation in scheduling_round.active_allocations
    }
    jobs = tuple(
        sorted(
            (
                job
                for job in scheduling_round.jobs
                if states_by_id[job.job_id].status
                in {"pending", "running"}
            ),
            key=lambda job: job.job_id,
        )
    )
    jobs_by_id = {
        job.job_id: job for job in scheduling_round.jobs
    }

    choices: list[list[tuple[str, Allocation | None]]] = []
    next_allocation_number = 0

    for job in jobs:
        status = states_by_id[job.job_id].status
        previous = previous_by_job.get(job.job_id)
        job_choices: list[tuple[str, Allocation | None]] = []

        if status == "running":
            if previous is None:
                raise ValueError("running job has no allocation")
            safe_to_change = (
                not job.preserve_effective_batch
                or states_by_id[job.job_id].safe_iteration_time_s
                == scheduling_round.timestamp_s
            )
            if safe_to_change:
                job_choices.append(("preempt", None))
            job_choices.append(("allocate", previous))
        else:
            safe_to_change = True
            job_choices.append(("pending", None))

        if not safe_to_change:
            choices.append(job_choices)
            continue

        for configuration in job.configurations:
            placements = enumerate_feasible_placements(
                scheduling_round,
                job.job_id,
                configuration.configuration_id,
                released_job_ids=running_ids,
            )
            for placement in placements:
                if (
                    previous is not None
                    and previous.configuration_id
                    == configuration.configuration_id
                    and previous.placements == placement
                ):
                    continue

                candidate_id = (
                    f"candidate-{scheduling_round.round_id}-"
                    f"{next_allocation_number}"
                )
                next_allocation_number += 1
                while candidate_id in existing_ids:
                    candidate_id += "-"
                existing_ids.add(candidate_id)

                job_choices.append(
                    (
                        "allocate",
                        Allocation(
                            allocation_id=candidate_id,
                            job_id=job.job_id,
                            configuration_id=(
                                configuration.configuration_id
                            ),
                            timestamp_s=scheduling_round.timestamp_s,
                            placements=placement,
                            expected_throughput_steps_per_second=(
                                configuration
                                .predicted_throughput_steps_per_second
                            ),
                            expected_goodput_samples_per_second=(
                                configuration
                                .predicted_goodput_samples_per_second
                            ),
                            restart_cost_s=restart_cost_s,
                            migration_cost_s=migration_cost_s,
                        ),
                    )
                )

        choices.append(job_choices)

    decisions: list[SchedulingDecision] = []
    for selected in product(*choices):
        allocations = tuple(
            allocation
            for _, allocation in selected
            if allocation is not None
        )
        try:
            validate_active_allocations(
                allocations,
                jobs_by_id,
                scheduling_round.cluster,
            )
        except AllocationValidationError:
            continue

        decisions.append(
            SchedulingDecision(
                decision_id=(
                    f"candidate-decision-{scheduling_round.round_id}-"
                    f"{len(decisions)}"
                ),
                round_id=scheduling_round.round_id,
                timestamp_s=scheduling_round.timestamp_s,
                allocations=allocations,
                preempt_job_ids=tuple(
                    job.job_id
                    for job, (action, _) in zip(
                        jobs, selected, strict=True
                    )
                    if action == "preempt"
                ),
                pending_job_ids=tuple(
                    job.job_id
                    for job, (action, _) in zip(
                        jobs, selected, strict=True
                    )
                    if action == "pending"
                ),
            )
        )

    return tuple(decisions)
