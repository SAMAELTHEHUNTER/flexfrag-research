from __future__ import annotations

from itertools import combinations_with_replacement

from flexfrag.contracts import (
    Allocation,
    ReplicaPlacement,
    SchedulingRound,
)
from flexfrag.contracts.validation import (
    AllocationValidationError,
    validate_active_allocations,
)


def enumerate_feasible_placements(
    scheduling_round: SchedulingRound,
    job_id: str,
    configuration_id: str,
    *,
    released_job_ids: frozenset[str] = frozenset(),
) -> tuple[tuple[ReplicaPlacement, ...], ...]:
    """Enumerate complete feasible placements for a small instance.

    Identical replicas are considered without duplicate permutations.
    The job's current allocation, if any, is replaced by each candidate.
    Other allocations remain reserved unless their job IDs are
    explicitly released for a joint scheduling search. Every complete
    decision must still pass combined allocation validation.
    """
    jobs_by_id = {job.job_id: job for job in scheduling_round.jobs}
    job = jobs_by_id.get(job_id)
    if job is None:
        raise ValueError(f"unknown scheduling job: {job_id}")

    status = next(
        state.status
        for state in scheduling_round.job_states
        if state.job_id == job_id
    )
    if status not in {"pending", "running"}:
        raise ValueError(f"job {job_id!r} is not schedulable")

    try:
        configuration = job.configuration_by_id(configuration_id)
    except KeyError as error:
        raise ValueError(str(error)) from error

    other_allocations = tuple(
        allocation
        for allocation in scheduling_round.active_allocations
        if (
            allocation.job_id != job_id
            and allocation.job_id not in released_job_ids
        )
    )
    used_allocation_ids = {
        allocation.allocation_id for allocation in other_allocations
    }
    candidate_id = "placement-candidate"
    while candidate_id in used_allocation_ids:
        candidate_id += "-"

    targets: list[tuple[str, str | None]] = []
    for node in scheduling_round.cluster.nodes:
        if configuration.gpu_milli_per_replica == 0:
            targets.append((node.node_id, None))
        else:
            targets.extend(
                (node.node_id, gpu.device_id)
                for gpu in node.gpus
                if gpu.gpu_type == configuration.gpu_type
            )

    feasible: list[tuple[ReplicaPlacement, ...]] = []
    for selected_targets in combinations_with_replacement(
        targets,
        configuration.replicas,
    ):
        placements = tuple(
            ReplicaPlacement(
                replica_index=index,
                node_id=node_id,
                gpu_device_id=gpu_device_id,
                cpu_millicores=(
                    configuration.cpu_millicores_per_replica
                ),
                memory_mib=configuration.memory_mib_per_replica,
                gpu_milli=configuration.gpu_milli_per_replica,
            )
            for index, (node_id, gpu_device_id)
            in enumerate(selected_targets)
        )
        candidate = Allocation(
            allocation_id=candidate_id,
            job_id=job_id,
            configuration_id=configuration_id,
            timestamp_s=scheduling_round.timestamp_s,
            placements=placements,
            expected_throughput_steps_per_second=(
                configuration.predicted_throughput_steps_per_second
            ),
            expected_goodput_samples_per_second=(
                configuration.predicted_goodput_samples_per_second
            ),
        )
        try:
            validate_active_allocations(
                (*other_allocations, candidate),
                jobs_by_id,
                scheduling_round.cluster,
            )
        except AllocationValidationError:
            continue
        feasible.append(placements)

    return tuple(feasible)
