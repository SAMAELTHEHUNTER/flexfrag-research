from __future__ import annotations

import math

from flexfrag.contracts import SchedulingDecision, SchedulingRound
from flexfrag.policies.decisions import enumerate_feasible_decisions


class BestFitPolicy:
    """Small-instance baseline packing pending jobs into the tightest slots.

    Preserve running allocations, admit pending jobs in submission order
    with backfilling, then minimize residual capacity on devices and nodes
    touched by new placements. This is a defined heuristic, not a claim
    of equivalence with any Kubernetes scheduler implementation.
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
        return "best_fit"

    def schedule(self, scheduling_round: SchedulingRound) -> SchedulingDecision:
        decisions = enumerate_feasible_decisions(
            scheduling_round,
            restart_cost_s=self._restart_cost_s,
            migration_cost_s=self._migration_cost_s,
        )
        previous = {
            allocation.job_id: allocation
            for allocation in scheduling_round.active_allocations
        }
        statuses = {state.job_id: state.status for state in scheduling_round.job_states}
        pending = tuple(
            job.job_id
            for job in sorted(
                scheduling_round.jobs,
                key=lambda job: (job.submission_time_s, job.job_id),
            )
            if statuses[job.job_id] == "pending"
        )
        eligible = tuple(
            decision
            for decision in decisions
            if all(
                next(
                    (
                        item for item in decision.allocations
                        if item.job_id == job_id
                    ),
                    None,
                ) == allocation
                for job_id, allocation in previous.items()
            )
        )
        if not eligible:
            raise ValueError("no decision preserves running allocations")

        gpu_capacity = {
            (node.node_id, gpu.device_id): gpu.capacity_milli
            for node in scheduling_round.cluster.nodes
            for gpu in node.gpus
        }
        nodes = {node.node_id: node for node in scheduling_round.cluster.nodes}

        def rank(
            decision: SchedulingDecision,
        ) -> tuple[tuple[bool, ...], int, int, int]:
            allocated = {item.job_id for item in decision.allocations}
            new_placements = tuple(
                placement
                for allocation in decision.allocations
                if allocation.job_id not in previous
                for placement in allocation.placements
            )
            used_gpu: dict[tuple[str, str], int] = {}
            used_cpu: dict[str, int] = {}
            used_memory: dict[str, int] = {}
            for allocation in decision.allocations:
                for placement in allocation.placements:
                    used_cpu[placement.node_id] = (
                        used_cpu.get(placement.node_id, 0)
                        + placement.cpu_millicores
                    )
                    used_memory[placement.node_id] = (
                        used_memory.get(placement.node_id, 0)
                        + placement.memory_mib
                    )
                    if placement.gpu_device_id is not None:
                        key = (placement.node_id, placement.gpu_device_id)
                        used_gpu[key] = used_gpu.get(key, 0) + placement.gpu_milli
            touched_gpu = {
                (placement.node_id, placement.gpu_device_id)
                for placement in new_placements
                if placement.gpu_device_id is not None
            }
            touched_nodes = {placement.node_id for placement in new_placements}
            gpu_slack = sum(
                gpu_capacity[key] - used_gpu[key] for key in touched_gpu
            )
            cpu_slack = sum(
                nodes[node_id].cpu_millicores - used_cpu[node_id]
                for node_id in touched_nodes
            )
            memory_slack = sum(
                nodes[node_id].memory_mib - used_memory[node_id]
                for node_id in touched_nodes
            )
            return (
                tuple(job_id in allocated for job_id in pending),
                -gpu_slack,
                -cpu_slack,
                -memory_slack,
            )

        selected = max(eligible, key=rank)
        return SchedulingDecision.model_validate(
            {
                **selected.model_dump(),
                "diagnostics": {
                    "policy": self.name,
                    "candidate_count": len(decisions),
                },
            }
        )
