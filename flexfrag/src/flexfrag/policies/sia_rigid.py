"""Constrained fixed-work adapter for rigid GPU-type scheduling, not full Sia."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from flexfrag.contracts import (
    Allocation,
    ClusterSpec,
    ContractModel,
    Identifier,
    JobConfiguration,
    JobSpec,
    ReplicaPlacement,
    SchedulingDecision,
    SchedulingRound,
)
from flexfrag.contracts.validation import validate_active_allocations
from flexfrag.policies.sia_rigid_core import UPSTREAM_COMMIT, RigidDemand, solve_rigid


class SiaRigidAdapterSettings(ContractModel):
    gpu_type_order: tuple[Identifier, Identifier]
    cpu_millicores_per_gpu: int = Field(gt=0, strict=True)
    memory_mib_per_gpu: int = Field(gt=0, strict=True)
    adaptation_contract: Literal["sia-rigid-fixed-work-v1"] = "sia-rigid-fixed-work-v1"
    p_fairness: float = Field(default=-0.5, allow_inf_nan=False, strict=True)
    solve_timeout_s: float = Field(default=2, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def distinct_types(self) -> SiaRigidAdapterSettings:
        if self.p_fairness not in (-0.5, 1):
            raise ValueError("supported Sia exponents are -0.5 and 1")
        if len(set(self.gpu_type_order)) != 2:
            raise ValueError("two distinct ordered GPU types are required")
        return self


def _capacities(
    cluster: ClusterSpec, settings: SiaRigidAdapterSettings
) -> tuple[int, int]:
    counts = dict.fromkeys(settings.gpu_type_order, 0)
    for node in cluster.nodes:
        types = {g.gpu_type for g in node.gpus}
        if len(node.gpus) != 4 or len(types) != 1 or not types.issubset(counts):
            raise ValueError("Sia rigid adapter needs homogeneous four-GPU nodes")
        if (
            any(g.capacity_milli != 1000 for g in node.gpus)
            or node.cpu_millicores != 4 * settings.cpu_millicores_per_gpu
            or node.memory_mib != 4 * settings.memory_mib_per_gpu
        ):
            raise ValueError("Sia rigid CPU/memory must be proportional to full GPUs")
        counts[node.gpus[0].gpu_type] += 4
    capacities = tuple(counts.values())
    if capacities not in ((4, 4), (8, 4)):
        raise ValueError("Sia rigid adapter capacities must be (4,4) or (8,4)")
    return capacities[0], capacities[1]


def _configs(
    job: JobSpec, settings: SiaRigidAdapterSettings
) -> dict[str, JobConfiguration]:
    if (
        not job.preserve_effective_batch
        or job.min_replicas != job.max_replicas
        or job.min_replicas not in (1, 4, 8)
        or job.priority != 0
        or job.fairness_weight != 1
        or job.deadline_s is not None
    ):
        raise ValueError(
            "Sia rigid adapter requires fixed-batch/count, default-priority jobs"
        )
    result = {}
    for config in job.configurations:
        first = job.configurations[0]
        if (
            config.gpu_type not in settings.gpu_type_order
            or config.gpu_type in result
            or config.gpu_milli_per_replica != 1000
            or config.gpu_memory_mib_per_replica
            or config.replicas != job.min_replicas
            or config.cpu_millicores_per_replica != settings.cpu_millicores_per_gpu
            or config.memory_mib_per_replica != settings.memory_mib_per_gpu
            or config.predicted_throughput_steps_per_second <= 0
            or config.rack_span_rates
            or config.placement_timing_rates
            or config.max_distinct_racks is not None
            or config.local_batch_size != first.local_batch_size
            or config.accumulation_steps != first.accumulation_steps
        ):
            raise ValueError(
                "unsupported Sia rigid configuration or missing positive rate"
            )
        assert config.gpu_type is not None
        result[config.gpu_type] = config
    if set(result) != set(settings.gpu_type_order):
        raise ValueError(
            "one explicit fixed-batch configuration per GPU type is required"
        )
    return result


def validate_sia_rigid_catalog(
    settings: SiaRigidAdapterSettings,
    cluster: ClusterSpec,
    jobs: tuple[JobSpec, ...],
) -> None:
    _capacities(cluster, settings)
    for job in jobs:
        _configs(job, settings)


class SiaRigidAdapterPolicy:
    def __init__(self, settings: SiaRigidAdapterSettings) -> None:
        self.settings = settings
        self.port_sha256 = hashlib.sha256(
            Path(__file__).with_name("sia_rigid_core.py").read_bytes()
        ).hexdigest()

    @property
    def name(self) -> str:
        return "sia_rigid_adapter"

    def schedule(self, scheduling_round: SchedulingRound) -> SchedulingDecision:
        if (
            scheduling_round.evaluation_mode != "fixed_work"
            or scheduling_round.gpu_pair_rates
        ):
            raise ValueError(
                "Sia rigid adapter needs fixed_work without pair interference"
            )
        settings = self.settings
        capacities = _capacities(scheduling_round.cluster, settings)
        configs = {j.job_id: _configs(j, settings) for j in scheduling_round.jobs}
        states = {s.job_id: s for s in scheduling_round.job_states}
        if any(
            s.transition_end_time_s is not None
            or s.observed_throughput_steps_per_second is not None
            or s.observed_goodput_samples_per_second is not None
            or s.observed_interference != 0
            for s in states.values()
        ):
            raise ValueError(
                "Sia rigid adapter rejects transition/observed-rate overrides"
            )
        previous = {a.job_id: a for a in scheduling_round.active_allocations}
        if any(a.restart_cost_s or a.migration_cost_s for a in previous.values()):
            raise ValueError("Sia rigid adapter needs zero explicit transition delays")
        eligible = sorted(
            (
                j
                for j in scheduling_round.jobs
                if states[j.job_id].status in {"pending", "running"}
            ),
            key=lambda j: j.job_id,
        )
        demands = []
        for job in eligible:
            state = states[job.job_id]
            old = previous.get(job.job_id)
            old_type = None
            if old:
                cfg = job.configuration_by_id(old.configuration_id)
                if (
                    old.expected_throughput_steps_per_second
                    != cfg.predicted_throughput_steps_per_second
                    or old.expected_goodput_samples_per_second is not None
                ):
                    raise ValueError(
                        "resident rate differs from explicit Sia configuration"
                    )
                assert cfg.gpu_type is not None
                old_type = settings.gpu_type_order.index(cfg.gpu_type)
            demands.append(
                RigidDemand(
                    job.job_id,
                    job.min_replicas,
                    (
                        configs[job.job_id][
                            settings.gpu_type_order[0]
                        ].predicted_throughput_steps_per_second,
                        configs[job.job_id][
                            settings.gpu_type_order[1]
                        ].predicted_throughput_steps_per_second,
                    ),
                    scheduling_round.timestamp_s - job.submission_time_s,
                    state.attained_service_s,
                    state.restart_count,
                    old_type,
                    old is not None
                    and state.safe_iteration_time_s != scheduling_round.timestamp_s,
                )
            )
        choices: tuple[int | None, ...] = ()
        objective = 0.0
        if demands:
            solution = solve_rigid(
                tuple(demands),
                capacities,
                p=settings.p_fairness,
                timeout_s=settings.solve_timeout_s,
            )
            choices, objective = solution.choices, solution.objective
        selected = {
            job.job_id: settings.gpu_type_order[index]
            for job, index in zip(eligible, choices, strict=True)
            if index is not None
        }
        allocations = []
        used: set[tuple[str, str | None]] = set()
        for job in eligible:
            old = previous.get(job.job_id)
            if (
                old
                and job.job_id in selected
                and old.configuration_id
                == (configs[job.job_id][selected[job.job_id]].configuration_id)
            ):
                allocations.append(old)
                used.update((p.node_id, p.gpu_device_id) for p in old.placements)
        kept = {a.job_id for a in allocations}
        for job in sorted(eligible, key=lambda j: (-j.min_replicas, j.job_id)):
            if job.job_id not in selected or job.job_id in kept:
                continue
            gpu_type = selected[job.job_id]
            targets = [
                (node.node_id, gpu.device_id)
                for node in sorted(
                    scheduling_round.cluster.nodes, key=lambda n: n.node_id
                )
                for gpu in sorted(node.gpus, key=lambda g: g.device_id)
                if gpu.gpu_type == gpu_type
                and (node.node_id, gpu.device_id) not in used
            ]
            if len(targets) < job.min_replicas:
                raise RuntimeError("Sia rigid GPU-type decision could not be placed")
            targets = targets[: job.min_replicas]
            used.update(targets)
            config = configs[job.job_id][gpu_type]
            allocations.append(
                Allocation(
                    allocation_id=f"sia-{scheduling_round.round_id}-{job.job_id}",
                    job_id=job.job_id,
                    configuration_id=config.configuration_id,
                    timestamp_s=scheduling_round.timestamp_s,
                    placements=tuple(
                        ReplicaPlacement(
                            replica_index=i,
                            node_id=node,
                            gpu_device_id=device,
                            cpu_millicores=settings.cpu_millicores_per_gpu,
                            memory_mib=settings.memory_mib_per_gpu,
                            gpu_milli=1000,
                        )
                        for i, (node, device) in enumerate(targets)
                    ),
                    expected_throughput_steps_per_second=config.predicted_throughput_steps_per_second,
                    expected_goodput_samples_per_second=None,
                )
            )
        validate_active_allocations(
            tuple(allocations),
            {j.job_id: j for j in scheduling_round.jobs},
            scheduling_round.cluster,
        )
        assigned = {a.job_id for a in allocations}
        return SchedulingDecision(
            decision_id=f"sia-decision-{scheduling_round.round_id}",
            round_id=scheduling_round.round_id,
            timestamp_s=scheduling_round.timestamp_s,
            allocations=tuple(allocations),
            pending_job_ids=tuple(
                j.job_id
                for j in eligible
                if states[j.job_id].status == "pending" and j.job_id not in assigned
            ),
            preempt_job_ids=tuple(sorted(set(previous) - assigned)),
            diagnostics={
                "policy": self.name,
                "adaptation_contract": "sia-rigid-fixed-work-v1",
                "upstream_commit": UPSTREAM_COMMIT,
                "decision_port_sha256": self.port_sha256,
                "p_fairness": settings.p_fairness,
                "rigid_objective": objective,
                "unsafe_resident_locks": ",".join(
                    d.job_id for d in demands if d.locked
                ),
                "progress": "shared_continuous_fixed_work",
                "damping_penalty_s": 30,
                "physical_transition_delay_s": 0,
                "full_native_scheduler_parity": False,
                "physical_performance_validated": False,
            },
        )
