"""Constrained single-server TUNE decisions mapped into shared fixed-work progress."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import Field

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
from flexfrag.contracts.cluster import NodeSpec
from flexfrag.contracts.validation import validate_active_allocations
from flexfrag.policies.synergy_allocation import SingleGPUJob, SingleServerSynergyPlan

SYNERGY_COMMIT = "1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c"


class SynergyAdapterSettings(ContractModel):
    """Explicit request IDs and MiB per native memory-ledger unit; no default scale."""

    adaptation_contract: Literal["synergy-fixed-work-adaptation-v2"] = (
        "synergy-fixed-work-adaptation-v2"
    )
    native_memory_unit_mib: int = Field(gt=0, strict=True)
    preferred_configuration_ids: dict[Identifier, Identifier] = Field(min_length=1)


def _node(cluster: ClusterSpec, unit: int) -> NodeSpec:
    if len(cluster.nodes) != 1:
        raise ValueError("Synergy adapter requires one server")
    node = cluster.nodes[0]
    if (
        node.cpu_millicores != 8000
        or node.memory_mib != 400 * unit
        or len(node.gpus) != 2
        or any(g.capacity_milli != 1000 for g in node.gpus)
        or len({g.gpu_type for g in node.gpus}) != 1
    ):
        raise ValueError(
            "Synergy adapter needs the declared 2-GPU/8-CPU/400-unit server"
        )
    return node


def _catalog(
    job: JobSpec,
    settings: SynergyAdapterSettings,
    gpu_type: str,
) -> tuple[JobConfiguration, dict[tuple[int, int], JobConfiguration]]:
    if (
        not job.preserve_effective_batch
        or job.min_replicas != 1
        or job.max_replicas != 1
        or job.priority != 0
        or job.fairness_weight != 1
        or job.deadline_s is not None
    ):
        raise ValueError("Synergy adapter requires fixed-batch single-GPU FIFO jobs")
    try:
        preferred = job.configuration_by_id(
            settings.preferred_configuration_ids[job.job_id]
        )
    except KeyError as error:
        raise ValueError("missing preferred Synergy configuration") from error
    by_resources = {}
    for config in job.configurations:
        if (
            config.replicas != 1
            or config.gpu_milli_per_replica != 1000
            or config.gpu_type != gpu_type
            or config.gpu_memory_mib_per_replica
            or config.rack_span_rates
            or config.placement_timing_rates
            or config.max_distinct_racks is not None
            or config.cpu_millicores_per_replica % 1000
            or config.memory_mib_per_replica % settings.native_memory_unit_mib
            or config.local_batch_size != preferred.local_batch_size
            or config.accumulation_steps != preferred.accumulation_steps
        ):
            raise ValueError("unsupported Synergy configuration shape, batch or timing")
        key = (config.cpu_millicores_per_replica, config.memory_mib_per_replica)
        if key in by_resources:
            raise ValueError("ambiguous Synergy resource-to-configuration mapping")
        by_resources[key] = config
    fair = (4000, 200 * settings.native_memory_unit_mib)
    requested = (preferred.cpu_millicores_per_replica, preferred.memory_mib_per_replica)
    if requested[0] // 1000 not in (1, 2, 4, 6, 10) or requested[
        1
    ] // settings.native_memory_unit_mib not in (50, 100, 200, 300):
        raise ValueError("preferred request is outside the frozen native grid domain")
    if fair not in by_resources or set(by_resources) != {fair, requested}:
        raise ValueError(
            "supply exactly preferred and proportional configurations with rates"
        )
    return preferred, by_resources


def validate_synergy_catalog(
    settings: SynergyAdapterSettings,
    cluster: ClusterSpec,
    jobs: tuple[JobSpec, ...],
) -> None:
    node = _node(cluster, settings.native_memory_unit_mib)
    if set(settings.preferred_configuration_ids) != {job.job_id for job in jobs}:
        raise ValueError("Synergy preferred IDs must cover exactly the scenario jobs")
    for job in jobs:
        _catalog(job, settings, node.gpus[0].gpu_type)


class SynergyTuneAdapterPolicy:
    """FIFO admission, native-checked resource port, common continuous progress.

    Replan on common events; preserve resident devices. Any unsafe resident
    change defers the entire plan and keeps current allocations. No preemption,
    profile inference, native lease timing or native progress rollback is applied.
    """

    def __init__(self, settings: SynergyAdapterSettings) -> None:
        self.settings = SynergyAdapterSettings.model_validate(settings.model_dump())
        self.port_sha256 = hashlib.sha256(
            Path(__file__).with_name("synergy_allocation.py").read_bytes()
        ).hexdigest()

    @property
    def name(self) -> str:
        return "synergy_tune_adapter"

    def schedule(self, scheduling_round: SchedulingRound) -> SchedulingDecision:
        if scheduling_round.evaluation_mode != "fixed_work":
            raise ValueError("Synergy adapter requires fixed_work mode")
        if scheduling_round.gpu_pair_rates:
            raise ValueError("Synergy adapter rejects pair-interference models")
        node = _node(scheduling_round.cluster, self.settings.native_memory_unit_mib)
        states = {s.job_id: s for s in scheduling_round.job_states}
        if any(
            s.transition_end_time_s is not None
            or s.observed_throughput_steps_per_second is not None
            or s.observed_goodput_samples_per_second is not None
            or s.observed_interference != 0
            for s in states.values()
        ):
            raise ValueError(
                "Synergy adapter rejects transition/observed-rate overrides"
            )
        catalogs = {
            job.job_id: _catalog(job, self.settings, node.gpus[0].gpu_type)
            for job in scheduling_round.jobs
        }
        eligible = sorted(
            (
                j
                for j in scheduling_round.jobs
                if states[j.job_id].status in {"pending", "running"}
            ),
            key=lambda j: (j.submission_time_s, j.job_id),
        )
        selected = eligible[:2]
        previous = {a.job_id: a for a in scheduling_round.active_allocations}
        if not set(previous).issubset({j.job_id for j in selected}):
            raise ValueError("Synergy wrapper rejects preemption of resident jobs")
        if any(a.restart_cost_s or a.migration_cost_s for a in previous.values()):
            raise ValueError("Synergy adapter rejects nonzero transition costs")
        for job_id, allocation in previous.items():
            job = next(j for j in scheduling_round.jobs if j.job_id == job_id)
            config = job.configuration_by_id(allocation.configuration_id)
            if (
                allocation.expected_throughput_steps_per_second
                != (config.predicted_throughput_steps_per_second)
                or allocation.expected_goodput_samples_per_second is not None
            ):
                raise ValueError(
                    "resident allocation rate differs from explicit configuration"
                )
        allocations: list[Allocation] = []
        branch_names: list[str] = []
        deferred = False
        if selected:
            specs = []
            for i, job in enumerate(selected):
                config = catalogs[job.job_id][0]
                specs.append(
                    SingleGPUJob(
                        i,
                        config.cpu_millicores_per_replica // 1000,
                        config.memory_mib_per_replica
                        // self.settings.native_memory_unit_mib,
                    )
                )
            plan = SingleServerSynergyPlan(specs)
            for i in range(len(specs)):
                plan.allocate(i, 5, fair=False, tune=True)
            # Discard ALL native-style progress: only resource vectors are mapped.
            reservations = plan.snapshot()["jobs"]
            branch_names = [d["branch"] for d in plan.decisions]
            devices = sorted(g.device_id for g in node.gpus)
            used = {a.placements[0].gpu_device_id for a in previous.values()}
            free = iter(device for device in devices if device not in used)
            for job, reservation in zip(selected, reservations, strict=True):
                vector = reservation["allocation"]
                key = (
                    int(vector[1] * 1000),
                    int(vector[2] * self.settings.native_memory_unit_mib),
                )
                if key not in catalogs[job.job_id][1]:
                    raise ValueError(
                        "missing explicit rate for selected Synergy resources"
                    )
                config = catalogs[job.job_id][1][key]
                old = previous.get(job.job_id)
                if old is not None and old.configuration_id == config.configuration_id:
                    allocations.append(old)
                    continue
                if old is not None and states[job.job_id].safe_iteration_time_s != (
                    scheduling_round.timestamp_s
                ):
                    deferred = True
                device = old.placements[0].gpu_device_id if old else next(free)
                allocations.append(
                    Allocation(
                        allocation_id=f"synergy-{scheduling_round.round_id}-{job.job_id}",
                        job_id=job.job_id,
                        configuration_id=config.configuration_id,
                        timestamp_s=scheduling_round.timestamp_s,
                        placements=(
                            ReplicaPlacement(
                                replica_index=0,
                                node_id=node.node_id,
                                gpu_device_id=device,
                                gpu_milli=1000,
                                cpu_millicores=config.cpu_millicores_per_replica,
                                memory_mib=config.memory_mib_per_replica,
                            ),
                        ),
                        expected_throughput_steps_per_second=(
                            config.predicted_throughput_steps_per_second
                        ),
                        expected_goodput_samples_per_second=None,
                    )
                )
        if deferred:
            allocations = list(scheduling_round.active_allocations)
        validate_active_allocations(
            tuple(allocations),
            {j.job_id: j for j in scheduling_round.jobs},
            scheduling_round.cluster,
        )
        allocated_ids = {a.job_id for a in allocations}
        return SchedulingDecision(
            decision_id=f"synergy-decision-{scheduling_round.round_id}",
            round_id=scheduling_round.round_id,
            timestamp_s=scheduling_round.timestamp_s,
            allocations=tuple(allocations),
            pending_job_ids=tuple(
                j.job_id
                for j in eligible
                if states[j.job_id].status == "pending"
                and j.job_id not in allocated_ids
            ),
            diagnostics={
                "policy": self.name,
                "adaptation_contract": self.settings.adaptation_contract,
                "synergy_upstream_commit": SYNERGY_COMMIT,
                "allocation_port_sha256": self.port_sha256,
                "native_memory_unit_mib": self.settings.native_memory_unit_mib,
                "admission": "fifo_submission_time_then_job_id",
                "planning_trigger": "common_event_boundary",
                "progress": "shared_continuous_fixed_work",
                "planner_progress_discarded": True,
                "planning_branch_trace": ",".join(branch_names),
                "unsafe_change_deferred": deferred,
                "native_full_scheduler_parity": False,
                "physical_performance_validated": False,
            },
        )
