"""FIFO/backfill wrapper with a constrained native-FGD score port."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from pathlib import Path

from flexfrag.contracts import (
    Allocation,
    ReplicaPlacement,
    SchedulingDecision,
    SchedulingRound,
)
from flexfrag.contracts.validation import validate_active_allocations
from flexfrag.metrics.fragmentation import FragmentationDemand
from flexfrag.policies.fgd_score import (
    FGD_UPSTREAM_COMMIT,
    FGDNode,
    FGDRequest,
    FGDTarget,
    score_fgd_node,
)


class FGDFIFOAdapterPolicy:
    """Rigid GPU configurations, same-node placement, no preemption or tuning.

    Host RAM is a FlexFrag feasibility filter; FGD history is explicitly the
    CPU/GPU projection. Inter-node score ties use node ID, not Kubernetes RNG.
    """

    def __init__(self, demands: Sequence[FragmentationDemand]) -> None:
        if not demands or any(len(d.configurations) != 1 for d in demands):
            raise ValueError("FGD adapter requires rigid, nonempty historical demands")
        self.score_port_sha256 = hashlib.sha256(
            Path(__file__).with_name("fgd_score.py").read_bytes()
        ).hexdigest()
        total = sum(d.weight for d in demands)
        if not math.isfinite(total):
            raise ValueError("FGD history total weight must be finite")
        self.history = tuple(
            FGDTarget(
                request=FGDRequest.from_configuration(d.configurations[0]),
                probability=d.weight / total,
            )
            for d in demands
        )

    @property
    def name(self) -> str:
        return "fgd_fifo_adapter"

    def schedule(self, scheduling_round: SchedulingRound) -> SchedulingDecision:
        if scheduling_round.evaluation_mode != "fixed_work":
            raise ValueError("FGD adapter currently requires fixed_work mode")
        if scheduling_round.gpu_pair_rates:
            raise ValueError("FGD adapter does not support pair-interference models")
        for node in scheduling_round.cluster.nodes:
            if (
                any(g.capacity_milli != 1000 for g in node.gpus)
                or len({g.gpu_type for g in node.gpus}) > 1
            ):
                raise ValueError(
                    "FGD adapter needs one GPU type and full device capacity per node"
                )
        for job in scheduling_round.jobs:
            if len(job.configurations) != 1:
                raise ValueError("FGD adapter requires one fixed configuration per job")
            config = job.configurations[0]
            FGDRequest.from_configuration(config)
            if (
                config.gpu_memory_mib_per_replica
                or config.rack_span_rates
                or config.placement_timing_rates
            ):
                raise ValueError(
                    "FGD adapter rejects VRAM requests and placement-dependent rates"
                )
        allocations = list(scheduling_round.active_allocations)
        pending = sorted(
            (
                job
                for job in scheduling_round.jobs
                if next(
                    s for s in scheduling_round.job_states if s.job_id == job.job_id
                ).status
                == "pending"
            ),
            key=lambda j: (j.submission_time_s, j.job_id),
        )
        for job in pending:
            config = job.configurations[0]
            request = FGDRequest.from_configuration(config)
            options = []
            for node in sorted(scheduling_round.cluster.nodes, key=lambda n: n.node_id):
                if not node.gpus:
                    continue
                used = [
                    p
                    for a in allocations
                    for p in a.placements
                    if p.node_id == node.node_id
                ]
                if (
                    node.memory_mib - sum(p.memory_mib for p in used)
                    < config.total_memory_mib
                ):
                    continue
                free = tuple(
                    g.capacity_milli
                    - sum(p.gpu_milli for p in used if p.gpu_device_id == g.device_id)
                    for g in node.gpus
                )
                candidate = score_fgd_node(
                    FGDNode(
                        node_id=node.node_id,
                        gpu_type=node.gpus[0].gpu_type,
                        free_cpu_millicores=node.cpu_millicores
                        - sum(p.cpu_millicores for p in used),
                        free_gpu_milli=free,
                    ),
                    request,
                    self.history,
                )
                if candidate is not None:
                    options.append((candidate, node))
            if not options:
                continue
            chosen, node = max(options, key=lambda item: item[0].score)
            placements = tuple(
                ReplicaPlacement(
                    replica_index=i,
                    node_id=node.node_id,
                    gpu_device_id=node.gpus[index].device_id,
                    cpu_millicores=config.cpu_millicores_per_replica,
                    memory_mib=config.memory_mib_per_replica,
                    gpu_milli=config.gpu_milli_per_replica,
                )
                for i, index in enumerate(chosen.gpu_indices)
            )
            allocations.append(
                Allocation(
                    allocation_id=f"fgd-{scheduling_round.round_id}-{job.job_id}",
                    job_id=job.job_id,
                    configuration_id=config.configuration_id,
                    timestamp_s=scheduling_round.timestamp_s,
                    placements=placements,
                    expected_throughput_steps_per_second=config.predicted_throughput_steps_per_second,
                    expected_goodput_samples_per_second=None,
                    attributes={
                        "fgd_score": chosen.score,
                        "fgd_gpu_indices": "-".join(str(i) for i in chosen.gpu_indices),
                    },
                )
            )
        validate_active_allocations(
            tuple(allocations),
            {j.job_id: j for j in scheduling_round.jobs},
            scheduling_round.cluster,
        )
        allocated_ids = {a.job_id for a in allocations}
        return SchedulingDecision(
            decision_id=f"fgd-decision-{scheduling_round.round_id}",
            round_id=scheduling_round.round_id,
            timestamp_s=scheduling_round.timestamp_s,
            allocations=tuple(allocations),
            pending_job_ids=tuple(
                j.job_id for j in pending if j.job_id not in allocated_ids
            ),
            diagnostics={
                "policy": self.name,
                "fgd_upstream_commit": FGD_UPSTREAM_COMMIT,
                "fgd_score_port_sha256": self.score_port_sha256,
                "history_projection": "cpu_gpu_only",
                "host_memory": "wrapper_feasibility_only",
                "node_tie_break": "node_id",
                "native_kubernetes_scheduler": False,
                "preemption": False,
            },
        )
