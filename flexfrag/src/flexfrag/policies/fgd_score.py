"""Constrained CPU/GPU port of the reviewed ATC23 FGD score helper."""

from __future__ import annotations

import math
from typing import Annotated

from pydantic import Field, model_validator

from flexfrag.contracts import ContractModel, Identifier, JobConfiguration

FGD_UPSTREAM_COMMIT = "aceb78941f089eb7f9380c03c472e4c2e78cdbc9"

MilliGPU = Annotated[int, Field(ge=0, le=1000, strict=True)]


class FGDRequest(ContractModel):
    cpu_millicores: int = Field(ge=0, strict=True)
    gpu_milli: int = Field(gt=0, le=1000, strict=True)
    replicas: int = Field(ge=1, strict=True)
    gpu_type: str = ""

    @model_validator(mode="after")
    def supported_shape(self) -> FGDRequest:
        if self.replicas > 1 and self.gpu_milli != 1000:
            raise ValueError("FGD adapter supports one shared GPU or full-GPU replicas")
        if "|" in self.gpu_type:
            raise ValueError(
                "FGD adapter requires a single GPU type or an empty wildcard"
            )
        return self

    @classmethod
    def from_configuration(cls, config: JobConfiguration) -> FGDRequest:
        return cls(
            cpu_millicores=config.total_cpu_millicores,
            gpu_milli=config.gpu_milli_per_replica,
            replicas=config.replicas,
            gpu_type=config.gpu_type or "",
        )


class FGDTarget(ContractModel):
    request: FGDRequest
    probability: float = Field(ge=0, le=1, allow_inf_nan=False)


class FGDNode(ContractModel):
    node_id: Identifier
    free_cpu_millicores: int = Field(ge=0, strict=True)
    free_gpu_milli: tuple[MilliGPU, ...] = Field(min_length=1)
    gpu_type: Identifier


class FGDScore(ContractModel):
    node_id: Identifier
    score: int = Field(ge=0, le=100)
    gpu_indices: tuple[int, ...]
    fragmentation_before_milli: float = Field(ge=0, allow_inf_nan=False)
    fragmentation_after_milli: float = Field(ge=0, allow_inf_nan=False)


def _check_history(history: tuple[FGDTarget, ...]) -> None:
    if not history or not math.isclose(
        sum(t.probability for t in history), 1, rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError("FGD history probabilities must sum to one")


def fragmentation_milli(node: FGDNode, history: tuple[FGDTarget, ...]) -> float:
    _check_history(history)
    # Match the native category accumulation and final summation order.
    buckets = [0.0] * 7
    total = sum(node.free_gpu_milli)
    for target in history:
        request = target.request
        cpu_ok = node.free_cpu_millicores >= request.cpu_millicores
        gpu_ok = (
            sum(v >= request.gpu_milli for v in node.free_gpu_milli) >= request.replicas
        )
        if request.gpu_type and request.gpu_type != node.gpu_type:
            category, amount = 6, total  # NoAccess
        elif cpu_ok and gpu_ok:
            category = 1  # sub-threshold GPU fragments, even when the pod fits
            amount = sum(v for v in node.free_gpu_milli if v < request.gpu_milli)
        elif cpu_ok:
            category, amount = 1, total  # Q2LackGpu
        elif gpu_ok:
            category, amount = 3, total  # Q4LackCpu
        else:
            category, amount = 0, total  # Q1LackBoth
        buckets[category] += target.probability * amount
    return sum(buckets[index] for index in (0, 1, 3, 4, 5, 6))


def score_fgd_node(
    node: FGDNode, request: FGDRequest, history: tuple[FGDTarget, ...]
) -> FGDScore | None:
    """Score feasible same-node placement; integer-score ties keep device order."""
    _check_history(history)
    if node.free_cpu_millicores < request.cpu_millicores or (
        request.gpu_type and request.gpu_type != node.gpu_type
    ):
        return None
    eligible = [
        i for i, free in enumerate(node.free_gpu_milli) if free >= request.gpu_milli
    ]
    if len(eligible) < request.replicas:
        return None
    choices: list[tuple[int, ...]] = (
        [(i,) for i in eligible]
        if request.gpu_milli < 1000
        else [tuple(eligible[: request.replicas])]
    )
    before = fragmentation_milli(node, history)
    best = None
    for indices in choices:
        free = list(node.free_gpu_milli)
        for index in indices:
            free[index] -= request.gpu_milli
        after_node = FGDNode(
            node_id=node.node_id,
            gpu_type=node.gpu_type,
            free_cpu_millicores=node.free_cpu_millicores - request.cpu_millicores,
            free_gpu_milli=tuple(free),
        )
        after = fragmentation_milli(after_node, history)
        scaled = (before - after) / 1000
        score = 0 if scaled < -700 else int(100 / (1 + math.exp(-scaled)))
        candidate = FGDScore(
            node_id=node.node_id,
            score=score,
            gpu_indices=indices,
            fragmentation_before_milli=before,
            fragmentation_after_milli=after,
        )
        if best is None or candidate.score > best.score:
            best = candidate
    return best
