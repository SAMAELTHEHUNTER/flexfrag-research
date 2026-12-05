"""Independent bounded binary formulation of the inspected Sia rigid objective."""

from __future__ import annotations

import math
from dataclasses import dataclass

UPSTREAM_COMMIT = "aaf7a0de7b6cb5eab06ea020467ede5d2fd18e70"


@dataclass(frozen=True)
class RigidDemand:
    job_id: str
    gpus: int
    rates: tuple[float, float]
    age_s: float = 0
    attained_s: float = 0
    restarts: int = 0
    previous: int | None = None
    locked: bool = False

    def __post_init__(self) -> None:
        if not self.job_id or type(self.gpus) is not int or self.gpus not in (1, 4, 8):
            raise ValueError("rigid core requires named 1/4/8-GPU jobs")
        if len(self.rates) != 2 or any(
            isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in self.rates
        ):
            raise ValueError("rigid core needs two positive finite supplied rates")
        if any(
            isinstance(v, bool) or not math.isfinite(v) or v < 0
            for v in (self.age_s, self.attained_s)
        ):
            raise ValueError("invalid rigid age/service")
        if type(self.restarts) is not int or self.restarts < 0:
            raise ValueError("invalid rigid restart count")
        if self.previous is not None and (
            type(self.previous) is not int or self.previous not in (0, 1)
        ):
            raise ValueError("previous type must be 0, 1 or None")
        if type(self.locked) is not bool or (self.locked and self.previous is None):
            raise ValueError("locked jobs need a previous type")


def coefficient_cents(job: RigidDemand, p: float) -> tuple[int, int]:
    if isinstance(p, bool) or p not in (-0.5, 1):
        raise ValueError("supported Sia exponents are -0.5 and 1")
    scale = job.gpus / min(job.rates)
    normalized = [value * scale for value in job.rates]
    if any(not math.isfinite(value) for value in normalized):
        raise ValueError("normalization exceeds the bounded numeric domain")
    factor = 1.0
    if job.attained_s >= 30 and not job.locked:
        factor = max(job.age_s - 30 * job.restarts, 0) / (job.age_s + 30)
    result = []
    for i, value in enumerate(normalized):
        if job.locked and i != job.previous:
            value = 0
        elif job.previous is not None and i != job.previous:
            value *= factor
        powered = value**p if value > 0 else (math.inf if p < 0 else 0)
        # NumPy's inspected float64 round-to-two-decimals uses scale/rint/unscale.
        # Keep exact cent coefficients for this bounded linear objective.
        result.append(300000 if powered >= 3000 else int(round(powered * 100)))
    return result[0], result[1]


@dataclass(frozen=True)
class RigidSolution:
    choices: tuple[int | None, ...]
    objective: float


def solve_rigid(
    jobs: tuple[RigidDemand, ...],
    capacities: tuple[int, int],
    *,
    p: float = -0.5,
    timeout_s: float = 2,
) -> RigidSolution:
    import pulp  # type: ignore[import-untyped]

    if not 1 <= len(jobs) <= 3 or len({j.job_id for j in jobs}) != len(jobs):
        raise ValueError("bounded rigid core requires 1..3 uniquely named jobs")
    if capacities not in ((4, 4), (8, 4)):
        raise ValueError("bounded rigid core capacities are (4,4) or (8,4)")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("positive finite rigid solve timeout required")
    coefficients = [coefficient_cents(job, p) for job in jobs]
    model = pulp.LpProblem(
        "sia_rigid_bounded", pulp.LpMinimize if p < 0 else pulp.LpMaximize
    )
    x = {
        (i, t): pulp.LpVariable(f"x_{i}_{t}", cat="Binary")
        for i in range(len(jobs))
        for t in (0, 1)
    }
    for i, job in enumerate(jobs):
        model += x[i, 0] + x[i, 1] <= 1
        if job.locked:
            assert job.previous is not None
            model += x[i, job.previous] == 1
    for t, capacity in enumerate(capacities):
        model += (
            pulp.lpSum(job.gpus * x[i, t] for i, job in enumerate(jobs)) <= capacity
        )
    assigned = pulp.lpSum(x.values())
    model += pulp.lpSum(coefficients[i][t] * x[i, t] for i, t in x) + (
        110 if p < 0 else -110
    ) * (len(jobs) - assigned)
    status = model.solve(
        pulp.PULP_CBC_CMD(msg=False, threads=1, gapRel=0, timeLimit=timeout_s)
    )
    if status != pulp.LpStatusOptimal:
        raise RuntimeError("bounded Sia rigid solve did not reach optimality")
    choices = tuple(
        next((t for t in (0, 1) if pulp.value(x[i, t]) > 0.5), None)
        for i in range(len(jobs))
    )
    for t, capacity in enumerate(capacities):
        if (
            sum(
                job.gpus
                for job, selected in zip(jobs, choices, strict=True)
                if selected == t
            )
            > capacity
        ):
            raise RuntimeError("rigid solver returned an infeasible allocation")
    return RigidSolution(
        choices=choices, objective=float(pulp.value(model.objective)) / 100
    )
