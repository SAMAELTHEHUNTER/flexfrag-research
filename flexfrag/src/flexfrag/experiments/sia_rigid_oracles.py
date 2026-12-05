"""Small exhaustive oracles for the inspected native Sia rigid MIP objective."""

from __future__ import annotations

import itertools
import math
from typing import Any

from flexfrag.experiments.sia_fixed_batch import PINS as BATCH_PINS

PROTOCOL = "sia-rigid-native-mip-v1"
PINS = {
    **BATCH_PINS,
    "cvxpy": "1.4.4",
    "cylp": "0.91.6",
    "ecos": "2.0.14",
    "scs": "3.2.7.post2",
    "osqp": "0.6.7.post3",
    "clarabel": "0.9.0",
    "pybind11": "2.13.6",
    "qdldl": "0.1.7.post5",
    "cffi": "1.17.1",
    "pycparser": "2.22",
    "setuptools": "75.8.0",
}


def rigid_mip_inputs() -> dict[str, Any]:
    def job(
        name: str,
        gpus: int,
        ratios: list[float],
        *,
        previous: str | None = None,
        history: bool = False,
        locked: bool = False,
    ) -> dict[str, Any]:
        return dict(
            name=name,
            gpus=gpus,
            ratios=ratios,
            previous=previous,
            age=100 if history else 0,
            attained_service=100 if history else 0,
            num_restarts=0,
            scaling_underway=locked,
        )

    def case(
        name: str, jobs: list[dict[str, Any]], *, slow: int = 1, p: float = -0.5
    ) -> dict[str, Any]:
        return dict(
            case_id=name, cluster_nodes={"slow": slow, "fast": 1}, p=p, jobs=jobs
        )

    opportunity = [job("job-a", 4, [1, 4]), job("job-b", 4, [1, 2])]
    return dict(
        protocol=PROTOCOL,
        dependency_pins=PINS.copy(),
        cases=[
            case("type-preference", [job("job-a", 1, [1, 4])]),
            case("opportunity-cost", opportunity),
            case("contention-optimum-ties", [*opportunity, job("job-c", 4, [1, 1])]),
            case("without-previous-mapping", [job("job-a", 1, [1, 1.2], history=True)]),
            case(
                "previous-mapping-damping",
                [job("job-a", 1, [1, 1.2], history=True, previous="slow")],
            ),
            case(
                "checkpoint-restore-lock",
                [job("job-a", 1, [1, 4], history=True, previous="slow", locked=True)],
            ),
            case(
                "two-node-capacity",
                [job("job-a", 8, [1, 2]), job("job-b", 4, [1, 3])],
                slow=2,
            ),
            case("positive-fairness-exponent", opportunity, p=1),
        ],
    )


def exhaustive_rigid_oracle(case: dict[str, Any]) -> dict[str, Any]:
    """Enumerate all unallocated/slow/fast choices, not a generic Sia solver port."""
    clusters = list(case["cluster_nodes"])
    jobs = case["jobs"]
    p = case["p"]
    coefficients = []
    for job in jobs:
        normalized = [
            ratio * job["gpus"] / min(job["ratios"]) for ratio in job["ratios"]
        ]
        if job["scaling_underway"]:
            normalized = [
                value if name == job["previous"] else 0
                for name, value in zip(clusters, normalized, strict=True)
            ]
            factor = 1.0
        else:
            factor = max(job["age"] - job["num_restarts"] * 30, 0) / (job["age"] + 30)
            if job["attained_service"] < 30:
                factor = 1.0
        if job["previous"] is not None:
            normalized = [
                value if name == job["previous"] else value * factor
                for name, value in zip(clusters, normalized, strict=True)
            ]
        coefficients.append(
            [
                min(3000, round(value**p, 2)) if value > 0 else (3000 if p < 0 else 0)
                for value in normalized
            ]
        )
    candidates = []
    for choice in itertools.product(range(-1, len(clusters)), repeat=len(jobs)):
        if any(
            job["scaling_underway"] and (selected != clusters.index(job["previous"]))
            for job, selected in zip(jobs, choice, strict=True)
        ):
            continue
        if any(
            sum(
                job["gpus"]
                for job, selected in zip(jobs, choice, strict=True)
                if selected == index
            )
            > 4 * count
            for index, count in enumerate(case["cluster_nodes"].values())
        ):
            continue
        no_alloc = sum(selected == -1 for selected in choice)
        objective = (
            sum(
                coefficients[i][selected]
                for i, selected in enumerate(choice)
                if selected >= 0
            )
            + (1.1 if p < 0 else -1.1) * no_alloc
        )
        candidates.append((objective, choice))
    optimum = (min if p < 0 else max)(value for value, _ in candidates)
    choices = [
        list(choice)
        for value, choice in candidates
        if math.isclose(value, optimum, abs_tol=1e-10)
    ]
    return dict(
        case_id=case["case_id"],
        objective=optimum,
        optimal_choices=choices,
        coefficients=coefficients,
        feasible_choice_count=len(candidates),
    )


def validate_rigid_mip_result(data: dict[str, Any]) -> list[dict[str, Any]]:
    inputs = rigid_mip_inputs()
    rows = data.get("cases")
    if data.get("protocol") != PROTOCOL or not isinstance(rows, list) or len(rows) != 8:
        raise ValueError("native Sia MIP protocol/case count mismatch")
    compared = []
    for case, row in zip(inputs["cases"], rows, strict=True):
        if (
            not isinstance(row, dict)
            or set(row) != {"case_id", "objective", "placements", "previous_after"}
            or row.get("case_id") != case["case_id"]
        ):
            raise ValueError("native Sia MIP case identity mismatch")
        names = list(case["cluster_nodes"])
        placements = row.get("placements", {})
        if not isinstance(placements, dict) or set(placements) != {
            job["name"] for job in case["jobs"]
        }:
            raise ValueError("native Sia placement job IDs mismatch")
        used = {
            (name, i): 0
            for name, count in case["cluster_nodes"].items()
            for i in range(count)
        }
        choice = []
        for job in case["jobs"]:
            placement = placements[job["name"]]
            if not isinstance(placement, list) or len(placement) != 2:
                raise ValueError("malformed native placement")
            cluster, nodes = placement
            if cluster is None:
                if nodes != []:
                    raise ValueError("unallocated job has a placement")
                choice.append(-1)
            else:
                if (
                    cluster not in names
                    or not isinstance(nodes, list)
                    or len(nodes) != job["gpus"]
                ):
                    raise ValueError("native placement GPU count/type mismatch")
                for node in nodes:
                    if type(node) is not int or (cluster, node) not in used:
                        raise ValueError("invalid native placement node")
                    used[cluster, node] += 1
                choice.append(names.index(cluster))
        if any(count > 4 for count in used.values()):
            raise ValueError("native placement exceeds a node's GPU capacity")
        oracle = exhaustive_rigid_oracle(case)
        actual = row.get("objective")
        if not isinstance(actual, int | float) or isinstance(actual, bool):
            raise ValueError("native Sia objective must be numeric")
        if (
            choice not in oracle["optimal_choices"]
            or type(actual) not in {int, float}
            or (
                not math.isclose(
                    actual, oracle["objective"], rel_tol=1e-7, abs_tol=1e-7
                )
            )
        ):
            raise ValueError("native Sia allocation/objective is not globally optimal")
        expected_after = {
            job["name"]: (index if index >= 0 else None)
            for job, index in zip(case["jobs"], choice, strict=True)
        }
        previous_after = row.get("previous_after")
        if (
            not isinstance(previous_after, dict)
            or any(
                value is not None and type(value) is not int
                for value in previous_after.values()
            )
            or previous_after != expected_after
        ):
            raise ValueError("native Sia previous-allocation update mismatch")
        compared.append(
            dict(**row, exhaustive_oracle=oracle, placement_capacity_passed=True)
        )
    runtime = data.get("runtime", {})
    if (
        runtime.get("versions") != PINS
        or runtime.get("python_major_minor") != [3, 10]
        or runtime.get("solver") != "CBC"
        or "CBC" not in runtime.get("installed_solvers", [])
        or runtime.get("isolated") is not True
        or runtime.get("dont_write_bytecode") is not True
        or runtime.get("source_patches") is not False
        or runtime.get("solver_configuration")
        != dict(verbose=False, threads=1, relative_gap=0)
    ):
        raise ValueError("unexpected native Sia MIP runtime/configuration")
    return compared
