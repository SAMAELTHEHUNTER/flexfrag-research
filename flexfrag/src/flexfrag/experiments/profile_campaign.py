from __future__ import annotations

import hashlib
import importlib.metadata
import math
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from flexfrag.contracts import ContractModel
from flexfrag.experiments.clock_measurement import (
    RAW_TIMING_MODE,
    SHARED_TIMING_MODES,
    verify_window_timing,
)
from flexfrag.experiments.training_measurement import TrainingWindowMeasurement

RunId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")]
POINTS: tuple[tuple[tuple[int, ...], Literal["training", "holdout"]], ...] = (
    ((0,), "training"),
    ((0, 2), "holdout"),
    ((0, 2, 4), "holdout"),
    ((0, 2, 4, 6), "training"),
)


class CampaignRun(ContractModel):
    run_id: RunId
    seed: int = Field(ge=0)
    role: Literal["training", "holdout"]
    cpus: tuple[int, ...]


class ProfileCampaignPlan(ContractModel):
    campaign_id: RunId
    timing_mode: Literal["legacy_utc", "perf_counter_ns_v1", "monotonic_raw_ns_v1"] = (
        "legacy_utc"
    )
    order_seed: int = Field(ge=0)
    repeats: int = Field(ge=1)
    data_root: str
    batch_size: int = Field(default=32, ge=2)
    workers: int = Field(default=2, ge=0)
    warmup_steps: int = Field(default=500, ge=1)
    measured_steps: int = Field(default=5000, ge=1)
    minimum_elapsed_s: float = Field(default=30, gt=0, allow_inf_nan=False)
    cooldown_s: float = Field(default=30, ge=0, allow_inf_nan=False)
    telemetry_cpu: int = Field(default=14, ge=0)
    telemetry_interval_s: float = Field(default=1, ge=1, allow_inf_nan=False)
    source_hashes: dict[str, str]
    package_versions: dict[str, str]
    git_head: str
    runs: tuple[CampaignRun, ...]

    @model_validator(mode="after")
    def check_schedule(self) -> ProfileCampaignPlan:
        expected = {
            (seed, cpus, role) for seed in range(self.repeats) for cpus, role in POINTS
        }
        actual = {(run.seed, run.cpus, run.role) for run in self.runs}
        if actual != expected or len(self.runs) != len(expected):
            raise ValueError(
                "campaign must contain every predeclared point for each seed once"
            )
        if len({run.run_id for run in self.runs}) != len(self.runs):
            raise ValueError("campaign run IDs must be unique")
        if any(self.telemetry_cpu in run.cpus for run in self.runs):
            raise ValueError("telemetry CPU must be outside all training masks")
        return self


def measurement_source_paths(timing_mode: str) -> tuple[str, ...]:
    paths = (
        "cli/profile_training.py",
        "cli/profile_campaign.py",
        "experiments/training_measurement.py",
        "experiments/profile_campaign.py",
        "experiments/gpu_telemetry.py",
    )
    if timing_mode == "legacy_utc":
        return paths
    if timing_mode in SHARED_TIMING_MODES:
        return (*paths, "experiments/clock_measurement.py")
    raise ValueError("unsupported measurement timing mode")


def source_hashes(timing_mode: str = RAW_TIMING_MODE) -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    return {
        path: hashlib.sha256((root / path).read_bytes()).hexdigest()
        for path in measurement_source_paths(timing_mode)
    }


def package_versions() -> dict[str, str]:
    versions = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata["Name"]
        if name:
            versions[name.lower().replace("_", "-")] = distribution.version
    return dict(sorted(versions.items()))


def build_campaign_plan(
    campaign_id: str,
    data_root: Path,
    git_head: str,
    *,
    repeats: int = 3,
    order_seed: int = 1729,
) -> ProfileCampaignPlan:
    """Shuffle CPU settings within each paired seed block; never inspect rates."""
    rng = random.Random(order_seed)
    runs = []
    for seed in range(repeats):
        points = list(POINTS)
        rng.shuffle(points)
        for cpus, role in points:
            runs.append(
                CampaignRun(
                    run_id=f"{campaign_id}-seed{seed}-cpu{len(cpus)}",
                    seed=seed,
                    role=role,
                    cpus=cpus,
                )
            )
    return ProfileCampaignPlan(
        campaign_id=campaign_id,
        timing_mode="monotonic_raw_ns_v1",
        data_root=str(data_root.resolve()),
        repeats=repeats,
        order_seed=order_seed,
        source_hashes=source_hashes(),
        package_versions=package_versions(),
        git_head=git_head,
        runs=tuple(runs),
    )


def training_command(
    python: str,
    plan: ProfileCampaignPlan,
    run: CampaignRun,
    output: Path,
) -> list[str]:
    return [
        python,
        "-m",
        "flexfrag.cli.profile_training",
        "--run-id",
        run.run_id,
        "--cpus",
        ",".join(map(str, run.cpus)),
        "--seed",
        str(run.seed),
        "--batch-size",
        str(plan.batch_size),
        "--workers",
        str(plan.workers),
        "--warmup-steps",
        str(plan.warmup_steps),
        "--measured-steps",
        str(plan.measured_steps),
        "--minimum-elapsed-s",
        str(plan.minimum_elapsed_s),
        "--data-root",
        plan.data_root,
        "--output",
        str(output),
    ]


def verify_campaign_report(
    plan: ProfileCampaignPlan,
    run: CampaignRun,
    raw: Mapping[str, Any],
) -> tuple[object, ...]:
    if plan.timing_mode in SHARED_TIMING_MODES:
        if raw["clock_context"]["timing_mode"] != plan.timing_mode:
            raise ValueError("profile clock does not match the predeclared plan")
        verify_window_timing(raw)
    measured = TrainingWindowMeasurement.model_validate(raw["measurement"])
    if (
        raw["run_id"] != run.run_id
        or tuple(raw["environment"]["selected_cpu_affinity"]) != run.cpus
        or raw["settings"]["seed"] != run.seed
        or raw["settings"]["data_loader_workers"] != plan.workers
        or raw["settings"]["precision"] != "fp32"
        or measured.batch_size != plan.batch_size
        or measured.warmup_steps != plan.warmup_steps
        or measured.measured_steps != plan.measured_steps
        or measured.minimum_elapsed_s != plan.minimum_elapsed_s
        or measured.elapsed_s < plan.minimum_elapsed_s
        or measured.processed_samples != plan.measured_steps * plan.batch_size
        or not math.isclose(
            measured.throughput_steps_per_second,
            plan.measured_steps / measured.elapsed_s,
            rel_tol=1e-9,
        )
        or not math.isclose(
            measured.throughput_samples_per_second,
            measured.processed_samples / measured.elapsed_s,
            rel_tol=1e-9,
        )
        or raw["environment"]["git_head"] != plan.git_head
        or raw["environment"]["git_status"] != ""
        or raw["environment"]["profiler_sha256"]
        != plan.source_hashes["cli/profile_training.py"]
        or len(raw["measurement_bounds_utc"]) != 2
    ):
        raise ValueError("profile report does not match the predeclared plan")
    return tuple(
        raw["environment"][field]
        for field in (
            "python",
            "torch",
            "torchvision",
            "cuda_runtime",
            "cudnn",
            "gpu_name",
            "gpu_total_memory_bytes",
        )
    )
