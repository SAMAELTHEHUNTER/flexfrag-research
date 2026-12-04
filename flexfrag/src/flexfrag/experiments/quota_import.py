"""Import the reviewed quota-001 archive without changing its experimental split."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, Literal

import yaml  # type: ignore[import-untyped]
from pydantic import Field, model_validator

from flexfrag.contracts import ContractModel, Identifier
from flexfrag.experiments.fixed_work_profiles import FixedWorkObservation
from flexfrag.experiments.quota_archive_audit import audit_quota_archive, require
from flexfrag.experiments.scenario import ExperimentScenario


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


class QuotaRecord(ContractModel):
    observation_id: Identifier
    configuration_id: Identifier
    role: Literal["training", "holdout"]
    seed: int = Field(ge=0, le=2)
    cpu_quota_millicores: Literal[1000, 2000, 3000, 4000]
    throughput_steps_per_second: float = Field(gt=0, allow_inf_nan=False)
    elapsed_raw_s: float = Field(ge=30, allow_inf_nan=False)
    profile_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    learning_goodput_samples_per_second: None = None

    @model_validator(mode="after")
    def fixed_partition(self) -> QuotaRecord:
        quota = self.cpu_quota_millicores
        expected = "training" if quota in (1000, 4000) else "holdout"
        if self.role != expected:
            raise ValueError("quota-001 training/holdout roles cannot be reassigned")
        if self.configuration_id != f"quota-{quota}m-memory-4096MiB":
            raise ValueError("configuration ID disagrees with the resource budget")
        return self


class QuotaCatalog(ContractModel):
    campaign_id: Literal["rtx4050-cpu-quota-campaign-001"]
    archive_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    measurement_git_head: str
    measurement_clock_context: dict[str, Any]
    domain: dict[str, Any]
    domain_sha256: str
    source_hashes: dict[str, str]
    source_bytes_verified: Literal[True]
    physical_time_accuracy_certified: Literal[False] = False
    thermal_stationarity_certified: Literal[False] = False
    records: tuple[QuotaRecord, ...]

    @model_validator(mode="after")
    def complete_partition(self) -> QuotaCatalog:
        if canonical_sha256(self.domain) != self.domain_sha256:
            raise ValueError("measurement domain digest mismatch")
        pairs = {(r.seed, r.cpu_quota_millicores) for r in self.records}
        if len(self.records) != 12 or pairs != {
            (seed, quota) for seed in range(3) for quota in (1000, 2000, 3000, 4000)
        }:
            raise ValueError("catalog requires all twelve quota-001 observations")
        if len({r.observation_id for r in self.records}) != 12:
            raise ValueError("duplicate observation IDs")
        return self

    def training_profiles(self, job_id: str) -> tuple[FixedWorkObservation, ...]:
        return tuple(
            FixedWorkObservation(
                observation_id=r.observation_id,
                configuration_id=r.configuration_id,
                job_id=job_id,
                throughput_steps_per_second=r.throughput_steps_per_second,
                source=f"archive-sha256:{self.archive_sha256}/profile-sha256:{r.profile_sha256}",
            )
            for r in self.records
            if r.role == "training"
        )


def load_quota_catalog(
    archive: Path, measurement_source_root: Path
) -> tuple[QuotaCatalog, dict[str, Any]]:
    report = audit_quota_archive(archive)
    source_hashes = {
        **report["source_hashes"],
        "experiments/gpu_telemetry.py": report["telemetry_source_sha256"],
    }
    # The auditor checks this exact source allowlist; never follow archive paths.
    for relative, expected in source_hashes.items():
        actual = hashlib.sha256(
            (measurement_source_root / relative).read_bytes()
        ).hexdigest()
        require(actual == expected, "measurement source bytes mismatch: " + relative)
    records = tuple(
        QuotaRecord(
            observation_id=r["run_id"],
            configuration_id=f"quota-{r['quota'] * 1000}m-memory-4096MiB",
            role=r["role"],
            seed=r["seed"],
            cpu_quota_millicores=r["quota"] * 1000,
            throughput_steps_per_second=r["throughput"],
            elapsed_raw_s=r["elapsed_raw_s"],
            profile_sha256=r["profile_sha256"],
        )
        for r in report["runs"]
    )
    catalog = QuotaCatalog(
        campaign_id=report["campaign_id"],
        archive_sha256=report["archive_sha256"],
        measurement_git_head=report["git_head"],
        measurement_clock_context=report["clock_context"],
        domain=report["domain"],
        domain_sha256=canonical_sha256(report["domain"]),
        source_hashes=source_hashes,
        source_bytes_verified=True,
        records=records,
    )
    report["source_bytes_verified"] = True
    report["limits"][0] = (
        "six measurement/telemetry source files verified against local bytes"
    )
    report["physical_time_accuracy_certified"] = False
    report["thermal_stationarity_certified"] = False
    return catalog, report


def calibration_scenario(catalog: QuotaCatalog) -> ExperimentScenario:
    """One full-GPU job; a calibration illustration, not scheduler validation."""
    profiles = catalog.training_profiles("quota-calibration-job")
    configs: list[dict[str, Any]] = []
    for quota in (1000, 4000):
        config_id = f"quota-{quota}m-memory-4096MiB"
        rate = mean(
            p.throughput_steps_per_second
            for p in profiles
            if p.configuration_id == config_id
        )
        configs.append(
            dict(
                configuration_id=config_id,
                gpu_type="rtx4050-laptop",
                replicas=1,
                gpu_milli_per_replica=1000,
                cpu_millicores_per_replica=quota,
                memory_mib_per_replica=4096,
                global_batch_size=32,
                local_batch_size=32,
                predicted_throughput_steps_per_second=rate,
                predicted_goodput_samples_per_second=None,
                attributes={
                    "measurement_domain_sha256": catalog.domain_sha256,
                    "measurement_archive_sha256": catalog.archive_sha256,
                    "cpu_control": "aggregate cgroup quota on fixed affinity 0,2,4,6",
                    "memory_control": "host memory cap, not measured memory demand",
                },
            )
        )
    horizon = (
        math.ceil(
            5000 / min(c["predicted_throughput_steps_per_second"] for c in configs)
        )
        + 1
    )
    return ExperimentScenario.model_validate(
        dict(
            scenario_id="quota-001-calibration-solo",
            initial_state=dict(
                evaluation_mode="fixed_work",
                cluster=dict(
                    cluster_id="calibration-budget-envelope",
                    nodes=[
                        dict(
                            node_id="solo",
                            cpu_millicores=4000,
                            memory_mib=4096,
                            gpus=[
                                dict(
                                    device_id="gpu-0",
                                    gpu_type="rtx4050-laptop",
                                    memory_mib=catalog.domain["gpu_total_memory_bytes"]
                                    // 1048576,
                                )
                            ],
                        )
                    ],
                ),
            ),
            submissions=[
                dict(
                    event_id="submit",
                    timestamp_s=0,
                    sequence=0,
                    job=dict(
                        job_id="quota-calibration-job",
                        application=catalog.domain["workload"],
                        submission_time_s=0,
                        total_steps=5000,
                        preserve_effective_batch=True,
                        configurations=configs,
                    ),
                )
            ],
            fixed_work_profiles=[p.model_dump(mode="json") for p in profiles],
            demands=[
                dict(
                    demand_id="calibration-only-demand",
                    weight=1,
                    configurations=[configs[1]],
                )
            ],
            horizon_s=horizon,
            objective_parameters=dict(
                evaluation_mode="fixed_work",
                horizon_s=horizon,
                fixed_work_reference_samples_per_second=32
                * configs[1]["predicted_throughput_steps_per_second"],
                fragmentation_reference_gpu_milli=1000,
                transition_reference_s=1,
                fragmentation_weight=0,
                transition_weight=0,
            ),
        )
    )


def import_quota_archive(
    archive: Path, output: Path, source_root: Path
) -> QuotaCatalog:
    # Validate everything before creating output. An existing output is never reused.
    if output.exists():
        raise FileExistsError(output)
    catalog, report = load_quota_catalog(archive, source_root)
    scenario = calibration_scenario(catalog)
    profiles = catalog.training_profiles("quota-calibration-job")
    payloads = {
        "catalog.json": catalog.model_dump_json(indent=2) + "\n",
        "audit-report.json": json.dumps(report, indent=2, allow_nan=False) + "\n",
        "training-profiles.jsonl": "".join(
            p.model_dump_json() + "\n" for p in profiles
        ),
        # Explicit role records cannot be loaded as FixedWorkObservation.
        "holdout-profiles.jsonl": "".join(
            r.model_dump_json() + "\n" for r in catalog.records if r.role == "holdout"
        ),
        "calibration-solo.yaml": "# Calibration demonstration only.\n"
        + yaml.safe_dump(scenario.model_dump(mode="json"), sort_keys=False),
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, contents in payloads.items():
        (output / name).write_text(contents)
    status = dict(
        success=True,
        archive_sha256=catalog.archive_sha256,
        training_records=len(profiles),
        holdout_records=6,
        importer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        auditor_sha256=hashlib.sha256(
            Path(__file__).with_name("quota_archive_audit.py").read_bytes()
        ).hexdigest(),
        output_sha256={
            name: hashlib.sha256(contents.encode()).hexdigest()
            for name, contents in payloads.items()
        },
    )
    (output / "import-status.json").write_text(json.dumps(status, indent=2) + "\n")
    return catalog
