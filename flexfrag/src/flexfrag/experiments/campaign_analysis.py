"""Offline audit of affinity campaigns; never invent goodput or CPU quotas."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from flexfrag.experiments.clock_measurement import (
    SHARED_TIMING_MODES,
    compare_clocks,
    query_inside_window,
    verify_window_timing,
)
from flexfrag.experiments.gpu_telemetry import telemetry_readable
from flexfrag.experiments.profile_campaign import (
    ProfileCampaignPlan,
    measurement_source_paths,
    verify_campaign_report,
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timestamp(value: str) -> datetime:
    result = datetime.fromisoformat(value)
    if result.utcoffset() is None:
        raise ValueError("timestamps must include a timezone")
    return result


def describe(values: list[float]) -> dict[str, Any]:
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("a nonempty finite sample is required")
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else None
    return {
        "count": len(values),
        "mean": mean,
        "sample_sd": sd,
        "min": min(values),
        "max": max(values),
        "cv_percent": 100 * sd / mean if sd is not None and mean else None,
    }


def evaluate_holdout(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Pool only endpoint training repeats; score every intermediate repeat.

    This uses the same linear interpolation rule as CpuProfileModel but retains
    the affinity domain and unavailable goodput. It does not create synthetic
    ConfigurationObservations, millicore quotas or scheduler configurations.
    """
    anchors: dict[int, list[float]] = defaultdict(list)
    for row in records:
        if row["role"] == "training":
            anchors[row["cpu_count"]].append(row["throughput_steps_per_second"])
    if set(anchors) != {1, 4}:
        raise ValueError("expected training affinity counts 1 and 4")
    means = {count: statistics.mean(values) for count, values in anchors.items()}
    predictions = []
    for row in records:
        if row["role"] != "holdout":
            continue
        cpu = row["cpu_count"]
        if cpu not in (2, 3):
            raise ValueError("holdout affinity must be 2 or 3 CPUs")
        weight = (cpu - 1) / 3
        predicted = (1 - weight) * means[1] + weight * means[4]
        baseline = means[1 if cpu == 2 else 4]
        observed = row["throughput_steps_per_second"]
        if not math.isfinite(observed) or observed <= 0:
            raise ValueError("holdout throughput must be positive and finite")
        predictions.append(
            {
                "run_id": row["run_id"],
                "seed": row["seed"],
                "cpu_count": cpu,
                "observed_steps_per_second": observed,
                "predicted_steps_per_second": predicted,
                "nearest_cpu_baseline_steps_per_second": baseline,
                "signed_error_steps_per_second": predicted - observed,
                "absolute_error_steps_per_second": abs(predicted - observed),
                "absolute_percentage_error": 100 * abs(predicted - observed) / observed,
                "baseline_absolute_error_steps_per_second": abs(baseline - observed),
                "baseline_absolute_percentage_error": (
                    100 * abs(baseline - observed) / observed
                ),
            }
        )
    if not predictions:
        raise ValueError("holdout observations cannot be empty")
    return {
        "training_anchor_means": {str(k): v for k, v in sorted(means.items())},
        "predictions": predictions,
        "mae_steps_per_second": statistics.mean(
            p["absolute_error_steps_per_second"] for p in predictions
        ),
        "mape_percent": statistics.mean(
            p["absolute_percentage_error"] for p in predictions
        ),
        "nearest_cpu_baseline_mae_steps_per_second": statistics.mean(
            p["baseline_absolute_error_steps_per_second"] for p in predictions
        ),
        "nearest_cpu_baseline_mape_percent": statistics.mean(
            p["baseline_absolute_percentage_error"] for p in predictions
        ),
    }


def analyze_campaign(root: Path, source_root: Path | None = None) -> dict[str, Any]:
    """Verify archived evidence without requiring the collection environment.

    Source root is the archived flexfrag package directory (containing cli/ and
    experiments/), not the repository root. Default: current installed source.
    UTC/monotonic differences are diagnostics, never used to rewrite rates.
    """
    plan = ProfileCampaignPlan.model_validate_json((root / "plan.json").read_text())
    state = json.loads((root / "execution.json").read_text())
    if state["status"] != "completed" or state.get("active_run") is not None:
        raise ValueError("analysis requires a completed campaign")
    if state["plan_sha256"] != digest(root / "plan.json"):
        raise ValueError("plan hash mismatch")
    entries = state["completed_runs"]
    if [r["run_id"] for r in entries] != [r.run_id for r in plan.runs]:
        raise ValueError("execution must match the complete planned order")
    measurement_root = source_root or Path(__file__).resolve().parents[1]
    expected_sources = {
        name: digest(measurement_root / name)
        for name in measurement_source_paths(plan.timing_mode)
    }
    if plan.source_hashes != expected_sources:
        raise ValueError("measurement source hashes mismatch; supply archived source")
    expected_names = {r.run_id for r in plan.runs}
    for directory, suffix in (
        ("profiles", ".json"),
        ("telemetry", ".jsonl"),
        ("logs", ".log"),
    ):
        if {p.stem for p in (root / directory).glob(f"*{suffix}")} != expected_names:
            raise ValueError(f"missing or unexpected files in {directory}")
    manifest = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        manifest[str(path.relative_to(root))] = digest(path)
    preflight = json.loads((root / "telemetry-preflight.json").read_text())
    if preflight.get("returncode") != 0 or not telemetry_readable(preflight):
        raise ValueError("invalid telemetry preflight")
    records = []
    runtime_reference = controls_reference = None
    warnings = []
    for order, (run, entry) in enumerate(zip(plan.runs, entries, strict=True), 1):
        profile = root / "profiles" / f"{run.run_id}.json"
        if entry["role"] != run.role or entry["profile_sha256"] != digest(profile):
            raise ValueError("profile hash or execution role mismatch")
        raw = json.loads(profile.read_text())
        runtime = verify_campaign_report(plan, run, raw)
        controls = dict(raw["settings"])
        controls.pop("seed")
        if runtime_reference is None:
            runtime_reference, controls_reference = runtime, controls
        if runtime != runtime_reference or controls != controls_reference:
            raise ValueError("runtime or fixed settings changed between runs")
        if (
            raw["workload"] != "torchvision-resnet18-cifar10-train-fp32"
            or raw["measurement"]["goodput_samples_per_second"] is not None
        ):
            raise ValueError("expected throughput-only ResNet18 campaign")
        expected_controls = {
            "batch_size": plan.batch_size,
            "persistent_workers": bool(plan.workers),
            "prefetch_factor": 2 if plan.workers else None,
            "torch_threads": 1,
            "torch_interop_threads": 1,
            "tf32": False,
            "cudnn_benchmark": False,
            "cudnn_deterministic": True,
            "optimizer": "SGD",
            "lr": 0.01,
            "momentum": 0.9,
            "pretrained_weights": None,
            "dataset_size": 50000,
        }
        if any(controls.get(k) != v for k, v in expected_controls.items()):
            raise ValueError("fixed controls differ from the collection protocol")
        if controls["data_root"] != plan.data_root:
            raise ValueError("dataset path does not match plan")
        if not math.isfinite(float(raw["mean_measured_training_loss"])):
            raise ValueError("nonfinite loss")
        start, end = map(timestamp, raw["measurement_bounds_utc"])
        wall = (end - start).total_seconds()
        elapsed = float(raw["measurement"]["elapsed_s"])
        monotonic_mode = plan.timing_mode in SHARED_TIMING_MODES
        clock_comparison = None
        if monotonic_mode:
            clock_comparison = compare_clocks(verify_window_timing(raw))
            if clock_comparison["raw_discrepancy_intervals"]:
                warnings.append(f"{run.run_id}: RAW/performance counter discrepancy")
        elif wall <= 0:
            raise ValueError("legacy UTC measurement bounds are not ordered")
        delta = wall - elapsed
        # A diagnostic threshold, not a prespecified experimental acceptance rule.
        timing_warning = abs(delta) > max(0.1, 0.01 * elapsed)
        if timing_warning:
            warnings.append(f"{run.run_id}: UTC/monotonic interval discrepancy")
        samples = [
            json.loads(line)
            for line in (root / "telemetry" / f"{run.run_id}.jsonl")
            .read_text()
            .splitlines()
        ]
        measured = []
        previous_end = None
        previous_query_end_ns = None
        timestamp_anomalies = []
        for sample in samples:
            if sample.get("returncode") != 0 or not telemetry_readable(sample):
                raise ValueError("invalid telemetry query")
            query_start = timestamp(sample["query_started_utc"])
            query_end = timestamp(sample["query_ended_utc"])
            reversed_query = query_end < query_start
            if reversed_query or (
                previous_end is not None and query_start < previous_end
            ):
                timestamp_anomalies.append(
                    {
                        "query_started_utc": sample["query_started_utc"],
                        "query_ended_utc": sample["query_ended_utc"],
                        "query_utc_duration_s": (
                            query_end - query_start
                        ).total_seconds(),
                    }
                )
            previous_end = query_end
            if (
                sample["values"]["index"] != "0"
                or sample["values"]["name"] != raw["environment"]["gpu_name"]
            ):
                raise ValueError("telemetry GPU identity mismatch")
            if monotonic_mode:
                inside, previous_query_end_ns = query_inside_window(
                    sample, raw, previous_query_end_ns
                )
            else:
                inside = (
                    not reversed_query and start <= query_start and query_end <= end
                )
            if inside:
                measured.append(sample)
        if timestamp_anomalies:
            warnings.append(f"{run.run_id}: backward UTC telemetry timestamps")
        if not measured:
            raise ValueError("no fully contained measured-window telemetry samples")
        telemetry = {}
        for field in ("temperature.gpu", "clocks.sm", "power.draw", "utilization.gpu"):
            values = []
            for sample in measured:
                try:
                    value = float(sample["values"][field])
                except (KeyError, ValueError, TypeError):
                    continue
                if math.isfinite(value):
                    values.append(value)
            telemetry[field] = describe(values) if values else None
        records.append(
            {
                "order": order,
                "run_id": run.run_id,
                "seed": run.seed,
                "role": run.role,
                "cpus": list(run.cpus),
                "cpu_count": len(run.cpus),
                "throughput_steps_per_second": raw["measurement"][
                    "throughput_steps_per_second"
                ],
                "elapsed_s": elapsed,
                "utc_interval_s": wall,
                "utc_minus_monotonic_s": delta,
                "timing_alignment_warning": timing_warning,
                "telemetry_timestamp_anomalies": timestamp_anomalies,
                "telemetry_alignment_certified": False,
                "telemetry_alignment_method": (
                    plan.timing_mode if monotonic_mode else "legacy_utc_approximate"
                ),
                "monotonic_alignment_validated": monotonic_mode,
                "clock_comparison": clock_comparison,
                "telemetry_total_samples": len(samples),
                "telemetry_measured_samples": len(measured),
                "telemetry_sample_summaries": telemetry,
            }
        )
    return {
        "schema_version": "0.1",
        "campaign_id": plan.campaign_id,
        "timing_mode": plan.timing_mode,
        "measurement_git_head": plan.git_head,
        "analysis_source_sha256": digest(Path(__file__)),
        "integrity_checks": "passed",
        "warnings": warnings,
        "goodput_samples_per_second": None,
        "cpu_control": "logical CPU affinity; not quota or exclusive reservation",
        "input_sha256": manifest,
        "fixed_settings": controls_reference,
        "runs": records,
        "throughput_by_cpu_count": {
            str(cpu): describe(
                [
                    r["throughput_steps_per_second"]
                    for r in records
                    if r["cpu_count"] == cpu
                ]
            )
            for cpu in (1, 2, 3, 4)
        },
        "holdout_validation": evaluate_holdout(records),
        "limitations": [
            "One workload/GPU/batch; three paired seeds are not independent clusters.",
            "SD/range describe repeats, not calibrated confidence intervals.",
            "Telemetry is sample-weighted; inspect each run's alignment method.",
            "UTC/monotonic discrepancies have unknown cause; no rates corrected.",
            "No proof of stationarity, absence of throttling or host-memory isolation.",
            "Telemetry/log hashes are computed at analysis, not collection.",
            "No holdout tuning, goodput imputation or scheduler integration.",
        ],
    }
