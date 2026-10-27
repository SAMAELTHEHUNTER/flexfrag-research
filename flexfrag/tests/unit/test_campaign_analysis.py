import json
from pathlib import Path
from typing import Any

import pytest

from flexfrag.cli.analyze_profile_campaign import main
from flexfrag.experiments.campaign_analysis import (
    analyze_campaign,
    describe,
    digest,
    evaluate_holdout,
)
from flexfrag.experiments.profile_campaign import build_campaign_plan, source_hashes


def write(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data))


def fixture_campaign(tmp_path: Path) -> Path:
    root = tmp_path / "campaign"
    root.mkdir()
    for directory in ("profiles", "telemetry", "logs"):
        (root / directory).mkdir()
    p = build_campaign_plan("test-campaign", tmp_path / "dataset", "head", repeats=2)
    p = p.model_copy(
        update={
            "timing_mode": "legacy_utc",
            "source_hashes": source_hashes("legacy_utc"),
        }
    )
    (root / "plan.json").write_text(p.model_dump_json())
    entries = []
    sample = {
        "query_started_utc": "2026-10-26T00:00:10+00:00",
        "query_ended_utc": "2026-10-26T00:00:11+00:00",
        "returncode": 0,
        "values": {
            "index": "0",
            "name": "GPU",
            "temperature.gpu": "60",
            "clocks.sm": "2000",
            "power.draw": "N/A",
            "utilization.gpu": "99",
        },
    }
    write(root / "telemetry-preflight.json", sample)
    for run in p.runs:
        raw = {
            "run_id": run.run_id,
            "workload": "torchvision-resnet18-cifar10-train-fp32",
            "mean_measured_training_loss": 1.0,
            "measurement_bounds_utc": [
                "2026-10-26T00:00:00+00:00",
                "2026-10-26T00:01:40+00:00",
            ],
            "measurement": {
                "warmup_steps": p.warmup_steps,
                "measured_steps": p.measured_steps,
                "batch_size": p.batch_size,
                "processed_samples": 160000,
                "minimum_elapsed_s": p.minimum_elapsed_s,
                "elapsed_s": 100,
                "throughput_steps_per_second": 50,
                "throughput_samples_per_second": 1600,
                "goodput_samples_per_second": None,
            },
            "settings": {
                "seed": run.seed,
                "data_loader_workers": p.workers,
                "precision": "fp32",
                "data_root": p.data_root,
                "batch_size": 32,
                "persistent_workers": True,
                "prefetch_factor": 2,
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
            },
            "environment": {
                "selected_cpu_affinity": list(run.cpus),
                "git_head": "head",
                "git_status": "",
                "profiler_sha256": p.source_hashes["cli/profile_training.py"],
                "python": "3.10.14",
                "torch": "test",
                "torchvision": "test",
                "cuda_runtime": "test",
                "cudnn": "test",
                "gpu_name": "GPU",
                "gpu_total_memory_bytes": 1,
            },
        }
        path = root / "profiles" / f"{run.run_id}.json"
        write(path, raw)
        (root / "telemetry" / f"{run.run_id}.jsonl").write_text(
            json.dumps(sample) + "\n"
        )
        (root / "logs" / f"{run.run_id}.log").write_text("completed")
        entries.append(
            {"run_id": run.run_id, "role": run.role, "profile_sha256": digest(path)}
        )
    write(
        root / "execution.json",
        {
            "status": "completed",
            "active_run": None,
            "plan_sha256": digest(root / "plan.json"),
            "completed_runs": entries,
        },
    )
    return root


def mutate_profile(root: Path, field: str, value: Any) -> None:
    state = json.loads((root / "execution.json").read_text())
    path = root / "profiles" / f"{state['completed_runs'][0]['run_id']}.json"
    raw = json.loads(path.read_text())
    if field == "bounds":
        raw["measurement_bounds_utc"][1] = value
    else:
        raw["settings"][field] = value
    write(path, raw)
    state["completed_runs"][0]["profile_sha256"] = digest(path)
    write(root / "execution.json", state)


def test_audit_and_cli_preserve_unknown_goodput_and_unavailable_power(
    tmp_path: Path,
) -> None:
    root = fixture_campaign(tmp_path)
    report = analyze_campaign(root)
    assert report["warnings"] == []
    assert report["goodput_samples_per_second"] is None
    assert report["runs"][0]["telemetry_sample_summaries"]["power.draw"] is None
    assert report["holdout_validation"]["mape_percent"] == 0
    output = tmp_path / "analysis.json"
    assert main([str(root), "--output", str(output)]) == 0
    assert json.loads(output.read_text()) == report
    with pytest.raises(FileExistsError):
        main([str(root), "--output", str(output)])
    with pytest.raises(ValueError, match="outside"):
        main([str(root), "--output", str(root / "analysis.json")])


@pytest.mark.parametrize(
    "mutation",
    ["plan", "profile", "order", "status", "missing", "source", "telemetry", "gpu"],
)
def test_rejects_broken_provenance_or_missing_evidence(
    tmp_path: Path,
    mutation: str,
) -> None:
    root = fixture_campaign(tmp_path)
    state_path = root / "execution.json"
    state = json.loads(state_path.read_text())
    if mutation == "plan":
        with (root / "plan.json").open("a") as output:
            output.write(" ")
    elif mutation == "profile":
        with next((root / "profiles").glob("*.json")).open("a") as output:
            output.write(" ")
    elif mutation == "order":
        state["completed_runs"].reverse()
    elif mutation == "status":
        state["status"] = "failed"
    elif mutation == "missing":
        next((root / "logs").glob("*.log")).unlink()
    elif mutation == "source":
        plan_path = root / "plan.json"
        p = json.loads(plan_path.read_text())
        p["source_hashes"]["cli/profile_training.py"] = "changed"
        write(plan_path, p)
        state["plan_sha256"] = digest(plan_path)
    else:
        path = next((root / "telemetry").glob("*.jsonl"))
        sample = json.loads(path.read_text())
        if mutation == "gpu":
            sample["values"]["name"] = "other GPU"
        else:
            sample["returncode"] = 1
        path.write_text(json.dumps(sample) + "\n")
    write(state_path, state)
    with pytest.raises(ValueError):
        analyze_campaign(root)


def test_clock_discrepancy_is_retained_without_rewriting_rates(tmp_path: Path) -> None:
    root = fixture_campaign(tmp_path)
    mutate_profile(root, "bounds", "2026-10-26T00:01:35+00:00")
    report = analyze_campaign(root)
    assert len(report["warnings"]) == 1
    assert report["runs"][0]["utc_minus_monotonic_s"] == -5
    assert report["runs"][0]["throughput_steps_per_second"] == 50


def test_rejects_incomparable_controls_even_with_updated_report_hash(
    tmp_path: Path,
) -> None:
    root = fixture_campaign(tmp_path)
    mutate_profile(root, "lr", 0.1)
    with pytest.raises(ValueError):
        analyze_campaign(root)


def test_holdout_rates_never_change_training_predictions() -> None:
    rows = [
        {"role": "training", "cpu_count": cpu, "throughput_steps_per_second": rate}
        for cpu, rate in [(1, 10.0), (1, 14.0), (4, 20.0), (4, 28.0)]
    ]
    holdouts = [
        {
            "role": "holdout",
            "cpu_count": cpu,
            "run_id": str(cpu),
            "seed": 0,
            "throughput_steps_per_second": rate,
        }
        for cpu, rate in [(2, 16.0), (3, 20.0)]
    ]
    result = evaluate_holdout(rows + holdouts)
    assert result["training_anchor_means"] == {"1": 12.0, "4": 24.0}
    assert result["mape_percent"] == pytest.approx(0)
    holdouts[0]["throughput_steps_per_second"] = 1000
    changed = evaluate_holdout(rows + holdouts)
    assert [p["predicted_steps_per_second"] for p in changed["predictions"]] == [16, 20]
    assert changed["mape_percent"] > 0
    assert [
        p["nearest_cpu_baseline_steps_per_second"] for p in changed["predictions"]
    ] == [12, 24]


def test_descriptive_spread_requires_repeats_and_finite_values() -> None:
    assert describe([4])["sample_sd"] is None
    assert describe([2, 4])["sample_sd"] == pytest.approx(2**0.5)
    with pytest.raises(ValueError):
        describe([float("nan")])


def test_backward_utc_query_is_flagged_and_excluded(tmp_path: Path) -> None:
    root = fixture_campaign(tmp_path)
    path = next((root / "telemetry").glob("*.jsonl"))
    sample = json.loads(path.read_text())
    sample["query_started_utc"] = "2026-10-26T00:00:20+00:00"
    sample["query_ended_utc"] = "2026-10-26T00:00:19+00:00"
    with path.open("a") as output:
        output.write(json.dumps(sample) + "\n")
    report = analyze_campaign(root)
    assert len(report["warnings"]) == 1
    row = next(r for r in report["runs"] if r["run_id"] == path.stem)
    assert row["telemetry_measured_samples"] == 1
    assert row["telemetry_total_samples"] == 2
    assert len(row["telemetry_timestamp_anomalies"]) == 1
    assert not row["telemetry_alignment_certified"]


def test_empty_measured_telemetry_is_rejected(tmp_path: Path) -> None:
    root = fixture_campaign(tmp_path)
    path = next((root / "telemetry").glob("*.jsonl"))
    sample = json.loads(path.read_text())
    sample["query_started_utc"] = "2026-10-26T01:00:00+00:00"
    sample["query_ended_utc"] = "2026-10-26T01:00:01+00:00"
    path.write_text(json.dumps(sample) + "\n")
    with pytest.raises(ValueError, match="no fully contained"):
        analyze_campaign(root)


def upgrade_to_shared_clock(root: Path) -> None:
    from flexfrag.experiments.clock_measurement import ClockReading

    def reading(perf: int, utc: int) -> ClockReading:
        return ClockReading(
            perf_counter_ns=perf,
            utc_ns=utc,
            raw_ns=perf,
            read_completed_perf_counter_ns=perf + 100,
        )

    context = {
        "timing_mode": "perf_counter_ns_v1",
        "boot_id": "boot",
        "time_namespace": "time:[test]",
        "implementation": "counter",
        "monotonic": True,
    }
    p = json.loads((root / "plan.json").read_text())
    p["timing_mode"] = "perf_counter_ns_v1"
    p["source_hashes"] = source_hashes()
    write(root / "plan.json", p)
    state = json.loads((root / "execution.json").read_text())
    state["plan_sha256"] = digest(root / "plan.json")
    for entry in state["completed_runs"]:
        path = root / "profiles" / f"{entry['run_id']}.json"
        raw = json.loads(path.read_text())
        # UTC goes backwards across training; perf remains an exact 100 seconds.
        boundaries = [
            reading(1_000_000_000, 100_000_000_000),
            reading(101_000_000_000, 95_000_000_000),
        ]
        raw["clock_context"] = context
        raw["measurement_clock_readings"] = [r.model_dump() for r in boundaries]
        raw["measurement_bounds_utc"] = [r.utc_iso for r in boundaries]
        write(path, raw)
        entry["profile_sha256"] = digest(path)
        telemetry = root / "telemetry" / f"{entry['run_id']}.jsonl"
        sample = json.loads(telemetry.read_text())
        query = [
            reading(11_000_000_000, 110_000_000_000),
            reading(12_000_000_000, 109_000_000_000),
        ]
        sample["clock_context"] = context
        sample["query_clock_readings"] = [r.model_dump() for r in query]
        sample["query_started_utc"], sample["query_ended_utc"] = [
            r.utc_iso for r in query
        ]
        telemetry.write_text(json.dumps(sample) + "\n")
    write(root / "execution.json", state)


def test_shared_monotonic_alignment_survives_backward_utc(tmp_path: Path) -> None:
    root = fixture_campaign(tmp_path)
    upgrade_to_shared_clock(root)
    report = analyze_campaign(root)
    assert all(r["monotonic_alignment_validated"] for r in report["runs"])
    assert all(r["telemetry_measured_samples"] == 1 for r in report["runs"])
    assert all(r["utc_interval_s"] == -5 for r in report["runs"])
    assert all(r["elapsed_s"] == 100 for r in report["runs"])
    assert report["holdout_validation"]["mape_percent"] == 0


@pytest.mark.parametrize("field", ["boot_id", "time_namespace"])
def test_shared_alignment_rejects_other_clock_domain(
    tmp_path: Path, field: str
) -> None:
    root = fixture_campaign(tmp_path)
    upgrade_to_shared_clock(root)
    path = next((root / "telemetry").glob("*.jsonl"))
    sample = json.loads(path.read_text())
    sample["clock_context"][field] = "another"
    path.write_text(json.dumps(sample) + "\n")
    with pytest.raises(ValueError, match="contexts differ"):
        analyze_campaign(root)


def test_new_plan_requires_monotonic_metadata_and_never_falls_back_to_utc(
    tmp_path: Path,
) -> None:
    root = fixture_campaign(tmp_path)
    upgrade_to_shared_clock(root)
    path = next((root / "telemetry").glob("*.jsonl"))
    sample = json.loads(path.read_text())
    del sample["query_clock_readings"]
    path.write_text(json.dumps(sample) + "\n")
    with pytest.raises(KeyError):
        analyze_campaign(root)


def test_monotonic_elapsed_corruption_is_rejected_even_after_rehash(
    tmp_path: Path,
) -> None:
    root = fixture_campaign(tmp_path)
    upgrade_to_shared_clock(root)
    state = json.loads((root / "execution.json").read_text())
    entry = state["completed_runs"][0]
    path = root / "profiles" / f"{entry['run_id']}.json"
    raw = json.loads(path.read_text())
    raw["measurement_clock_readings"][1]["perf_counter_ns"] -= 1_000_000
    write(path, raw)
    entry["profile_sha256"] = digest(path)
    write(root / "execution.json", state)
    with pytest.raises(ValueError, match="elapsed"):
        analyze_campaign(root)


def test_valid_utc_does_not_override_monotonic_outside_window(tmp_path: Path) -> None:
    root = fixture_campaign(tmp_path)
    upgrade_to_shared_clock(root)
    path = next((root / "telemetry").glob("*.jsonl"))
    sample = json.loads(path.read_text())
    for index, reading in enumerate(sample["query_clock_readings"]):
        reading["perf_counter_ns"] = (201 + index) * 1_000_000_000
        reading["read_completed_perf_counter_ns"] = reading["perf_counter_ns"] + 100
    path.write_text(json.dumps(sample) + "\n")
    with pytest.raises(ValueError, match="no fully contained"):
        analyze_campaign(root)


def test_raw_campaign_scores_original_rates_despite_adjusted_clock_drift(
    tmp_path: Path,
) -> None:
    root = fixture_campaign(tmp_path)
    upgrade_to_shared_clock(root)
    plan = json.loads((root / "plan.json").read_text())
    plan["timing_mode"] = "monotonic_raw_ns_v1"
    write(root / "plan.json", plan)
    state = json.loads((root / "execution.json").read_text())
    state["plan_sha256"] = digest(root / "plan.json")
    for entry in state["completed_runs"]:
        path = root / "profiles" / f"{entry['run_id']}.json"
        raw = json.loads(path.read_text())
        raw["clock_context"]["timing_mode"] = "monotonic_raw_ns_v1"
        raw["clock_context"]["implementation"] = "clock_gettime(CLOCK_MONOTONIC_RAW)"
        for reading in raw["measurement_clock_readings"]:
            reading["read_completed_raw_ns"] = reading["raw_ns"] + 100
            reading["perf_counter_ns"] = int(reading["raw_ns"] * 1.002)
            reading["read_completed_perf_counter_ns"] = reading["perf_counter_ns"] + 100
        write(path, raw)
        entry["profile_sha256"] = digest(path)
        telemetry = root / "telemetry" / f"{entry['run_id']}.jsonl"
        sample = json.loads(telemetry.read_text())
        sample["clock_context"] = raw["clock_context"]
        for reading in sample["query_clock_readings"]:
            reading["read_completed_raw_ns"] = reading["raw_ns"] + 100
        telemetry.write_text(json.dumps(sample) + "\n")
    write(root / "execution.json", state)
    report = analyze_campaign(root)
    assert report["holdout_validation"]["mape_percent"] == 0
    assert all(r["elapsed_s"] == 100 for r in report["runs"])
    assert all(
        r["telemetry_alignment_method"] == "monotonic_raw_ns_v1" for r in report["runs"]
    )
    assert all(
        r["clock_comparison"]["perf_elapsed_s"] == pytest.approx(100.2)
        for r in report["runs"]
    )
