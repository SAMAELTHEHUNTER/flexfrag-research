import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from flexfrag.cli import profile_campaign as cli
from flexfrag.experiments import gpu_telemetry as gpu
from flexfrag.experiments.clock_measurement import ClockReading
from flexfrag.experiments.profile_campaign import (
    POINTS,
    CampaignRun,
    ProfileCampaignPlan,
    build_campaign_plan,
    training_command,
    verify_campaign_report,
)


def fake_clock_context(mode: str = "monotonic_raw_ns_v1") -> dict[str, Any]:
    return {
        "timing_mode": mode,
        "boot_id": "test-boot",
        "time_namespace": "time:[test]",
        "implementation": (
            "clock_gettime(CLOCK_MONOTONIC_RAW)"
            if mode == "monotonic_raw_ns_v1"
            else "test-counter"
        ),
        "monotonic": True,
    }


@pytest.fixture(autouse=True)
def isolated_clock_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu, "clock_context", fake_clock_context)
    monkeypatch.setattr(cli, "clock_context", fake_clock_context)


def plan(tmp_path: Path) -> ProfileCampaignPlan:
    return build_campaign_plan("test-campaign", tmp_path / "dataset", "head")


def raw_report(p: ProfileCampaignPlan, run: CampaignRun) -> dict[str, Any]:
    readings = [
        ClockReading(
            perf_counter_ns=t,
            utc_ns=t,
            raw_ns=t,
            read_completed_perf_counter_ns=t + 1,
            read_completed_raw_ns=t + 1,
        )
        for t in (1_000_000_000, 101_000_000_000)
    ]
    return {
        "run_id": run.run_id,
        "clock_context": fake_clock_context(),
        "measurement_clock_readings": [r.model_dump() for r in readings],
        "measurement_bounds_utc": [r.utc_iso for r in readings],
        "measurement": {
            "warmup_steps": p.warmup_steps,
            "measured_steps": p.measured_steps,
            "batch_size": p.batch_size,
            "processed_samples": p.measured_steps * p.batch_size,
            "minimum_elapsed_s": p.minimum_elapsed_s,
            "elapsed_s": 100,
            "throughput_steps_per_second": p.measured_steps / 100,
            "throughput_samples_per_second": p.measured_steps * p.batch_size / 100,
        },
        "settings": {
            "seed": run.seed,
            "data_loader_workers": p.workers,
            "precision": "fp32",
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
            "gpu_name": "test",
            "gpu_total_memory_bytes": 1,
        },
    }


def test_plan_has_fixed_roles_and_paired_seed_blocks(tmp_path: Path) -> None:
    p = plan(tmp_path)
    assert len(p.runs) == 12
    assert len({run.run_id for run in p.runs}) == 12
    assert p.runs == plan(tmp_path).runs
    for seed in range(3):
        block = p.runs[seed * 4 : (seed + 1) * 4]
        assert {run.seed for run in block} == {seed}
        assert {(run.cpus, run.role) for run in block} == set(POINTS)
    assert Counter(run.role for run in p.runs) == {"training": 6, "holdout": 6}
    other = build_campaign_plan("test-campaign", tmp_path, "head", order_seed=42)
    assert p.runs != other.runs
    assert ProfileCampaignPlan.model_validate_json(p.model_dump_json()) == p


@pytest.mark.parametrize("identifier", ["", "../bad", "with spaces"])
def test_plan_rejects_nonportable_ids(tmp_path: Path, identifier: str) -> None:
    with pytest.raises(ValueError):
        build_campaign_plan(identifier, tmp_path, "head")


@pytest.mark.parametrize("change", ["missing", "duplicate", "role", "telemetry"])
def test_plan_rejects_invalid_splits_or_masks(tmp_path: Path, change: str) -> None:
    data = plan(tmp_path).model_dump()
    if change == "missing":
        data["runs"] = data["runs"][:-1]
    elif change == "duplicate":
        data["runs"] = (*data["runs"][:-1], data["runs"][0])
    elif change == "role":
        data["runs"][0]["role"] = (
            "holdout" if data["runs"][0]["role"] == "training" else "training"
        )
    else:
        data["telemetry_cpu"] = 0
    with pytest.raises(ValueError):
        ProfileCampaignPlan.model_validate(data)


def test_training_command_keeps_settings_fixed_and_does_not_download(
    tmp_path: Path,
) -> None:
    p = plan(tmp_path)
    for run in p.runs:
        command = training_command("python", p, run, tmp_path / "report.json")
        assert command[command.index("--measured-steps") + 1] == "5000"
        assert command[command.index("--warmup-steps") + 1] == "500"
        assert command[command.index("--cpus") + 1] == ",".join(map(str, run.cpus))
        assert "--download" not in command


@pytest.mark.parametrize(
    "field",
    [
        "measured_steps",
        "batch_size",
        "processed_samples",
        "throughput_steps_per_second",
    ],
)
def test_report_rejects_wrong_counts_or_arithmetic(tmp_path: Path, field: str) -> None:
    p = plan(tmp_path)
    raw = raw_report(p, p.runs[0])
    verify_campaign_report(p, p.runs[0], raw)
    raw["measurement"][field] += 1
    with pytest.raises(ValueError, match="does not match"):
        verify_campaign_report(p, p.runs[0], raw)


@pytest.mark.parametrize(
    "field", ["git_head", "git_status", "profiler_sha256", "selected_cpu_affinity"]
)
def test_report_rejects_source_or_affinity_mismatch(tmp_path: Path, field: str) -> None:
    p = plan(tmp_path)
    raw = raw_report(p, p.runs[0])
    raw["environment"][field] = [] if field == "selected_cpu_affinity" else "changed"
    with pytest.raises(ValueError, match="does not match"):
        verify_campaign_report(p, p.runs[0], raw)


def test_environment_guard_checks_revision_and_available_cpus(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    p = plan(tmp_path)
    monkeypatch.setattr(
        cli, "command_output", lambda command: "head" if "HEAD" in command else ""
    )
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 2, 4, 6, 14})
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    cli.check_campaign_environment(p)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0})
    with pytest.raises(ValueError, match="CPU IDs"):
        cli.check_campaign_environment(p)


def test_environment_guard_rejects_changed_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p = plan(tmp_path)
    monkeypatch.setattr(cli, "source_hashes", lambda: {})
    with pytest.raises(ValueError, match="source changed"):
        cli.check_campaign_environment(p)


def test_environment_guard_rejects_package_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    p = plan(tmp_path)
    monkeypatch.setattr(
        cli, "command_output", lambda command: "head" if "HEAD" in command else ""
    )
    monkeypatch.setattr(cli, "package_versions", lambda: {})
    with pytest.raises(ValueError, match="package versions changed"):
        cli.check_campaign_environment(p)


def test_telemetry_query_preserves_unsupported_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def completed(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            command, 0, "0, RTX 4050, 55, N/A, 2100, 99\n", ""
        )

    monkeypatch.setattr(subprocess, "run", completed)
    sample = gpu.sample_gpu()
    assert gpu.telemetry_readable(sample)
    assert isinstance(sample["values"], dict)
    assert sample["values"]["power.draw"] == "N/A"


@pytest.mark.parametrize("value", ["N/A", "nan", "inf", "[Not Supported]"])
def test_missing_thermal_or_clock_readings_are_not_valid_samples(value: str) -> None:
    assert not gpu.telemetry_readable(
        {"values": {"temperature.gpu": value, "clocks.sm": "2000"}}
    )


def test_telemetry_process_failure_is_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("no nvidia-smi")

    monkeypatch.setattr(subprocess, "run", missing)
    assert not gpu.telemetry_readable(gpu.sample_gpu())


def test_collector_pins_its_sampling_thread_and_flushes_jsonl(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    masks: list[set[int]] = []
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: masks.append(cpus))
    monkeypatch.setattr(
        gpu,
        "sample_gpu",
        lambda: {"values": {"temperature.gpu": "50", "clocks.sm": "2000"}},
    )
    collector = gpu.GpuTelemetry(tmp_path / "telemetry.jsonl", 14)
    collector.stop.set()
    collector._sample()
    assert collector.error is None
    assert masks == [{14}]
    assert collector.samples == 1
    assert collector.failed_queries == 0
    assert json.loads(collector.path.read_text())["values"]["temperature.gpu"] == "50"


def write_plan(tmp_path: Path) -> tuple[ProfileCampaignPlan, Path]:
    p = plan(tmp_path)
    path = tmp_path / "plan.json"
    path.write_text(p.model_dump_json(), encoding="utf-8")
    return p, path


def test_failed_preflight_is_recorded_without_starting_training(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _, path = write_plan(tmp_path)
    monkeypatch.setattr(cli, "check_campaign_environment", lambda p: None)
    monkeypatch.setattr(cli, "sample_gpu", lambda: {"values": None})
    with pytest.raises(RuntimeError, match="telemetry query failed"):
        cli.execute_campaign(path)
    status = json.loads((tmp_path / "execution.json").read_text())
    assert status["status"] == "failed"
    assert status["completed_runs"] == []
    with pytest.raises(FileExistsError):
        cli.execute_campaign(path)


def test_plan_command_does_not_start_training_or_overwrite_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(cli, "command_output", lambda command: "head")
    output = tmp_path / "new-campaign"
    args = [
        "plan",
        "--campaign-id",
        "test",
        "--data-root",
        str(tmp_path),
        "--output-dir",
        str(output),
    ]
    assert cli.main(args) == 0
    assert (output / "plan.json").exists()
    assert not (output / "execution.json").exists()
    with pytest.raises(FileExistsError):
        cli.main(args)


@pytest.mark.parametrize("exit_code", [0, 1])
def test_campaign_runs_each_profile_once_and_stops_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    exit_code: int,
) -> None:
    p, path = write_plan(tmp_path)
    invoked: list[str] = []
    cooldowns: list[float] = []
    monkeypatch.setattr(cli, "check_campaign_environment", lambda p: None)
    monkeypatch.setattr(
        cli,
        "sample_gpu",
        lambda: {"values": {"temperature.gpu": "50", "clocks.sm": "2000"}},
    )
    monkeypatch.setattr(time, "sleep", cooldowns.append)

    class RecordedTelemetry:
        samples = 1
        failed_queries = 0

        def __init__(self, path: Path, cpu: int, interval: float) -> None:
            assert cpu == 14
            path.write_text("{}\n", encoding="utf-8")

        def __enter__(self) -> "RecordedTelemetry":
            return self

        def __exit__(self, *args: object) -> None:
            pass

    monkeypatch.setattr(cli, "GpuTelemetry", RecordedTelemetry)

    def profile(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        run_id = command[command.index("--run-id") + 1]
        invoked.append(run_id)
        run = next(run for run in p.runs if run.run_id == run_id)
        if exit_code == 0:
            destination = Path(command[command.index("--output") + 1])
            destination.write_text(json.dumps(raw_report(p, run)), encoding="utf-8")
        return subprocess.CompletedProcess(command, exit_code)

    monkeypatch.setattr(subprocess, "run", profile)
    if exit_code:
        with pytest.raises(RuntimeError, match="profile failed"):
            cli.execute_campaign(path)
    else:
        assert cli.execute_campaign(path) == 0
    state = json.loads((tmp_path / "execution.json").read_text())
    assert state["status"] == ("failed" if exit_code else "completed")
    assert len(invoked) == (1 if exit_code else 12)
    assert len(state["completed_runs"]) == (0 if exit_code else 12)
    assert len(cooldowns) == (0 if exit_code else 11)


def test_new_campaign_requires_raw_clock_without_changing_the_cpu_split(
    tmp_path: Path,
) -> None:
    p = plan(tmp_path)
    assert p.timing_mode == "monotonic_raw_ns_v1"
    raw = raw_report(p, p.runs[0])
    verify_campaign_report(p, p.runs[0], raw)
    raw["clock_context"]["timing_mode"] = "perf_counter_ns_v1"
    with pytest.raises(ValueError, match="clock does not match"):
        verify_campaign_report(p, p.runs[0], raw)
