"""Synthetic archives exercise the importer without CUDA or private evidence files."""

from __future__ import annotations

import hashlib
import json
import random
from copy import deepcopy
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest
from pydantic import ValidationError

from flexfrag.experiments import quota_archive_audit as audit
from flexfrag.experiments.clock_measurement import ClockReading
from flexfrag.experiments.fixed_work_profiles import FixedWorkObservation
from flexfrag.experiments.quota_import import (
    QuotaCatalog,
    calibration_scenario,
    import_quota_archive,
    load_quota_catalog,
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(data: Any) -> bytes:
    return json.dumps(data).encode()


@pytest.fixture
def evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    root = "rtx4050-cpu-quota-campaign-001/"
    source = tmp_path / "source"
    names = [
        "cli/profile_training.py",
        "cli/profile_limited_training.py",
        "experiments/cgroup_limits.py",
        "experiments/clock_measurement.py",
        "experiments/training_measurement.py",
        "experiments/gpu_telemetry.py",
    ]
    hashes = {}
    for name in names:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic source " + name)
        hashes[name] = digest(path.read_bytes())
    telemetry_sha = hashes.pop("experiments/gpu_telemetry.py")
    runner = b"synthetic reviewed runner"
    monkeypatch.setattr(audit, "REVIEWED_RUNNER_SHA256", digest(runner))
    context = dict(
        timing_mode="monotonic_raw_ns_v1",
        boot_id="synthetic-boot",
        time_namespace="synthetic-time",
        monotonic=True,
        implementation="clock_gettime(CLOCK_MONOTONIC_RAW)",
    )
    head = "6a77dee6d4c0953da32d8c163112d1f5f4718d8e"
    plan: dict[str, Any] = dict(
        campaign_id=root[:-1],
        git_head=head,
        cpus="0,2,4,6",
        memory_max_mib=4096,
        workers=2,
        batch_size=32,
        warmup_steps=3000,
        measured_steps=5000,
        minimum_elapsed_s=30,
        cooldown_s=30,
        telemetry_cpu=14,
        order_seed=1729,
        data_root="/synthetic/cifar10",
        runner_sha256=digest(runner),
        runs=[],
        fingerprint=dict(
            clock_context=context,
            runner_sha256=digest(runner),
            sources=hashes,
            telemetry_source_sha256=telemetry_sha,
            packages=dict(torch="synthetic-torch", torchvision="synthetic-tv"),
        ),
    )
    files = {root + "runner.py": runner}
    completed = []
    rng = random.Random(1729)

    def reading(raw_ns: int) -> dict[str, Any]:
        return ClockReading(
            perf_counter_ns=raw_ns,
            utc_ns=1700000000000000000 + raw_ns,
            raw_ns=raw_ns,
            read_completed_perf_counter_ns=raw_ns + 100,
            read_completed_raw_ns=raw_ns + 200,
        ).model_dump(mode="json")

    for seed in range(3):
        order = [1, 2, 3, 4]
        rng.shuffle(order)
        for quota in order:
            rid = f"{root[:-1]}-seed{seed}-quota{quota}"
            run = dict(
                run_id=rid,
                seed=seed,
                cpu_quota_us=quota * 100000,
                role="training" if quota in (1, 4) else "holdout",
            )
            plan["runs"].append(run)
            unit = rid + ".service"
            elapsed_ns = round(5000 / (40 if quota == 1 else 54) * 1e9)
            readings = [reading(1000000000), reading(1000000000 + elapsed_ns)]
            elapsed = elapsed_ns / 1e9
            rate = 5000 / elapsed
            before = dict(
                cgroup="/synthetic/" + unit,
                inode=1,
                cgroup_namespace="synthetic-cgroup",
                limits_and_ancestors=[
                    {
                        "cpu.max": f"{quota * 100000} 100000",
                        "memory.max": "4294967296",
                        "memory.swap.max": "0",
                        "memory.high": "max",
                        "cpu.max.burst": "0",
                    }
                ],
                cpu_stat=dict(usage_usec=0, nr_throttled=0),
                memory_events=dict(max=0, oom=0, oom_kill=0),
            )
            after = deepcopy(before)
            after.update(memory_peak_bytes=1000000, memory_stat={}, memory_pressure={})
            after["cpu_stat"] = dict(usage_usec=1000000, nr_throttled=1)
            env = dict(
                git_head=head,
                git_status="",
                selected_cpu_affinity=[0, 2, 4, 6],
                cpu_topology=[],
                cpu_control="logical affinity plus aggregate quota",
                gpu_name="NVIDIA GeForce RTX 4050 Laptop GPU",
                gpu_total_memory_bytes=6438780928,
                torch="synthetic-torch",
                torchvision="synthetic-tv",
                cuda_runtime="synthetic",
                cudnn=1,
                python="synthetic-python",
                kernel="synthetic-kernel",
                host_memory_limit_enforced_by_profiler=True,
                profiler_sha256=hashes["cli/profile_training.py"],
                resource_control=dict(
                    before=before,
                    after=after,
                    source_sha256=hashes["experiments/cgroup_limits.py"],
                    counter_deltas=dict(
                        cpu_stat=after["cpu_stat"],
                        memory_events=before["memory_events"],
                    ),
                ),
            )
            profile = dict(
                run_id=rid,
                workload="torchvision-resnet18-cifar10-train-fp32",
                environment=env,
                clock_context=context,
                measurement_clock_readings=readings,
                measurement_bounds_utc=[
                    ClockReading.model_validate(r).utc_iso for r in readings
                ],
                measurement=dict(
                    goodput_samples_per_second=None,
                    batch_size=32,
                    warmup_steps=3000,
                    measured_steps=5000,
                    processed_samples=160000,
                    minimum_elapsed_s=30,
                    elapsed_s=elapsed,
                    throughput_steps_per_second=rate,
                    throughput_samples_per_second=rate * 32,
                ),
                settings=dict(
                    seed=seed,
                    batch_size=32,
                    data_loader_workers=2,
                    persistent_workers=True,
                    completed_dataset_epochs=5,
                    precision="fp32",
                    tf32=False,
                    cudnn_benchmark=False,
                    cudnn_deterministic=True,
                    torch_threads=1,
                    torch_interop_threads=1,
                    dataset_size=50000,
                    optimizer="SGD",
                    lr=0.01,
                    momentum=0.9,
                    pretrained_weights=None,
                    prefetch_factor=2,
                    data_root=plan["data_root"],
                ),
            )
            flags = {
                "--expected-cpu-quota-us": str(quota * 100000),
                "--expected-memory-max-bytes": "4294967296",
                "--run-id": rid,
                "--cpus": "0,2,4,6",
                "--workers": "2",
                "--batch-size": "32",
                "--warmup-steps": "3000",
                "--measured-steps": "5000",
                "--minimum-elapsed-s": "30",
                "--seed": str(seed),
                "--data-root": plan["data_root"],
            }
            command = [
                f"CPUQuota={quota * 100}%",
                "CPUQuotaPeriodSec=100ms",
                "MemoryMax=4294967296",
                "MemorySwapMax=0",
            ]
            for flag, value in flags.items():
                command.extend([flag, value])
            invocation = dict(
                unit=unit, git_head=head, source_hashes=hashes, command=command
            )
            execution = dict(
                success=True,
                systemd_run_returncode=0,
                unit=unit,
                profile_sha256=digest(encode(profile)),
            )
            completed.append(
                dict(
                    **run,
                    profile_sha256=execution["profile_sha256"],
                    inside_telemetry_samples=1,
                    runtime={"torch": env["torch"]},
                )
            )
            for name, value in (
                ("profile.json", profile),
                ("execution.json", execution),
                ("invocation.json", invocation),
            ):
                files[root + rid + "/" + name] = encode(value)
            files[root + rid + "/training.log"] = b"synthetic training log"
            qr = [reading(2000000000), reading(2010000000)]
            sample = dict(
                clock_context=context,
                returncode=0,
                query_clock_readings=qr,
                query_started_utc=ClockReading.model_validate(qr[0]).utc_iso,
                query_ended_utc=ClockReading.model_validate(qr[1]).utc_iso,
                values={
                    "index": "0",
                    "name": env["gpu_name"],
                    "temperature.gpu": "65",
                    "clocks.sm": "2700",
                },
            )
            files[root + rid + "-telemetry.jsonl"] = encode(sample) + b"\n"
    files[root + "plan.json"] = encode(plan)
    files[root + "execution.json"] = encode(
        dict(status="completed", active_run=None, completed=completed)
    )
    return dict(
        files=files, root=root, source=source, archive=tmp_path / "evidence.zip"
    )


def archive(evidence: dict[str, Any]) -> Path:
    files = evidence["files"]
    with ZipFile(evidence["archive"], "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
        z.writestr(
            "evidence-sha256.json", encode({n: digest(d) for n, d in files.items()})
        )
    return Path(evidence["archive"])


def mutate_profile(evidence: dict[str, Any], change: Any) -> None:
    files = evidence["files"]
    root = evidence["root"]
    execution = json.loads(files[root + "execution.json"])
    run = execution["completed"][0]
    path = root + run["run_id"] + "/"
    profile = json.loads(files[path + "profile.json"])
    change(profile)
    files[path + "profile.json"] = encode(profile)
    sha = digest(files[path + "profile.json"])
    run["profile_sha256"] = sha
    local = json.loads(files[path + "execution.json"])
    local["profile_sha256"] = sha
    files[path + "execution.json"] = encode(local)
    files[root + "execution.json"] = encode(execution)


def test_import_preserves_training_holdout_boundary(
    evidence: dict[str, Any], tmp_path: Path
) -> None:
    output = tmp_path / "import"
    catalog = import_quota_archive(archive(evidence), output, evidence["source"])
    assert catalog.source_bytes_verified
    assert not catalog.physical_time_accuracy_certified
    profiles = [
        FixedWorkObservation.model_validate_json(line)
        for line in (output / "training-profiles.jsonl").read_text().splitlines()
    ]
    assert len(profiles) == 6
    assert {p.configuration_id for p in profiles} == {
        "quota-1000m-memory-4096MiB",
        "quota-4000m-memory-4096MiB",
    }
    holdouts = (output / "holdout-profiles.jsonl").read_text().splitlines()
    assert len(holdouts) == 6
    for line in holdouts:
        with pytest.raises(ValidationError):
            FixedWorkObservation.model_validate_json(line)
    scenario = calibration_scenario(catalog)
    assert scenario.initial_state.evaluation_mode == "fixed_work"
    assert len(scenario.submissions[0].job.configurations) == 2
    assert {p.observation_id for p in scenario.fixed_work_profiles} == {
        p.observation_id for p in profiles
    }
    assert all(
        c.predicted_goodput_samples_per_second is None
        for c in scenario.submissions[0].job.configurations
    )
    status = json.loads((output / "import-status.json").read_text())
    for name, sha in status["output_sha256"].items():
        assert digest((output / name).read_bytes()) == sha
    with pytest.raises(FileExistsError):
        import_quota_archive(evidence["archive"], output, evidence["source"])


@pytest.mark.parametrize("fault", ["domain", "limit", "counter", "utc", "goodput"])
def test_rejects_semantic_corruption_with_valid_hashes(
    evidence: dict[str, Any], tmp_path: Path, fault: str
) -> None:
    def change(p: dict[str, Any]) -> None:
        if fault == "domain":
            p["environment"]["kernel"] = "changed-kernel"
        elif fault == "limit":
            for when in ("before", "after"):
                p["environment"]["resource_control"][when]["limits_and_ancestors"][0][
                    "memory.max"
                ] = "max"
        elif fault == "counter":
            p["environment"]["resource_control"]["counter_deltas"]["cpu_stat"][
                "usage_usec"
            ] += 1
        elif fault == "utc":
            p["measurement_bounds_utc"][0] = "wrong"
        else:
            p["measurement"]["goodput_samples_per_second"] = 100

    mutate_profile(evidence, change)
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        import_quota_archive(archive(evidence), output, evidence["source"])
    assert not output.exists()


def test_rejects_source_mismatch(evidence: dict[str, Any]) -> None:
    (evidence["source"] / "cli/profile_training.py").write_text("changed")
    with pytest.raises(ValueError, match="source bytes mismatch"):
        load_quota_catalog(archive(evidence), evidence["source"])


def test_rejects_reassigned_holdout(evidence: dict[str, Any]) -> None:
    key = evidence["root"] + "plan.json"
    plan = json.loads(evidence["files"][key])
    plan["runs"][1]["role"] = "training"
    evidence["files"][key] = encode(plan)
    with pytest.raises(ValueError, match="role assignment"):
        load_quota_catalog(archive(evidence), evidence["source"])


def test_catalog_rejects_domain_digest_or_missing_repeats(
    evidence: dict[str, Any],
) -> None:
    catalog, _ = load_quota_catalog(archive(evidence), evidence["source"])
    raw = catalog.model_dump()
    raw["domain"]["kernel"] = "tampered"
    with pytest.raises(ValidationError, match="domain digest"):
        QuotaCatalog.model_validate(raw)
    raw = catalog.model_dump()
    raw["records"] = raw["records"][:-1]
    with pytest.raises(ValidationError, match="twelve"):
        QuotaCatalog.model_validate(raw)


def test_rejects_unmanifested_file(evidence: dict[str, Any]) -> None:
    path = archive(evidence)
    with ZipFile(path, "a") as z:
        z.writestr("unexpected.txt", "unexpected")
    with pytest.raises(ValueError, match="manifest coverage"):
        load_quota_catalog(path, evidence["source"])


def test_rejects_bad_telemetry_timestamp(evidence: dict[str, Any]) -> None:
    files = evidence["files"]
    name = next(n for n in files if n.endswith("-telemetry.jsonl"))
    sample = json.loads(files[name])
    sample["query_started_utc"] = "wrong"
    files[name] = encode(sample)
    with pytest.raises(ValueError, match="query UTC"):
        load_quota_catalog(archive(evidence), evidence["source"])


def test_rejects_manifest_digest_mismatch(evidence: dict[str, Any]) -> None:
    path = archive(evidence)
    with ZipFile(path) as z:
        payloads = {n: z.read(n) for n in z.namelist()}
    key = next(n for n in payloads if n.endswith("training.log"))
    payloads[key] = b"altered log"
    with ZipFile(path, "w") as z:
        for name, data in payloads.items():
            z.writestr(name, data)
    with pytest.raises(ValueError, match="manifest hash"):
        load_quota_catalog(path, evidence["source"])


def test_rejects_unreviewed_runner(
    evidence: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audit, "REVIEWED_RUNNER_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="unreviewed"):
        load_quota_catalog(archive(evidence), evidence["source"])


def test_rejects_fractional_plan_quota(evidence: dict[str, Any]) -> None:
    files = evidence["files"]
    key = evidence["root"] + "plan.json"
    plan = json.loads(files[key])
    plan["runs"][0]["cpu_quota_us"] += 1
    files[key] = encode(plan)
    with pytest.raises(ValueError, match="exact declared quota"):
        load_quota_catalog(archive(evidence), evidence["source"])
