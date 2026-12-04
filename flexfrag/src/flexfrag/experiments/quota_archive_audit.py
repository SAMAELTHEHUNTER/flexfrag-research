"""Independent, standard-library audit of the frozen CPU quota campaign."""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics as stats
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast
from zipfile import ZipFile

from flexfrag.experiments.clock_measurement import (
    query_inside_window,
    verify_window_timing,
)

REVIEWED_RUNNER_SHA256 = (
    "ef7e53d83be7ebdc0c18778a385a9540caaaf04d607a3f6cfd7afd5e2d4ba4d0"
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def summary(values: Sequence[float]) -> dict[str, Any]:
    mean = stats.mean(values)
    sd = stats.stdev(values) if len(values) > 1 else None
    return dict(
        count=len(values),
        mean=mean,
        sample_sd=sd,
        cv_percent=100 * sd / mean if sd is not None else None,
        min=min(values),
        max=max(values),
    )


def score(groups: dict[int, list[float]]) -> dict[str, Any]:
    anchors = {q: stats.mean(groups[q]) for q in (1, 4)}
    rows = []
    for q in (2, 3):
        predicted = anchors[1] + (q - 1) * (anchors[4] - anchors[1]) / 3
        baseline = anchors[1 if q == 2 else 4]
        for actual in groups[q]:
            rows.append(
                dict(
                    quota=q,
                    actual=actual,
                    predicted=predicted,
                    nearest_baseline=baseline,
                    absolute_error=abs(predicted - actual),
                    ape_percent=100 * abs(predicted - actual) / actual,
                    baseline_absolute_error=abs(baseline - actual),
                    baseline_ape_percent=100 * abs(baseline - actual) / actual,
                )
            )
    return dict(
        training_means=anchors,
        observations=rows,
        mae=stats.mean(r["absolute_error"] for r in rows),
        mape_percent=stats.mean(r["ape_percent"] for r in rows),
        baseline_mae=stats.mean(r["baseline_absolute_error"] for r in rows),
        baseline_mape_percent=stats.mean(r["baseline_ape_percent"] for r in rows),
    )


def audit_quota_archive(archive: Path) -> dict[str, Any]:
    with ZipFile(archive) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), "duplicate archive names")
        files = {n: z.read(n) for n in names if not n.endswith("/")}
    manifest = json.loads(files["evidence-sha256.json"])
    require(set(files) - {"evidence-sha256.json"} == set(manifest), "manifest coverage")
    for name, digest in manifest.items():
        require(
            hashlib.sha256(files[name]).hexdigest() == digest, "manifest hash: " + name
        )
    roots = {n.split("/")[0] for n in manifest}
    require(len(roots) == 1, "multiple campaign roots")
    root = roots.pop() + "/"

    def read(name: str) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(files[root + name]))

    plan = read("plan.json")
    execution = read("execution.json")
    require(
        plan["campaign_id"] == "rtx4050-cpu-quota-campaign-001", "campaign identity"
    )
    require(plan["git_head"] == "6a77dee6d4c0953da32d8c163112d1f5f4718d8e", "revision")
    require(
        plan["fingerprint"]["clock_context"]["timing_mode"] == "monotonic_raw_ns_v1",
        "RAW mode",
    )
    require(
        hashlib.sha256(files[root + "runner.py"]).hexdigest()
        == plan["runner_sha256"]
        == plan["fingerprint"]["runner_sha256"],
        "runner fingerprint",
    )
    require(
        execution["status"] == "completed" and execution["active_run"] is None,
        "execution incomplete",
    )
    require(len(plan["runs"]) == len(execution["completed"]) == 12, "run count")
    rng = random.Random(1729)
    expected: list[tuple[int, int]] = []
    for seed in range(3):
        order = [1, 2, 3, 4]
        rng.shuffle(order)
        expected.extend((seed, q) for q in order)
    require(
        [(r["seed"], r["cpu_quota_us"] // 100000) for r in plan["runs"]] == expected,
        "fixed order",
    )
    require(
        plan["memory_max_mib"] == 4096 and plan["cpus"] == "0,2,4,6", "fixed resources"
    )
    require(
        plan["telemetry_cpu"] == 14
        and plan["cooldown_s"] == 30
        and plan["order_seed"] == 1729,
        "campaign controls",
    )
    for key, value in {
        "workers": 2,
        "batch_size": 32,
        "warmup_steps": 3000,
        "measured_steps": 5000,
        "minimum_elapsed_s": 30,
    }.items():
        require(plan[key] == value, "plan control: " + key)
    require(
        plan["runner_sha256"] == REVIEWED_RUNNER_SHA256, "unreviewed campaign runner"
    )
    require(
        set(plan["fingerprint"]["sources"])
        == {
            "cli/profile_training.py",
            "cli/profile_limited_training.py",
            "experiments/cgroup_limits.py",
            "experiments/clock_measurement.py",
            "experiments/training_measurement.py",
        },
        "measurement source file set",
    )
    groups: dict[int, list[float]] = {q: [] for q in range(1, 5)}
    runs = []
    runtime = None
    domain = None
    total_samples = 0
    total_inside = 0
    expected_files = {root + "plan.json", root + "runner.py", root + "execution.json"}
    for run, complete in zip(plan["runs"], execution["completed"], strict=False):
        rid = run["run_id"]
        require(
            run["cpu_quota_us"] in (100000, 200000, 300000, 400000),
            "exact declared quota",
        )
        q = run["cpu_quota_us"] // 100000
        expected_files.update(
            root + rid + "/" + n
            for n in (
                "execution.json",
                "invocation.json",
                "profile.json",
                "training.log",
            )
        )
        expected_files.add(root + rid + "-telemetry.jsonl")
        require(
            rid == f"{plan['campaign_id']}-seed{run['seed']}-quota{q}", "run identity"
        )
        require(
            run["role"] == ("training" if q in (1, 4) else "holdout"), "role assignment"
        )
        require(all(complete[k] == run[k] for k in run), "completion order")
        d = read(rid + "/profile.json")
        e = read(rid + "/execution.json")
        i = read(rid + "/invocation.json")
        digest = hashlib.sha256(files[root + rid + "/profile.json"]).hexdigest()
        require(
            digest == e["profile_sha256"] == complete["profile_sha256"],
            "profile execution hash",
        )
        require(
            e["success"]
            and e["systemd_run_returncode"] == 0
            and e["unit"] == i["unit"],
            "service status",
        )
        require(
            i["git_head"] == plan["git_head"] == d["environment"]["git_head"]
            and d["environment"]["git_status"] == "",
            "Git provenance",
        )
        require(
            i["source_hashes"] == plan["fingerprint"]["sources"],
            "recorded source hashes",
        )
        command = i["command"]

        def argument(flag: str, command: list[str] = command) -> str:
            require(command.count(flag) == 1, "unique command flag: " + flag)
            return str(command[command.index(flag) + 1])

        for flag, arg_value in {
            "--expected-cpu-quota-us": str(q * 100000),
            "--expected-memory-max-bytes": "4294967296",
            "--run-id": rid,
            "--cpus": "0,2,4,6",
            "--workers": "2",
            "--batch-size": "32",
            "--warmup-steps": "3000",
            "--measured-steps": "5000",
            "--minimum-elapsed-s": "30",
            "--seed": str(run["seed"]),
            "--data-root": plan["data_root"],
        }.items():
            require(argument(flag) == arg_value, "invocation control: " + flag)
        for property_value in (
            f"CPUQuota={q * 100}%",
            "CPUQuotaPeriodSec=100ms",
            "MemoryMax=4294967296",
            "MemorySwapMax=0",
        ):
            require(property_value in command, "systemd property: " + property_value)
        env = d["environment"]
        require(
            env["gpu_name"] == "NVIDIA GeForce RTX 4050 Laptop GPU",
            "unsupported GPU identity",
        )
        m = d["measurement"]
        s = d["settings"]
        control = env["resource_control"]
        run_domain = {
            "workload": d["workload"],
            "gpu_name": env["gpu_name"],
            "gpu_total_memory_bytes": env["gpu_total_memory_bytes"],
            "cpu_affinity": env["selected_cpu_affinity"],
            "cpu_topology": env["cpu_topology"],
            "cpu_control": env["cpu_control"],
            "memory_max_bytes": 4294967296,
            "cpu_period_us": 100000,
            "memory_swap_max_bytes": 0,
            "torch": env["torch"],
            "torchvision": env["torchvision"],
            "cuda_runtime": env["cuda_runtime"],
            "cudnn": env["cudnn"],
            "python": env["python"],
            "kernel": env["kernel"],
            "timing_mode": d["clock_context"]["timing_mode"],
            "training_settings": {
                key: value
                for key, value in s.items()
                if key not in ("seed", "completed_dataset_epochs")
            },
        }
        if domain is None:
            domain = run_domain
        require(run_domain == domain, "measurement domain changed across runs")
        require(
            d["workload"] == "torchvision-resnet18-cifar10-train-fp32",
            "unsupported workload",
        )
        require(
            d["run_id"] == rid and env["selected_cpu_affinity"] == [0, 2, 4, 6],
            "profile identity/affinity",
        )
        require(
            env["profiler_sha256"] == i["source_hashes"]["cli/profile_training.py"],
            "profiler hash",
        )
        require(
            control["source_sha256"]
            == i["source_hashes"]["experiments/cgroup_limits.py"],
            "cgroup source hash",
        )
        require(
            env["host_memory_limit_enforced_by_profiler"] is True,
            "resource enforcement flag",
        )
        require(m["goodput_samples_per_second"] is None, "unmeasured learning goodput")
        for key, value in dict(
            batch_size=32,
            warmup_steps=3000,
            measured_steps=5000,
            processed_samples=160000,
            minimum_elapsed_s=30,
        ).items():
            require(m[key] == value, "measurement control: " + key)
        for key, value in dict(
            seed=run["seed"],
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
        ).items():
            require(s[key] == value, "training control: " + key)
        require(
            d["clock_context"] == plan["fingerprint"]["clock_context"],
            "profile clock identity",
        )
        verify_window_timing(d)
        start, end = d["measurement_clock_readings"]
        left = start["read_completed_raw_ns"]
        right = end["raw_ns"]
        require(
            start["raw_ns"] <= left < right <= end["read_completed_raw_ns"],
            "ordered capture bounds",
        )
        elapsed = (end["raw_ns"] - start["raw_ns"]) / 1e9
        require(
            math.isclose(elapsed, m["elapsed_s"], abs_tol=1e-6, rel_tol=1e-9)
            and elapsed >= 30,
            "RAW elapsed arithmetic",
        )
        rate = m["measured_steps"] / elapsed
        require(
            math.isclose(rate, m["throughput_steps_per_second"], rel_tol=1e-9),
            "step rate",
        )
        require(
            math.isclose(32 * rate, m["throughput_samples_per_second"], rel_tol=1e-9),
            "sample rate",
        )
        b, a = control["before"], control["after"]
        for key in ("cgroup", "inode", "cgroup_namespace", "limits_and_ancestors"):
            require(b[key] == a[key], "cgroup identity/limits changed")
        require(a["cgroup"].endswith("/" + i["unit"]), "unit membership")
        local = a["limits_and_ancestors"][0]
        require(
            local["cpu.max"] == f"{q * 100000} 100000"
            and local["memory.max"] == "4294967296"
            and local["memory.swap.max"] == "0",
            "actual local resource limits",
        )
        for ancestor in a["limits_and_ancestors"]:
            quota, period = ancestor["cpu.max"].split()
            require(
                quota == "max" or int(quota) * 100000 >= q * 100000 * int(period),
                "tighter ancestor CPU limit",
            )
            for field in ("memory.max", "memory.high"):
                ancestor_value = ancestor.get(field, "max")
                require(
                    ancestor_value == "max" or int(ancestor_value) >= 4294967296,
                    "tighter ancestor memory limit",
                )
            require(ancestor.get("cpu.max.burst", "0") == "0", "burst enabled")
        for field in ("cpu_stat", "memory_events"):
            delta = {k: v - b[field][k] for k, v in a[field].items()}
            require(
                delta == control["counter_deltas"][field]
                and all(v >= 0 for v in delta.values()),
                "counter arithmetic",
            )
        require(
            not any(
                control["counter_deltas"]["memory_events"][k]
                for k in ("oom", "oom_kill", "max")
            ),
            "memory pressure or OOM",
        )
        rt = {k: env[k] for k in complete["runtime"]}
        require(rt == complete["runtime"], "recorded runtime")
        runtime = rt if runtime is None else runtime
        require(rt == runtime, "runtime changed across runs")
        for package, key in (("torch", "torch"), ("torchvision", "torchvision")):
            require(
                env[key] == plan["fingerprint"]["packages"][package],
                "package fingerprint",
            )
        temps = []
        clocks = []
        samples = 0
        previous: int | None = None
        inside = 0
        for line in files[root + rid + "-telemetry.jsonl"].decode().splitlines():
            x = json.loads(line)
            samples += 1
            contained, _ = query_inside_window(x, d, previous)
            require(
                x["clock_context"] == d["clock_context"] and x["returncode"] == 0,
                "telemetry context/status",
            )
            u, v = x["query_clock_readings"]
            u0, u1 = u["raw_ns"], u["read_completed_raw_ns"]
            v0, v1 = v["raw_ns"], v["read_completed_raw_ns"]
            require(
                u0 <= u1 <= v0 <= v1 and (previous is None or u0 >= previous),
                "ordered GPU query bounds",
            )
            previous = v1
            values = x["values"]
            require(
                values["index"] == "0" and values["name"] == env["gpu_name"],
                "GPU identity",
            )
            temperature = float(values["temperature.gpu"])
            clock = float(values["clocks.sm"])
            require(
                math.isfinite(temperature) and math.isfinite(clock),
                "readable telemetry",
            )
            if contained:
                inside += 1
                temps.append(temperature)
                clocks.append(clock)
        require(
            inside == complete["inside_telemetry_samples"] and inside > 0,
            "contained telemetry count",
        )
        total_samples += samples
        total_inside += inside
        groups[q].append(rate)
        perf = (end["perf_counter_ns"] - start["perf_counter_ns"]) / 1e9
        utc = (end["utc_ns"] - start["utc_ns"]) / 1e9
        runs.append(
            dict(
                run_id=rid,
                quota=q,
                seed=run["seed"],
                role=run["role"],
                throughput=rate,
                elapsed_raw_s=elapsed,
                profile_sha256=digest,
                telemetry_samples=samples,
                inside_samples=inside,
                temperature=summary(temps),
                sm_clock=summary(clocks),
                memory_peak_bytes=a["memory_peak_bytes"],
                memory_stat_after=a["memory_stat"],
                memory_pressure_after=a["memory_pressure"],
                memory_event_deltas=control["counter_deltas"]["memory_events"],
                cpu_stat_deltas=control["counter_deltas"]["cpu_stat"],
                raw_vs_perf_percent=100 * (elapsed / perf - 1),
                raw_vs_utc_percent=100 * (elapsed / utc - 1),
            )
        )
    require(expected_files == set(manifest), "unexpected or missing campaign artifacts")
    return dict(
        schema_version="1",
        archive_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
        audited_manifest_files=len(manifest),
        status="record_integrity_passed",
        limits=[
            "recorded source fingerprints reconciled; source bytes absent from archive",
            "shared RAW recording consistent; physical clock accuracy uncertified",
            "throughput only; statistical efficiency and learning goodput not measured",
            "three seed repeats do not establish independent-session uncertainty",
        ],
        campaign_id=plan["campaign_id"],
        git_head=plan["git_head"],
        runtime=runtime,
        domain=domain,
        clock_context=plan["fingerprint"]["clock_context"],
        source_hashes=plan["fingerprint"]["sources"],
        telemetry_source_sha256=plan["fingerprint"]["telemetry_source_sha256"],
        runner_sha256=plan["runner_sha256"],
        total_gpu_queries=total_samples,
        inside_gpu_queries=total_inside,
        repeat_summaries={q: summary(v) for q, v in groups.items()},
        held_out_score=score(groups),
        runs=runs,
    )
