from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from flexfrag.cli.profile_training import command_output
from flexfrag.experiments.clock_measurement import (
    RAW_TIMING_MODE,
    SHARED_TIMING_MODES,
    clock_context,
    validate_context,
)
from flexfrag.experiments.gpu_telemetry import (
    GpuTelemetry,
    sample_gpu,
    telemetry_readable,
    utc_now,
)
from flexfrag.experiments.profile_campaign import (
    ProfileCampaignPlan,
    build_campaign_plan,
    package_versions,
    source_hashes,
    training_command,
    verify_campaign_report,
)


def check_campaign_environment(plan: ProfileCampaignPlan) -> None:
    validate_context(clock_context(RAW_TIMING_MODE))
    if source_hashes() != plan.source_hashes:
        raise ValueError(
            "source changed since planning; create a new plan after committing"
        )
    if command_output(["git", "rev-parse", "HEAD"]) != plan.git_head:
        raise ValueError("Git HEAD changed since planning")
    if command_output(["git", "status", "--porcelain"]) != "":
        raise ValueError("campaign requires a clean Git working tree")
    if package_versions() != plan.package_versions:
        raise ValueError("installed package versions changed since planning")
    required = {plan.telemetry_cpu} | {cpu for run in plan.runs for cpu in run.cpus}
    if not required.issubset(os.sched_getaffinity(0)):
        raise ValueError("planned CPU IDs are not currently available")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "0"):
        raise ValueError("campaign expects physical GPU 0 without device remapping")


def execute_campaign(plan_path: Path) -> int:
    plan = ProfileCampaignPlan.model_validate_json(
        plan_path.read_text(encoding="utf-8")
    )
    check_campaign_environment(plan)
    root = plan_path.parent
    state: dict[str, object] = {
        "status": "running",
        "started_utc": utc_now(),
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "completed_runs": [],
    }
    state_path = root / "execution.json"
    # Exclusive marker: never silently resume or overwrite a previous attempt.
    with state_path.open("x", encoding="utf-8") as output:
        json.dump(state, output, indent=2)

    def save_state() -> None:
        temporary = root / "execution.json.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        temporary.replace(state_path)

    completed: list[dict[str, object]] = []
    try:
        first_sample = sample_gpu()
        (root / "telemetry-preflight.json").write_text(
            json.dumps(first_sample, indent=2) + "\n",
            encoding="utf-8",
        )
        if not telemetry_readable(first_sample):
            raise RuntimeError(
                "GPU telemetry query failed; inspect telemetry-preflight.json"
            )
        for directory in ("profiles", "logs", "telemetry"):
            (root / directory).mkdir()
        reference_runtime: tuple[object, ...] | None = None
        for index, run in enumerate(plan.runs):
            check_campaign_environment(plan)
            print(
                f"[{index + 1}/{len(plan.runs)}] {run.run_id} ({run.role})", flush=True
            )
            report_path = root / "profiles" / f"{run.run_id}.json"
            log_path = root / "logs" / f"{run.run_id}.log"
            state["active_run"] = run.run_id
            save_state()
            with (
                GpuTelemetry(
                    root / "telemetry" / f"{run.run_id}.jsonl",
                    plan.telemetry_cpu,
                    plan.telemetry_interval_s,
                ) as telemetry,
                log_path.open("x", encoding="utf-8") as log,
            ):
                result = subprocess.run(
                    training_command(sys.executable, plan, run, report_path),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if result.returncode != 0:
                raise RuntimeError(
                    f"profile failed ({result.returncode}); inspect {log_path}"
                )
            raw = json.loads(report_path.read_text(encoding="utf-8"))
            if telemetry.samples == 0 or telemetry.failed_queries:
                raise RuntimeError(
                    "telemetry has missing/invalid samples; retain this failed attempt"
                )
            runtime = verify_campaign_report(plan, run, raw)
            if plan.timing_mode in SHARED_TIMING_MODES and raw[
                "clock_context"
            ] != clock_context(RAW_TIMING_MODE):
                raise ValueError("training and collector clock contexts differ")
            if reference_runtime is None:
                reference_runtime = runtime
            elif runtime != reference_runtime:
                raise ValueError("GPU/runtime changed during the campaign")
            completed.append(
                {
                    "run_id": run.run_id,
                    "role": run.role,
                    "profile_sha256": hashlib.sha256(
                        report_path.read_bytes()
                    ).hexdigest(),
                    "completed_utc": utc_now(),
                }
            )
            state["completed_runs"] = completed
            state["active_run"] = None
            save_state()
            if index + 1 < len(plan.runs):
                print(f"Fixed cooldown: {plan.cooldown_s:g}s", flush=True)
                time.sleep(plan.cooldown_s)
        state["status"] = "completed"
    except BaseException as error:
        state["status"] = "failed"
        state["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        state["ended_utc"] = utc_now()
        save_state()
    print(state_path)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plan and run a fixed paired CPU profile campaign."
    )
    subparsers = parser.add_subparsers(dest="operation", required=True)
    planner = subparsers.add_parser("plan")
    planner.add_argument("--campaign-id", required=True)
    planner.add_argument("--data-root", type=Path, required=True)
    planner.add_argument("--output-dir", type=Path, required=True)
    planner.add_argument("--repeats", type=int, default=3)
    planner.add_argument("--order-seed", type=int, default=1729)
    runner = subparsers.add_parser("run")
    runner.add_argument("plan", type=Path)
    args = parser.parse_args(argv)
    if args.operation == "run":
        return execute_campaign(args.plan.resolve())
    head = command_output(["git", "rev-parse", "HEAD"])
    if head is None:
        raise RuntimeError("create the plan from the project Git checkout")
    plan = build_campaign_plan(
        args.campaign_id,
        args.data_root,
        head,
        repeats=args.repeats,
        order_seed=args.order_seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    path = args.output_dir / "plan.json"
    path.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(path)
    print("Plan only: no training started. Runs:", len(plan.runs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
