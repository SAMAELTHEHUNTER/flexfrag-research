"""Start one training profile inside a temporary systemd user service."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flexfrag.experiments.cgroup_limits import LimitRequest

SOURCE_PATHS = (
    "cli/profile_training.py",
    "cli/profile_limited_training.py",
    "experiments/cgroup_limits.py",
    "experiments/training_measurement.py",
    "experiments/clock_measurement.py",
)


def source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in SOURCE_PATHS
    }


def build_command(
    request: LimitRequest,
    arguments: Sequence[str],
    output: Path,
    unit: str,
    timeout_s: int,
) -> list[str]:
    """Use argument arrays, a fixed period, and the active venv interpreter."""
    forbidden = ("--output", "--expected-cpu-quota-us", "--expected-memory-max-bytes")
    # argparse abbreviations are disabled in the training CLI as well.
    if any(arg.split("=", 1)[0] in forbidden for arg in arguments):
        raise ValueError("output and expected limits are owned by the launcher")
    cuda = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    if cuda != "0":
        raise ValueError("this single-device pilot requires CUDA_VISIBLE_DEVICES=0")
    command = [
        "systemd-run",
        "--user",
        "--wait",
        "--pipe",
        "--collect",
        "--no-ask-password",
        "--expand-environment=no",
        "--service-type=exec",
        f"--unit={unit}",
        f"--working-directory={Path.cwd()}",
        "--setenv=CUDA_VISIBLE_DEVICES=0",
        f"--setenv=PYTHONPATH={Path(__file__).resolve().parents[2]}",
    ]
    for name in ("CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE"):
        if name in os.environ:
            command.append(f"--setenv={name}={os.environ[name]}")
    for setting in (
        "CPUAccounting=yes",
        f"CPUQuota={request.cpu_quota_us / 1000:.3f}%",
        "CPUQuotaPeriodSec=100ms",
        "MemoryAccounting=yes",
        f"MemoryMax={request.memory_max_bytes}",
        "MemorySwapMax=0",
        "OOMPolicy=stop",
        f"RuntimeMaxSec={timeout_s}s",
        "TimeoutStopSec=10s",
    ):
        command.extend(("-p", setting))
    command.extend(
        (
            str(Path(sys.executable).absolute()),
            "-m",
            "flexfrag.cli.profile_training",
            *arguments,
            "--expected-cpu-quota-us",
            str(request.cpu_quota_us),
            "--expected-memory-max-bytes",
            str(request.memory_max_bytes),
            "--output",
            str(output),
        )
    )
    return command


def write_json(path: Path, value: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run ONE CUDA profile with cgroup CPU/memory limits.",
        allow_abbrev=False,
    )
    parser.add_argument("--cpu-quota-us", type=int, required=True)
    parser.add_argument("--memory-max-mib", type=int, required=True)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--timeout-s", type=int, default=900)
    parser.add_argument("training_arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    request = LimitRequest(args.cpu_quota_us, args.memory_max_mib * 1024**2)
    if not 1 <= args.timeout_s <= 3600:
        raise ValueError("timeout must be between 1 and 3600 seconds")
    arguments = args.training_arguments
    if not arguments or arguments[0] != "--":
        raise ValueError("separate the training arguments with --")
    directory = args.run_directory.resolve()
    unit = f"flexfrag-profile-{uuid.uuid4().hex}.service"
    command = build_command(
        request, arguments[1:], directory / "profile.json", unit, args.timeout_s
    )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    if dirty:
        raise ValueError("commit the implementation first; clean Git tree required")
    sources = source_hashes()
    directory.mkdir(parents=True, exist_ok=False)
    write_json(
        directory / "invocation.json",
        {
            "schema_version": "0.1",
            "unit": unit,
            "command": command,
            "git_head": revision,
            "source_hashes": sources,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "single controlled training pilot; no model fitting",
        },
    )
    status: dict[str, Any] = {"success": False, "unit": unit}
    try:
        print(
            f"Starting ONE limited CUDA profile; log: {directory / 'training.log'}",
            flush=True,
        )
        with (directory / "training.log").open("x", encoding="utf-8") as log:
            result = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=args.timeout_s + 60,
                check=False,
            )
        status["systemd_run_returncode"] = result.returncode
        if result.returncode != 0:
            raise RuntimeError("limited training failed; inspect retained training.log")
        if sources != source_hashes():
            raise RuntimeError("measurement sources changed during the pilot")
        if (
            subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
            != revision
        ):
            raise RuntimeError("Git revision changed during the pilot")
        if subprocess.check_output(["git", "status", "--porcelain"], text=True):
            raise RuntimeError("Git working tree changed during the pilot")
        profile_path = directory / "profile.json"
        profile = json.loads(profile_path.read_text())
        control = profile["environment"]["resource_control"]
        if control is None:
            raise RuntimeError("missing enforced resource record")
        status["profile_sha256"] = hashlib.sha256(profile_path.read_bytes()).hexdigest()
        status["success"] = True
        print(f"Limited profile completed: {profile_path}")
        rate = profile["measurement"]["throughput_steps_per_second"]
        print(f"Throughput: {rate:.3f} steps/s")
        return 0
    except BaseException as error:
        status["error"] = f"{type(error).__name__}: {error}"
        # The launcher owns this unique unit; stop it even after interruption.
        try:
            subprocess.run(
                ["systemctl", "--user", "stop", unit],
                capture_output=True,
                timeout=20,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            status["cleanup_failed"] = True
        raise
    finally:
        status["ended_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(directory / "execution.json", status)


if __name__ == "__main__":
    raise SystemExit(main())
