from __future__ import annotations

import argparse
import functools
import hashlib
import importlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flexfrag.experiments.cgroup_limits import (
    LimitRequest,
    current_cgroup,
)
from flexfrag.experiments.cgroup_limits import (
    snapshot as cgroup_snapshot,
)
from flexfrag.experiments.cgroup_limits import (
    summarize as summarize_cgroup,
)
from flexfrag.experiments.clock_measurement import (
    RAW_TIMING_MODE,
    capture_clock,
    clock_context,
    reference_bounds,
    validate_context,
)
from flexfrag.experiments.training_measurement import (
    cycle_training_batches,
    measure_training_window,
    parse_cpu_affinity,
    select_cpu_affinity,
)


def check_worker_affinity(
    expected: tuple[int, ...], worker_id: int, expected_cgroup: str | None = None
) -> None:
    """Spawned data-loader workers must inherit the selected logical CPUs."""
    if expected_cgroup is not None and current_cgroup() != expected_cgroup:
        raise RuntimeError(f"data worker {worker_id} did not inherit cgroup")
    if tuple(sorted(os.sched_getaffinity(0))) != expected:
        raise RuntimeError(f"data worker {worker_id} did not inherit CPU affinity")


def command_output(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def nvidia_smi_snapshot() -> dict[str, Any]:
    """Retain diagnostics and use the documented WSL path when PATH lacks SMI."""
    executable = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    command = [executable]
    record: dict[str, Any] = {
        "command": command,
        "returncode": None,
        "stdout": None,
        "stderr": None,
        "error": None,
    }
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as error:
        record["error"] = f"{type(error).__name__}: {error}"
    else:
        record.update(
            returncode=result.returncode,
            stdout=result.stdout.strip(),
            stderr=result.stderr.strip(),
        )
    return record


def successful_command_stdout(record: dict[str, Any]) -> str | None:
    value = record["stdout"]
    return str(value) if record["returncode"] == 0 and value is not None else None


def memory_snapshot() -> dict[str, int]:
    result = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        fields = line.split()
        if fields[0] in ("MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:"):
            result[fields[0].rstrip(":") + "_kib"] = int(fields[1])
    return result


def cpu_topology(cpus: tuple[int, ...]) -> list[dict[str, str | int]]:
    records: list[dict[str, str | int]] = []
    for cpu in cpus:
        record: dict[str, str | int] = {"logical_cpu": cpu}
        for field in ("core_id", "physical_package_id", "thread_siblings_list"):
            path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/{field}")
            if path.exists():
                record[field] = path.read_text().strip()
        records.append(record)
    return records


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Profile CUDA ResNet18/CIFAR10 training.", allow_abbrev=False
    )
    parser.add_argument("--run-id", required=True)
    cpu_group = parser.add_mutually_exclusive_group(required=True)
    cpu_group.add_argument("--cpu-count", type=int)
    cpu_group.add_argument("--cpus", help="explicit logical CPU IDs, e.g. 0,2,4")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--measured-steps", type=int, default=100)
    parser.add_argument("--minimum-elapsed-s", type=float, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-cpu-quota-us", type=int)
    parser.add_argument("--expected-memory-max-bytes", type=int)
    args = parser.parse_args(argv)
    if (args.expected_cpu_quota_us is None) != (args.expected_memory_max_bytes is None):
        raise ValueError("both expected cgroup limits must be supplied together")
    if args.expected_cpu_quota_us is not None:
        LimitRequest(args.expected_cpu_quota_us, args.expected_memory_max_bytes)
    if not args.run_id.strip():
        raise ValueError("run ID must not be empty")
    if args.batch_size < 2 or args.warmup_steps < 1 or args.measured_steps < 1:
        raise ValueError("positive step counts and batch >= 2 are required")
    if args.workers < 0 or args.seed < 0:
        raise ValueError("workers and seed must be nonnegative")
    if not math.isfinite(args.minimum_elapsed_s) or args.minimum_elapsed_s < 0:
        raise ValueError("minimum elapsed time must be finite and nonnegative")
    if args.output.exists():
        raise FileExistsError("output already exists; use a new run ID and output path")
    if not hasattr(os, "sched_getaffinity"):
        raise RuntimeError("profiling requires Linux CPU affinity")
    available = tuple(sorted(os.sched_getaffinity(0)))
    selected = (
        parse_cpu_affinity(args.cpus, available)
        if args.cpus is not None
        else select_cpu_affinity(available, args.cpu_count)
    )
    # Restrict before importing Torch and before spawning data workers.
    os.sched_setaffinity(0, selected)
    try:
        return run_profile(args, available, selected)
    finally:
        os.sched_setaffinity(0, available)


def run_profile(
    args: argparse.Namespace,
    available: tuple[int, ...],
    selected: tuple[int, ...],
) -> int:
    request = (
        LimitRequest(args.expected_cpu_quota_us, args.expected_memory_max_bytes)
        if args.expected_cpu_quota_us is not None
        else None
    )
    cgroup_before = cgroup_snapshot(request) if request is not None else None
    timing_context = clock_context(RAW_TIMING_MODE)
    validate_context(timing_context)
    try:
        torch = importlib.import_module("torch")
        vision = importlib.import_module("torchvision")
    except ImportError as error:
        raise RuntimeError("activate the optional PyTorch GPU environment") from error
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required; CPU fallback is not a physical GPU profile"
        )
    torch.cuda.set_device(0)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    transform = vision.transforms.Compose(
        [
            vision.transforms.RandomCrop(32, padding=4),
            vision.transforms.RandomHorizontalFlip(),
            vision.transforms.ToTensor(),
            vision.transforms.Normalize(
                (0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)
            ),
        ]
    )
    dataset = vision.datasets.CIFAR10(
        root=str(args.data_root),
        train=True,
        transform=transform,
        download=args.download,
    )
    loader_options: dict[str, object] = {}
    if args.workers:
        loader_options = {
            "multiprocessing_context": "spawn",
            "prefetch_factor": 2,
            "worker_init_fn": functools.partial(
                check_worker_affinity,
                selected,
                expected_cgroup=cgroup_before["cgroup"] if cgroup_before else None,
            ),
        }
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        persistent_workers=bool(args.workers),
        pin_memory=True,
        generator=torch.Generator().manual_seed(args.seed),
        **loader_options,
    )
    if len(loader) == 0:
        raise ValueError("batch size must fit at least one full dataset batch")
    model = vision.models.resnet18(weights=None, num_classes=10).cuda().train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    criterion = torch.nn.CrossEntropyLoss()
    batches = cycle_training_batches(loader)
    losses = []

    def step() -> int:
        images, targets = next(batches)
        images = images.to("cuda", non_blocking=True)
        targets = targets.to("cuda", non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), targets)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
        return int(images.shape[0])

    properties = torch.cuda.get_device_properties(0)
    memory_before = memory_snapshot()
    smi_before = nvidia_smi_snapshot()
    torch.cuda.reset_peak_memory_stats()
    measurement_bounds_utc: list[str] = []
    measurement_clock_readings: list[dict[str, object]] = []

    def measurement_clock() -> float:
        reading = capture_clock(RAW_TIMING_MODE)
        measurement_bounds_utc.append(reading.utc_iso)
        measurement_clock_readings.append(reading.model_dump(mode="json"))
        return reference_bounds(reading, RAW_TIMING_MODE)[0] / 1e9

    measurement = measure_training_window(
        step,
        torch.cuda.synchronize,
        warmup_steps=args.warmup_steps,
        measured_steps=args.measured_steps,
        batch_size=args.batch_size,
        minimum_elapsed_s=args.minimum_elapsed_s,
        clock=measurement_clock,
    )
    measured_losses = losses[args.warmup_steps :]
    mean_loss = float(torch.stack(measured_losses).mean().item())
    if not math.isfinite(mean_loss):
        raise ValueError("nonfinite training loss; this run is not a valid profile")
    if clock_context(RAW_TIMING_MODE) != timing_context:
        raise ValueError("clock context changed during training")
    smi_after = nvidia_smi_snapshot()
    payload: dict[str, Any] = {
        "schema_version": "0.1",
        "run_id": args.run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "workload": "torchvision-resnet18-cifar10-train-fp32",
        "measurement": measurement.model_dump(mode="json"),
        "measurement_bounds_utc": measurement_bounds_utc,
        "clock_context": timing_context,
        "measurement_clock_readings": measurement_clock_readings,
        "mean_measured_training_loss": mean_loss,
        "goodput_status": "unavailable: statistical efficiency has not been measured",
        "settings": {
            "batch_size": args.batch_size,
            "seed": args.seed,
            "data_loader_workers": args.workers,
            "persistent_workers": bool(args.workers),
            "completed_dataset_epochs": (args.warmup_steps + args.measured_steps)
            // len(loader),
            "prefetch_factor": 2 if args.workers else None,
            "torch_threads": 1,
            "torch_interop_threads": 1,
            "precision": "fp32",
            "tf32": False,
            "cudnn_benchmark": False,
            "cudnn_deterministic": True,
            "optimizer": "SGD",
            "lr": 0.01,
            "momentum": 0.9,
            "pretrained_weights": None,
            "data_root": str(args.data_root.resolve()),
            "dataset_size": len(dataset),
        },
        "environment": {
            "profiler_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "python": sys.version,
            "torch": torch.__version__,
            "torchvision": vision.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "kernel": platform.release(),
            "gpu_name": properties.name,
            "gpu_total_memory_bytes": properties.total_memory,
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "available_cpu_affinity": available,
            "selected_cpu_affinity": selected,
            "cpu_topology": cpu_topology(selected),
            "cpu_control": (
                "cgroup v2 CPU bandwidth ceiling plus logical CPU affinity"
                if request is not None
                else "logical CPU affinity, not quota or exclusive reservation"
            ),
            "host_memory_limit_enforced_by_profiler": request is not None,
            "resource_control": None,
            "memory_before": memory_before,
            "memory_after": memory_snapshot(),
            "nvidia_smi_before": successful_command_stdout(smi_before),
            "nvidia_smi_after": successful_command_stdout(smi_after),
            "nvidia_smi_diagnostics": {"before": smi_before, "after": smi_after},
            "git_head": command_output(["git", "rev-parse", "HEAD"]),
            "git_status": command_output(["git", "status", "--porcelain"]),
        },
    }
    if request is not None and cgroup_before is not None:
        payload["environment"]["resource_control"] = summarize_cgroup(
            cgroup_before, cgroup_snapshot(request)
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")
    print(args.output)
    print(f"Measured throughput: {measurement.throughput_steps_per_second:.3f} steps/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
