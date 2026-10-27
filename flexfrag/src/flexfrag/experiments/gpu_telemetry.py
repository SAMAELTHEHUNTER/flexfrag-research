from __future__ import annotations

import csv
import io
import json
import math
import os
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import Any

from flexfrag.experiments.clock_measurement import (
    RAW_TIMING_MODE,
    ClockReading,
    capture_clock,
    clock_context,
)

GPU_FIELDS = (
    "index",
    "name",
    "temperature.gpu",
    "power.draw",
    "clocks.sm",
    "utilization.gpu",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def query_timing(context: dict[str, Any], started: ClockReading) -> dict[str, object]:
    ended = capture_clock(RAW_TIMING_MODE)
    if clock_context(RAW_TIMING_MODE) != context:
        raise ValueError("clock context changed during GPU query")
    return {
        "clock_context": context,
        "query_clock_readings": [
            started.model_dump(mode="json"),
            ended.model_dump(mode="json"),
        ],
        "query_started_utc": started.utc_iso,
        "query_ended_utc": ended.utc_iso,
    }


def sample_gpu() -> dict[str, object]:
    """Retain unsupported values and query failures rather than inventing metrics."""
    context = clock_context(RAW_TIMING_MODE)
    started = capture_clock(RAW_TIMING_MODE)
    command = [
        "nvidia-smi",
        "--id=0",
        "--query-gpu=" + ",".join(GPU_FIELDS),
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {
            **query_timing(context, started),
            "error": str(error),
            "returncode": None,
            "values": None,
        }
    timing = query_timing(context, started)
    rows = list(csv.reader(io.StringIO(result.stdout)))
    values = None
    if result.returncode == 0 and len(rows) == 1 and len(rows[0]) == len(GPU_FIELDS):
        values = dict(
            zip(GPU_FIELDS, (field.strip() for field in rows[0]), strict=True)
        )
    return {
        **timing,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "values": values,
    }


def telemetry_readable(sample: dict[str, object]) -> bool:
    values = sample.get("values")
    if not isinstance(values, dict):
        return False
    try:
        return all(
            math.isfinite(float(values[field]))
            for field in (
                "temperature.gpu",
                "clocks.sm",
            )
        )
    except (KeyError, TypeError, ValueError):
        return False


class GpuTelemetry:
    """Approximate one-second GPU sampling from a spare logical CPU.

    Query overhead remains part of the experiment. Sampling does not establish
    exclusive access, thermal stationarity or the absence of throttling.
    """

    def __init__(self, path: Path, cpu: int, interval_s: float = 1.0) -> None:
        self.path = path
        self.cpu = cpu
        self.interval_s = interval_s
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.error: BaseException | None = None
        self.samples = 0
        self.failed_queries = 0
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        try:
            # Linux pid=0 sets the calling thread's mask, not the parent's main thread.
            os.sched_setaffinity(0, {self.cpu})
            with self.path.open("x", encoding="utf-8") as output:
                while True:
                    sample = sample_gpu()
                    self.samples += 1
                    self.failed_queries += int(not telemetry_readable(sample))
                    output.write(json.dumps(sample, allow_nan=False) + "\n")
                    output.flush()
                    self.ready.set()
                    if self.stop.wait(self.interval_s):
                        break
        except BaseException as error:
            self.error = error
            self.ready.set()

    def __enter__(self) -> GpuTelemetry:
        if self.interval_s <= 0:
            raise ValueError("sampling interval must be positive")
        self.thread.start()
        if not self.ready.wait(10):
            self.stop.set()
            self.thread.join(10)
            raise RuntimeError("telemetry did not start")
        if self.error is not None:
            self.thread.join(10)
            raise RuntimeError("telemetry startup failed") from self.error
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop.set()
        self.thread.join(10)
        if self.thread.is_alive():
            raise RuntimeError("telemetry did not stop")
        if self.error is not None and exc is None:
            raise RuntimeError("telemetry recording failed") from self.error
