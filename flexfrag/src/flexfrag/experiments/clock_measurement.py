"""Shared Linux performance-counter readings and read-only clock diagnostics."""

from __future__ import annotations

import math
import os
import platform
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from flexfrag.contracts import ContractModel

TIMING_MODE = "perf_counter_ns_v1"


class ClockReading(ContractModel):
    perf_counter_ns: int = Field(ge=0, strict=True)
    utc_ns: int = Field(strict=True)
    raw_ns: int | None = Field(default=None, ge=0, strict=True)
    read_completed_perf_counter_ns: int = Field(ge=0, strict=True)

    @model_validator(mode="after")
    def ordered_capture(self) -> ClockReading:
        if self.read_completed_perf_counter_ns < self.perf_counter_ns:
            raise ValueError("performance counter moved backwards during capture")
        return self

    @property
    def utc_iso(self) -> str:
        return datetime.fromtimestamp(self.utc_ns / 1e9, timezone.utc).isoformat()


def capture_clock() -> ClockReading:
    started = time.perf_counter_ns()
    utc = time.time_ns()
    raw = None
    if hasattr(time, "CLOCK_MONOTONIC_RAW"):
        with suppress(OSError):
            raw = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    return ClockReading(
        perf_counter_ns=started,
        utc_ns=utc,
        raw_ns=raw,
        read_completed_perf_counter_ns=time.perf_counter_ns(),
    )


def clock_context() -> dict[str, Any]:
    """Conservative identity checks; neither identity nor RAW proves clock accuracy."""
    if platform.system() != "Linux":
        raise RuntimeError("shared campaign timing requires Linux")
    info = time.get_clock_info("perf_counter")
    try:
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        boot_id = None
    try:
        time_namespace = os.readlink("/proc/self/ns/time")
    except OSError:
        time_namespace = None
    result = {
        "timing_mode": TIMING_MODE,
        "boot_id": boot_id,
        "time_namespace": time_namespace,
        "shared_context_available": bool(boot_id and time_namespace),
        "implementation": info.implementation,
        "monotonic": info.monotonic,
        "adjustable": info.adjustable,
        "resolution_s": info.resolution,
    }
    validate_context(result, require_identity=False)
    return result


def validate_context(
    context: Mapping[str, Any],
    *,
    require_identity: bool = True,
) -> None:
    if (
        context.get("timing_mode") != TIMING_MODE
        or context.get("monotonic") is not True
        or not context.get("implementation")
    ):
        raise ValueError("missing or unsupported shared clock context")
    if require_identity and (
        not context.get("boot_id") or not context.get("time_namespace")
    ):
        raise ValueError("boot/time-namespace identity unavailable for shared timing")


def timing_pair(
    readings: Sequence[Mapping[str, Any]],
) -> tuple[ClockReading, ClockReading]:
    if len(readings) != 2:
        raise ValueError("exactly two clock boundary readings are required")
    start, end = (ClockReading.model_validate(item) for item in readings)
    if end.perf_counter_ns <= start.read_completed_perf_counter_ns:
        raise ValueError("performance-counter intervals must be ordered and positive")
    return start, end


def verify_window_timing(raw: Mapping[str, Any]) -> tuple[ClockReading, ClockReading]:
    validate_context(raw["clock_context"])
    start, end = timing_pair(raw["measurement_clock_readings"])
    elapsed = (end.perf_counter_ns - start.perf_counter_ns) / 1e9
    if not math.isclose(
        elapsed, raw["measurement"]["elapsed_s"], rel_tol=1e-9, abs_tol=1e-6
    ):
        raise ValueError("clock boundaries disagree with measured elapsed time")
    if [start.utc_iso, end.utc_iso] != raw["measurement_bounds_utc"]:
        raise ValueError("UTC labels disagree with captured clock readings")
    return start, end


def query_inside_window(
    sample: Mapping[str, Any],
    raw: Mapping[str, Any],
    previous_query_end_ns: int | None = None,
) -> tuple[bool, int]:
    """Select conservatively using one OS counter, never UTC ordering."""
    validate_context(sample["clock_context"])
    if sample["clock_context"] != raw["clock_context"]:
        raise ValueError("telemetry and training clock contexts differ")
    left, right = verify_window_timing(raw)
    start, end = timing_pair(sample["query_clock_readings"])
    if (
        previous_query_end_ns is not None
        and start.perf_counter_ns < previous_query_end_ns
    ):
        raise ValueError("telemetry performance counter moved backwards")
    if [start.utc_iso, end.utc_iso] != [
        sample["query_started_utc"],
        sample["query_ended_utc"],
    ]:
        raise ValueError("query UTC labels disagree with captured readings")
    inside = (
        left.read_completed_perf_counter_ns <= start.perf_counter_ns
        and end.read_completed_perf_counter_ns <= right.perf_counter_ns
    )
    return inside, end.read_completed_perf_counter_ns


def compare_clocks(readings: Sequence[ClockReading]) -> dict[str, Any]:
    if len(readings) < 2:
        raise ValueError("at least two clock readings are required")
    intervals = []
    for left, right in zip(readings[:-1], readings[1:], strict=True):
        timing_pair([left.model_dump(), right.model_dump()])
        perf = (right.perf_counter_ns - left.perf_counter_ns) / 1e9
        wall = (right.utc_ns - left.utc_ns) / 1e9
        raw = (
            (right.raw_ns - left.raw_ns) / 1e9
            if left.raw_ns is not None and right.raw_ns is not None
            else None
        )
        uncertainty = (
            left.read_completed_perf_counter_ns
            - left.perf_counter_ns
            + right.read_completed_perf_counter_ns
            - right.perf_counter_ns
        ) / 1e9
        # Diagnostic tolerances, not a certification of physical time accuracy.
        tolerance = max(0.01, 0.01 * perf) + uncertainty
        intervals.append(
            {
                "perf_elapsed_s": perf,
                "utc_elapsed_s": wall,
                "raw_elapsed_s": raw,
                "utc_minus_perf_s": wall - perf,
                "raw_minus_perf_s": raw - perf if raw is not None else None,
                "capture_span_bound_s": uncertainty,
                "utc_backward": wall < 0,
                "utc_discrepancy": abs(wall - perf) > tolerance,
                "raw_discrepancy": abs(raw - perf) > tolerance
                if raw is not None
                else None,
            }
        )
    first, last = readings[0], readings[-1]
    return {
        "intervals": intervals,
        "perf_elapsed_s": (last.perf_counter_ns - first.perf_counter_ns) / 1e9,
        "utc_elapsed_s": (last.utc_ns - first.utc_ns) / 1e9,
        "raw_elapsed_s": (
            (last.raw_ns - first.raw_ns) / 1e9
            if last.raw_ns is not None and first.raw_ns is not None
            else None
        ),
        "utc_backward_intervals": sum(x["utc_backward"] for x in intervals),
        "utc_discrepancy_intervals": sum(x["utc_discrepancy"] for x in intervals),
        "raw_discrepancy_intervals": sum(
            x["raw_discrepancy"] is True for x in intervals
        ),
        "raw_available_for_every_reading": all(r.raw_ns is not None for r in readings),
        "clock_accuracy_certified": False,
    }


def probe_clocks(
    samples: int,
    interval_s: float,
    *,
    capture: Callable[[], ClockReading] = capture_clock,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    if samples < 2 or not math.isfinite(interval_s) or not 0 < interval_s <= 10:
        raise ValueError("use >=2 samples and a finite interval in (0, 10] seconds")
    context = clock_context()
    readings = [capture()]
    for _ in range(samples - 1):
        sleep(interval_s)
        readings.append(capture())
    if clock_context() != context:
        raise ValueError("clock context changed during probe")
    return {
        "schema_version": "0.1",
        "clock_context": context,
        "requested_samples": samples,
        "requested_interval_s": interval_s,
        "readings": [r.model_dump(mode="json") for r in readings],
        "comparison": compare_clocks(readings),
        "limitations": [
            "Read-only internal clock comparison; not an external time reference.",
            "RAW may share a hardware/virtual clock source with perf_counter.",
            "Sleep requests are not assumed to equal actual elapsed time.",
            "No clock correction or performance-rate rewriting is performed.",
        ],
    }
