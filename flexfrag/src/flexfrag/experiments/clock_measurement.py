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
RAW_TIMING_MODE = "monotonic_raw_ns_v1"
SHARED_TIMING_MODES = (TIMING_MODE, RAW_TIMING_MODE)


class ClockReading(ContractModel):
    perf_counter_ns: int = Field(ge=0, strict=True)
    utc_ns: int = Field(strict=True)
    raw_ns: int | None = Field(default=None, ge=0, strict=True)
    read_completed_perf_counter_ns: int = Field(ge=0, strict=True)

    read_completed_raw_ns: int | None = Field(default=None, ge=0, strict=True)

    @model_validator(mode="after")
    def ordered_capture(self) -> ClockReading:
        if self.read_completed_perf_counter_ns < self.perf_counter_ns:
            raise ValueError("performance counter moved backwards during capture")
        if self.read_completed_raw_ns is not None and (
            self.raw_ns is None or self.read_completed_raw_ns < self.raw_ns
        ):
            raise ValueError("RAW counter moved backwards or has no start reading")
        return self

    @property
    def utc_iso(self) -> str:
        return datetime.fromtimestamp(self.utc_ns / 1e9, timezone.utc).isoformat()


def capture_clock(timing_mode: str = TIMING_MODE) -> ClockReading:
    if timing_mode not in SHARED_TIMING_MODES:
        raise ValueError("unsupported shared timing mode")
    started = time.perf_counter_ns()
    raw = None
    raw_end = None
    if hasattr(time, "CLOCK_MONOTONIC_RAW"):
        with suppress(OSError):
            raw = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    utc = time.time_ns()
    perf_end = time.perf_counter_ns()
    if raw is not None:
        with suppress(OSError):
            raw_end = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    reading = ClockReading(
        perf_counter_ns=started,
        utc_ns=utc,
        raw_ns=raw,
        read_completed_perf_counter_ns=perf_end,
        read_completed_raw_ns=raw_end,
    )
    # RAW mode has no silent fallback to adjusted monotonic time.
    reference_bounds(reading, timing_mode)
    return reading


def reference_bounds(reading: ClockReading, timing_mode: str) -> tuple[int, int]:
    if timing_mode == TIMING_MODE:
        return reading.perf_counter_ns, reading.read_completed_perf_counter_ns
    if timing_mode == RAW_TIMING_MODE:
        if reading.raw_ns is None or reading.read_completed_raw_ns is None:
            raise ValueError("RAW timing requires both RAW capture boundaries")
        return reading.raw_ns, reading.read_completed_raw_ns
    raise ValueError("unsupported shared timing mode")


def clock_context(timing_mode: str = TIMING_MODE) -> dict[str, Any]:
    """Conservative identity checks; neither identity nor RAW proves clock accuracy."""
    if platform.system() != "Linux":
        raise RuntimeError("shared campaign timing requires Linux")
    if timing_mode not in SHARED_TIMING_MODES:
        raise ValueError("unsupported shared timing mode")
    info = time.get_clock_info("perf_counter")
    raw_resolution = None
    if timing_mode == RAW_TIMING_MODE:
        if not hasattr(time, "CLOCK_MONOTONIC_RAW"):
            raise RuntimeError("Linux CLOCK_MONOTONIC_RAW is required; no fallback")
        time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        raw_resolution = time.clock_getres(time.CLOCK_MONOTONIC_RAW)
    try:
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        boot_id = None
    try:
        time_namespace = os.readlink("/proc/self/ns/time")
    except OSError:
        time_namespace = None
    result = {
        "timing_mode": timing_mode,
        "boot_id": boot_id,
        "time_namespace": time_namespace,
        "shared_context_available": bool(boot_id and time_namespace),
        "implementation": (
            "clock_gettime(CLOCK_MONOTONIC_RAW)"
            if timing_mode == RAW_TIMING_MODE
            else info.implementation
        ),
        "monotonic": True if timing_mode == RAW_TIMING_MODE else info.monotonic,
        "adjustable": False if timing_mode == RAW_TIMING_MODE else info.adjustable,
        "resolution_s": raw_resolution
        if raw_resolution is not None
        else info.resolution,
    }
    validate_context(result, require_identity=False)
    return result


def validate_context(
    context: Mapping[str, Any],
    *,
    require_identity: bool = True,
) -> None:
    if (
        context.get("timing_mode") not in SHARED_TIMING_MODES
        or context.get("monotonic") is not True
        or not context.get("implementation")
    ):
        raise ValueError("missing or unsupported shared clock context")
    if context["timing_mode"] == RAW_TIMING_MODE and context["implementation"] != (
        "clock_gettime(CLOCK_MONOTONIC_RAW)"
    ):
        raise ValueError("RAW mode requires the RAW clock implementation")
    if require_identity and (
        not context.get("boot_id") or not context.get("time_namespace")
    ):
        raise ValueError("boot/time-namespace identity unavailable for shared timing")


def timing_pair(
    readings: Sequence[Mapping[str, Any]],
    timing_mode: str = TIMING_MODE,
) -> tuple[ClockReading, ClockReading]:
    if len(readings) != 2:
        raise ValueError("exactly two clock boundary readings are required")
    start, end = (ClockReading.model_validate(item) for item in readings)
    _, start_end = reference_bounds(start, timing_mode)
    end_start, _ = reference_bounds(end, timing_mode)
    if end_start <= start_end:
        raise ValueError("reference-clock intervals must be ordered and positive")
    return start, end


def verify_window_timing(raw: Mapping[str, Any]) -> tuple[ClockReading, ClockReading]:
    validate_context(raw["clock_context"])
    mode = raw["clock_context"]["timing_mode"]
    start, end = timing_pair(raw["measurement_clock_readings"], mode)
    elapsed = (reference_bounds(end, mode)[0] - reference_bounds(start, mode)[0]) / 1e9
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
    mode = raw["clock_context"]["timing_mode"]
    start, end = timing_pair(sample["query_clock_readings"], mode)
    query_start, _ = reference_bounds(start, mode)
    _, query_end = reference_bounds(end, mode)
    if previous_query_end_ns is not None and query_start < previous_query_end_ns:
        raise ValueError("telemetry reference counter moved backwards")
    if [start.utc_iso, end.utc_iso] != [
        sample["query_started_utc"],
        sample["query_ended_utc"],
    ]:
        raise ValueError("query UTC labels disagree with captured readings")
    inside = (
        reference_bounds(left, mode)[1] <= query_start
        and query_end <= reference_bounds(right, mode)[0]
    )
    return inside, query_end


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
        if (
            left.raw_ns is not None
            and left.read_completed_raw_ns is not None
            and right.raw_ns is not None
            and right.read_completed_raw_ns is not None
        ):
            uncertainty += (
                left.read_completed_raw_ns
                - left.raw_ns
                + right.read_completed_raw_ns
                - right.raw_ns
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
