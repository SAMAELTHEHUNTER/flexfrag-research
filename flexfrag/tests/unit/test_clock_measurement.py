import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from flexfrag.cli import probe_clocks as cli
from flexfrag.experiments import clock_measurement as cm


def context() -> dict[str, Any]:
    return {
        "timing_mode": cm.TIMING_MODE,
        "boot_id": "boot",
        "time_namespace": "time:[test]",
        "monotonic": True,
        "implementation": "counter",
        "shared_context_available": True,
    }


def reading(perf: int, utc: int, raw: int | None) -> cm.ClockReading:
    return cm.ClockReading(
        perf_counter_ns=perf,
        utc_ns=utc,
        raw_ns=raw,
        read_completed_perf_counter_ns=perf + 100,
    )


def test_clock_probe_retains_utc_steps_and_missing_raw_without_changing_rates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cm, "clock_context", context)
    values = iter(
        [
            reading(1_000_000_000, 10_000_000_000, None),
            reading(2_000_000_000, 9_000_000_000, None),
            reading(3_000_000_000, 10_000_000_000, None),
        ]
    )
    sleeps: list[float] = []
    report = cm.probe_clocks(3, 1, capture=lambda: next(values), sleep=sleeps.append)
    assert sleeps == [1, 1]
    result = report["comparison"]
    assert result["perf_elapsed_s"] == 2
    assert result["utc_elapsed_s"] == 0
    assert result["utc_backward_intervals"] == 1
    assert result["raw_elapsed_s"] is None
    assert not result["raw_available_for_every_reading"]
    assert not result["clock_accuracy_certified"]


def test_raw_disagreement_is_diagnostic_not_a_rate_correction() -> None:
    result = cm.compare_clocks(
        [
            reading(1_000_000_000, 1_000_000_000, 1_000_000_000),
            reading(2_000_000_000, 2_000_000_000, 3_000_000_000),
        ]
    )
    assert result["raw_discrepancy_intervals"] == 1
    assert result["perf_elapsed_s"] == 1
    assert result["raw_elapsed_s"] == 2


@pytest.mark.parametrize("interval", [0.0, -1.0, float("nan"), float("inf"), 11.0])
def test_invalid_probe_does_not_sleep(interval: float) -> None:
    with pytest.raises(ValueError):
        cm.probe_clocks(2, interval)


def test_performance_counter_must_not_reverse() -> None:
    with pytest.raises(ValueError, match="ordered"):
        cm.compare_clocks([reading(200, 100, 100), reading(100, 200, 200)])
    with pytest.raises(ValueError, match="backwards"):
        cm.ClockReading(
            perf_counter_ns=200, utc_ns=1, read_completed_perf_counter_ns=100
        )


def test_missing_namespace_can_be_diagnosed_but_not_used_for_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(path: str) -> str:
        raise FileNotFoundError(path)

    monkeypatch.setattr(os, "readlink", unavailable)
    c = cm.clock_context()
    assert c["time_namespace"] is None
    assert not c["shared_context_available"]
    with pytest.raises(ValueError, match="identity unavailable"):
        cm.validate_context(c)


def test_capture_preserves_missing_raw_and_records_capture_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counter = iter([100, 110])

    def unavailable(clock: int) -> int:
        raise OSError("unavailable")

    monkeypatch.setattr(time, "perf_counter_ns", lambda: next(counter))
    monkeypatch.setattr(time, "time_ns", lambda: 500)
    monkeypatch.setattr(time, "clock_gettime_ns", unavailable)
    r = cm.capture_clock()
    assert r.perf_counter_ns == 100
    assert r.read_completed_perf_counter_ns == 110
    assert r.raw_ns is None
    assert r.utc_ns == 500


def test_probe_context_change_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    contexts = iter([context(), {**context(), "boot_id": "other"}])
    monkeypatch.setattr(cm, "clock_context", lambda: next(contexts))
    values = iter([reading(1_000_000_000, 1, None), reading(2_000_000_000, 2, None)])
    with pytest.raises(ValueError, match="context changed"):
        cm.probe_clocks(2, 1, capture=lambda: next(values), sleep=lambda _: None)


def test_cli_writes_probe_once_and_never_imports_torch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(cli, "command_output", lambda command: None)
    monkeypatch.setattr(cm, "clock_context", context)
    report = cm.probe_clocks(
        2,
        1,
        capture=iter(
            [reading(1_000_000_000, 1, None), reading(2_000_000_000, 2, None)]
        ).__next__,
        sleep=lambda _: None,
    )
    monkeypatch.setattr(cm, "probe_clocks", lambda samples, interval: report)
    output = tmp_path / "probe.json"
    assert cli.main(["--output", str(output)]) == 0
    data = json.loads(output.read_text())
    assert data["comparison"]["perf_elapsed_s"] == 1
    assert data["environment"]["source_sha256"]
    with pytest.raises(FileExistsError):
        cli.main(["--output", str(output)])


def raw_context() -> dict[str, Any]:
    return {
        **context(),
        "timing_mode": cm.RAW_TIMING_MODE,
        "implementation": "clock_gettime(CLOCK_MONOTONIC_RAW)",
    }


def raw_window() -> dict[str, Any]:
    # RAW advances 100 seconds; adjusted monotonic advances 101 seconds.
    readings = [
        cm.ClockReading(
            perf_counter_ns=10_000_000_000,
            utc_ns=10_000_000_000,
            raw_ns=10_000_000_000,
            read_completed_perf_counter_ns=10_000_000_100,
            read_completed_raw_ns=10_000_000_100,
        ),
        cm.ClockReading(
            perf_counter_ns=111_000_000_000,
            utc_ns=111_000_000_000,
            raw_ns=110_000_000_000,
            read_completed_perf_counter_ns=111_000_000_100,
            read_completed_raw_ns=110_000_000_100,
        ),
    ]
    return {
        "clock_context": raw_context(),
        "measurement_clock_readings": [r.model_dump() for r in readings],
        "measurement_bounds_utc": [r.utc_iso for r in readings],
        "measurement": {"elapsed_s": 100.0},
    }


def test_raw_window_uses_raw_elapsed_instead_of_adjusted_monotonic() -> None:
    raw = raw_window()
    left, right = cm.verify_window_timing(raw)
    assert cm.reference_bounds(right, cm.RAW_TIMING_MODE)[0] == 110_000_000_000
    assert right.perf_counter_ns - left.perf_counter_ns == 101_000_000_000
    raw["measurement"]["elapsed_s"] = 101
    with pytest.raises(ValueError, match="elapsed"):
        cm.verify_window_timing(raw)


@pytest.mark.parametrize("field", ["raw_ns", "read_completed_raw_ns"])
def test_raw_window_has_no_fallback_to_available_performance_counter(
    field: str,
) -> None:
    raw = raw_window()
    raw["measurement_clock_readings"][0][field] = None
    with pytest.raises(ValueError):
        cm.verify_window_timing(raw)


def test_raw_capture_brackets_all_diagnostic_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    perf = iter([100, 110])
    raw = iter([20, 23])
    monkeypatch.setattr(time, "perf_counter_ns", lambda: next(perf))
    monkeypatch.setattr(time, "clock_gettime_ns", lambda clock: next(raw))
    monkeypatch.setattr(time, "time_ns", lambda: 200)
    captured = cm.capture_clock(cm.RAW_TIMING_MODE)
    assert cm.reference_bounds(captured, cm.RAW_TIMING_MODE) == (20, 23)
    assert captured.utc_ns == 200


def test_raw_clock_unavailable_is_explicit_and_diagnostic_probe_stays_usable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(time, "CLOCK_MONOTONIC_RAW")
    with pytest.raises(RuntimeError, match="no fallback"):
        cm.clock_context(cm.RAW_TIMING_MODE)
    with pytest.raises(ValueError, match="RAW timing requires"):
        cm.capture_clock(cm.RAW_TIMING_MODE)
    assert cm.capture_clock().raw_ns is None


def test_raw_query_selection_uses_raw_even_if_perf_is_outside() -> None:
    raw = raw_window()
    readings = [
        cm.ClockReading(
            perf_counter_ns=t,
            utc_ns=t,
            raw_ns=r,
            read_completed_perf_counter_ns=t + 100,
            read_completed_raw_ns=r + 100,
        )
        for t, r in [
            (200_000_000_000, 20_000_000_000),
            (201_000_000_000, 21_000_000_000),
        ]
    ]
    sample = {
        "clock_context": raw_context(),
        "query_clock_readings": [r.model_dump() for r in readings],
        "query_started_utc": readings[0].utc_iso,
        "query_ended_utc": readings[1].utc_iso,
    }
    inside, end_ns = cm.query_inside_window(sample, raw)
    assert inside
    assert end_ns == 21_000_000_100
    with pytest.raises(ValueError, match="reference counter"):
        cm.query_inside_window(sample, raw, previous_query_end_ns=end_ns)
