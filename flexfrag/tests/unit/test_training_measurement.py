import argparse
import os
from itertools import islice
from pathlib import Path

import pytest

from flexfrag.cli import profile_training
from flexfrag.experiments.training_measurement import (
    TrainingWindowMeasurement,
    cycle_training_batches,
    measure_training_window,
    parse_cpu_affinity,
    select_cpu_affinity,
)


def test_window_excludes_warmup_and_drains_gpu_at_both_boundaries() -> None:
    calls: list[str] = []
    times = iter((100.0, 102.0))

    def step() -> int:
        calls.append("step")
        return 8

    def synchronize() -> None:
        calls.append("sync")

    def clock() -> float:
        calls.append("clock")
        return next(times)

    result = measure_training_window(
        step,
        synchronize,
        warmup_steps=2,
        measured_steps=3,
        batch_size=8,
        clock=clock,
    )
    assert calls == [
        "step",
        "step",
        "sync",
        "clock",
        "step",
        "step",
        "step",
        "sync",
        "clock",
    ]
    assert result.elapsed_s == 2
    assert result.processed_samples == 24
    assert result.throughput_steps_per_second == 1.5
    assert result.throughput_samples_per_second == 12
    assert result.goodput_samples_per_second is None
    assert (
        TrainingWindowMeasurement.model_validate_json(result.model_dump_json())
        == result
    )


@pytest.mark.parametrize(
    ("warmup", "steps", "batch"),
    [
        (0, 3, 8),
        (2, 0, 8),
        (2, 3, 1),
        (-1, 3, 8),
    ],
)
def test_invalid_window_does_not_run_training(
    warmup: int, steps: int, batch: int
) -> None:
    def forbidden() -> int:
        raise AssertionError("must validate before running")

    with pytest.raises(ValueError, match="required"):
        measure_training_window(
            forbidden,
            lambda: None,
            warmup_steps=warmup,
            measured_steps=steps,
            batch_size=batch,
        )


@pytest.mark.parametrize("samples", [0, 7, 9, True])
def test_short_or_inconsistent_batches_are_rejected(samples: int) -> None:
    with pytest.raises(ValueError, match="fixed batch size"):
        measure_training_window(
            lambda: samples,
            lambda: None,
            warmup_steps=1,
            measured_steps=1,
            batch_size=8,
        )


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (1.0, 1.0),
        (2.0, 1.0),
        (float("nan"), 2.0),
        (1.0, float("inf")),
    ],
)
def test_invalid_timing_does_not_produce_a_rate(start: float, end: float) -> None:
    times = iter((start, end))
    with pytest.raises(ValueError, match="positive finite interval"):
        measure_training_window(
            lambda: 8,
            lambda: None,
            warmup_steps=1,
            measured_steps=1,
            batch_size=8,
            clock=lambda: next(times),
        )


def test_failed_training_does_not_produce_a_measurement() -> None:
    def step() -> int:
        raise RuntimeError("training failed")

    with pytest.raises(RuntimeError, match="training failed"):
        measure_training_window(
            step,
            lambda: None,
            warmup_steps=1,
            measured_steps=1,
            batch_size=8,
        )


def test_cpu_selection_uses_available_logical_ids_without_assuming_zero() -> None:
    assert select_cpu_affinity((7, 3, 5, 3), 2) == (3, 5)


@pytest.mark.parametrize("count", [0, -1, 4])
def test_cpu_selection_rejects_unavailable_capacity(count: int) -> None:
    with pytest.raises(ValueError, match="available CPU affinity"):
        select_cpu_affinity((2, 5), count)


def test_cli_help_does_not_require_pytorch(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        profile_training.main(["--help"])
    assert error.value.code == 0
    assert "--cpu-count" in capsys.readouterr().out


def test_cli_restores_affinity_after_failed_profile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    applied: list[tuple[int, ...]] = []
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {2, 3})
    monkeypatch.setattr(
        os,
        "sched_setaffinity",
        lambda pid, cpus: applied.append(tuple(cpus)),
    )

    def failed(
        args: argparse.Namespace,
        available: tuple[int, ...],
        selected: tuple[int, ...],
    ) -> int:
        assert available == (2, 3)
        assert selected == (2,)
        raise RuntimeError("no CUDA")

    monkeypatch.setattr(profile_training, "run_profile", failed)
    with pytest.raises(RuntimeError, match="no CUDA"):
        profile_training.main(
            [
                "--run-id",
                "test",
                "--cpu-count",
                "1",
                "--data-root",
                str(tmp_path),
                "--output",
                str(tmp_path / "profile.json"),
            ]
        )
    assert applied == [(2,), (2, 3)]


def test_cli_rejects_existing_output_before_affinity_or_cuda(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "report.json"
    path.write_text("preserve", encoding="utf-8")

    def forbidden(pid: int) -> set[int]:
        raise AssertionError("must reject before selecting affinity")

    monkeypatch.setattr(os, "sched_getaffinity", forbidden)
    with pytest.raises(FileExistsError):
        profile_training.main(
            [
                "--run-id",
                "test",
                "--cpu-count",
                "1",
                "--data-root",
                str(tmp_path),
                "--output",
                str(path),
            ]
        )
    assert path.read_text() == "preserve"


def test_worker_checks_inherited_affinity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {2, 3})
    profile_training.check_worker_affinity((2, 3), 0)
    with pytest.raises(RuntimeError, match="did not inherit"):
        profile_training.check_worker_affinity((2,), 1)


def test_explicit_cpu_ids_preserve_distinct_core_choice() -> None:
    assert parse_cpu_affinity("6, 0,4,2", tuple(range(16))) == (0, 2, 4, 6)


@pytest.mark.parametrize("value", ["", "0,", "-1", "0-4", "0,0", "0,99", "1.0", "a"])
def test_explicit_cpu_ids_reject_invalid_or_unavailable_ids(value: str) -> None:
    with pytest.raises(ValueError):
        parse_cpu_affinity(value, (0, 1, 2, 3))


@pytest.mark.parametrize("minimum", [-1.0, float("nan"), float("inf")])
def test_invalid_minimum_duration_is_rejected_before_running(minimum: float) -> None:
    def forbidden() -> int:
        raise AssertionError("invalid duration must fail before training")

    with pytest.raises(ValueError, match="minimum elapsed time"):
        measure_training_window(
            forbidden,
            lambda: None,
            warmup_steps=1,
            measured_steps=1,
            batch_size=8,
            minimum_elapsed_s=minimum,
        )


@pytest.mark.parametrize("minimum", [1.0, 2.0, 3.0])
def test_duration_guard_preserves_fixed_step_count(minimum: float) -> None:
    clocks = iter((10.0, 12.0))
    count = 0

    def step() -> int:
        nonlocal count
        count += 1
        return 8

    if minimum > 2:
        with pytest.raises(ValueError, match="shorter than required"):
            measure_training_window(
                step,
                lambda: None,
                warmup_steps=1,
                measured_steps=4,
                batch_size=8,
                minimum_elapsed_s=minimum,
                clock=lambda: next(clocks),
            )
    else:
        result = measure_training_window(
            step,
            lambda: None,
            warmup_steps=1,
            measured_steps=4,
            batch_size=8,
            minimum_elapsed_s=minimum,
            clock=lambda: next(clocks),
        )
        assert result.measured_steps == 4
        assert result.minimum_elapsed_s == minimum
    assert count == 5


def test_long_training_windows_cross_epochs_and_keep_full_batches() -> None:
    batches = cycle_training_batches([8, 8, 8])
    assert list(islice(batches, 8)) == [8] * 8
    clocks = iter((0.0, 2.0))
    result = measure_training_window(
        lambda: next(batches),
        lambda: None,
        warmup_steps=1,
        measured_steps=7,
        batch_size=8,
        clock=lambda: next(clocks),
    )
    assert result.processed_samples == 56


def test_empty_epoch_is_rejected_instead_of_looping_forever() -> None:
    with pytest.raises(ValueError, match="full batches on every epoch"):
        next(cycle_training_batches([]))


def test_cli_cpu_options_are_mutually_exclusive(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as error:
        profile_training.main(
            [
                "--run-id",
                "test",
                "--cpu-count",
                "1",
                "--cpus",
                "0,2",
                "--data-root",
                str(tmp_path),
                "--output",
                str(tmp_path / "new.json"),
            ]
        )
    assert error.value.code == 2


def test_cli_explicit_affinity_is_applied_and_restored(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    applied: list[tuple[int, ...]] = []
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3})
    monkeypatch.setattr(
        os, "sched_setaffinity", lambda pid, cpus: applied.append(tuple(cpus))
    )

    def succeed(
        args: argparse.Namespace,
        available: tuple[int, ...],
        selected: tuple[int, ...],
    ) -> int:
        assert selected == (0, 2)
        assert args.minimum_elapsed_s == 30
        return 0

    monkeypatch.setattr(profile_training, "run_profile", succeed)
    assert (
        profile_training.main(
            [
                "--run-id",
                "test",
                "--cpus",
                "0,2",
                "--minimum-elapsed-s",
                "30",
                "--data-root",
                str(tmp_path),
                "--output",
                str(tmp_path / "new.json"),
            ]
        )
        == 0
    )
    assert applied == [(0, 2), (0, 1, 2, 3)]
