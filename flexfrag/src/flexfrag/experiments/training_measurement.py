from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TypeVar

from pydantic import Field

from flexfrag.contracts import ContractModel

Batch = TypeVar("Batch")


def cycle_training_batches(loader: Iterable[Batch]) -> Iterator[Batch]:
    """Repeat a re-iterable full-batch loader without truncating long windows."""
    while True:
        nonempty = False
        for batch in loader:
            nonempty = True
            yield batch
        if not nonempty:
            raise ValueError("training loader must produce full batches on every epoch")


class TrainingWindowMeasurement(ContractModel):
    """End-to-end training throughput, not statistical learning progress."""

    warmup_steps: int = Field(ge=1)
    measured_steps: int = Field(ge=1)
    batch_size: int = Field(ge=2)
    processed_samples: int = Field(ge=1)
    elapsed_s: float = Field(gt=0, allow_inf_nan=False)
    minimum_elapsed_s: float = Field(default=0, ge=0, allow_inf_nan=False)
    throughput_steps_per_second: float = Field(gt=0, allow_inf_nan=False)
    throughput_samples_per_second: float = Field(gt=0, allow_inf_nan=False)
    goodput_samples_per_second: None = None


def measure_training_window(
    step: Callable[[], int],
    synchronize: Callable[[], None],
    *,
    warmup_steps: int,
    measured_steps: int,
    batch_size: int,
    minimum_elapsed_s: float = 0,
    clock: Callable[[], float] = time.perf_counter,
) -> TrainingWindowMeasurement:
    """Exclude warmup, drain queued GPU work at both timing boundaries.

    A step includes fetching its batch, transfer, forward, backward and update.
    No per-step synchronization is introduced into the measured window.
    """
    if warmup_steps < 1 or measured_steps < 1 or batch_size < 2:
        raise ValueError(
            "positive warmup/measurement steps and batch >= 2 are required"
        )
    if not math.isfinite(minimum_elapsed_s) or minimum_elapsed_s < 0:
        raise ValueError("minimum elapsed time must be finite and nonnegative")

    def checked_step() -> None:
        samples = step()
        if isinstance(samples, bool) or samples != batch_size:
            raise ValueError("every training step must process the fixed batch size")

    for _ in range(warmup_steps):
        checked_step()
    synchronize()
    start = clock()
    for _ in range(measured_steps):
        checked_step()
    synchronize()
    end = clock()
    elapsed = end - start
    if (
        not math.isfinite(start)
        or not math.isfinite(end)
        or not math.isfinite(elapsed)
        or elapsed <= 0
    ):
        raise ValueError("measurement clock must give a positive finite interval")
    if elapsed < minimum_elapsed_s:
        raise ValueError(
            f"measured window {elapsed:.6f}s is shorter than required "
            f"{minimum_elapsed_s:.6f}s; increase the common fixed step count"
        )
    return TrainingWindowMeasurement(
        warmup_steps=warmup_steps,
        measured_steps=measured_steps,
        batch_size=batch_size,
        processed_samples=measured_steps * batch_size,
        elapsed_s=elapsed,
        minimum_elapsed_s=minimum_elapsed_s,
        throughput_steps_per_second=measured_steps / elapsed,
        throughput_samples_per_second=measured_steps * batch_size / elapsed,
    )


def select_cpu_affinity(available: Sequence[int], count: int) -> tuple[int, ...]:
    """Select logical CPUs; this is not a CFS quota or an exclusive reservation."""
    cpus = tuple(sorted(set(available)))
    if count < 1 or count > len(cpus):
        raise ValueError("CPU count must fit the process's available CPU affinity")
    return cpus[:count]


def parse_cpu_affinity(value: str, available: Sequence[int]) -> tuple[int, ...]:
    """Validate explicit logical IDs, without silently changing unavailable IDs."""
    fields = value.split(",")
    if not fields or any(
        not field.strip().isascii() or not field.strip().isdigit() for field in fields
    ):
        raise ValueError("CPUs must be comma-separated nonnegative integer IDs")
    requested = tuple(int(field.strip()) for field in fields)
    if len(requested) != len(set(requested)):
        raise ValueError("CPU IDs must be distinct")
    if not set(requested).issubset(available):
        raise ValueError("requested CPUs are outside the available process affinity")
    return tuple(sorted(requested))
