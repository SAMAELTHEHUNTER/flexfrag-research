from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence

from pydantic import Field

from flexfrag.contracts import ContractModel


class TrainingWindowMeasurement(ContractModel):
    """End-to-end training throughput, not statistical learning progress."""

    warmup_steps: int = Field(ge=1)
    measured_steps: int = Field(ge=1)
    batch_size: int = Field(ge=2)
    processed_samples: int = Field(ge=1)
    elapsed_s: float = Field(gt=0, allow_inf_nan=False)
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
    if not math.isfinite(start) or not math.isfinite(end) or elapsed <= 0:
        raise ValueError("measurement clock must give a positive finite interval")
    return TrainingWindowMeasurement(
        warmup_steps=warmup_steps,
        measured_steps=measured_steps,
        batch_size=batch_size,
        processed_samples=measured_steps * batch_size,
        elapsed_s=elapsed,
        throughput_steps_per_second=measured_steps / elapsed,
        throughput_samples_per_second=measured_steps * batch_size / elapsed,
    )


def select_cpu_affinity(available: Sequence[int], count: int) -> tuple[int, ...]:
    """Select logical CPUs; this is not a CFS quota or an exclusive reservation."""
    cpus = tuple(sorted(set(available)))
    if count < 1 or count > len(cpus):
        raise ValueError("CPU count must fit the process's available CPU affinity")
    return cpus[:count]
