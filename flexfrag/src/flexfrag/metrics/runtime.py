from __future__ import annotations

from collections.abc import Sequence
from statistics import mean

from pydantic import Field

from flexfrag.contracts import ContractModel, Identifier


class SchedulingCallTiming(ContractModel):
    """Elapsed wall time spent inside a successful policy.schedule call."""

    round_id: Identifier
    timestamp_s: float = Field(ge=0)
    elapsed_s: float = Field(ge=0, allow_inf_nan=False)


class SchedulerRuntimeSummary(ContractModel):
    """Wall-clock scheduler cost, separate from simulation timestamps."""

    calls: tuple[SchedulingCallTiming, ...] = ()
    total_s: float = Field(ge=0, allow_inf_nan=False)
    mean_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    p99_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    max_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @property
    def call_count(self) -> int:
        return len(self.calls)


def summarize_scheduler_runtimes(
    calls: Sequence[SchedulingCallTiming],
) -> SchedulerRuntimeSummary:
    """Summarize successful policy invocations with linear p99 interpolation."""
    if not calls:
        return SchedulerRuntimeSummary(total_s=0.0)
    ordered = sorted(call.elapsed_s for call in calls)
    position = (len(ordered) - 1) * 0.99
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    p99 = ordered[lower] + (position - lower) * (
        ordered[upper] - ordered[lower]
    )
    return SchedulerRuntimeSummary(
        calls=tuple(calls),
        total_s=sum(ordered),
        mean_s=mean(ordered),
        p99_s=p99,
        max_s=ordered[-1],
    )
