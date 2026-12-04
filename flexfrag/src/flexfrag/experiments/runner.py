from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

from pydantic import Field

from flexfrag.contracts import ContractModel, Identifier
from flexfrag.contracts.performance import EvaluationMode
from flexfrag.metrics import (
    FragmentationDemand,
    FragmentationMetrics,
    JobCompletionSummary,
    PendingTimeSummary,
    SchedulerRuntimeSummary,
    TimeWeightedMetrics,
    calculate_fragmentation_metrics,
    summarize_job_completions,
    summarize_pending_times,
    summarize_scheduler_runtimes,
    summarize_time_weighted_metrics,
)
from flexfrag.metrics.fixed_work import FixedWorkAccounting, summarize_fixed_work
from flexfrag.policies import (
    BoundedCandidatePolicy,
    ReferencePolicy,
    SchedulingPolicy,
)
from flexfrag.simulator import (
    ExperimentEndEvent,
    SchedulingTickEvent,
    SimulationBoundaryRecord,
    SimulationEngine,
    SimulationEvent,
    SimulationState,
)


class ExperimentResult(ContractModel):
    """State, boundary history, and metrics at a fixed horizon."""

    evaluation_mode: EvaluationMode = "learning_goodput"
    policy_name: Identifier
    start_time_s: float = Field(ge=0)
    horizon_s: float = Field(ge=0)
    final_state: SimulationState
    history: tuple[SimulationBoundaryRecord, ...]
    time_weighted_metrics: TimeWeightedMetrics
    job_completions: JobCompletionSummary
    initial_fragmentation: FragmentationMetrics
    final_fragmentation: FragmentationMetrics
    fixed_work_accounting: FixedWorkAccounting | None = None
    pending_times: PendingTimeSummary | None = None
    scheduler_runtime: SchedulerRuntimeSummary | None = None


def run_experiment(
    initial_state: SimulationState,
    events: Iterable[SimulationEvent],
    policy: SchedulingPolicy,
    demands: Sequence[FragmentationDemand],
    *,
    horizon_s: float,
    max_boundaries: int = 10_000,
    max_pending_wait_s: float | None = None,
) -> ExperimentResult:
    """Run all boundaries through a shared observation horizon."""

    if not math.isfinite(horizon_s) or horizon_s <= initial_state.timestamp_s:
        raise ValueError("horizon_s must be finite and later than the initial time")
    if type(max_boundaries) is not int or max_boundaries < 2:
        raise ValueError("max_boundaries must be an integer of at least 2")

    if isinstance(policy, ReferencePolicy | BoundedCandidatePolicy):
        if (
            max_pending_wait_s is not None
            and max_pending_wait_s != policy.max_pending_wait_s
        ):
            raise ValueError("runner pending-wait threshold differs from policy")
        max_pending_wait_s = policy.max_pending_wait_s

    supplied_events = tuple(events)
    if any(event.timestamp_s > horizon_s for event in supplied_events):
        raise ValueError("submission events cannot be after the horizon")

    used_ids = {event.event_id for event in supplied_events}

    def unique_id(prefix: str) -> str:
        candidate = prefix
        while candidate in used_ids:
            candidate += "-"
        used_ids.add(candidate)
        return candidate

    start = SchedulingTickEvent(
        event_id=unique_id("experiment-start"),
        timestamp_s=initial_state.timestamp_s,
        sequence=0,
    )
    end = ExperimentEndEvent(
        event_id=unique_id("experiment-end"),
        timestamp_s=horizon_s,
        sequence=0,
    )

    initial_fragmentation = calculate_fragmentation_metrics(initial_state, demands)
    engine = SimulationEngine(
        initial_state,
        events=(*supplied_events, start, end),
        policy=policy,
        max_pending_wait_s=max_pending_wait_s,
    )

    while engine.now_s < horizon_s:
        if len(engine.history) >= max_boundaries:
            raise RuntimeError("experiment exceeded max_boundaries")
        engine.process_next_boundary()

    history = engine.history
    weighted = summarize_time_weighted_metrics(engine.initial_snapshot_metrics, history)
    accounting = (
        summarize_fixed_work(initial_state, engine.state)
        if initial_state.evaluation_mode == "fixed_work"
        else None
    )
    if accounting is not None and (
        weighted.estimated_processed_samples is None
        or not math.isclose(
            accounting.observed_processed_samples,
            weighted.estimated_processed_samples,
            rel_tol=1e-8,
            abs_tol=1e-6,
        )
    ):
        raise ValueError("integrated throughput disagrees with fixed-work progress")
    return ExperimentResult(
        evaluation_mode=initial_state.evaluation_mode,
        policy_name=policy.name,
        start_time_s=initial_state.timestamp_s,
        horizon_s=horizon_s,
        final_state=engine.state,
        history=history,
        time_weighted_metrics=weighted,
        fixed_work_accounting=accounting,
        job_completions=summarize_job_completions(engine.state, history),
        pending_times=summarize_pending_times(initial_state, engine.state, history),
        scheduler_runtime=summarize_scheduler_runtimes(engine.decision_timings),
        initial_fragmentation=initial_fragmentation,
        final_fragmentation=calculate_fragmentation_metrics(engine.state, demands),
    )
