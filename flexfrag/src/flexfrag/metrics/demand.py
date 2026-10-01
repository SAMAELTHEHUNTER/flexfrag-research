from __future__ import annotations

import math
from collections.abc import Sequence

from flexfrag.contracts import JobSpec, SchedulingRound
from flexfrag.metrics.fragmentation import FragmentationDemand


def demands_from_history(
    jobs: Sequence[JobSpec],
) -> tuple[FragmentationDemand, ...]:
    """Use each distinct historical arrival once as an empirical demand sample.

    Historical jobs are separate from the evaluation workload. Alternative
    configurations of one job remain one demand, so one flexible arrival is
    counted once rather than once per configuration.
    """
    if not jobs:
        raise ValueError("historical demand jobs cannot be empty")
    identifiers = [job.job_id for job in jobs]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("historical demand job IDs must be unique")
    return tuple(
        FragmentationDemand(
            demand_id=f"historical:{job.job_id}",
            configurations=job.configurations,
            weight=1.0,
        )
        for job in sorted(jobs, key=lambda item: (item.submission_time_s, item.job_id))
    )


def demands_from_recent_arrivals(
    scheduling_round: SchedulingRound,
    fallback: Sequence[FragmentationDemand],
    *,
    window_s: float,
) -> tuple[FragmentationDemand, ...]:
    """Use only jobs admitted by this round within a trailing time window.

    Before an arrival enters the window, use the fixed historical demand
    sample. This function cannot inspect future submission events.
    """
    if not math.isfinite(window_s) or window_s <= 0:
        raise ValueError("recent demand window must be finite and positive")
    if not fallback:
        raise ValueError("fallback demands cannot be empty")
    recent = tuple(
        job
        for job in scheduling_round.jobs
        if scheduling_round.timestamp_s - window_s < job.submission_time_s
        <= scheduling_round.timestamp_s
    )
    return demands_from_history(recent) if recent else tuple(fallback)
