from __future__ import annotations

from collections.abc import Sequence

from flexfrag.contracts import JobSpec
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
