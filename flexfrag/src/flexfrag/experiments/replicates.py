from __future__ import annotations

from collections.abc import Sequence
from statistics import mean, stdev

from pydantic import Field

from flexfrag.contracts import ContractModel, Identifier
from flexfrag.contracts.performance import EvaluationMode
from flexfrag.experiments.comparison import ComparisonSuite, PairedPolicyDelta


class EmpiricalSpread(ContractModel):
    """Across-replicate spread of one paired policy-minus-baseline metric."""

    count: int = Field(ge=2)
    mean: float = Field(allow_inf_nan=False)
    sample_std: float = Field(ge=0, allow_inf_nan=False)
    minimum: float = Field(allow_inf_nan=False)
    maximum: float = Field(allow_inf_nan=False)


class ReplicatePolicySummary(ContractModel):
    """Observed paired variation for one policy on an explicit group."""

    policy_name: Identifier
    baseline_policy: Identifier
    estimated_goodput_samples_delta: EmpiricalSpread | None
    estimated_processed_samples_delta: EmpiricalSpread | None = None
    completed_job_count_delta: EmpiricalSpread
    mean_jct_s_delta: EmpiricalSpread | None = None
    mean_pending_s_delta: EmpiricalSpread | None = None
    final_fragmentation_ratio_delta: EmpiricalSpread | None = None
    scheduler_p99_s_delta: EmpiricalSpread | None = None


class ReplicateSummary(ContractModel):
    """Separate, explicitly selected comparable scenario repetitions."""

    evaluation_mode: EvaluationMode = "learning_goodput"
    scenario_ids: tuple[Identifier, ...] = Field(min_length=2)
    baseline_policy: Identifier
    policies: tuple[ReplicatePolicySummary, ...]


def _spread(values: Sequence[float | int | None]) -> EmpiricalSpread | None:
    # An absent paired value invalidates this metric for the whole group.
    if any(value is None for value in values):
        return None
    numbers = [float(value) for value in values if value is not None]
    return EmpiricalSpread(
        count=len(numbers),
        mean=mean(numbers),
        sample_std=stdev(numbers),
        minimum=min(numbers),
        maximum=max(numbers),
    )


def summarize_replicates(
    suite: ComparisonSuite,
    scenario_ids: Sequence[str],
) -> ReplicateSummary:
    """Describe empirical paired deltas across an explicit comparable group.

    This reports variation in the supplied scenarios, not a confidence
    interval or independent repeated physical measurements.
    """
    ids = tuple(scenario_ids)
    if len(ids) < 2 or len(ids) != len(set(ids)):
        raise ValueError("replicate group needs at least two distinct scenarios")
    cases_by_id = {case.scenario.scenario_id: case for case in suite.scenarios}
    try:
        cases = tuple(cases_by_id[item] for item in ids)
    except KeyError as error:
        raise ValueError(f"unknown replicate scenario: {error.args[0]}") from error

    first = cases[0].scenario
    workload_fields = {
        "scenario_id",
        "initial_state",
        "submissions",
        "profiles",
        "rack_span_observations",
        "distributed_step_observations",
        "gpu_pair_observations",
        "fixed_work_profiles",
        "demands",
        "historical_demand_jobs",
        "historical_demand_source",
    }
    settings = first.model_dump(exclude=workload_fields)
    for case in cases:
        scenario = case.scenario
        if (
            scenario.initial_state.cluster != first.initial_state.cluster
            or scenario.initial_state.evaluation_mode
            != first.initial_state.evaluation_mode
            or scenario.initial_state.timestamp_s != first.initial_state.timestamp_s
            or scenario.model_dump(exclude=workload_fields) != settings
            or case.baseline_policy != suite.baseline_policy
        ):
            raise ValueError(
                "replicate scenarios need the same cluster, time horizon, "
                "policy settings, and baseline"
            )

    summaries = []
    for policy_name in suite.policies:
        if policy_name == suite.baseline_policy:
            continue
        differences: list[PairedPolicyDelta] = []
        for case in cases:
            match = [item for item in case.deltas if item.policy_name == policy_name]
            if len(match) != 1:
                raise ValueError("replicate missing a paired policy delta")
            differences.append(match[0])

        goodput = _spread(
            [item.estimated_goodput_samples_delta for item in differences]
        )
        completed = _spread([item.completed_job_count_delta for item in differences])
        assert completed is not None
        summaries.append(
            ReplicatePolicySummary(
                policy_name=policy_name,
                baseline_policy=suite.baseline_policy,
                estimated_goodput_samples_delta=goodput,
                estimated_processed_samples_delta=_spread(
                    [item.estimated_processed_samples_delta for item in differences]
                ),
                completed_job_count_delta=completed,
                mean_jct_s_delta=_spread(
                    [item.mean_jct_s_delta for item in differences]
                ),
                mean_pending_s_delta=_spread(
                    [item.mean_pending_s_delta for item in differences]
                ),
                final_fragmentation_ratio_delta=_spread(
                    [item.final_fragmentation_ratio_delta for item in differences]
                ),
                scheduler_p99_s_delta=_spread(
                    [item.scheduler_p99_s_delta for item in differences]
                ),
            )
        )

    return ReplicateSummary(
        evaluation_mode=first.initial_state.evaluation_mode,
        scenario_ids=ids,
        baseline_policy=suite.baseline_policy,
        policies=tuple(summaries),
    )
