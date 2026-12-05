from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import Field

from flexfrag.contracts import ContractModel, Identifier
from flexfrag.experiments.runner import ExperimentResult
from flexfrag.experiments.scenario import ExperimentScenario, run_scenario

PolicyName = Literal[
    "reference",
    "bounded",
    "milp",
    "fifo",
    "best_fit",
    "noop",
    "fgd_fifo_adapter",
    "synergy_tune_adapter",
    "sia_rigid_adapter",
]


class PairedPolicyDelta(ContractModel):
    """Policy metrics minus a baseline on the same scenario and horizon."""

    policy_name: Identifier
    baseline_policy: Identifier
    estimated_goodput_samples_delta: float | None = Field(allow_inf_nan=False)
    estimated_processed_samples_delta: float | None = Field(
        default=None, allow_inf_nan=False
    )
    completed_job_count_delta: int
    mean_jct_s_delta: float | None = Field(default=None, allow_inf_nan=False)
    mean_pending_s_delta: float | None = Field(default=None, allow_inf_nan=False)
    final_fragmentation_ratio_delta: float | None = Field(
        default=None, allow_inf_nan=False
    )
    scheduler_p99_s_delta: float | None = Field(default=None, allow_inf_nan=False)


class ScenarioComparison(ContractModel):
    """Inputs and policy results from one shared fixed-horizon scenario."""

    scenario: ExperimentScenario
    baseline_policy: Identifier
    results: tuple[ExperimentResult, ...]
    deltas: tuple[PairedPolicyDelta, ...]


class ComparisonSuite(ContractModel):
    """Independent comparisons across named scenario inputs."""

    policies: tuple[Identifier, ...]
    baseline_policy: Identifier
    scenarios: tuple[ScenarioComparison, ...]


def _difference(first: float | None, second: float | None) -> float | None:
    if first is None or second is None:
        return None
    return first - second


def _paired_delta(
    result: ExperimentResult,
    baseline: ExperimentResult,
) -> PairedPolicyDelta:
    result_ids = {item.job_id for item in result.job_completions.jobs}
    baseline_ids = {item.job_id for item in baseline.job_completions.jobs}
    same_completed_cohort = bool(result_ids) and result_ids == baseline_ids
    result_pending = result.pending_times
    baseline_pending = baseline.pending_times
    result_runtime = result.scheduler_runtime
    baseline_runtime = baseline.scheduler_runtime
    return PairedPolicyDelta(
        policy_name=result.policy_name,
        baseline_policy=baseline.policy_name,
        estimated_goodput_samples_delta=(
            _difference(
                result.time_weighted_metrics.estimated_goodput_samples,
                baseline.time_weighted_metrics.estimated_goodput_samples,
            )
        ),
        estimated_processed_samples_delta=(
            _difference(
                result.time_weighted_metrics.estimated_processed_samples,
                baseline.time_weighted_metrics.estimated_processed_samples,
            )
        ),
        completed_job_count_delta=(
            result.job_completions.completed_job_count
            - baseline.job_completions.completed_job_count
        ),
        mean_jct_s_delta=(
            _difference(
                result.job_completions.mean_jct_s,
                baseline.job_completions.mean_jct_s,
            )
            if same_completed_cohort
            else None
        ),
        mean_pending_s_delta=_difference(
            result_pending.mean_observed_pending_s if result_pending else None,
            baseline_pending.mean_observed_pending_s if baseline_pending else None,
        ),
        final_fragmentation_ratio_delta=_difference(
            result.final_fragmentation.fragmentation_ratio,
            baseline.final_fragmentation.fragmentation_ratio,
        ),
        scheduler_p99_s_delta=_difference(
            result_runtime.p99_s if result_runtime else None,
            baseline_runtime.p99_s if baseline_runtime else None,
        ),
    )


def run_comparison_suite(
    scenarios: Sequence[ExperimentScenario],
    policies: Sequence[PolicyName],
    *,
    baseline_policy: PolicyName = "fifo",
) -> ComparisonSuite:
    """Run each policy with identical inputs for every named scenario.

    JCT differences are reported only when the completed job IDs match.
    Scenarios remain separate; no cross-workload average is inferred.
    """
    if not scenarios or not policies:
        raise ValueError("comparison needs scenarios and policies")
    policy_names = tuple(policies)
    if len(set(policy_names)) != len(policy_names):
        raise ValueError("comparison policy names must be unique")
    if baseline_policy not in policy_names:
        raise ValueError("baseline policy must be included in policies")
    scenario_ids = [scenario.scenario_id for scenario in scenarios]
    if len(set(scenario_ids)) != len(scenario_ids):
        raise ValueError("comparison scenario IDs must be unique")

    comparisons = []
    for scenario in scenarios:
        results = tuple(run_scenario(scenario, name) for name in policy_names)
        baseline = results[policy_names.index(baseline_policy)]
        comparisons.append(
            ScenarioComparison(
                scenario=scenario,
                baseline_policy=baseline_policy,
                results=results,
                deltas=tuple(
                    _paired_delta(result, baseline)
                    for result in results
                    if result.policy_name != baseline_policy
                ),
            )
        )

    return ComparisonSuite(
        policies=policy_names,
        baseline_policy=baseline_policy,
        scenarios=tuple(comparisons),
    )
