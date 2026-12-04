from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from flexfrag.cli.experiment import load_scenario
from flexfrag.contracts import JobConfiguration, JobRuntimeState, JobSpec
from flexfrag.contracts.performance import configuration_reward
from flexfrag.experiments.comparison import run_comparison_suite
from flexfrag.experiments.fixed_work_profiles import (
    FixedWorkObservation,
    calibrate_fixed_work_job,
)
from flexfrag.experiments.replicates import summarize_replicates
from flexfrag.experiments.runner import run_experiment
from flexfrag.experiments.scenario import ExperimentScenario, run_scenario
from flexfrag.policies import FIFOPolicy, NoOpPolicy
from flexfrag.policies.candidates import select_profiled_candidates
from flexfrag.policies.objective import ObjectiveParameters, score_decision_objective
from flexfrag.policies.pareto import pareto_configurations
from flexfrag.simulator import SimulationState
from flexfrag.simulator.transition import apply_decision

BASE = Path(__file__).resolve().parents[2] / "examples/tiny-gpu.yaml"


def values() -> dict[str, Any]:
    raw = load_scenario(BASE).model_dump()
    raw["scenario_id"] = "tiny-fixed-work"
    raw["initial_state"]["evaluation_mode"] = "fixed_work"
    raw["objective_parameters"]["evaluation_mode"] = "fixed_work"
    raw["objective_parameters"].pop("goodput_reference_samples_per_second")
    raw["objective_parameters"]["fixed_work_reference_samples_per_second"] = 32
    job = raw["submissions"][0]["job"]
    job["preserve_effective_batch"] = True
    job["configurations"][0]["predicted_goodput_samples_per_second"] = None
    return raw


@pytest.mark.parametrize("policy", ["fifo", "reference", "bounded", "milp", "best_fit"])
def test_null_goodput_fixed_work_finishes_same_work(policy: Any) -> None:
    scenario = ExperimentScenario.model_validate(values())
    result = run_scenario(scenario, policy)
    assert result.job_completions.completed_job_count == 1
    assert result.job_completions.mean_jct_s == 10
    metrics = result.time_weighted_metrics
    assert metrics.evaluation_mode == "fixed_work"
    assert metrics.estimated_processed_samples == 320
    assert metrics.estimated_goodput_samples is None
    assert metrics.average_estimated_goodput_samples_per_second is None
    assert result.final_state.evaluation_mode == "fixed_work"
    assert result.evaluation_mode == "fixed_work"
    for record in result.history:
        if record.decision:
            assert (
                "weighted_goodput_samples_per_second"
                not in record.decision.objective_components
            )


def test_default_zero_goodput_behavior_is_preserved() -> None:
    raw = load_scenario(BASE).model_dump()
    raw["submissions"][0]["job"]["preserve_effective_batch"] = True
    raw["submissions"][0]["job"]["configurations"][0][
        "predicted_goodput_samples_per_second"
    ] = 0
    scenario = ExperimentScenario.model_validate(raw)
    assert run_scenario(scenario, "fifo").job_completions.mean_jct_s == 10
    assert run_scenario(scenario, "reference").job_completions.completed_job_count == 0


@pytest.mark.parametrize("policy", ["fifo", "reference", "bounded", "milp"])
def test_zero_throughput_creates_no_fixed_work(policy: Any) -> None:
    raw = values()
    raw["submissions"][0]["job"]["configurations"][0][
        "predicted_throughput_steps_per_second"
    ] = 0
    result = run_scenario(ExperimentScenario.model_validate(raw), policy)
    assert result.job_completions.completed_job_count == 0
    assert result.time_weighted_metrics.estimated_processed_samples == 0
    assert result.time_weighted_metrics.estimated_goodput_samples is None


@pytest.mark.parametrize(
    "mutation",
    ["unpreserved", "legacy_null", "mode_mismatch", "missing_rate", "wrong_reference"],
)
def test_invalid_fixed_work_inputs_fail_explicitly(mutation: str) -> None:
    raw = values()
    if mutation == "unpreserved":
        raw["submissions"][0]["job"]["preserve_effective_batch"] = False
    elif mutation == "legacy_null":
        raw = load_scenario(BASE).model_dump()
        raw["submissions"][0]["job"]["configurations"][0][
            "predicted_goodput_samples_per_second"
        ] = None
    elif mutation == "mode_mismatch":
        raw["initial_state"]["evaluation_mode"] = "learning_goodput"
    elif mutation == "missing_rate":
        raw["submissions"][0]["job"]["configurations"][0].pop(
            "predicted_throughput_steps_per_second"
        )
    else:
        raw["objective_parameters"]["goodput_reference_samples_per_second"] = 32
    with pytest.raises(ValidationError):
        ExperimentScenario.model_validate(raw)


def test_sia_effective_batch_rounding_is_rejected() -> None:
    job = values()["submissions"][0]["job"]
    job["max_replicas"] = 24
    config = job["configurations"][0]
    config.update(replicas=24, local_batch_size=14, global_batch_size=320)
    assert 24 * 14 == 336
    with pytest.raises(ValidationError, match="effective global batch"):
        JobSpec.model_validate(job)


def pending_state(
    raw: dict[str, Any] | None = None,
) -> tuple[SimulationState, ExperimentScenario]:
    scenario = ExperimentScenario.model_validate(raw or values())
    job = scenario.submissions[0].job
    state = SimulationState.model_validate(
        {
            **scenario.initial_state.model_dump(),
            "jobs": (job,),
            "job_states": (JobRuntimeState(job_id=job.job_id, status="pending"),),
        }
    )
    return state, scenario


def test_score_and_processed_samples_share_observed_rate_and_transition_delay() -> None:
    state, scenario = pending_state()
    policy = FIFOPolicy(restart_cost_s=4)
    decision = policy.schedule(state.to_scheduling_round())
    state = apply_decision(state, decision)
    state = SimulationState.model_validate(
        {
            **state.model_dump(),
            "job_states": (
                {
                    **state.job_states[0].model_dump(),
                    "observed_throughput_steps_per_second": 0.5,
                    "transition_end_time_s": 4,
                    "last_transition_time_s": 0,
                },
            ),
        }
    )
    score = score_decision_objective(
        state,
        NoOpPolicy().schedule(state.to_scheduling_round()),
        scenario.resolved_demands,
        scenario.objective_parameters,
    )
    assert score.weighted_fixed_work_samples_per_second == pytest.approx(9.6)
    assert score.weighted_goodput_samples_per_second is None
    result = run_experiment(
        state, (), NoOpPolicy(), scenario.resolved_demands, horizon_s=30
    )
    assert result.job_completions.mean_jct_s == 24
    assert result.time_weighted_metrics.estimated_processed_samples == 320
    assert result.time_weighted_metrics.estimated_goodput_samples is None


def test_objective_rejects_mismatched_mode_even_for_direct_api() -> None:
    state, scenario = pending_state()
    old = load_scenario(BASE).objective_parameters
    with pytest.raises(ValueError, match="modes must match"):
        score_decision_objective(
            state,
            NoOpPolicy().schedule(state.to_scheduling_round()),
            scenario.resolved_demands,
            old,
        )


def test_pruning_uses_fixed_work_instead_of_learning_credit() -> None:
    job = JobSpec.model_validate(values()["submissions"][0]["job"])
    a = job.configurations[0]
    fast = JobConfiguration.model_validate(
        {
            **a.model_dump(),
            "configuration_id": "fast",
            "predicted_throughput_steps_per_second": 2,
            "predicted_goodput_samples_per_second": 1,
        }
    )
    slow = JobConfiguration.model_validate(
        {
            **a.model_dump(),
            "configuration_id": "slow",
            "predicted_throughput_steps_per_second": 1,
            "predicted_goodput_samples_per_second": 10000,
        }
    )
    assert len(pareto_configurations((fast, slow))) == 2
    assert pareto_configurations((fast, slow), evaluation_mode="fixed_work") == (fast,)
    assert pareto_configurations(
        (fast, slow), evaluation_mode="fixed_work", current_configuration_id="slow"
    ) == (fast, slow)


def test_profile_guided_selection_uses_fixed_work_peak() -> None:
    job = JobSpec.model_validate(values()["submissions"][0]["job"])
    base = job.configurations[0]
    configs = tuple(
        JobConfiguration.model_validate(
            {
                **base.model_dump(),
                "configuration_id": f"level-{gpu}",
                "gpu_milli_per_replica": gpu,
                "predicted_throughput_steps_per_second": rate,
                "predicted_goodput_samples_per_second": gp,
                "attributes": {"profile_observation_count": 2},
            }
        )
        for gpu, rate, gp in [(250, 4, 1000), (500, 8, 1), (1000, 10, 1)]
    )
    job = JobSpec.model_validate({**job.model_dump(), "configurations": configs})
    fixed = select_profiled_candidates(
        job, evaluation_mode="fixed_work", max_intermediate_levels=0
    )
    legacy = select_profiled_candidates(job, max_intermediate_levels=0)
    assert {c.total_gpu_milli for c in fixed} == {250, 1000}
    assert {c.total_gpu_milli for c in legacy} == {250}


def test_fixed_work_profiles_keep_unknown_goodput_and_observation_ids() -> None:
    raw = values()
    job = JobSpec.model_validate(raw["submissions"][0]["job"])
    cid = job.configurations[0].configuration_id
    observations = tuple(
        FixedWorkObservation(
            observation_id=f"run-{i}",
            job_id=job.job_id,
            configuration_id=cid,
            source="physical-calibration",
            throughput_steps_per_second=rate,
        )
        for i, rate in enumerate([0.5, 1.5])
    )
    calibrated = calibrate_fixed_work_job(job, observations)
    c = calibrated.configurations[0]
    assert c.predicted_throughput_steps_per_second == 1
    assert c.predicted_goodput_samples_per_second is None
    assert c.attributes["profile_observation_ids"] == "run-0;run-1"
    assert c.attributes["profile_throughput_min_steps_per_second"] == 0.5
    raw["fixed_work_profiles"] = observations
    assert (
        run_scenario(
            ExperimentScenario.model_validate(raw), "bounded"
        ).time_weighted_metrics.estimated_processed_samples
        == 320
    )
    with pytest.raises(ValueError, match="unique"):
        calibrate_fixed_work_job(job, (observations[0], observations[0]))


def test_comparison_and_replicates_do_not_invent_goodput_deltas() -> None:
    raw = values()
    first = ExperimentScenario.model_validate(raw)
    raw["scenario_id"] = "repeat-fixed"
    second = ExperimentScenario.model_validate(raw)
    suite = run_comparison_suite((first, second), ("fifo", "reference", "noop"))
    delta = suite.scenarios[0].deltas[1]
    assert delta.mean_jct_s_delta is None
    assert delta.estimated_goodput_samples_delta is None
    assert delta.estimated_processed_samples_delta == -320
    repeated = summarize_replicates(suite, ("tiny-fixed-work", "repeat-fixed"))
    assert repeated.evaluation_mode == "fixed_work"
    assert repeated.policies[1].estimated_goodput_samples_delta is None
    spread = repeated.policies[1].estimated_processed_samples_delta
    assert spread is not None and spread.mean == -320


def test_fixed_work_configuration_reward_has_no_learning_dependency() -> None:
    c = JobConfiguration.model_validate(
        values()["submissions"][0]["job"]["configurations"][0]
    )
    assert configuration_reward(c, "fixed_work") == 32
    with pytest.raises(ValueError, match="explicit goodput"):
        configuration_reward(c, "learning_goodput")


def test_throughput_only_pair_interference_changes_reward_and_completions() -> None:
    from flexfrag.contracts.interference import GPUPairRateEstimate
    from flexfrag.policies.objective import score_decision_objective

    state, scenario = pending_state()
    template = state.jobs[0].model_dump()
    template["configurations"][0]["gpu_milli_per_replica"] = 500
    jobs = tuple(
        JobSpec.model_validate({**template, "job_id": name})
        for name in ("job-a", "job-b")
    )
    pending = SimulationState.model_validate(
        {
            **state.model_dump(),
            "jobs": jobs,
            "job_states": tuple(
                JobRuntimeState(job_id=j.job_id, status="pending") for j in jobs
            ),
        }
    )
    active = apply_decision(
        pending, FIFOPolicy().schedule(pending.to_scheduling_round())
    )
    cid = jobs[0].configurations[0].configuration_id
    pair = GPUPairRateEstimate(
        first_job_id="job-a",
        second_job_id="job-b",
        first_configuration_id=cid,
        second_configuration_id=cid,
        gpu_type="a100",
        observation_count=2,
        sources=("synthetic-pair",),
        first_throughput_steps_per_second=1,
        second_throughput_steps_per_second=0.5,
    )
    active = SimulationState.model_validate(
        {**active.model_dump(), "gpu_pair_rates": (pair,)}
    )
    params = ObjectiveParameters.model_validate(
        {**scenario.objective_parameters.model_dump(), "horizon_s": 20}
    )
    score = score_decision_objective(
        active,
        NoOpPolicy().schedule(active.to_scheduling_round()),
        scenario.resolved_demands,
        params,
    )
    assert score.weighted_fixed_work_samples_per_second == 32
    assert score.weighted_goodput_samples_per_second is None
    result = run_experiment(
        active, (), NoOpPolicy(), scenario.resolved_demands, horizon_s=20
    )
    assert result.time_weighted_metrics.estimated_processed_samples == 640
    assert result.time_weighted_metrics.estimated_goodput_samples is None
    assert sorted(j.completion_time_s for j in result.job_completions.jobs) == [10, 15]


@pytest.mark.parametrize("supported", [True, False])
def test_bounded_upgrade_guard_uses_throughput_ranges(supported: bool) -> None:
    from flexfrag.policies import BoundedCandidatePolicy

    state, scenario = pending_state()
    job = state.jobs[0]
    base = job.configurations[0]
    configs = []
    for name, rate in [("slow", 0.5), ("fast", 1.0)]:
        attrs: dict[str, Any] = {"profile_observation_count": 2}
        if supported:
            attrs.update(
                {
                    "profile_throughput_min_steps_per_second": rate - 0.01,
                    "profile_throughput_max_steps_per_second": rate + 0.01,
                }
            )
        configs.append(
            JobConfiguration.model_validate(
                {
                    **base.model_dump(),
                    "configuration_id": name,
                    "predicted_throughput_steps_per_second": rate,
                    "attributes": attrs,
                }
            )
        )
    job = JobSpec.model_validate({**job.model_dump(), "configurations": tuple(configs)})
    pending = SimulationState.model_validate({**state.model_dump(), "jobs": (job,)})
    state = apply_decision(
        pending, FIFOPolicy().schedule(pending.to_scheduling_round())
    )
    state = SimulationState.model_validate(
        {
            **state.model_dump(),
            "job_states": (
                {**state.job_states[0].model_dump(), "safe_iteration_time_s": 0},
            ),
        }
    )
    policy = BoundedCandidatePolicy(
        scenario.resolved_demands,
        scenario.objective_parameters,
        require_observed_upgrade_gain=True,
    )
    decision = policy.schedule(state.to_scheduling_round())
    assert decision.allocations[0].configuration_id == ("fast" if supported else "slow")


@pytest.mark.parametrize("policy", ["reference", "bounded", "milp"])
def test_optimizers_choose_throughput_in_fixed_work_mode(policy: Any) -> None:
    raw = values()
    job = raw["submissions"][0]["job"]
    base = job["configurations"][0]
    job["total_steps"] = 100
    job["configurations"] = [
        {
            **base,
            "configuration_id": "fast",
            "predicted_throughput_steps_per_second": 2,
            "predicted_goodput_samples_per_second": 1,
        },
        {
            **base,
            "configuration_id": "slow",
            "predicted_throughput_steps_per_second": 1,
            "predicted_goodput_samples_per_second": 10000,
        },
    ]
    result = run_scenario(ExperimentScenario.model_validate(raw), policy)
    selected = next(
        record.decision
        for record in result.history
        if record.decision is not None and record.decision.allocations
    )
    assert selected.allocations[0].configuration_id == "fast"
    assert result.time_weighted_metrics.estimated_goodput_samples is None


def test_fixed_work_calibration_rejects_partial_configuration_coverage() -> None:
    raw = values()
    job = raw["submissions"][0]["job"]
    base = job["configurations"][0]
    job["configurations"] = (
        *job["configurations"],
        {**base, "configuration_id": "other"},
    )
    observed = FixedWorkObservation(
        observation_id="one",
        source="calibration-only",
        job_id=job["job_id"],
        configuration_id=base["configuration_id"],
        throughput_steps_per_second=1,
    )
    with pytest.raises(ValueError, match="every configuration"):
        calibrate_fixed_work_job(JobSpec.model_validate(job), (observed,))


def test_fixed_work_score_rejects_mislabeled_learning_credit() -> None:
    from flexfrag.policies.objective import DecisionObjectiveScore

    state, scenario = pending_state()
    decision = FIFOPolicy().schedule(state.to_scheduling_round())
    score = score_decision_objective(
        state, decision, scenario.resolved_demands, scenario.objective_parameters
    )
    with pytest.raises(ValidationError, match="only fixed-work reward"):
        DecisionObjectiveScore.model_validate(
            {
                **score.model_dump(),
                "weighted_goodput_samples_per_second": 32,
            }
        )


def test_old_report_without_processed_metric_stays_unknown() -> None:
    from flexfrag.metrics.summary import TimeWeightedMetrics

    old = run_scenario(load_scenario(BASE), "fifo").time_weighted_metrics.model_dump()
    old.pop("estimated_processed_samples")
    restored = TimeWeightedMetrics.model_validate(old)
    assert restored.estimated_processed_samples is None
    assert restored.estimated_goodput_samples == 320
