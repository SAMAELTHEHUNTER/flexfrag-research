from pathlib import Path
from typing import Literal

import pytest

from flexfrag.cli.experiment import load_scenario
from flexfrag.contracts import JobRuntimeState
from flexfrag.experiments import ExperimentScenario, run_scenario
from flexfrag.metrics import demands_from_recent_arrivals
from flexfrag.simulator import SimulationState

SCENARIO = Path(__file__).resolve().parents[2] / "examples" / "tiny-gpu.yaml"


def test_recent_window_uses_only_admitted_jobs_and_expires() -> None:
    scenario = load_scenario(SCENARIO)
    fallback = scenario.demands
    empty = scenario.initial_state.to_scheduling_round()
    assert demands_from_recent_arrivals(
        empty, fallback, window_s=5.0
    ) == fallback

    admitted = scenario.submissions[0].job
    state = SimulationState(
        timestamp_s=5.0,
        cluster=scenario.initial_state.cluster,
        jobs=(admitted,),
        job_states=(JobRuntimeState(job_id=admitted.job_id, status="pending"),),
    )
    recent = demands_from_recent_arrivals(
        state.to_scheduling_round(), fallback, window_s=6.0
    )
    assert len(recent) == 1
    assert recent[0].configurations == admitted.configurations
    assert recent[0].demand_id == "historical:job-1"

    expired = SimulationState.model_validate({
        **state.model_dump(), "timestamp_s": 10.0,
    })
    assert demands_from_recent_arrivals(
        expired.to_scheduling_round(), fallback, window_s=5.0
    ) == fallback


@pytest.mark.parametrize("policy_name", ["reference", "bounded", "milp"])
def test_policy_uses_recent_arrivals_with_fixed_fallback(
    policy_name: Literal["reference", "bounded", "milp"],
) -> None:
    values = load_scenario(SCENARIO).model_dump()
    other = values["demands"][0].copy()
    other["demand_id"] = "second-baseline-demand"
    values["demands"] += (other,)
    values["recent_demand_window_s"] = 5.0
    scenario = ExperimentScenario.model_validate(values)

    result = run_scenario(scenario, policy_name)
    first_decision = result.history[0].decision
    assert first_decision is not None
    assert first_decision.diagnostics["demand_count"] == 1
    assert result.initial_fragmentation.free_gpu_milli == 1000


def test_window_rejects_nonfinite_or_nonpositive_values() -> None:
    scenario = load_scenario(SCENARIO)
    for window_s in (0.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and positive"):
            demands_from_recent_arrivals(
                scenario.initial_state.to_scheduling_round(),
                scenario.demands,
                window_s=window_s,
            )


def test_future_submission_does_not_change_first_decision() -> None:
    values = load_scenario(SCENARIO).model_dump()
    values["recent_demand_window_s"] = 5.0
    baseline = run_scenario(ExperimentScenario.model_validate(values), "reference")

    later = values["submissions"][0].copy()
    later["event_id"] = "submit-later"
    later["timestamp_s"] = 5.0
    later["sequence"] = 1
    later["job"] = {
        **later["job"],
        "job_id": "later-job",
        "submission_time_s": 5.0,
    }
    values["submissions"] += (later,)
    with_future = run_scenario(
        ExperimentScenario.model_validate(values), "reference"
    )

    first = baseline.history[0].decision
    later_first = with_future.history[0].decision
    assert first is not None and later_first is not None
    assert first.allocations == later_first.allocations
    assert first.objective_components == later_first.objective_components
