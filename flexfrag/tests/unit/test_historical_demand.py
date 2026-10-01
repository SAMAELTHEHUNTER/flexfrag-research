from pathlib import Path

import pytest
from pydantic import ValidationError

from flexfrag.cli.experiment import load_scenario
from flexfrag.experiments import ExperimentScenario, run_scenario
from flexfrag.metrics import demands_from_history

SCENARIO = Path(__file__).resolve().parents[2] / "examples" / "tiny-gpu.yaml"


def historical_scenario() -> ExperimentScenario:
    values = load_scenario(SCENARIO).model_dump()
    prior = values["submissions"][0]["job"].copy()
    prior["job_id"] = "historical-job"
    prior["configurations"] = tuple(
        {
            **configuration,
            "gpu_milli_per_replica": 500,
        }
        for configuration in prior["configurations"]
    )
    values["demands"] = ()
    values["historical_demand_jobs"] = (prior,)
    values["historical_demand_source"] = "training-trace"
    return ExperimentScenario.model_validate(values)


def test_historical_arrivals_derive_stable_empirical_demand() -> None:
    scenario = historical_scenario()
    demands = demands_from_history(scenario.historical_demand_jobs)

    assert scenario.resolved_demands == demands
    assert len(demands) == 1
    assert demands[0].demand_id == "historical:historical-job"
    assert demands[0].weight == 1.0
    assert demands[0].configurations[0].gpu_milli_per_replica == 500
    assert ExperimentScenario.model_validate_json(
        scenario.model_dump_json()
    ) == scenario

    reference = run_scenario(scenario, "reference")
    noop = run_scenario(scenario, "noop")
    assert reference.initial_fragmentation == noop.initial_fragmentation
    assert reference.job_completions.completed_job_count == 1
    assert noop.job_completions.completed_job_count == 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"historical_demand_source": None}, "require a source"),
        ({"historical_demand_jobs": ()}, "either explicit demands"),
        ({"demands": "explicit"}, "either explicit demands"),
    ],
)
def test_scenario_requires_one_documented_demand_source(
    change: dict[str, object], message: str,
) -> None:
    values = historical_scenario().model_dump()
    if change.get("demands") == "explicit":
        values["demands"] = load_scenario(SCENARIO).model_dump()["demands"]
    else:
        values.update(change)
    with pytest.raises(ValidationError, match=message):
        ExperimentScenario.model_validate(values)


def test_historical_trace_cannot_include_evaluation_job() -> None:
    values = historical_scenario().model_dump()
    values["historical_demand_jobs"][0]["job_id"] = "job-1"
    with pytest.raises(ValidationError, match="separate from evaluation"):
        ExperimentScenario.model_validate(values)


def test_historical_demand_counts_flexible_job_once() -> None:
    job = historical_scenario().historical_demand_jobs[0]
    second = job.configurations[0].model_copy(
        update={"configuration_id": "smaller", "gpu_milli_per_replica": 250}
    )
    flexible = job.model_copy(
        update={"configurations": (job.configurations[0], second)}
    )
    demands = demands_from_history((flexible,))
    assert len(demands) == 1
    assert len(demands[0].configurations) == 2


def test_historical_demand_rejects_duplicate_arrivals() -> None:
    job = historical_scenario().historical_demand_jobs[0]
    with pytest.raises(ValueError, match="must be unique"):
        demands_from_history((job, job))
