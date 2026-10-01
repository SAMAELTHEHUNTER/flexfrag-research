from pathlib import Path

import pytest
from pydantic import ValidationError

from flexfrag.cli.experiment import load_scenario
from flexfrag.experiments import (
    ConfigurationObservation,
    ExperimentScenario,
    run_scenario,
)

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def observation(
    observation_id: str,
    *,
    job_id: str = "job-1",
    configuration_id: str = "three-quarters",
    throughput: float = 3.0,
    goodput: float = 96.0,
) -> ConfigurationObservation:
    return ConfigurationObservation(
        observation_id=observation_id,
        source="short-gpu-run",
        job_id=job_id,
        configuration_id=configuration_id,
        throughput_steps_per_second=throughput,
        goodput_samples_per_second=goodput,
    )


def test_profiled_scenario_uses_observed_configuration_mean() -> None:
    original = load_scenario(EXAMPLES / "tiny-gpu.yaml")
    scenario = ExperimentScenario.model_validate(
        {
            **original.model_dump(),
            "profiles": (
                observation("sample-1", throughput=2.0, goodput=64.0),
                observation("sample-2", throughput=4.0, goodput=128.0),
            ),
        }
    )

    unprofiled = run_scenario(original, "reference")
    profiled = run_scenario(scenario, "reference")
    assert unprofiled.job_completions.mean_jct_s == 10.0
    assert profiled.job_completions.mean_jct_s == pytest.approx(10.0 / 3.0)
    configuration = profiled.final_state.job_by_id(
        "job-1"
    ).configuration_by_id("three-quarters")
    assert configuration.predicted_throughput_steps_per_second == 3.0
    assert configuration.predicted_goodput_samples_per_second == 96.0
    assert configuration.attributes["profile_observation_count"] == 2
    assert configuration.attributes["profile_sources"] == "short-gpu-run"
    assert configuration.attributes["profile_goodput_min_samples_per_second"] == 64.0
    assert configuration.attributes["profile_goodput_max_samples_per_second"] == 128.0
    assert ExperimentScenario.model_validate_json(
        scenario.model_dump_json()
    ) == scenario


def test_profile_requires_every_configuration_of_profiled_job() -> None:
    original = load_scenario(EXAMPLES / "heterogeneous-two-jobs.yaml")
    with pytest.raises(ValidationError, match="every configuration"):
        ExperimentScenario.model_validate(
            {
                **original.model_dump(),
                "profiles": (
                    observation(
                        "one",
                        job_id="flexible",
                        configuration_id="flexible-a100",
                    ),
                ),
            }
        )


def test_profile_rejects_unknown_jobs_and_duplicate_observation_ids() -> None:
    original = load_scenario(EXAMPLES / "tiny-gpu.yaml")
    with pytest.raises(ValidationError, match="submitted jobs"):
        ExperimentScenario.model_validate(
            {
                **original.model_dump(),
                "profiles": (observation("one", job_id="unknown"),),
            }
        )

    with pytest.raises(ValidationError, match="observation IDs"):
        ExperimentScenario.model_validate(
            {
                **original.model_dump(),
                "profiles": (observation("one"), observation("one")),
            }
        )


def test_single_observation_does_not_claim_an_observed_range() -> None:
    original = load_scenario(EXAMPLES / "tiny-gpu.yaml")
    scenario = ExperimentScenario.model_validate(
        {**original.model_dump(), "profiles": (observation("only"),)}
    )
    result = run_scenario(scenario, "reference")
    attributes = result.final_state.job_by_id("job-1").configurations[0].attributes
    assert attributes["profile_observation_count"] == 1
    assert "profile_goodput_min_samples_per_second" not in attributes


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -1.0])
def test_profile_rejects_invalid_rates(invalid: float) -> None:
    with pytest.raises(ValidationError):
        observation("bad", throughput=invalid)
