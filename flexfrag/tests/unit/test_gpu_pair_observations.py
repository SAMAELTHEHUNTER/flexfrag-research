from pathlib import Path

import pytest
from pydantic import ValidationError

from flexfrag.cli.experiment import load_scenario
from flexfrag.experiments import (
    ExperimentScenario,
    GPUPairObservation,
    GPUPairRateEstimate,
    summarize_gpu_pair_observations,
)

SCENARIO = Path(__file__).resolve().parents[2] / "examples" / "tiny-gpu.yaml"


def sample(observation_id: str, first_rate: float) -> GPUPairObservation:
    return GPUPairObservation(
        observation_id=observation_id,
        source="paired-gpu-run",
        first_job_id="job-a",
        first_configuration_id="three-quarters",
        second_job_id="job-b",
        second_configuration_id="three-quarters",
        gpu_type="a100",
        first_throughput_steps_per_second=first_rate,
        first_goodput_samples_per_second=first_rate * 32.0,
        second_throughput_steps_per_second=0.5,
        second_goodput_samples_per_second=16.0,
    )


def scenario_with_pair() -> ExperimentScenario:
    values = load_scenario(SCENARIO).model_dump()
    original = values["submissions"][0]
    original["job"]["job_id"] = "job-a"
    original["job"]["configurations"][0]["gpu_milli_per_replica"] = 500
    other = load_scenario(SCENARIO).submissions[0].model_dump()
    other["event_id"] = "submit-b"
    other["job"]["job_id"] = "job-b"
    other["job"]["configurations"][0]["gpu_milli_per_replica"] = 500
    values["submissions"] = (original, other)
    values["gpu_pair_observations"] = (sample("first", 0.75), sample("second", 1.25))
    return ExperimentScenario.model_validate(values)


def test_exact_gpu_pair_observations_aggregate_and_serialize() -> None:
    scenario = scenario_with_pair()
    estimate = summarize_gpu_pair_observations(scenario.gpu_pair_observations)
    assert estimate.observation_count == 2
    assert estimate.sources == ("paired-gpu-run",)
    assert estimate.first_throughput_steps_per_second == 1.0
    assert estimate.first_goodput_samples_per_second == 32.0
    assert estimate.second_goodput_samples_per_second == 16.0
    assert GPUPairRateEstimate.model_validate_json(
        estimate.model_dump_json()
    ) == estimate
    assert ExperimentScenario.model_validate_json(
        scenario.model_dump_json()
    ) == scenario


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("second_job_id", "unknown", "unknown job"),
        ("gpu_type", "t4", "types must match"),
        ("first_configuration_id", "missing", "unknown job"),
    ],
)
def test_pair_rejects_unmatched_job_configuration_or_gpu(
    field: str, value: str, message: str,
) -> None:
    values = scenario_with_pair().model_dump()
    values["gpu_pair_observations"][0][field] = value
    with pytest.raises(ValidationError, match=message):
        ExperimentScenario.model_validate(values)


def test_pair_rejects_impossible_share() -> None:
    values = scenario_with_pair().model_dump()
    values["submissions"][0]["job"]["configurations"][0][
        "gpu_milli_per_replica"
    ] = 750
    with pytest.raises(ValidationError, match="cannot share a device"):
        ExperimentScenario.model_validate(values)


def test_pair_rejects_reversed_ids_and_invalid_rates() -> None:
    with pytest.raises(ValidationError, match="distinct and sorted"):
        GPUPairObservation.model_validate({
            **sample("first", 1.0).model_dump(),
            "first_job_id": "job-b", "second_job_id": "job-a",
        })
    with pytest.raises(ValidationError):
        GPUPairObservation.model_validate({
            **sample("first", 1.0).model_dump(),
            "first_goodput_samples_per_second": float("nan"),
        })
    with pytest.raises(ValueError, match="same exact pair"):
        summarize_gpu_pair_observations((
            sample("first", 1.0),
            sample("second", 1.0).model_copy(update={"second_job_id": "job-c"}),
        ))
