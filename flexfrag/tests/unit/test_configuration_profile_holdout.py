import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from flexfrag.cli.experiment import load_scenario
from flexfrag.cli.validate_profiles import load_holdout, main
from flexfrag.experiments import (
    ConfigurationObservation,
    ConfigurationValidationSummary,
    ExperimentScenario,
    validate_configuration_profiles_against_holdout,
)

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "tiny-gpu.yaml"


def observation(
    identifier: str,
    throughput: float,
    goodput: float,
    *,
    configuration_id: str = "three-quarters",
) -> ConfigurationObservation:
    return ConfigurationObservation(
        observation_id=identifier,
        source="separate-run",
        job_id="job-1",
        configuration_id=configuration_id,
        throughput_steps_per_second=throughput,
        goodput_samples_per_second=goodput,
    )


def test_exact_profile_holdout_reports_error_without_refitting() -> None:
    job = load_scenario(EXAMPLE).submissions[0].job
    training = (observation("train-1", 2, 64), observation("train-2", 4, 128))
    holdout = (observation("held-out", 5, 160),)
    summary = validate_configuration_profiles_against_holdout(
        job, training, holdout
    )
    assert summary.training_observation_count == 2
    assert summary.holdout_observation_count == 1
    assert summary.points[0].training_observation_count == 2
    assert summary.points[0].predicted_throughput_steps_per_second == 3
    assert summary.points[0].predicted_goodput_samples_per_second == 96
    assert summary.mean_absolute_throughput_error == 2
    assert summary.mean_absolute_goodput_error == 64
    assert ConfigurationValidationSummary.model_validate_json(
        summary.model_dump_json()
    ) == summary


def test_holdout_rejects_reused_id_and_unknown_configuration() -> None:
    job = load_scenario(EXAMPLE).submissions[0].job
    training = (observation("train", 2, 64),)
    with pytest.raises(ValueError, match="IDs must be distinct"):
        validate_configuration_profiles_against_holdout(
            job, training, (observation("train", 3, 96),)
        )
    with pytest.raises(ValueError, match="unknown"):
        validate_configuration_profiles_against_holdout(
            job, training,
            (observation("held-out", 3, 96, configuration_id="missing"),),
        )
    with pytest.raises(ValidationError, match="positive goodput requires"):
        observation("bad", 0, 64)


def test_profile_validation_cli_keeps_holdout_out_of_training(
    tmp_path: Path,
) -> None:
    original = load_scenario(EXAMPLE)
    scenario = ExperimentScenario.model_validate({
        **original.model_dump(),
        "profiles": (observation("train", 2, 64),),
    })
    scenario_path = tmp_path / "scenario.yaml"
    scenario_path.write_text(scenario.model_dump_json(), encoding="utf-8")
    holdout_path = tmp_path / "holdout.jsonl"
    holdout_path.write_text(
        json.dumps(observation("held-out", 3, 96).model_dump(mode="json"))
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "profile-report.json"
    assert main([
        str(scenario_path), "--job-id", "job-1",
        "--holdout", str(holdout_path), "--output", str(output),
    ]) == 0
    result = ConfigurationValidationSummary.model_validate_json(
        output.read_text(encoding="utf-8")
    )
    assert result.mean_absolute_throughput_error == 1
    assert result.mean_absolute_goodput_error == 32
    assert len(scenario.profiles) == 1


@pytest.mark.parametrize("empty_training", [True, False])
def test_holdout_requires_both_partitions(empty_training: bool) -> None:
    job = load_scenario(EXAMPLE).submissions[0].job
    training = () if empty_training else (observation("train", 2, 64),)
    holdout = (observation("test", 3, 96),) if empty_training else ()
    with pytest.raises(ValueError, match="cannot be empty"):
        validate_configuration_profiles_against_holdout(job, training, holdout)


@pytest.mark.parametrize("duplicate_training", [True, False])
def test_holdout_rejects_duplicates_within_each_partition(
    duplicate_training: bool,
) -> None:
    job = load_scenario(EXAMPLE).submissions[0].job
    training: tuple[ConfigurationObservation, ...] = (observation("train", 2, 64),)
    holdout: tuple[ConfigurationObservation, ...] = (observation("test", 3, 96),)
    if duplicate_training:
        training *= 2
    else:
        holdout *= 2
    with pytest.raises(ValueError, match="IDs must be distinct"):
        validate_configuration_profiles_against_holdout(job, training, holdout)


@pytest.mark.parametrize("wrong_training_job", [True, False])
def test_holdout_rejects_another_job_in_either_partition(
    wrong_training_job: bool,
) -> None:
    job = load_scenario(EXAMPLE).submissions[0].job
    training = observation("train", 2, 64).model_dump()
    holdout = observation("test", 3, 96).model_dump()
    (training if wrong_training_job else holdout)["job_id"] = "another-job"
    with pytest.raises(ValueError, match="another job"):
        validate_configuration_profiles_against_holdout(
            job,
            (ConfigurationObservation.model_validate(training),),
            (ConfigurationObservation.model_validate(holdout),),
        )


def test_holdout_uses_each_configurations_training_mean_and_preserves_inputs() -> None:
    original = load_scenario(EXAMPLE).submissions[0].job
    first = original.configurations[0].model_dump()
    second = {**first, "configuration_id": "alternative"}
    job = type(original).model_validate({
        **original.model_dump(), "configurations": (first, second),
    })
    training = (
        observation("train-1", 2, 64),
        observation("train-2", 4, 128),
        observation("train-3", 10, 160, configuration_id="alternative"),
    )
    holdout = (
        observation("test-1", 5, 160),
        observation("test-2", 1, 32),
        observation("test-3", 12, 192, configuration_id="alternative"),
    )
    before = (job.model_dump_json(), tuple(o.model_dump_json() for o in training))
    summary = validate_configuration_profiles_against_holdout(job, training, holdout)
    assert [p.training_observation_count for p in summary.points] == [2, 2, 1]
    assert [p.predicted_throughput_steps_per_second for p in summary.points] == [
        3, 3, 10,
    ]
    assert summary.mean_absolute_throughput_error == 2
    assert summary.mean_absolute_goodput_error == pytest.approx(160 / 3)
    assert before == (
        job.model_dump_json(), tuple(o.model_dump_json() for o in training),
    )


def test_holdout_rejects_untrained_configuration_despite_supplied_estimate() -> None:
    original = load_scenario(EXAMPLE).submissions[0].job
    second = {
        **original.configurations[0].model_dump(),
        "configuration_id": "untrained",
        "attributes": {"profile_observation_count": 99},
    }
    job = type(original).model_validate({
        **original.model_dump(),
        "configurations": (original.configurations[0], second),
    })
    with pytest.raises(ValueError, match="every configuration"):
        validate_configuration_profiles_against_holdout(
            job, (observation("train", 2, 64),),
            (observation("test", 3, 96, configuration_id="untrained"),),
        )


@pytest.mark.parametrize("field", [
    "throughput_steps_per_second", "goodput_samples_per_second",
])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -1.0])
def test_holdout_loader_rejects_invalid_rates_with_line_context(
    tmp_path: Path, field: str, invalid: float,
) -> None:
    payload = {**observation("test", 2, 64).model_dump(), field: invalid}
    path = tmp_path / "holdout.jsonl"
    path.write_text("\n" + json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="holdout.jsonl:2: invalid holdout"):
        load_holdout(path)


def test_holdout_loader_skips_blank_lines_and_reports_invalid_json(
    tmp_path: Path,
) -> None:
    path = tmp_path / "holdout.jsonl"
    item = observation("test", 2, 64)
    path.write_text("\n" + item.model_dump_json() + "\n  \n", encoding="utf-8")
    assert load_holdout(path) == (item,)
    path.write_text(item.model_dump_json() + "\n{bad\n", encoding="utf-8")
    with pytest.raises(ValueError, match="holdout.jsonl:2: invalid holdout"):
        load_holdout(path)


def test_cli_rejects_unknown_job_without_writing_report(tmp_path: Path) -> None:
    output = tmp_path / "missing" / "report.json"
    with pytest.raises(ValueError, match="job must be submitted"):
        main([
            str(EXAMPLE), "--job-id", "missing", "--holdout",
            str(tmp_path / "unused.jsonl"), "--output", str(output),
        ])
    assert not output.exists()
