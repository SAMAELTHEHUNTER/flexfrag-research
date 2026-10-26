from pathlib import Path

import pytest

from flexfrag.cli.validate_cpu_profiles import load_observations, main
from flexfrag.contracts import JobConfiguration, JobSpec
from flexfrag.experiments import (
    ConfigurationObservation,
    CpuTransferValidationSummary,
    fit_cpu_profile_model,
    validate_cpu_profiles_against_holdout,
)
from flexfrag.experiments.performance_model import UnsupportedCpuProfileError
from flexfrag.experiments.profiles import calibrate_submitted_job


def configuration(identifier: str, cpu: int, **changes: object) -> JobConfiguration:
    return JobConfiguration.model_validate(
        {
            "configuration_id": identifier,
            "gpu_type": "a100",
            "replicas": 1,
            "gpu_milli_per_replica": 1000,
            "gpu_memory_mib_per_replica": 4096,
            "cpu_millicores_per_replica": cpu,
            "memory_mib_per_replica": 8192,
            "global_batch_size": 32,
            "local_batch_size": 32,
            "predicted_throughput_steps_per_second": 9999,
            "predicted_goodput_samples_per_second": 9999,
            **changes,
        }
    )


def job(*extra: JobConfiguration) -> JobSpec:
    return JobSpec(
        job_id="training-job",
        application="resnet",
        submission_time_s=0,
        total_steps=100,
        max_replicas=4,
        configurations=(
            configuration("low", 1000),
            configuration("high", 3000),
            configuration("middle", 2000),
            *extra,
        ),
    )


def observation(
    identifier: str,
    config: str,
    throughput: float,
    goodput: float,
    **changes: object,
) -> ConfigurationObservation:
    return ConfigurationObservation.model_validate(
        {
            "observation_id": identifier,
            "source": "synthetic-test",
            "job_id": "training-job",
            "configuration_id": config,
            "throughput_steps_per_second": throughput,
            "goodput_samples_per_second": goodput,
            **changes,
        }
    )


def training() -> tuple[ConfigurationObservation, ...]:
    return (
        observation("train-low", "low", 2, 48),
        observation("train-high", "high", 4, 96),
    )


def test_cpu_interpolation_uses_measured_rates_not_supplied_predictions() -> None:
    model = fit_cpu_profile_model(job(), training())
    result = model.predict("middle")
    assert result.method == "linear_cpu_interpolation"
    assert result.rates.throughput_steps_per_second == 3
    assert result.rates.goodput_samples_per_second == 72
    assert result.upper_weight == 0.5
    assert result.nearest_cpu_baseline_rates == model.predict("low").rates
    assert result.lower_anchor.training_observation_ids == ("train-low",)
    assert result.upper_anchor.training_configuration_ids == ("high",)
    # Useful progress is supplied separately, not inferred as throughput * batch.
    assert result.rates.goodput_samples_per_second != 3 * 32


def test_piecewise_model_uses_local_bracket_not_global_endpoints() -> None:
    candidate_job = job(configuration("peak", 5000), configuration("target", 4000))
    model = fit_cpu_profile_model(
        candidate_job,
        (*training(), observation("peak-run", "peak", 4, 96)),
    )
    result = model.predict("target")
    assert result.lower_anchor.training_configuration_ids == ("high",)
    assert result.upper_anchor.training_configuration_ids == ("peak",)
    assert result.rates.throughput_steps_per_second == 4


def test_repeats_and_aliases_form_one_cpu_anchor_without_order_dependence() -> None:
    candidate_job = job(configuration("alias", 1000))
    records = (*training(), observation("repeat", "alias", 4, 96))
    before = candidate_job.model_dump_json()
    model = fit_cpu_profile_model(candidate_job, records)
    reversed_model = fit_cpu_profile_model(candidate_job, tuple(reversed(records)))
    assert model.anchors == reversed_model.anchors
    assert len(model.anchors) == 2
    assert model.predict("middle").rates.throughput_steps_per_second == 3.5
    exact = model.predict("alias")
    assert exact.method == "observed_cpu_setting"
    assert exact.rates.throughput_steps_per_second == 3
    assert len(exact.lower_anchor.training_observation_ids) == 2
    assert candidate_job.model_dump_json() == before


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gpu_type", "v100"),
        ("replicas", 2),
        ("gpu_milli_per_replica", 500),
        ("gpu_memory_mib_per_replica", 2048),
        ("memory_mib_per_replica", 16384),
        ("global_batch_size", 64),
        ("local_batch_size", 16),
        ("accumulation_steps", 1),
        ("max_distinct_racks", 1),
    ],
)
def test_model_does_not_transfer_across_other_resource_dimensions(
    field: str,
    value: object,
) -> None:
    candidate = configuration("changed", 2000, **{field: value})
    model = fit_cpu_profile_model(job(candidate), training())
    with pytest.raises(UnsupportedCpuProfileError, match="unobserved_domain"):
        model.predict("changed")


@pytest.mark.parametrize("cpu", [500, 4000])
def test_model_rejects_extrapolation(cpu: int) -> None:
    model = fit_cpu_profile_model(job(configuration("outside", cpu)), training())
    with pytest.raises(UnsupportedCpuProfileError, match="outside_observed_cpu_range"):
        model.predict("outside")


def test_validation_keeps_unsupported_observations_in_coverage() -> None:
    records = (
        observation("test-mid", "middle", 3.5, 80),
        observation("test-out", "outside", 5, 120),
    )
    summary = validate_cpu_profiles_against_holdout(
        job(configuration("outside", 5000)),
        training(),
        records,
    )
    assert summary.holdout_observation_count == 2
    assert summary.evaluated_observation_count == 1
    assert summary.observation_coverage == 0.5
    assert summary.mean_absolute_throughput_error == 0.5
    assert summary.mean_absolute_goodput_error == 8
    assert summary.baseline_mean_absolute_throughput_error == 1.5
    assert summary.baseline_mean_absolute_goodput_error == 32
    assert summary.unsupported_points[0].reason == "outside_observed_cpu_range"
    assert (
        CpuTransferValidationSummary.model_validate_json(summary.model_dump_json())
        == summary
    )


def test_no_covered_holdouts_does_not_report_zero_error() -> None:
    summary = validate_cpu_profiles_against_holdout(
        job(),
        training()[:1],
        (observation("test", "middle", 3, 72),),
    )
    assert summary.observation_coverage == 0
    assert summary.mean_absolute_throughput_error is None
    assert summary.mean_absolute_goodput_error is None
    assert summary.baseline_mean_absolute_throughput_error is None
    assert summary.unsupported_points[0].reason == "insufficient_cpu_points"


def test_predictions_do_not_depend_on_holdout_rates() -> None:
    first = validate_cpu_profiles_against_holdout(
        job(),
        training(),
        (observation("test", "middle", 3, 72),),
    )
    second = validate_cpu_profiles_against_holdout(
        job(),
        training(),
        (observation("test", "middle", 100, 200),),
    )
    assert first.points[0].prediction == second.points[0].prediction
    assert first.mean_absolute_throughput_error == 0
    assert second.mean_absolute_throughput_error == 97


@pytest.mark.parametrize("alias", [False, True])
def test_split_rejects_reused_resource_configuration_even_with_new_name(
    alias: bool,
) -> None:
    candidate_job = job(configuration("alias", 1000))
    with pytest.raises(ValueError, match="resource configurations must be disjoint"):
        validate_cpu_profiles_against_holdout(
            candidate_job,
            training(),
            (observation("test", "alias" if alias else "low", 3, 72),),
        )


@pytest.mark.parametrize("partition", ["training", "holdout", "both"])
def test_validation_rejects_reused_observation_ids(partition: str) -> None:
    train = training()
    test: tuple[ConfigurationObservation, ...] = (observation("test", "middle", 3, 72),)
    if partition == "training":
        train = (*train, train[0])
    elif partition == "holdout":
        test = (*test, test[0])
    else:
        test = (observation("train-low", "middle", 3, 72),)
    with pytest.raises(ValueError, match="IDs must be distinct"):
        validate_cpu_profiles_against_holdout(job(), train, test)


@pytest.mark.parametrize("partition", ["training", "holdout"])
@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"job_id": "other-job"}, "another job"),
        ({"configuration_id": "missing"}, "configuration is unknown"),
    ],
)
def test_validation_rejects_unknown_configuration_or_wrong_job(
    partition: str,
    changes: dict[str, object],
    message: str,
) -> None:
    train = training()
    test = (observation("test", "middle", 3, 72),)
    if partition == "training":
        train = (observation("bad", "low", 2, 48, **changes),)
    else:
        test = (observation("bad", "middle", 3, 72, **changes),)
    with pytest.raises(ValueError, match=message):
        validate_cpu_profiles_against_holdout(job(), train, test)


@pytest.mark.parametrize("empty_training", [True, False])
def test_validation_requires_nonempty_partitions(empty_training: bool) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        validate_cpu_profiles_against_holdout(
            job(),
            () if empty_training else training(),
            (observation("test", "middle", 3, 72),) if empty_training else (),
        )


def test_partial_training_does_not_weaken_existing_exact_calibration() -> None:
    assert fit_cpu_profile_model(job(), training()).predict("middle")
    with pytest.raises(ValueError, match="every configuration"):
        calibrate_submitted_job(job(), training())


def test_mean_of_large_finite_observations_stays_finite() -> None:
    records = (
        observation("one", "low", 1e308, 1e308),
        observation("two", "low", 1e308, 1e308),
    )
    assert (
        fit_cpu_profile_model(job(), records)
        .predict("low")
        .rates.throughput_steps_per_second
        == 1e308
    )


def test_zero_rate_measurements_do_not_create_positive_useful_progress() -> None:
    records = (observation("one", "low", 0, 0), observation("two", "high", 0, 0))
    prediction = fit_cpu_profile_model(job(), records).predict("middle")
    assert prediction.rates.throughput_steps_per_second == 0
    assert prediction.rates.goodput_samples_per_second == 0


@pytest.mark.parametrize(
    "extra",
    [
        configuration("unsupported", 2000, attributes={"sharing_mode": "unknown"}),
        configuration(
            "unsupported",
            2000,
            gpu_type=None,
            gpu_milli_per_replica=0,
            gpu_memory_mib_per_replica=0,
        ),
        configuration(
            "unsupported",
            2000,
            rack_span_rates=(
                {
                    "distinct_racks": 1,
                    "throughput_steps_per_second": 3,
                    "goodput_samples_per_second": 72,
                    "observation_count": 1,
                    "sources": ("rack-run",),
                },
            ),
        ),
    ],
)
def test_unmodeled_execution_conditions_get_no_prediction(
    extra: JobConfiguration,
) -> None:
    candidate_job = job(extra)
    summary = validate_cpu_profiles_against_holdout(
        candidate_job,
        training(),
        (observation("test", "unsupported", 3, 72),),
    )
    assert summary.evaluated_observation_count == 0
    assert len(summary.unsupported_points) == 1
    with pytest.raises(UnsupportedCpuProfileError):
        fit_cpu_profile_model(
            candidate_job,
            (observation("train", "unsupported", 3, 72),),
        )


def test_validation_averages_observations_on_same_model_and_baseline_cohort() -> None:
    summary = validate_cpu_profiles_against_holdout(
        job(configuration("near-high", 2500)),
        training(),
        (
            observation("test-1", "middle", 3.5, 80),
            observation("test-2", "middle", 2, 50),
            observation("test-3", "near-high", 4, 90),
        ),
    )
    assert summary.holdout_configuration_count == 2
    assert summary.evaluated_observation_count == 3
    assert summary.mean_absolute_throughput_error == pytest.approx(2 / 3)
    assert summary.mean_absolute_goodput_error == 12
    assert summary.baseline_mean_absolute_throughput_error == 0.5
    assert summary.baseline_mean_absolute_goodput_error == pytest.approx(40 / 3)


def write_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    job_path = tmp_path / "job.json"
    training_path = tmp_path / "training.jsonl"
    holdout_path = tmp_path / "holdout.jsonl"
    job_path.write_text(job().model_dump_json(), encoding="utf-8")
    training_path.write_text(
        "\n".join(o.model_dump_json() for o in training()) + "\n",
        encoding="utf-8",
    )
    holdout_path.write_text(
        observation("test", "middle", 3.5, 80).model_dump_json() + "\n",
        encoding="utf-8",
    )
    return job_path, training_path, holdout_path


def test_cli_uses_separate_inputs_and_writes_nested_report(tmp_path: Path) -> None:
    job_path, train_path, test_path = write_inputs(tmp_path)
    before = tuple(p.read_bytes() for p in (job_path, train_path, test_path))
    output = tmp_path / "nested" / "report.json"
    assert (
        main(
            [
                str(job_path),
                "--training",
                str(train_path),
                "--holdout",
                str(test_path),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    summary = CpuTransferValidationSummary.model_validate_json(output.read_text())
    assert summary.mean_absolute_throughput_error == 0.5
    assert tuple(p.read_bytes() for p in (job_path, train_path, test_path)) == before


def test_cli_rejects_input_overwrite(tmp_path: Path) -> None:
    job_path, train_path, test_path = write_inputs(tmp_path)
    with pytest.raises(ValueError, match="must not overwrite"):
        main(
            [
                str(job_path),
                "--training",
                str(train_path),
                "--holdout",
                str(test_path),
                "--output",
                str(train_path),
            ]
        )


def test_jsonl_reader_preserves_line_context_and_accepts_blanks(tmp_path: Path) -> None:
    path = tmp_path / "profiles.jsonl"
    item = observation("one", "low", 2, 48)
    path.write_text("\n" + item.model_dump_json() + "\n \n", encoding="utf-8")
    assert load_observations(path) == (item,)
    path.write_text("\n{invalid\n", encoding="utf-8")
    with pytest.raises(ValueError, match="profiles.jsonl:2: invalid configuration"):
        load_observations(path)
