import json
from pathlib import Path

import pytest

from flexfrag.adapters import load_job_trace, scenario_from_traces
from flexfrag.cli.compare_trace import main
from flexfrag.cli.experiment import load_scenario
from flexfrag.experiments import ComparisonSuite, ExperimentScenario

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "tiny-gpu.yaml"


def write_trace(path: Path, *jobs: dict[str, object]) -> None:
    path.write_text(
        "".join(json.dumps(job) + "\n" for job in jobs),
        encoding="utf-8",
    )


def test_trace_comparison_uses_separate_history_and_evaluation(
    tmp_path: Path,
) -> None:
    example = load_scenario(EXAMPLE)
    template = tmp_path / "template.yaml"
    template.write_text(
        json.dumps({**example.model_dump(mode="json"), "submissions": []}),
        encoding="utf-8",
    )
    evaluation_job = example.submissions[0].job.model_dump(mode="json")
    history_job = {**evaluation_job, "job_id": "historical-job"}
    history = tmp_path / "history.jsonl"
    evaluation = tmp_path / "evaluation.jsonl"
    write_trace(history, history_job)
    write_trace(evaluation, evaluation_job)
    output = tmp_path / "comparison.json"

    assert main([
        str(template), "--history", str(history),
        "--evaluation", str(evaluation),
        "--history-source", "independent-trace",
        "--policies", "fifo", "reference", "noop",
        "--output", str(output),
    ]) == 0
    suite = ComparisonSuite.model_validate_json(output.read_text())
    case = suite.scenarios[0]
    assert case.scenario.historical_demand_source == "independent-trace"
    assert [job.job_id for job in case.scenario.historical_demand_jobs] == [
        "historical-job"
    ]
    assert [event.job.job_id for event in case.scenario.submissions] == [
        "job-1"
    ]
    assert case.results[0].job_completions.completed_job_count == 1
    assert case.results[-1].job_completions.completed_job_count == 0


def test_trace_rejects_duplicate_or_out_of_order_jobs(tmp_path: Path) -> None:
    job = load_scenario(EXAMPLE).submissions[0].job.model_dump(mode="json")
    trace = tmp_path / "jobs.jsonl"
    write_trace(trace, job, job)
    with pytest.raises(ValueError, match="duplicate job ID"):
        load_job_trace(trace)
    later = {**job, "job_id": "later", "submission_time_s": 5.0}
    write_trace(trace, later, job)
    with pytest.raises(ValueError, match="ordered by submission time"):
        load_job_trace(trace)
    trace.write_text('{"job_id": "incomplete"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="jobs.jsonl:1: invalid job record"):
        load_job_trace(trace)


def test_trace_rejects_overlap_and_time_outside_horizon() -> None:
    example = load_scenario(EXAMPLE)
    template = ExperimentScenario.model_validate(
        {**example.model_dump(), "submissions": ()}
    )
    job = example.submissions[0].job
    with pytest.raises(ValueError, match="separate from evaluation"):
        scenario_from_traces(
            template, (job,), (job,), history_source="independent-trace"
        )
    late = job.model_copy(update={"job_id": "late", "submission_time_s": 21.0})
    with pytest.raises(ValueError, match="within the horizon"):
        scenario_from_traces(
            template, (job,), (late,), history_source="independent-trace"
        )
