from pathlib import Path

import pytest

from flexfrag.cli.experiment import load_scenario
from flexfrag.contracts import SchedulingDecision, SchedulingRound
from flexfrag.experiments import run_scenario
from flexfrag.metrics import SchedulerRuntimeSummary
from flexfrag.policies import NoOpPolicy
from flexfrag.simulator import (
    ExperimentEndEvent,
    SchedulingTickEvent,
    SimulationEngine,
)


def test_decision_time_is_separate_from_simulation_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = load_scenario(
        Path(__file__).resolve().parents[2] / "examples" / "tiny-gpu.yaml"
    )
    readings = iter((100.0, 100.25))
    monkeypatch.setattr(
        "flexfrag.simulator.engine.perf_counter", lambda: next(readings)
    )
    engine = SimulationEngine(
        scenario.initial_state,
        events=(
            SchedulingTickEvent(
                event_id="tick", timestamp_s=0.0, sequence=0
            ),
            ExperimentEndEvent(
                event_id="end", timestamp_s=5.0, sequence=1
            ),
        ),
        policy=NoOpPolicy(),
    )

    engine.process_next_boundary()
    engine.process_next_boundary()

    assert engine.now_s == 5.0
    assert len(engine.history) == 2
    assert len(engine.decision_timings) == 1
    assert engine.decision_timings[0].timestamp_s == 0.0
    assert engine.decision_timings[0].elapsed_s == 0.25


def test_policy_failure_does_not_record_timing() -> None:
    class FailingPolicy:
        @property
        def name(self) -> str:
            return "failing"

        def schedule(
            self, scheduling_round: SchedulingRound
        ) -> SchedulingDecision:
            raise ValueError("policy failed")

    scenario = load_scenario(
        Path(__file__).resolve().parents[2] / "examples" / "tiny-gpu.yaml"
    )
    engine = SimulationEngine(
        scenario.initial_state,
        events=(
            SchedulingTickEvent(
                event_id="tick", timestamp_s=0.0, sequence=0
            ),
        ),
        policy=FailingPolicy(),
    )

    with pytest.raises(ValueError, match="policy failed"):
        engine.process_next_boundary()

    assert engine.decision_timings == ()
    assert engine.history == ()
    assert engine.now_s == 0.0


def test_experiment_exports_runtime_summary() -> None:
    scenario = load_scenario(
        Path(__file__).resolve().parents[2]
        / "examples"
        / "heterogeneous-two-jobs.yaml"
    )
    reference = run_scenario(scenario, "reference")
    noop = run_scenario(scenario, "noop")

    for result in (reference, noop):
        summary = result.scheduler_runtime
        assert summary is not None
        assert summary.call_count == sum(
            record.decision is not None for record in result.history
        )
        assert all(call.elapsed_s >= 0 for call in summary.calls)
        assert summary.total_s >= 0
        assert summary.max_s is not None
        assert summary.p99_s is not None
        assert summary.max_s >= summary.p99_s
        assert SchedulerRuntimeSummary.model_validate_json(
            summary.model_dump_json()
        ) == summary
