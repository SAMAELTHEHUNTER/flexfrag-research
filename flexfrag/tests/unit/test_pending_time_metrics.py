from pathlib import Path

import pytest

from flexfrag.cli.experiment import load_scenario
from flexfrag.contracts import (
    Allocation,
    JobRuntimeState,
    JobSpec,
    ReplicaPlacement,
)
from flexfrag.experiments import run_experiment, run_scenario
from flexfrag.metrics import PendingTimeSummary
from flexfrag.policies import NoOpPolicy, ReferencePolicy
from flexfrag.simulator import SimulationState


def test_incomplete_jobs_contribute_wait_through_horizon() -> None:
    example = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "heterogeneous-two-jobs.yaml"
    )
    scenario = load_scenario(example)
    reference = run_scenario(scenario, "reference")
    fifo = run_scenario(scenario, "fifo")
    noop = run_scenario(scenario, "noop")

    assert reference.pending_times is not None
    assert fifo.pending_times is not None
    assert noop.pending_times is not None
    assert reference.pending_times.mean_observed_pending_s == 0.0
    assert {
        job.job_id: job.observed_pending_s
        for job in fifo.pending_times.jobs
    } == pytest.approx({"flexible": 0.0, "specialized": 97.0 / 3.0})
    assert fifo.pending_times.mean_observed_pending_s == pytest.approx(
        97.0 / 6.0
    )
    assert {
        job.job_id: job.observed_pending_s
        for job in noop.pending_times.jobs
    } == {"flexible": 60.0, "specialized": 59.0}
    assert all(
        not job.completed_at_horizon for job in noop.pending_times.jobs
    )
    assert noop.pending_times.p99_observed_pending_s == pytest.approx(59.99)
    assert PendingTimeSummary.model_validate_json(
        noop.pending_times.model_dump_json()
    ) == noop.pending_times


def test_observed_wait_starts_at_initial_snapshot() -> None:
    scenario = load_scenario(
        Path(__file__).resolve().parents[2]
        / "examples"
        / "tiny-gpu.yaml"
    )
    job = scenario.submissions[0].job
    initial = SimulationState(
        timestamp_s=5.0,
        cluster=scenario.initial_state.cluster,
        jobs=(job,),
        job_states=(
            JobRuntimeState(
                job_id=job.job_id,
                status="pending",
                last_transition_time_s=0.0,
            ),
        ),
    )
    result = run_experiment(
        initial,
        (),
        NoOpPolicy(),
        scenario.demands,
        horizon_s=10.0,
    )

    assert result.pending_times is not None
    assert result.pending_times.start_time_s == 5.0
    assert result.pending_times.end_time_s == 10.0
    assert result.pending_times.jobs[0].observed_pending_s == 5.0


def test_preemption_starts_new_pending_interval() -> None:
    scenario = load_scenario(
        Path(__file__).resolve().parents[2]
        / "examples"
        / "tiny-gpu.yaml"
    )
    template = scenario.submissions[0].job.model_dump()
    template["total_steps"] = 100
    running = JobSpec.model_validate({**template, "job_id": "running"})
    waiting = JobSpec.model_validate({**template, "job_id": "waiting"})
    initial = SimulationState(
        cluster=scenario.initial_state.cluster,
        jobs=(running, waiting),
        job_states=(
            JobRuntimeState(job_id="running", status="running"),
            JobRuntimeState(job_id="waiting", status="pending"),
        ),
        active_allocations=(
            Allocation(
                allocation_id="running-allocation",
                job_id="running",
                configuration_id="three-quarters",
                timestamp_s=0.0,
                placements=(
                    ReplicaPlacement(
                        replica_index=0,
                        node_id="node-1",
                        gpu_device_id="gpu-1",
                        cpu_millicores=1000,
                        memory_mib=1024,
                        gpu_milli=750,
                    ),
                ),
                expected_throughput_steps_per_second=1.0,
                expected_goodput_samples_per_second=32.0,
            ),
        ),
    )
    policy = ReferencePolicy(
        scenario.demands,
        scenario.objective_parameters,
        max_pending_wait_s=10.0,
    )
    result = run_experiment(
        initial,
        (),
        policy,
        scenario.demands,
        horizon_s=20.0,
    )

    assert result.pending_times is not None
    assert result.history[1].timestamp_s == 10.0
    assert result.history[1].decision is not None
    assert result.history[1].decision.preempt_job_ids == ("running",)
    assert {
        job.job_id: job.observed_pending_s
        for job in result.pending_times.jobs
    } == {"running": 10.0, "waiting": 10.0}
