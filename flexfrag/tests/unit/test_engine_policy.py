import pytest

from flexfrag.contracts import (
    Allocation,
    ClusterSpec,
    JobConfiguration,
    JobRuntimeState,
    JobSpec,
    NodeSpec,
    ReplicaPlacement,
    SchedulingDecision,
    SchedulingRound,
)
from flexfrag.policies import NoOpPolicy, SchedulingPolicy
from flexfrag.simulator import (
    DecisionValidationError,
    JobSubmissionEvent,
    SimulationEngine,
    SimulationState,
)


def make_cluster() -> ClusterSpec:
    return ClusterSpec(
        cluster_id="cluster-1",
        nodes=(
            NodeSpec(
                node_id="node-1",
                cpu_millicores=8000,
                memory_mib=32768,
            ),
        ),
    )


def make_job(
    job_id: str,
    *,
    submission_time_s: float,
    total_steps: int = 100,
) -> JobSpec:
    return JobSpec(
        job_id=job_id,
        application="training-workload",
        submission_time_s=submission_time_s,
        total_steps=total_steps,
        configurations=(
            JobConfiguration(
                configuration_id="cpu-1",
                gpu_type=None,
                replicas=1,
                gpu_milli_per_replica=0,
                cpu_millicores_per_replica=1000,
                memory_mib_per_replica=2048,
                global_batch_size=32,
                local_batch_size=32,
                predicted_throughput_steps_per_second=5.0,
                predicted_goodput_samples_per_second=160.0,
            ),
        ),
    )


def make_submission_event(
    *,
    timestamp_s: float = 10.0,
) -> JobSubmissionEvent:
    job = make_job(
        "job-1",
        submission_time_s=timestamp_s,
    )
    return JobSubmissionEvent(
        event_id="submit-job-1",
        timestamp_s=timestamp_s,
        sequence=0,
        job=job,
    )


def make_running_state() -> SimulationState:
    job = make_job(
        "job-1",
        submission_time_s=0.0,
        total_steps=40,
    )
    allocation = Allocation(
        allocation_id="allocation-job-1",
        job_id=job.job_id,
        configuration_id="cpu-1",
        timestamp_s=0.0,
        placements=(
            ReplicaPlacement(
                replica_index=0,
                node_id="node-1",
                gpu_device_id=None,
                cpu_millicores=1000,
                memory_mib=2048,
                gpu_milli=0,
            ),
        ),
        expected_throughput_steps_per_second=10.0,
        expected_goodput_samples_per_second=160.0,
    )
    return SimulationState(
        timestamp_s=0.0,
        cluster=make_cluster(),
        jobs=(job,),
        job_states=(
            JobRuntimeState(
                job_id=job.job_id,
                status="running",
            ),
        ),
        active_allocations=(allocation,),
    )


class StartSubmittedJobPolicy:
    @property
    def name(self) -> str:
        return "start-submitted-job"

    def schedule(
        self,
        scheduling_round: SchedulingRound,
    ) -> SchedulingDecision:
        pending_job = next(
            job
            for job in scheduling_round.jobs
            if scheduling_round.job_states[
                tuple(
                    item.job_id
                    for item in scheduling_round.job_states
                ).index(job.job_id)
            ].status
            == "pending"
        )
        configuration = pending_job.configuration_by_id(
            "cpu-1"
        )
        allocation = Allocation(
            allocation_id=(
                f"allocation-{pending_job.job_id}-"
                f"{scheduling_round.round_id}"
            ),
            job_id=pending_job.job_id,
            configuration_id=configuration.configuration_id,
            timestamp_s=scheduling_round.timestamp_s,
            placements=(
                ReplicaPlacement(
                    replica_index=0,
                    node_id="node-1",
                    gpu_device_id=None,
                    cpu_millicores=(
                        configuration.cpu_millicores_per_replica
                    ),
                    memory_mib=(
                        configuration.memory_mib_per_replica
                    ),
                    gpu_milli=0,
                ),
            ),
            expected_throughput_steps_per_second=(
                configuration.predicted_throughput_steps_per_second
            ),
            expected_goodput_samples_per_second=(
                configuration.predicted_goodput_samples_per_second
            ),
        )
        return SchedulingDecision(
            decision_id=(
                f"{scheduling_round.round_id}:{self.name}"
            ),
            round_id=scheduling_round.round_id,
            timestamp_s=scheduling_round.timestamp_s,
            allocations=(allocation,),
            diagnostics={"policy": self.name},
        )


class InvalidDecisionPolicy:
    @property
    def name(self) -> str:
        return "invalid-decision"

    def schedule(
        self,
        scheduling_round: SchedulingRound,
    ) -> SchedulingDecision:
        return SchedulingDecision(
            decision_id="invalid-decision",
            round_id="wrong-round",
            timestamp_s=scheduling_round.timestamp_s,
            pending_job_ids=tuple(
                job.job_id
                for job in scheduling_round.jobs
            ),
        )


def test_engine_exposes_configured_policy() -> None:
    policy = NoOpPolicy()
    engine = SimulationEngine(
        SimulationState(cluster=make_cluster()),
        policy=policy,
    )

    assert isinstance(policy, SchedulingPolicy)
    assert engine.policy is policy
    assert engine.last_decision is None


def test_noop_policy_runs_after_submission() -> None:
    policy = NoOpPolicy()
    event = make_submission_event()
    engine = SimulationEngine(
        SimulationState(cluster=make_cluster()),
        events=(event,),
        policy=policy,
    )

    processed = engine.process_next_boundary()

    assert processed == (event,)
    assert engine.state.round_index == 1
    assert engine.state.job_state_by_id("job-1").status == "pending"
    assert engine.last_decision is not None
    assert engine.last_decision.round_id == "round-000000"
    assert engine.last_decision.pending_job_ids == ("job-1",)
    assert engine.last_decision.diagnostics == {"policy": "noop"}


def test_policy_can_start_submitted_job() -> None:
    policy = StartSubmittedJobPolicy()
    event = make_submission_event()
    engine = SimulationEngine(
        SimulationState(cluster=make_cluster()),
        events=(event,),
        policy=policy,
    )

    engine.process_next_boundary()

    job_state = engine.state.job_state_by_id("job-1")

    assert job_state.status == "running"
    assert job_state.last_transition_time_s == 10.0
    assert engine.state.round_index == 1
    assert len(engine.state.active_allocations) == 1
    assert engine.state.active_allocations[0].job_id == "job-1"
    assert engine.next_boundary_timestamp_s == 30.0


def test_policy_runs_after_completion_boundary() -> None:
    policy = NoOpPolicy()
    engine = SimulationEngine(
        make_running_state(),
        policy=policy,
    )

    processed = engine.process_next_boundary()

    assert processed == ()
    assert engine.now_s == 4.0
    assert engine.state.job_state_by_id("job-1").status == "completed"
    assert engine.state.round_index == 1
    assert engine.last_decision is not None
    assert engine.last_decision.round_id == "round-000000"
    assert engine.last_decision.allocations == ()
    assert engine.last_decision.pending_job_ids == ()


def test_invalid_policy_decision_failure_is_atomic() -> None:
    event = make_submission_event()
    initial_state = SimulationState(cluster=make_cluster())
    engine = SimulationEngine(
        initial_state,
        events=(event,),
        policy=InvalidDecisionPolicy(),
    )

    with pytest.raises(
        DecisionValidationError,
        match="does not match state round",
    ):
        engine.process_next_boundary()

    assert engine.state == initial_state
    assert engine.now_s == 0.0
    assert engine.pending_events == (event,)
    assert engine.last_decision is None


def test_policy_execution_is_deterministic() -> None:
    event = make_submission_event()
    first_engine = SimulationEngine(
        SimulationState(cluster=make_cluster()),
        events=(event,),
        policy=StartSubmittedJobPolicy(),
    )
    second_engine = SimulationEngine(
        SimulationState(cluster=make_cluster()),
        events=(event,),
        policy=StartSubmittedJobPolicy(),
    )

    first_engine.process_next_boundary()
    second_engine.process_next_boundary()

    assert first_engine.state == second_engine.state
    assert first_engine.last_decision == second_engine.last_decision
