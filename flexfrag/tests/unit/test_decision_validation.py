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
)
from flexfrag.policies import NoOpPolicy
from flexfrag.simulator import (
    DecisionValidationError,
    SimulationState,
    validate_decision_against_state,
)


def make_cluster(
    *,
    cpu_millicores: int = 8000,
) -> ClusterSpec:
    return ClusterSpec(
        cluster_id="cluster-1",
        nodes=(
            NodeSpec(
                node_id="node-1",
                cpu_millicores=cpu_millicores,
                memory_mib=32768,
            ),
        ),
    )


def make_job(job_id: str = "job-1") -> JobSpec:
    return JobSpec(
        job_id=job_id,
        application="cpu-workload",
        submission_time_s=0.0,
        total_steps=1000,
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


def make_allocation(
    job_id: str = "job-1",
    *,
    allocation_id: str = "allocation-1",
) -> Allocation:
    return Allocation(
        allocation_id=allocation_id,
        job_id=job_id,
        configuration_id="cpu-1",
        timestamp_s=60.0,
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
        expected_throughput_steps_per_second=5.0,
        expected_goodput_samples_per_second=160.0,
    )


def make_pending_state(
    *,
    cluster: ClusterSpec | None = None,
) -> SimulationState:
    job = make_job()
    return SimulationState(
        timestamp_s=60.0,
        round_index=1,
        cluster=cluster or make_cluster(),
        jobs=(job,),
        job_states=(
            JobRuntimeState(
                job_id=job.job_id,
                status="pending",
            ),
        ),
    )


def make_running_state() -> SimulationState:
    job = make_job()
    allocation = make_allocation()
    return SimulationState(
        timestamp_s=60.0,
        round_index=1,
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


def test_valid_noop_decision_passes() -> None:
    state = make_pending_state()
    decision = NoOpPolicy().schedule(
        state.to_scheduling_round()
    )

    validate_decision_against_state(decision, state)


def test_valid_start_decision_passes() -> None:
    state = make_pending_state()
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        allocations=(make_allocation(),),
    )

    validate_decision_against_state(decision, state)


def test_valid_preemption_decision_passes() -> None:
    state = make_running_state()
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        preempt_job_ids=("job-1",),
    )

    validate_decision_against_state(decision, state)


def test_decision_rejects_round_mismatch() -> None:
    state = make_pending_state()
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id="wrong-round",
        timestamp_s=state.timestamp_s,
        pending_job_ids=("job-1",),
    )

    with pytest.raises(
        DecisionValidationError,
        match="does not match state round",
    ):
        validate_decision_against_state(decision, state)


def test_decision_rejects_timestamp_mismatch() -> None:
    state = make_pending_state()
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id=state.round_id,
        timestamp_s=120.0,
        pending_job_ids=("job-1",),
    )

    with pytest.raises(
        DecisionValidationError,
        match="does not match state timestamp",
    ):
        validate_decision_against_state(decision, state)


def test_decision_rejects_unknown_job() -> None:
    state = make_pending_state()
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        pending_job_ids=("missing",),
    )

    with pytest.raises(
        DecisionValidationError,
        match="references unknown jobs",
    ):
        validate_decision_against_state(decision, state)


def test_decision_rejects_missing_job_action() -> None:
    state = make_pending_state()
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
    )

    with pytest.raises(
        DecisionValidationError,
        match="missing actions for job-1",
    ):
        validate_decision_against_state(decision, state)


def test_decision_rejects_preemption_of_pending_job() -> None:
    state = make_pending_state()
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        preempt_job_ids=("job-1",),
    )

    with pytest.raises(
        DecisionValidationError,
        match="only running jobs can be preempted",
    ):
        validate_decision_against_state(decision, state)


def test_decision_rejects_running_job_marked_pending() -> None:
    state = make_running_state()
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        pending_job_ids=("job-1",),
    )

    with pytest.raises(
        DecisionValidationError,
        match="only already-pending jobs",
    ):
        validate_decision_against_state(decision, state)


def test_decision_rejects_infeasible_allocation() -> None:
    state = make_pending_state(
        cluster=make_cluster(cpu_millicores=500)
    )
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        allocations=(make_allocation(),),
    )

    with pytest.raises(
        DecisionValidationError,
        match="CPU capacity exceeded",
    ):
        validate_decision_against_state(decision, state)


def test_completed_job_requires_no_decision_action() -> None:
    job = make_job()
    state = SimulationState(
        timestamp_s=60.0,
        round_index=1,
        cluster=make_cluster(),
        jobs=(job,),
        job_states=(
            JobRuntimeState(
                job_id=job.job_id,
                status="completed",
                completed_steps=1000.0,
            ),
        ),
    )
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
    )

    validate_decision_against_state(decision, state)
