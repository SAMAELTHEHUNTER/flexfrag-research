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
    apply_decision,
)


def make_cluster() -> ClusterSpec:
    return ClusterSpec(
        cluster_id="cluster-1",
        nodes=(
            NodeSpec(
                node_id="node-1",
                cpu_millicores=4000,
                memory_mib=16384,
            ),
            NodeSpec(
                node_id="node-2",
                cpu_millicores=4000,
                memory_mib=16384,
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
            JobConfiguration(
                configuration_id="cpu-2",
                gpu_type=None,
                replicas=1,
                gpu_milli_per_replica=0,
                cpu_millicores_per_replica=1000,
                memory_mib_per_replica=2048,
                global_batch_size=64,
                local_batch_size=64,
                predicted_throughput_steps_per_second=7.0,
                predicted_goodput_samples_per_second=224.0,
            ),
        ),
    )


def make_allocation(
    job_id: str = "job-1",
    *,
    allocation_id: str = "allocation-1",
    configuration_id: str = "cpu-1",
    node_id: str = "node-1",
) -> Allocation:
    throughput = 5.0 if configuration_id == "cpu-1" else 7.0
    goodput = 160.0 if configuration_id == "cpu-1" else 224.0

    return Allocation(
        allocation_id=allocation_id,
        job_id=job_id,
        configuration_id=configuration_id,
        timestamp_s=60.0,
        placements=(
            ReplicaPlacement(
                replica_index=0,
                node_id=node_id,
                gpu_device_id=None,
                cpu_millicores=1000,
                memory_mib=2048,
                gpu_milli=0,
            ),
        ),
        expected_throughput_steps_per_second=throughput,
        expected_goodput_samples_per_second=goodput,
    )


def make_pending_state() -> SimulationState:
    job = make_job()
    return SimulationState(
        timestamp_s=60.0,
        round_index=1,
        cluster=make_cluster(),
        jobs=(job,),
        job_states=(
            JobRuntimeState(
                job_id=job.job_id,
                status="pending",
            ),
        ),
    )


def make_running_state(
    *,
    allocation: Allocation | None = None,
) -> SimulationState:
    job = make_job()
    active_allocation = allocation or make_allocation()
    return SimulationState(
        timestamp_s=60.0,
        round_index=1,
        cluster=make_cluster(),
        jobs=(job,),
        job_states=(
            JobRuntimeState(
                job_id=job.job_id,
                status="running",
                last_transition_time_s=30.0,
            ),
        ),
        active_allocations=(active_allocation,),
    )


def test_start_pending_job_creates_running_snapshot() -> None:
    state = make_pending_state()
    allocation = make_allocation()
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        allocations=(allocation,),
    )

    next_state = apply_decision(state, decision)
    next_job_state = next_state.job_state_by_id("job-1")

    assert state.job_state_by_id("job-1").status == "pending"
    assert state.active_allocations == ()
    assert next_state.round_index == 2
    assert next_state.round_id == "round-000002"
    assert next_job_state.status == "running"
    assert next_job_state.last_transition_time_s == 60.0
    assert next_job_state.restart_count == 0
    assert next_job_state.migration_count == 0
    assert next_state.active_allocations == (allocation,)


def test_noop_decision_retains_running_job() -> None:
    state = make_running_state()
    decision = NoOpPolicy().schedule(
        state.to_scheduling_round()
    )

    next_state = apply_decision(state, decision)
    next_job_state = next_state.job_state_by_id("job-1")

    assert next_state.round_index == state.round_index + 1
    assert next_state.active_allocations == state.active_allocations
    assert next_job_state.status == "running"
    assert next_job_state.restart_count == 0
    assert next_job_state.migration_count == 0
    assert next_job_state.last_transition_time_s == 30.0


def test_preemption_moves_job_to_pending() -> None:
    state = make_running_state()
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        preempt_job_ids=("job-1",),
    )

    next_state = apply_decision(state, decision)
    next_job_state = next_state.job_state_by_id("job-1")

    assert next_job_state.status == "pending"
    assert next_job_state.restart_count == 1
    assert next_job_state.migration_count == 0
    assert next_job_state.last_transition_time_s == 60.0
    assert next_state.active_allocations == ()


def test_new_allocation_id_does_not_force_restart() -> None:
    state = make_running_state()
    replacement = make_allocation(
        allocation_id="allocation-replacement"
    )
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        allocations=(replacement,),
    )

    next_state = apply_decision(state, decision)
    next_job_state = next_state.job_state_by_id("job-1")

    assert next_job_state.restart_count == 0
    assert next_job_state.migration_count == 0
    assert next_job_state.last_transition_time_s == 30.0


def test_configuration_change_counts_restart() -> None:
    state = make_running_state()
    replacement = make_allocation(
        allocation_id="allocation-resized",
        configuration_id="cpu-2",
    )
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        allocations=(replacement,),
    )

    next_state = apply_decision(state, decision)
    next_job_state = next_state.job_state_by_id("job-1")

    assert next_job_state.restart_count == 1
    assert next_job_state.migration_count == 0
    assert next_job_state.last_transition_time_s == 60.0


def test_node_change_counts_restart_and_migration() -> None:
    state = make_running_state()
    replacement = make_allocation(
        allocation_id="allocation-migrated",
        node_id="node-2",
    )
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        allocations=(replacement,),
    )

    next_state = apply_decision(state, decision)
    next_job_state = next_state.job_state_by_id("job-1")

    assert next_job_state.restart_count == 1
    assert next_job_state.migration_count == 1
    assert next_job_state.last_transition_time_s == 60.0


def test_allocations_are_stored_in_canonical_job_order() -> None:
    job_b = make_job("job-b")
    job_a = make_job("job-a")
    state = SimulationState(
        timestamp_s=60.0,
        round_index=1,
        cluster=make_cluster(),
        jobs=(job_b, job_a),
        job_states=(
            JobRuntimeState(job_id="job-b", status="pending"),
            JobRuntimeState(job_id="job-a", status="pending"),
        ),
    )
    allocation_b = make_allocation(
        "job-b",
        allocation_id="allocation-b",
        node_id="node-2",
    )
    allocation_a = make_allocation(
        "job-a",
        allocation_id="allocation-a",
        node_id="node-1",
    )
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        allocations=(allocation_b, allocation_a),
    )

    next_state = apply_decision(state, decision)

    assert tuple(
        allocation.job_id
        for allocation in next_state.active_allocations
    ) == ("job-a", "job-b")


def test_invalid_decision_does_not_change_state() -> None:
    state = make_pending_state()
    original_json = state.model_dump_json()
    decision = SchedulingDecision(
        decision_id="decision-invalid",
        round_id="wrong-round",
        timestamp_s=state.timestamp_s,
        pending_job_ids=("job-1",),
    )

    with pytest.raises(DecisionValidationError):
        apply_decision(state, decision)

    assert state.model_dump_json() == original_json


def test_transition_is_deterministic() -> None:
    state = make_pending_state()
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        allocations=(make_allocation(),),
    )

    first_result = apply_decision(state, decision)
    second_result = apply_decision(state, decision)

    assert first_result == second_result
