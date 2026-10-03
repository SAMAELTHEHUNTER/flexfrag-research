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
from flexfrag.policies import NoOpPolicy
from flexfrag.policies.decisions import enumerate_feasible_decisions
from flexfrag.simulator import (
    DecisionValidationError,
    EventProcessingError,
    SafeIterationEvent,
    SimulationState,
    apply_decision,
)
from flexfrag.simulator.engine import SimulationEngine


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


def make_batch_preserving_running_state() -> SimulationState:
    values = make_running_state().model_dump()
    values["jobs"][0]["preserve_effective_batch"] = True
    values["jobs"][0]["configurations"][1]["global_batch_size"] = 32
    values["jobs"][0]["configurations"][1]["local_batch_size"] = 32
    return SimulationState.model_validate(values)


def test_safe_iteration_event_controls_running_reconfiguration() -> None:
    state = make_batch_preserving_running_state()
    replacement = make_allocation(configuration_id="cpu-2")

    def change(current: SimulationState) -> SchedulingDecision:
        return SchedulingDecision(
            decision_id="change",
            round_id=current.round_id,
            timestamp_s=current.timestamp_s,
            allocations=(replacement,),
        )

    with pytest.raises(DecisionValidationError, match="safe iteration"):
        apply_decision(state, change(state))
    preempt = SchedulingDecision(
        decision_id="preempt",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        preempt_job_ids=("job-1",),
    )
    with pytest.raises(DecisionValidationError, match="safe iteration"):
        apply_decision(state, preempt)
    assert all(
        decision.allocations == state.active_allocations
        for decision in enumerate_feasible_decisions(state.to_scheduling_round())
    )

    engine = SimulationEngine(
        state,
        events=(
            SafeIterationEvent(
                event_id="step-1",
                timestamp_s=60.2,
                sequence=0,
                job_id="job-1",
                completed_steps=1,
            ),
        ),
        policy=NoOpPolicy(),
    )
    engine.process_next_boundary()
    ready = engine.state
    assert ready.job_state_by_id("job-1").completed_steps == pytest.approx(1.0)
    assert ready.job_state_by_id("job-1").safe_iteration_time_s == 60.2
    assert any(
        decision.allocations != ready.active_allocations
        for decision in enumerate_feasible_decisions(ready.to_scheduling_round())
    )
    changed = apply_decision(ready, change(ready))
    assert changed.job_state_by_id("job-1").safe_iteration_time_s is None
    assert changed.job_state_by_id("job-1").completed_steps == pytest.approx(1.0)

    engine.process_next_boundary()
    assert engine.state.job_state_by_id("job-1").status == "completed"
    assert engine.state.job_state_by_id("job-1").safe_iteration_time_s is None


def test_safe_iteration_event_rejects_fractional_progress() -> None:
    engine = SimulationEngine(
        make_batch_preserving_running_state(),
        events=(
            SafeIterationEvent(
                event_id="wrong-step",
                timestamp_s=60.1,
                sequence=0,
                job_id="job-1",
                completed_steps=1,
            ),
        ),
    )
    with pytest.raises(EventProcessingError, match="does not match progress"):
        engine.process_next_boundary()
    assert engine.now_s == 60.0
    assert engine.history == ()
    assert engine.pending_events[0].event_id == "wrong-step"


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


@pytest.mark.parametrize(
    ("configuration_id", "node_id", "expected_end_s"),
    [
        ("cpu-2", "node-1", 65.0),
        ("cpu-1", "node-2", 72.0),
        ("cpu-2", "node-2", 72.0),
    ],
)
def test_allocation_change_sets_transition_delay(
    configuration_id: str,
    node_id: str,
    expected_end_s: float,
) -> None:
    state = make_running_state()
    replacement = make_allocation(
        configuration_id=configuration_id,
        node_id=node_id,
    )
    decision = SchedulingDecision(
        decision_id="decision-delay",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        allocations=(replacement,),
    )

    result = apply_decision(
        state,
        decision,
        restart_delay_s=5.0,
        migration_delay_s=7.0,
    )
    job_state = result.job_state_by_id("job-1")

    assert job_state.status == "running"
    assert job_state.transition_end_time_s == expected_end_s
    assert job_state.last_transition_time_s == 60.0
    assert job_state.completed_steps == 0.0
    assert job_state.attained_service_s == 0.0
    assert result.active_allocations == (replacement,)
    assert state.job_state_by_id("job-1").transition_end_time_s is None


def make_state_during_transition() -> SimulationState:
    values = make_running_state().model_dump()
    values["job_states"][0]["transition_end_time_s"] = 90.0
    return SimulationState.model_validate(values)


def test_noop_preserves_existing_transition_delay() -> None:
    state = make_state_during_transition()
    decision = NoOpPolicy().schedule(state.to_scheduling_round())

    result = apply_decision(
        state,
        decision,
        restart_delay_s=5.0,
        migration_delay_s=7.0,
    )

    assert result.job_state_by_id("job-1") == state.job_state_by_id("job-1")


def test_allocation_id_change_preserves_existing_delay() -> None:
    state = make_state_during_transition()
    decision = SchedulingDecision(
        decision_id="decision-new-id",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        allocations=(make_allocation(allocation_id="replacement-id"),),
    )

    result = apply_decision(state, decision, restart_delay_s=5.0)

    assert result.job_state_by_id("job-1") == state.job_state_by_id("job-1")


def test_preemption_clears_transition_delay() -> None:
    state = make_state_during_transition()
    decision = SchedulingDecision(
        decision_id="decision-preempt",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        preempt_job_ids=("job-1",),
    )

    result = apply_decision(state, decision, restart_delay_s=5.0)
    job_state = result.job_state_by_id("job-1")

    assert job_state.status == "pending"
    assert job_state.transition_end_time_s is None
    assert job_state.restart_count == 1
    assert result.active_allocations == ()


@pytest.mark.parametrize("previously_preempted", [False, True])
def test_restart_delay_applies_to_resume(
    previously_preempted: bool,
) -> None:
    state = make_pending_state()
    if previously_preempted:
        values = state.model_dump()
        values["job_states"][0]["restart_count"] = 1
        state = SimulationState.model_validate(values)

    decision = SchedulingDecision(
        decision_id="decision-start",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        allocations=(make_allocation(),),
    )

    result = apply_decision(
        state,
        decision,
        restart_delay_s=5.0,
        migration_delay_s=7.0,
    )

    expected_end = 65.0 if previously_preempted else None
    assert result.job_state_by_id("job-1").transition_end_time_s == expected_end


@pytest.mark.parametrize(
    "delay_s",
    [-1.0, float("inf"), float("-inf"), float("nan")],
)
def test_invalid_transition_delays_are_rejected(delay_s: float) -> None:
    state = make_running_state()
    decision = NoOpPolicy().schedule(state.to_scheduling_round())
    original_json = state.model_dump_json()

    with pytest.raises(ValueError, match="finite and nonnegative"):
        apply_decision(state, decision, restart_delay_s=delay_s)

    with pytest.raises(ValueError, match="finite and nonnegative"):
        apply_decision(state, decision, migration_delay_s=delay_s)

    assert state.model_dump_json() == original_json


class MigrateOncePolicy(NoOpPolicy):
    def schedule(
        self,
        scheduling_round: SchedulingRound,
    ) -> SchedulingDecision:
        allocation = next(
            (
                allocation
                for allocation in scheduling_round.active_allocations
                if allocation.job_id == "job-1"
            ),
            None,
        )
        if allocation is None or allocation.configuration_id == "cpu-2":
            return super().schedule(scheduling_round)

        replacement_values = make_allocation(
            configuration_id="cpu-2",
            node_id="node-2",
        ).model_dump()
        replacement_values["timestamp_s"] = scheduling_round.timestamp_s
        replacement_values["restart_cost_s"] = 5.0
        replacement_values["migration_cost_s"] = 7.0

        return SchedulingDecision(
            decision_id=f"migrate-{scheduling_round.round_id}",
            round_id=scheduling_round.round_id,
            timestamp_s=scheduling_round.timestamp_s,
            allocations=(Allocation.model_validate(replacement_values),),
        )


@pytest.mark.parametrize(
    ("restart_s", "migration_s", "expected_end_s"),
    [
        (5.0, 0.0, 65.0),
        (0.0, 7.0, 67.0),
        (5.0, 7.0, 72.0),
        (0.0, 0.0, None),
        (None, None, 72.0),
    ],
)
def test_engine_applies_configured_transition_delays(
    restart_s: float | None,
    migration_s: float | None,
    expected_end_s: float | None,
) -> None:
    original = make_running_state()
    trigger_job = make_job("trigger")
    state = SimulationState(
        timestamp_s=60.0,
        round_index=original.round_index,
        cluster=original.cluster,
        jobs=(*original.jobs, trigger_job),
        job_states=(
            *original.job_states,
            JobRuntimeState(
                job_id="trigger",
                status="running",
                completed_steps=float(trigger_job.total_steps),
            ),
        ),
        active_allocations=(
            *original.active_allocations,
            make_allocation(
                "trigger",
                allocation_id="trigger-allocation",
                node_id="node-2",
            ),
        ),
    )
    engine = SimulationEngine(
        state,
        policy=MigrateOncePolicy(),
        restart_delay_s=restart_s,
        migration_delay_s=migration_s,
    )

    engine.process_next_boundary()

    job_state = engine.state.job_state_by_id("job-1")
    assert job_state.status == "running"
    assert job_state.transition_end_time_s == expected_end_s
    assert job_state.restart_count == 1
    assert job_state.migration_count == 1

    snapshot = engine.history[0].snapshot_metrics
    assert snapshot is not None
    assert snapshot.timestamp_s == 60.0
    assert snapshot.running_job_count == 1
    assert snapshot.reserved_cpu_millicores == 1000
    assert snapshot.transitioning_job_count == int(expected_end_s is not None)
    assert snapshot.estimated_goodput_samples_per_second == (
        0.0 if expected_end_s is not None else 224.0
    )

    training_start_s = expected_end_s if expected_end_s is not None else 60.0
    if expected_end_s is not None:
        assert engine.next_boundary_timestamp_s == expected_end_s
        engine.process_next_boundary()
        assert engine.now_s == expected_end_s
        resumed_snapshot = engine.history[-1].snapshot_metrics
        assert resumed_snapshot is not None
        assert resumed_snapshot.transitioning_job_count == 0
        assert resumed_snapshot.estimated_goodput_samples_per_second == 224.0

    assert engine.next_boundary_timestamp_s == pytest.approx(
        training_start_s + 1000.0 / 7.0
    )

    engine.process_next_boundary()
    final_state = engine.state
    assert engine.now_s == pytest.approx(
        training_start_s + 1000.0 / 7.0
    )
    assert not engine.has_pending_work
    final_job = final_state.job_state_by_id("job-1")
    assert final_job.status == "completed"
    assert final_job.attained_service_s == pytest.approx(1000.0 / 7.0)
    assert final_job.last_transition_time_s == pytest.approx(
        training_start_s + 1000.0 / 7.0
    )
    assert final_job.transition_end_time_s is None


@pytest.mark.parametrize(
    "delay_s",
    [-1.0, float("inf"), float("-inf"), float("nan")],
)
def test_engine_rejects_invalid_transition_delays(delay_s: float) -> None:
    state = make_pending_state()

    with pytest.raises(ValueError, match="finite and nonnegative"):
        SimulationEngine(state, restart_delay_s=delay_s)

    with pytest.raises(ValueError, match="finite and nonnegative"):
        SimulationEngine(state, migration_delay_s=delay_s)


def test_allocation_transition_costs_apply_without_overrides() -> None:
    state = make_running_state()
    values = make_allocation(
        configuration_id="cpu-2",
        node_id="node-2",
    ).model_dump()
    values["restart_cost_s"] = 5.0
    values["migration_cost_s"] = 7.0
    replacement = Allocation.model_validate(values)
    decision = SchedulingDecision(
        decision_id="decision-allocation-costs",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        allocations=(replacement,),
    )

    result = apply_decision(state, decision)
    assert result.job_state_by_id("job-1").transition_end_time_s == 72.0

    overridden = apply_decision(
        state,
        decision,
        restart_delay_s=2.0,
        migration_delay_s=3.0,
    )
    assert overridden.job_state_by_id("job-1").transition_end_time_s == 65.0
