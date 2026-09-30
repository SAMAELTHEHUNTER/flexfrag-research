from flexfrag.contracts import (
    Allocation,
    ClusterSpec,
    GPUDeviceSpec,
    JobConfiguration,
    JobRuntimeState,
    JobSpec,
    NodeSpec,
    ReplicaPlacement,
    SchedulingRound,
)
from flexfrag.policies.decisions import enumerate_feasible_decisions
from flexfrag.policies.fairness import (
    pending_wait_s,
    retain_fair_decisions,
)


def make_round(
    timestamp_s: float,
    *,
    pending_since_s: float = 0.0,
) -> SchedulingRound:
    configuration = JobConfiguration(
        configuration_id="full",
        gpu_type="a100",
        replicas=1,
        gpu_milli_per_replica=1000,
        cpu_millicores_per_replica=1000,
        memory_mib_per_replica=1024,
        global_batch_size=32,
        local_batch_size=32,
        predicted_throughput_steps_per_second=1.0,
        predicted_goodput_samples_per_second=32.0,
    )
    cluster = ClusterSpec(
        cluster_id="cluster-1",
        nodes=(
            NodeSpec(
                node_id="node-1",
                cpu_millicores=1000,
                memory_mib=2048,
                gpus=(
                    GPUDeviceSpec(
                        device_id="gpu-1",
                        gpu_type="a100",
                        memory_mib=40960,
                    ),
                ),
            ),
        ),
    )
    jobs = tuple(
        JobSpec(
            job_id=job_id,
            application="training",
            submission_time_s=0.0,
            total_steps=100,
            configurations=(configuration,),
        )
        for job_id in ("running", "waiting")
    )
    allocation = Allocation(
        allocation_id="existing",
        job_id="running",
        configuration_id="full",
        timestamp_s=0.0,
        placements=(
            ReplicaPlacement(
                replica_index=0,
                node_id="node-1",
                gpu_device_id="gpu-1",
                cpu_millicores=1000,
                memory_mib=1024,
                gpu_milli=1000,
            ),
        ),
        expected_throughput_steps_per_second=1.0,
        expected_goodput_samples_per_second=32.0,
    )
    return SchedulingRound(
        round_id="round-000000",
        timestamp_s=timestamp_s,
        cluster=cluster,
        jobs=jobs,
        job_states=(
            JobRuntimeState(job_id="running", status="running"),
            JobRuntimeState(
                job_id="waiting",
                status="pending",
                last_transition_time_s=pending_since_s,
            ),
        ),
        active_allocations=(allocation,),
    )


def test_wait_threshold_changes_which_job_can_run() -> None:
    early = make_round(5.0)
    early_candidates = enumerate_feasible_decisions(early)
    early_kept = retain_fair_decisions(
        early,
        early_candidates,
        max_pending_wait_s=10.0,
    )
    assert early_kept
    assert all(
        {allocation.job_id for allocation in decision.allocations}
        == {"running"}
        for decision in early_kept
    )

    overdue = make_round(10.0)
    overdue_candidates = enumerate_feasible_decisions(overdue)
    overdue_kept = retain_fair_decisions(
        overdue,
        overdue_candidates,
        max_pending_wait_s=10.0,
    )
    assert overdue_kept
    assert all(
        {allocation.job_id for allocation in decision.allocations}
        == {"waiting"}
        and decision.preempt_job_ids == ("running",)
        for decision in overdue_kept
    )


def test_pending_wait_restarts_after_preemption() -> None:
    scheduling_round = make_round(
        12.0,
        pending_since_s=9.0,
    )

    assert pending_wait_s(scheduling_round, "waiting") == 3.0


def test_engine_processes_pending_wait_deadline_once() -> None:
    from flexfrag.policies import NoOpPolicy
    from flexfrag.simulator import SimulationEngine, SimulationState

    scheduling_round = make_round(0.0)
    state = SimulationState(
        timestamp_s=scheduling_round.timestamp_s,
        cluster=scheduling_round.cluster,
        jobs=scheduling_round.jobs,
        job_states=scheduling_round.job_states,
        active_allocations=scheduling_round.active_allocations,
    )
    engine = SimulationEngine(
        state,
        policy=NoOpPolicy(),
        max_pending_wait_s=10.0,
    )

    assert engine.next_boundary_timestamp_s == 10.0
    assert engine.has_pending_work
    assert engine.process_next_boundary() == ()

    assert engine.now_s == 10.0
    assert len(engine.history) == 1
    assert engine.history[0].processed_event_ids == ()
    assert engine.history[0].decision is not None
    assert engine.state.job_state_by_id("waiting").status == "pending"
    assert engine.next_boundary_timestamp_s == 100.0


def test_engine_handles_already_overdue_pending_job_once() -> None:
    from flexfrag.policies import NoOpPolicy
    from flexfrag.simulator import SimulationEngine, SimulationState

    scheduling_round = make_round(12.0)
    state = SimulationState(
        timestamp_s=scheduling_round.timestamp_s,
        cluster=scheduling_round.cluster,
        jobs=scheduling_round.jobs,
        job_states=scheduling_round.job_states,
        active_allocations=scheduling_round.active_allocations,
    )
    engine = SimulationEngine(
        state,
        policy=NoOpPolicy(),
        max_pending_wait_s=10.0,
    )

    assert engine.next_boundary_timestamp_s == 12.0
    engine.process_next_boundary()

    assert engine.now_s == 12.0
    assert len(engine.history) == 1
    assert engine.next_boundary_timestamp_s == 112.0
