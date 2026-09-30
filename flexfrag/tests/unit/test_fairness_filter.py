import pytest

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


def test_reference_policy_preserves_custom_round_id() -> None:
    from flexfrag.metrics import FragmentationDemand
    from flexfrag.policies import ReferencePolicy
    from flexfrag.policies.objective import ObjectiveParameters

    values = make_round(5.0).model_dump()
    values["round_id"] = "custom-round"
    scheduling_round = SchedulingRound.model_validate(values)
    demand = FragmentationDemand(
        demand_id="full-gpu-demand",
        configurations=scheduling_round.jobs[0].configurations,
        weight=1.0,
    )
    parameters = ObjectiveParameters(
        horizon_s=10.0,
        goodput_reference_samples_per_second=32.0,
        fragmentation_reference_gpu_milli=1000.0,
        transition_reference_s=10.0,
        fragmentation_weight=0.5,
        transition_weight=0.25,
    )
    policy = ReferencePolicy(
        (demand,),
        parameters,
        max_pending_wait_s=10.0,
    )

    decision = policy.schedule(scheduling_round)

    assert decision.round_id == "custom-round"
    assert decision.timestamp_s == 5.0
    assert {item.job_id for item in decision.allocations} == {"running"}
    assert decision.diagnostics["policy"] == "reference"
    assert decision.objective_components["value"] > 0


def test_reference_policy_serves_job_at_pending_wait_boundary() -> None:
    from flexfrag.metrics import FragmentationDemand
    from flexfrag.policies import ReferencePolicy
    from flexfrag.policies.objective import ObjectiveParameters
    from flexfrag.simulator import SimulationEngine, SimulationState

    scheduling_round = make_round(5.0)
    state = SimulationState(
        timestamp_s=scheduling_round.timestamp_s,
        cluster=scheduling_round.cluster,
        jobs=scheduling_round.jobs,
        job_states=scheduling_round.job_states,
        active_allocations=scheduling_round.active_allocations,
    )
    policy = ReferencePolicy(
        (
            FragmentationDemand(
                demand_id="full-gpu-demand",
                configurations=scheduling_round.jobs[0].configurations,
                weight=1.0,
            ),
        ),
        ObjectiveParameters(
            horizon_s=10.0,
            goodput_reference_samples_per_second=32.0,
            fragmentation_reference_gpu_milli=1000.0,
            transition_reference_s=10.0,
            fragmentation_weight=0.5,
            transition_weight=0.25,
        ),
        max_pending_wait_s=10.0,
    )
    engine = SimulationEngine(
        state,
        policy=policy,
        max_pending_wait_s=10.0,
    )

    assert engine.next_boundary_timestamp_s == 10.0
    engine.process_next_boundary()

    assert engine.now_s == 10.0
    assert engine.state.job_state_by_id("waiting").status == "running"
    assert engine.state.job_state_by_id("running").status == "pending"
    assert engine.last_decision is not None
    assert engine.last_decision.preempt_job_ids == ("running",)


def test_reference_policy_selects_higher_goodput_configuration() -> None:
    from flexfrag.contracts import JobSpec
    from flexfrag.metrics import FragmentationDemand
    from flexfrag.policies import ReferencePolicy
    from flexfrag.policies.objective import ObjectiveParameters

    original = make_round(0.0)
    waiting_job = next(
        job for job in original.jobs if job.job_id == "waiting"
    )
    fast_values = waiting_job.configurations[0].model_dump()
    fast_values["configuration_id"] = "fast"
    fast_values["predicted_goodput_samples_per_second"] = 64.0

    job_values = waiting_job.model_dump()
    job_values["configurations"] += (fast_values,)
    job = JobSpec.model_validate(job_values)

    scheduling_round = SchedulingRound(
        round_id="choose-goodput",
        timestamp_s=0.0,
        cluster=original.cluster,
        jobs=(job,),
        job_states=(
            JobRuntimeState(job_id="waiting", status="pending"),
        ),
    )
    policy = ReferencePolicy(
        (
            FragmentationDemand(
                demand_id="full-gpu-demand",
                configurations=(waiting_job.configurations[0],),
                weight=1.0,
            ),
        ),
        ObjectiveParameters(
            horizon_s=10.0,
            goodput_reference_samples_per_second=32.0,
            fragmentation_reference_gpu_milli=1000.0,
            transition_reference_s=10.0,
            fragmentation_weight=0.0,
            transition_weight=0.0,
        ),
    )

    decision = policy.schedule(scheduling_round)

    assert len(decision.allocations) == 1
    assert decision.allocations[0].configuration_id == "fast"
    assert decision.objective_components["value"] == 2.0


def test_experiment_runner_inherits_reference_wait_threshold() -> None:
    from flexfrag.experiments import run_experiment
    from flexfrag.metrics import FragmentationDemand
    from flexfrag.policies import ReferencePolicy
    from flexfrag.policies.objective import ObjectiveParameters
    from flexfrag.simulator import SimulationState

    scheduling_round = make_round(5.0)
    state = SimulationState(
        timestamp_s=scheduling_round.timestamp_s,
        cluster=scheduling_round.cluster,
        jobs=scheduling_round.jobs,
        job_states=scheduling_round.job_states,
        active_allocations=scheduling_round.active_allocations,
    )
    demands = (
        FragmentationDemand(
            demand_id="full-gpu-demand",
            configurations=scheduling_round.jobs[0].configurations,
            weight=1.0,
        ),
    )
    policy = ReferencePolicy(
        demands,
        ObjectiveParameters(
            horizon_s=10.0,
            goodput_reference_samples_per_second=32.0,
            fragmentation_reference_gpu_milli=1000.0,
            transition_reference_s=10.0,
            fragmentation_weight=0.5,
            transition_weight=0.25,
        ),
        max_pending_wait_s=10.0,
    )

    result = run_experiment(
        state,
        (),
        policy,
        demands,
        horizon_s=12.0,
    )

    assert [record.timestamp_s for record in result.history] == [
        5.0,
        10.0,
        12.0,
    ]
    assert result.final_state.job_state_by_id("waiting").status == "running"
    assert result.final_state.job_state_by_id("running").status == "pending"
    assert result.history[-1].decision is None
    assert result.time_weighted_metrics.duration_s == 7.0

    with pytest.raises(
        ValueError,
        match="runner pending-wait threshold differs",
    ):
        run_experiment(
            state,
            (),
            policy,
            demands,
            horizon_s=12.0,
            max_pending_wait_s=5.0,
        )


def test_fifo_preserves_running_allocation() -> None:
    from flexfrag.policies import FIFOPolicy

    scheduling_round = make_round(10.0)
    decision = FIFOPolicy().schedule(scheduling_round)

    assert decision.allocations == scheduling_round.active_allocations
    assert decision.pending_job_ids == ("waiting",)
    assert decision.preempt_job_ids == ()


def test_fifo_admits_oldest_pending_job_first() -> None:
    from flexfrag.policies import FIFOPolicy

    values = make_round(5.0).model_dump()
    values["active_allocations"] = ()
    for job in values["jobs"]:
        if job["job_id"] == "running":
            job["submission_time_s"] = 4.0
    for state in values["job_states"]:
        state["status"] = "pending"
    scheduling_round = SchedulingRound.model_validate(values)

    decision = FIFOPolicy().schedule(scheduling_round)

    assert len(decision.allocations) == 1
    assert decision.allocations[0].job_id == "waiting"
    assert decision.pending_job_ids == ("running",)
    assert decision.preempt_job_ids == ()
