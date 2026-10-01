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
    SchedulingDecision,
)
from flexfrag.metrics import FragmentationDemand
from flexfrag.policies.objective import (
    ObjectiveParameters,
    score_decision_objective,
)
from flexfrag.simulator import SimulationState, apply_decision


def make_state_and_allocation() -> tuple[SimulationState, Allocation]:
    selected = JobConfiguration(
        configuration_id="three-quarters",
        gpu_type="a100",
        replicas=1,
        gpu_milli_per_replica=750,
        cpu_millicores_per_replica=1000,
        memory_mib_per_replica=1024,
        global_batch_size=32,
        local_batch_size=32,
        predicted_throughput_steps_per_second=1.0,
        predicted_goodput_samples_per_second=32.0,
    )
    job = JobSpec(
        job_id="job-1",
        application="training",
        submission_time_s=0.0,
        total_steps=100,
        configurations=(selected,),
    )
    cluster = ClusterSpec(
        cluster_id="cluster-1",
        nodes=tuple(
            NodeSpec(
                node_id=f"node-{index}",
                cpu_millicores=2000,
                memory_mib=4096,
                gpus=(
                    GPUDeviceSpec(
                        device_id=f"gpu-{index}",
                        gpu_type="a100",
                        memory_mib=40960,
                    ),
                ),
            )
            for index in (1, 2)
        ),
    )
    state = SimulationState(
        cluster=cluster,
        jobs=(job,),
        job_states=(JobRuntimeState(job_id="job-1", status="pending"),),
    )
    allocation = Allocation(
        allocation_id="allocation-1",
        job_id="job-1",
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
    )
    return state, allocation


def future_demand() -> tuple[FragmentationDemand, ...]:
    return (
        FragmentationDemand(
            demand_id="half-gpu",
            configurations=(
                JobConfiguration(
                    configuration_id="half",
                    gpu_type="a100",
                    replicas=1,
                    gpu_milli_per_replica=500,
                    cpu_millicores_per_replica=1000,
                    memory_mib_per_replica=1024,
                    global_batch_size=32,
                    local_batch_size=32,
                    predicted_throughput_steps_per_second=1.0,
                    predicted_goodput_samples_per_second=32.0,
                ),
            ),
            weight=1.0,
        ),
    )


def parameters(*, horizon_s: float = 10.0) -> ObjectiveParameters:
    return ObjectiveParameters(
        horizon_s=horizon_s,
        goodput_reference_samples_per_second=32.0,
        fragmentation_reference_gpu_milli=250.0,
        transition_reference_s=12.0,
        fragmentation_weight=0.5,
        transition_weight=0.25,
    )


def test_start_score_balances_goodput_and_fragmentation() -> None:
    state, allocation = make_state_and_allocation()
    decision = SchedulingDecision(
        decision_id="start",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        allocations=(allocation,),
    )

    score = score_decision_objective(
        state, decision, future_demand(), parameters()
    )

    assert score.weighted_goodput_samples_per_second == 32.0
    assert score.delta_unusable_gpu_milli == 250.0
    assert score.new_transition_delay_s == 0.0
    assert score.value == 0.5


def test_migration_delay_reduces_horizon_goodput() -> None:
    state, allocation = make_state_and_allocation()
    start = SchedulingDecision(
        decision_id="start",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        allocations=(allocation,),
    )
    running = apply_decision(state, start)
    moved_values = allocation.model_dump()
    moved_values["allocation_id"] = "allocation-2"
    moved_values["placements"][0]["node_id"] = "node-2"
    moved_values["placements"][0]["gpu_device_id"] = "gpu-2"
    moved_values["restart_cost_s"] = 5.0
    moved_values["migration_cost_s"] = 7.0
    moved = Allocation.model_validate(moved_values)
    migration = SchedulingDecision(
        decision_id="migrate",
        round_id=running.round_id,
        timestamp_s=running.timestamp_s,
        allocations=(moved,),
    )

    score = score_decision_objective(
        running,
        migration,
        future_demand(),
        parameters(horizon_s=20.0),
    )

    assert score.weighted_goodput_samples_per_second == pytest.approx(12.8)
    assert score.delta_unusable_gpu_milli == 0.0
    assert score.new_transition_delay_s == 12.0
    assert score.value == pytest.approx(0.15)

    keep = SchedulingDecision(
        decision_id="keep",
        round_id=running.round_id,
        timestamp_s=running.timestamp_s,
        allocations=(allocation,),
    )
    keep_score = score_decision_objective(
        running,
        keep,
        future_demand(),
        parameters(horizon_s=20.0),
    )
    assert keep_score.value == 1.0
    assert keep_score.value > score.value


def test_existing_transition_reduces_goodput_without_new_cost() -> None:
    state, allocation = make_state_and_allocation()
    start = SchedulingDecision(
        decision_id="start",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        allocations=(allocation,),
    )
    running = apply_decision(state, start)

    values = running.model_dump()
    values["job_states"][0]["transition_end_time_s"] = 10.0
    delayed = SimulationState.model_validate(values)
    keep = SchedulingDecision(
        decision_id="keep",
        round_id=delayed.round_id,
        timestamp_s=delayed.timestamp_s,
        allocations=(allocation,),
    )

    score = score_decision_objective(
        delayed,
        keep,
        future_demand(),
        parameters(horizon_s=20.0),
    )

    assert score.weighted_goodput_samples_per_second == 16.0
    assert score.delta_unusable_gpu_milli == 0.0
    assert score.new_transition_delay_s == 0.0
    assert score.value == 0.5


def test_reference_policy_prefers_less_fragmented_configuration() -> None:
    from flexfrag.policies import ReferencePolicy

    original, _ = make_state_and_allocation()
    half_values = original.jobs[0].configurations[0].model_dump()
    half_values["configuration_id"] = "half"
    half_values["gpu_milli_per_replica"] = 500

    job_values = original.jobs[0].model_dump()
    job_values["configurations"] += (half_values,)
    job = JobSpec.model_validate(job_values)

    state = SimulationState(
        cluster=original.cluster,
        jobs=(job,),
        job_states=original.job_states,
    )
    policy = ReferencePolicy(future_demand(), parameters())

    decision = policy.schedule(state.to_scheduling_round())

    assert len(decision.allocations) == 1
    assert decision.allocations[0].configuration_id == "half"
    assert decision.objective_components["delta_unusable_gpu_milli"] == 0.0
    assert decision.objective_components["value"] == 1.0


def test_fixed_horizon_compares_reference_and_noop_policy() -> None:
    from flexfrag.experiments import ExperimentResult, run_experiment
    from flexfrag.policies import NoOpPolicy, ReferencePolicy

    original, _ = make_state_and_allocation()
    values = original.model_dump()
    values["jobs"][0]["total_steps"] = 10
    state = SimulationState.model_validate(values)
    demands = future_demand()

    reference = run_experiment(
        state,
        (),
        ReferencePolicy(demands, parameters()),
        demands,
        horizon_s=20.0,
    )
    noop = run_experiment(
        state,
        (),
        NoOpPolicy(),
        demands,
        horizon_s=20.0,
    )

    assert reference.policy_name == "reference"
    assert [record.timestamp_s for record in reference.history] == [
        0.0,
        10.0,
        20.0,
    ]
    assert reference.history[-1].decision is None
    assert reference.time_weighted_metrics.duration_s == 20.0
    assert reference.time_weighted_metrics.gpu_milli_seconds == 7500.0
    assert reference.time_weighted_metrics.estimated_goodput_samples == 320.0
    assert reference.job_completions.completed_job_count == 1
    assert reference.job_completions.mean_jct_s == 10.0
    assert reference.final_state.timestamp_s == 20.0

    assert noop.policy_name == "noop"
    assert noop.time_weighted_metrics.duration_s == 20.0
    assert noop.time_weighted_metrics.estimated_goodput_samples == 0.0
    assert noop.job_completions.completed_job_count == 0

    restored = ExperimentResult.model_validate_json(
        reference.model_dump_json()
    )
    assert restored == reference


def test_scenario_runs_same_submission_with_two_policies() -> None:
    from flexfrag.experiments import (
        ExperimentScenario,
        run_scenario,
    )
    from flexfrag.simulator import JobSubmissionEvent

    pending, _ = make_state_and_allocation()
    values = pending.jobs[0].model_dump()
    values["total_steps"] = 10
    job = JobSpec.model_validate(values)

    scenario = ExperimentScenario(
        scenario_id="tiny-gpu",
        initial_state=SimulationState(cluster=pending.cluster),
        submissions=(
            JobSubmissionEvent(
                event_id="submit-job-1",
                timestamp_s=0.0,
                sequence=0,
                job=job,
            ),
        ),
        demands=future_demand(),
        horizon_s=20.0,
        objective_parameters=parameters(),
    )
    restored = ExperimentScenario.model_validate_json(
        scenario.model_dump_json()
    )
    assert restored == scenario

    reference = run_scenario(scenario, "reference")
    noop = run_scenario(scenario, "noop")

    assert reference.time_weighted_metrics.duration_s == 20.0
    assert noop.time_weighted_metrics.duration_s == 20.0
    assert reference.job_completions.mean_jct_s == 10.0
    assert noop.job_completions.completed_job_count == 0
    assert reference.history[0].submitted_job_ids == ("job-1",)


def test_pending_wait_debt_can_change_reference_choice() -> None:
    from flexfrag.policies import ReferencePolicy

    original, allocation = make_state_and_allocation()
    first_node = original.cluster.nodes[0]
    cluster = ClusterSpec(cluster_id="one-gpu", nodes=(first_node,))
    full = JobConfiguration.model_validate(
        {
            **original.jobs[0].configurations[0].model_dump(),
            "configuration_id": "full-gpu",
            "gpu_milli_per_replica": 1000,
            "predicted_goodput_samples_per_second": 8.0,
        }
    )
    waiting = JobSpec(
        job_id="waiting", application="training", submission_time_s=0.0,
        total_steps=100, configurations=(full,),
    )
    state = SimulationState(
        timestamp_s=10.0,
        cluster=cluster,
        jobs=(*original.jobs, waiting),
        job_states=(
            JobRuntimeState(job_id="job-1", status="running"),
            JobRuntimeState(
                job_id="waiting", status="pending", last_transition_time_s=0.0,
            ),
        ),
        active_allocations=(allocation,),
    )
    replacement = Allocation.model_validate(
        {
            **allocation.model_dump(),
            "allocation_id": "waiting-allocation",
            "job_id": "waiting",
            "configuration_id": "full-gpu",
            "timestamp_s": 10.0,
            "placements": (
                {
                    **allocation.placements[0].model_dump(),
                    "gpu_milli": 1000,
                },
            ),
            "expected_goodput_samples_per_second": 8.0,
        }
    )
    serve = SchedulingDecision(
        decision_id="serve-waiting", round_id=state.round_id,
        timestamp_s=state.timestamp_s, allocations=(replacement,),
        preempt_job_ids=("job-1",),
    )
    no_debt = parameters()
    with_debt = no_debt.model_copy(
        update={"pending_wait_weight": 1.0, "pending_wait_reference_s": 10.0}
    )
    baseline = score_decision_objective(state, serve, future_demand(), no_debt)
    score = score_decision_objective(state, serve, future_demand(), with_debt)
    assert baseline.served_pending_wait_weighted_s == 10.0
    assert score.value == pytest.approx(baseline.value + 1.0)
    assert ReferencePolicy(future_demand(), no_debt).schedule(
        state.to_scheduling_round()
    ).allocations[0].job_id == "job-1"
    selected = ReferencePolicy(future_demand(), with_debt).schedule(
        state.to_scheduling_round()
    )
    assert selected.allocations[0].job_id == "waiting"
    assert selected.preempt_job_ids == ("job-1",)
    assert selected.objective_components["served_pending_wait_weighted_s"] == 10.0

    recently_preempted = state.model_dump()
    recently_preempted["job_states"][1]["last_transition_time_s"] = 9.0
    reset = SimulationState.model_validate(recently_preempted)
    reset_serve = serve.model_copy(update={"round_id": reset.round_id})
    assert score_decision_objective(
        reset, reset_serve, future_demand(), with_debt
    ).served_pending_wait_weighted_s == 1.0
    assert ReferencePolicy(future_demand(), with_debt).schedule(
        reset.to_scheduling_round()
    ).allocations[0].job_id == "job-1"
