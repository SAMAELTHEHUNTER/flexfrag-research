from flexfrag.contracts import (
    Allocation,
    ClusterSpec,
    GPUDeviceSpec,
    JobConfiguration,
    JobRuntimeState,
    JobSpec,
    NodeSpec,
    ReplicaPlacement,
)
from flexfrag.policies.decisions import enumerate_feasible_decisions
from flexfrag.simulator import (
    SimulationState,
    validate_decision_against_state,
)


def test_joint_search_can_swap_running_jobs() -> None:
    configuration = JobConfiguration(
        configuration_id="full-gpu",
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
        nodes=tuple(
            NodeSpec(
                node_id=f"node-{index}",
                cpu_millicores=1000,
                memory_mib=2048,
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
    jobs = tuple(
        JobSpec(
            job_id=f"job-{index}",
            application="training",
            submission_time_s=0.0,
            total_steps=100,
            configurations=(configuration,),
        )
        for index in (1, 2)
    )
    allocations = tuple(
        Allocation(
            allocation_id=f"allocation-{index}",
            job_id=f"job-{index}",
            configuration_id="full-gpu",
            timestamp_s=0.0,
            placements=(
                ReplicaPlacement(
                    replica_index=0,
                    node_id=f"node-{index}",
                    gpu_device_id=f"gpu-{index}",
                    cpu_millicores=1000,
                    memory_mib=1024,
                    gpu_milli=1000,
                ),
            ),
            expected_throughput_steps_per_second=1.0,
            expected_goodput_samples_per_second=32.0,
        )
        for index in (1, 2)
    )
    state = SimulationState(
        cluster=cluster,
        jobs=jobs,
        job_states=tuple(
            JobRuntimeState(
                job_id=job.job_id,
                status="running",
            )
            for job in jobs
        ),
        active_allocations=allocations,
    )

    decisions = enumerate_feasible_decisions(
        state.to_scheduling_round(),
        restart_cost_s=5.0,
        migration_cost_s=7.0,
    )

    assert decisions
    for decision in decisions:
        validate_decision_against_state(decision, state)

    swapped = [
        decision
        for decision in decisions
        if {
            allocation.job_id: allocation.placements[0].node_id
            for allocation in decision.allocations
        } == {"job-1": "node-2", "job-2": "node-1"}
    ]
    assert len(swapped) == 1
    assert all(
        allocation.restart_cost_s == 5.0
        and allocation.migration_cost_s == 7.0
        for allocation in swapped[0].allocations
    )

    assert any(
        decision.allocations == allocations
        for decision in decisions
    )
    assert any(
        set(decision.preempt_job_ids) == {"job-1", "job-2"}
        for decision in decisions
    )
