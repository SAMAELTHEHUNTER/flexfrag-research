from flexfrag.contracts import (
    Allocation,
    ClusterSpec,
    JobConfiguration,
    JobRuntimeState,
    JobSpec,
    NodeSpec,
    ReplicaPlacement,
    SchedulingRound,
)
from flexfrag.policies import NoOpPolicy, SchedulingPolicy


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


def make_job(job_id: str) -> JobSpec:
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


def make_allocation(job_id: str) -> Allocation:
    return Allocation(
        allocation_id=f"allocation-{job_id}",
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


def test_noop_policy_implements_policy_protocol() -> None:
    policy = NoOpPolicy()

    assert isinstance(policy, SchedulingPolicy)
    assert policy.name == "noop"


def test_noop_policy_handles_empty_round() -> None:
    scheduling_round = SchedulingRound(
        round_id="round-empty",
        timestamp_s=0.0,
        cluster=make_cluster(),
    )

    decision = NoOpPolicy().schedule(scheduling_round)

    assert decision.round_id == scheduling_round.round_id
    assert decision.timestamp_s == scheduling_round.timestamp_s
    assert decision.allocations == ()
    assert decision.pending_job_ids == ()
    assert decision.preempt_job_ids == ()


def test_noop_policy_retains_running_and_sorts_pending_jobs() -> None:
    running_job = make_job("job-running")
    pending_job_b = make_job("job-b")
    pending_job_a = make_job("job-a")
    allocation = make_allocation(running_job.job_id)

    scheduling_round = SchedulingRound(
        round_id="round-1",
        timestamp_s=60.0,
        cluster=make_cluster(),
        jobs=(
            running_job,
            pending_job_b,
            pending_job_a,
        ),
        job_states=(
            JobRuntimeState(
                job_id=running_job.job_id,
                status="running",
            ),
            JobRuntimeState(
                job_id=pending_job_b.job_id,
                status="pending",
            ),
            JobRuntimeState(
                job_id=pending_job_a.job_id,
                status="pending",
            ),
        ),
        active_allocations=(allocation,),
    )

    decision = NoOpPolicy().schedule(scheduling_round)

    assert decision.allocations == (allocation,)
    assert decision.pending_job_ids == ("job-a", "job-b")
    assert decision.preempt_job_ids == ()
    assert decision.objective_components == {
        "allocated_jobs": 1.0,
        "pending_jobs": 2.0,
    }
    assert decision.diagnostics == {"policy": "noop"}


def test_noop_policy_is_deterministic() -> None:
    job = make_job("job-1")
    scheduling_round = SchedulingRound(
        round_id="round-1",
        timestamp_s=60.0,
        cluster=make_cluster(),
        jobs=(job,),
        job_states=(
            JobRuntimeState(
                job_id=job.job_id,
                status="pending",
            ),
        ),
    )
    policy = NoOpPolicy()

    first_decision = policy.schedule(scheduling_round)
    second_decision = policy.schedule(scheduling_round)

    assert first_decision == second_decision
