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
)
from flexfrag.contracts.validation import (
    AllocationValidationError,
    validate_allocation,
)
from flexfrag.metrics.feasibility import can_place_configuration
from flexfrag.policies.placements import enumerate_feasible_placements
from flexfrag.simulator import SimulationState


def configuration(
    *,
    replicas: int = 1,
    gpu_milli: int = 1000,
    gpu_memory_mib: int = 0,
    gpu_type: str | None = "a100",
    cpu: int = 1000,
) -> JobConfiguration:
    return JobConfiguration(
        configuration_id="config-1",
        gpu_type=gpu_type,
        replicas=replicas,
        gpu_milli_per_replica=gpu_milli,
        gpu_memory_mib_per_replica=gpu_memory_mib,
        cpu_millicores_per_replica=cpu,
        memory_mib_per_replica=1024,
        global_batch_size=32,
        local_batch_size=32,
        predicted_throughput_steps_per_second=1.0,
        predicted_goodput_samples_per_second=32.0,
    )


def cluster() -> ClusterSpec:
    return ClusterSpec(
        cluster_id="cluster-1",
        nodes=(
            NodeSpec(
                node_id="node-1",
                cpu_millicores=2000,
                memory_mib=4096,
                gpus=(
                    GPUDeviceSpec(
                        device_id="gpu-1",
                        gpu_type="a100",
                        memory_mib=40960,
                    ),
                ),
            ),
            NodeSpec(
                node_id="node-2",
                cpu_millicores=1000,
                memory_mib=4096,
                gpus=(
                    GPUDeviceSpec(
                        device_id="gpu-2",
                        gpu_type="a100",
                        memory_mib=40960,
                    ),
                ),
            ),
        ),
    )


def test_rack_span_is_consistent_across_validation_and_search() -> None:
    values = cluster().model_dump()
    request_values = configuration(replicas=2).model_dump()
    request_values["max_distinct_racks"] = 1
    request = JobConfiguration.model_validate(request_values)
    job = JobSpec(
        job_id="gang",
        application="training",
        submission_time_s=0.0,
        total_steps=100,
        min_replicas=2,
        max_replicas=2,
        configurations=(request,),
    )

    def options(spec: ClusterSpec) -> tuple[tuple[ReplicaPlacement, ...], ...]:
        state = SimulationState(
            cluster=spec,
            jobs=(job,),
            job_states=(JobRuntimeState(job_id="gang", status="pending"),),
        )
        return enumerate_feasible_placements(
            state.to_scheduling_round(), "gang", "config-1"
        )

    for node in values["nodes"]:
        node["rack_id"] = "rack-a"
    shared_rack = ClusterSpec.model_validate(values)
    shared_state = SimulationState(cluster=shared_rack)
    assert can_place_configuration(shared_state, request)
    assert len(options(shared_rack)) == 1

    allocation = Allocation(
        allocation_id="gang-allocation",
        job_id="gang",
        configuration_id="config-1",
        timestamp_s=0.0,
        placements=options(shared_rack)[0],
        expected_throughput_steps_per_second=1.0,
        expected_goodput_samples_per_second=32.0,
    )
    validate_allocation(allocation, job, shared_rack)

    values["nodes"][1]["rack_id"] = "rack-b"
    separate_racks = ClusterSpec.model_validate(values)
    assert not can_place_configuration(SimulationState(cluster=separate_racks), request)
    assert options(separate_racks) == ()
    with pytest.raises(AllocationValidationError, match="rack span"):
        validate_allocation(allocation, job, separate_racks)

    # Without rack metadata, distinct nodes are conservatively distinct racks.
    assert not can_place_configuration(SimulationState(cluster=cluster()), request)


def test_complete_gang_can_span_nodes() -> None:
    state = SimulationState(cluster=cluster())
    request = configuration(replicas=2)

    assert can_place_configuration(state, request)
    assert can_place_configuration(
        state, request, required_gpu=("node-1", "gpu-1")
    )
    assert can_place_configuration(
        state, request, required_gpu=("node-2", "gpu-2")
    )
    assert not can_place_configuration(
        state, request, required_gpu=("node-2", "missing")
    )


def test_cpu_capacity_can_prevent_a_complete_gang() -> None:
    state = SimulationState(cluster=cluster())

    assert can_place_configuration(
        state, configuration(replicas=2, gpu_milli=500)
    )
    assert not can_place_configuration(
        state, configuration(replicas=2, gpu_milli=500, cpu=2000)
    )


def test_cpu_only_replicas_do_not_use_gpu_devices() -> None:
    state = SimulationState(cluster=cluster())
    request = configuration(
        replicas=3,
        gpu_milli=0,
        gpu_type=None,
    )

    assert can_place_configuration(state, request)
    assert not can_place_configuration(
        state, request, required_gpu=("node-1", "gpu-1")
    )


def test_existing_reservation_affects_device_participation() -> None:
    running_config = configuration(gpu_milli=750)
    running_job = JobSpec(
        job_id="running-job",
        application="training",
        submission_time_s=0.0,
        total_steps=100,
        configurations=(running_config,),
    )
    state = SimulationState(
        cluster=cluster(),
        jobs=(running_job,),
        job_states=(
            JobRuntimeState(job_id="running-job", status="running"),
        ),
        active_allocations=(
            Allocation(
                allocation_id="allocation-1",
                job_id="running-job",
                configuration_id="config-1",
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
    request = configuration(gpu_milli=500)

    assert can_place_configuration(state, request)
    assert not can_place_configuration(
        state, request, required_gpu=("node-1", "gpu-1")
    )
    assert can_place_configuration(
        state, request, required_gpu=("node-2", "gpu-2")
    )


def test_free_gpu_share_without_memory_cannot_fit_request() -> None:
    from flexfrag.policies.placements import enumerate_feasible_placements

    values = cluster().model_dump()
    values["nodes"][0]["gpus"][0]["memory_mib"] = 16000
    constrained_cluster = ClusterSpec.model_validate(values)
    running_config = configuration(
        gpu_milli=750, gpu_memory_mib=9000
    )
    requested_config = configuration(
        gpu_milli=250, gpu_memory_mib=9000
    )
    running = JobSpec(
        job_id="running",
        application="training",
        submission_time_s=0.0,
        total_steps=100,
        configurations=(running_config,),
    )
    pending = JobSpec(
        job_id="pending",
        application="training",
        submission_time_s=0.0,
        total_steps=100,
        configurations=(requested_config,),
    )
    state = SimulationState(
        cluster=constrained_cluster,
        jobs=(running, pending),
        job_states=(
            JobRuntimeState(job_id="running", status="running"),
            JobRuntimeState(job_id="pending", status="pending"),
        ),
        active_allocations=(
            Allocation(
                allocation_id="running-allocation",
                job_id="running",
                configuration_id="config-1",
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

    assert not can_place_configuration(
        state, requested_config, required_gpu=("node-1", "gpu-1")
    )
    assert can_place_configuration(
        state, requested_config, required_gpu=("node-2", "gpu-2")
    )
    placements = enumerate_feasible_placements(
        state.to_scheduling_round(), "pending", "config-1"
    )
    assert len(placements) == 1
    assert placements[0][0].node_id == "node-2"


def test_weighted_fragmentation_and_configuration_alternatives() -> None:
    from flexfrag.metrics import (
        FragmentationDemand,
        FragmentationMetrics,
        calculate_fragmentation_metrics,
    )

    values = cluster().model_dump()
    values["nodes"][0]["gpus"][0]["capacity_milli"] = 250
    state = SimulationState(
        cluster=ClusterSpec.model_validate(values),
    )

    large = configuration(gpu_milli=500)
    smaller = configuration(gpu_milli=250).model_copy(
        update={"configuration_id": "smaller"}
    )
    incompatible = configuration(gpu_type="h100")

    only_large = calculate_fragmentation_metrics(
        state,
        (FragmentationDemand(
            demand_id="large",
            configurations=(large,),
            weight=1.0,
        ),),
    )
    assert only_large.free_gpu_milli == 1250
    assert only_large.expected_unusable_gpu_milli == 250.0
    assert only_large.fragmentation_ratio == 0.2

    weighted = calculate_fragmentation_metrics(
        state,
        (
            FragmentationDemand(
                demand_id="flexible",
                configurations=(large, smaller),
                weight=3.0,
            ),
            FragmentationDemand(
                demand_id="incompatible",
                configurations=(incompatible,),
                weight=1.0,
            ),
        ),
    )
    assert weighted.expected_unusable_gpu_milli == 312.5
    assert weighted.fragmentation_ratio == 0.25
    assert FragmentationMetrics.model_validate_json(
        weighted.model_dump_json()
    ) == weighted


def test_fragmentation_requires_a_complete_gang() -> None:
    from flexfrag.metrics import (
        FragmentationDemand,
        calculate_fragmentation_metrics,
    )

    state = SimulationState(cluster=cluster())
    demand = FragmentationDemand(
        demand_id="two-workers",
        configurations=(
            configuration(replicas=2, cpu=1500),
        ),
        weight=1.0,
    )

    metrics = calculate_fragmentation_metrics(state, (demand,))

    assert metrics.free_gpu_milli == 2000
    assert metrics.expected_unusable_gpu_milli == 2000.0
    assert metrics.fragmentation_ratio == 1.0


def test_decision_fragmentation_delta_and_preemption() -> None:
    from flexfrag.contracts import SchedulingDecision
    from flexfrag.metrics import (
        DecisionFragmentationDelta,
        FragmentationDemand,
        score_decision_fragmentation,
    )
    from flexfrag.simulator import apply_decision

    selected = configuration(gpu_milli=750)
    job = JobSpec(
        job_id="job-1",
        application="training",
        submission_time_s=0.0,
        total_steps=100,
        configurations=(selected,),
    )
    state = SimulationState(
        cluster=cluster(),
        jobs=(job,),
        job_states=(JobRuntimeState(job_id="job-1", status="pending"),),
    )
    allocation = Allocation(
        allocation_id="allocation-1",
        job_id="job-1",
        configuration_id="config-1",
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
    start = SchedulingDecision(
        decision_id="start",
        round_id=state.round_id,
        timestamp_s=state.timestamp_s,
        allocations=(allocation,),
    )
    demands = (
        FragmentationDemand(
            demand_id="future-half-gpu-job",
            configurations=(configuration(gpu_milli=500),),
            weight=1.0,
        ),
    )

    started = score_decision_fragmentation(state, start, demands)
    assert started.before.free_gpu_milli == 2000
    assert started.before.expected_unusable_gpu_milli == 0.0
    assert started.after.free_gpu_milli == 1250
    assert started.after.expected_unusable_gpu_milli == 250.0
    assert started.delta_unusable_gpu_milli == 250.0
    assert DecisionFragmentationDelta.model_validate_json(
        started.model_dump_json()
    ) == started

    running = apply_decision(state, start)
    preempt = SchedulingDecision(
        decision_id="preempt",
        round_id=running.round_id,
        timestamp_s=running.timestamp_s,
        preempt_job_ids=("job-1",),
    )
    stopped = score_decision_fragmentation(running, preempt, demands)

    assert stopped.before.expected_unusable_gpu_milli == 250.0
    assert stopped.after.expected_unusable_gpu_milli == 0.0
    assert stopped.delta_unusable_gpu_milli == -250.0
    assert state.job_state_by_id("job-1").status == "pending"
    assert running.job_state_by_id("job-1").status == "running"


def test_enumerator_finds_complete_gang_placements() -> None:
    from flexfrag.policies.placements import (
        enumerate_feasible_placements,
    )

    request = configuration(replicas=2, gpu_milli=500)
    job = JobSpec(
        job_id="job-1",
        application="training",
        submission_time_s=0.0,
        total_steps=100,
        min_replicas=2,
        max_replicas=2,
        configurations=(request,),
    )
    state = SimulationState(
        cluster=cluster(),
        jobs=(job,),
        job_states=(JobRuntimeState(job_id="job-1", status="pending"),),
    )

    placements = enumerate_feasible_placements(
        state.to_scheduling_round(),
        "job-1",
        "config-1",
    )

    assert [
        tuple(placement.gpu_device_id for placement in option)
        for option in placements
    ] == [
        ("gpu-1", "gpu-1"),
        ("gpu-1", "gpu-2"),
    ]
    assert can_place_configuration(state, request)


def test_enumerator_respects_other_jobs_reservations() -> None:
    from flexfrag.policies.placements import (
        enumerate_feasible_placements,
    )

    running_config = configuration()
    pending_config = configuration(gpu_milli=500)
    running_job = JobSpec(
        job_id="running-job",
        application="training",
        submission_time_s=0.0,
        total_steps=100,
        configurations=(running_config,),
    )
    pending_job = JobSpec(
        job_id="pending-job",
        application="training",
        submission_time_s=0.0,
        total_steps=100,
        configurations=(pending_config,),
    )
    state = SimulationState(
        cluster=cluster(),
        jobs=(running_job, pending_job),
        job_states=(
            JobRuntimeState(job_id="running-job", status="running"),
            JobRuntimeState(job_id="pending-job", status="pending"),
        ),
        active_allocations=(
            Allocation(
                allocation_id="existing",
                job_id="running-job",
                configuration_id="config-1",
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
            ),
        ),
    )

    placements = enumerate_feasible_placements(
        state.to_scheduling_round(),
        "pending-job",
        "config-1",
    )

    assert len(placements) == 1
    assert placements[0][0].node_id == "node-2"
    assert placements[0][0].gpu_device_id == "gpu-2"

    released = enumerate_feasible_placements(
        state.to_scheduling_round(),
        "pending-job",
        "config-1",
        released_job_ids=frozenset({"running-job"}),
    )
    assert {
        option[0].node_id for option in released
    } == {"node-1", "node-2"}


def test_enumerator_supports_cpu_only_gangs() -> None:
    from flexfrag.policies.placements import (
        enumerate_feasible_placements,
    )

    request = configuration(
        replicas=3,
        gpu_milli=0,
        gpu_type=None,
    )
    job = JobSpec(
        job_id="cpu-job",
        application="preprocessing",
        submission_time_s=0.0,
        total_steps=100,
        min_replicas=3,
        max_replicas=3,
        configurations=(request,),
    )
    state = SimulationState(
        cluster=cluster(),
        jobs=(job,),
        job_states=(JobRuntimeState(job_id="cpu-job", status="pending"),),
    )

    placements = enumerate_feasible_placements(
        state.to_scheduling_round(),
        "cpu-job",
        "config-1",
    )

    assert len(placements) == 1
    assert [
        placement.node_id for placement in placements[0]
    ] == ["node-1", "node-1", "node-2"]
    assert all(
        placement.gpu_device_id is None
        for placement in placements[0]
    )
