import pytest

from flexfrag.contracts import (
    Allocation,
    AllocationValidationError,
    ClusterSpec,
    GPUDeviceSpec,
    JobConfiguration,
    JobSpec,
    NodeSpec,
    ReplicaPlacement,
    find_gpu_device,
    validate_active_allocations,
    validate_allocation,
)


def make_cluster(
    *,
    cpu_millicores: int = 8000,
    memory_mib: int = 32768,
    gpu_capacity_milli: int = 1000,
) -> ClusterSpec:
    return ClusterSpec(
        cluster_id="cluster-1",
        nodes=(
            NodeSpec(
                node_id="node-1",
                cpu_millicores=cpu_millicores,
                memory_mib=memory_mib,
                gpus=(
                    GPUDeviceSpec(
                        device_id="gpu-0",
                        gpu_type="a100",
                        memory_mib=40960,
                        capacity_milli=gpu_capacity_milli,
                    ),
                    GPUDeviceSpec(
                        device_id="gpu-1",
                        gpu_type="rtx",
                        memory_mib=24576,
                    ),
                ),
            ),
        ),
    )


def make_job(
    job_id: str = "job-1",
    *,
    configuration_id: str = "config-1",
    gpu_type: str | None = "a100",
    replicas: int = 1,
    gpu_milli: int = 500,
    gpu_memory_mib: int = 0,
    cpu_millicores: int = 2000,
    memory_mib: int = 4096,
) -> JobSpec:
    return JobSpec(
        job_id=job_id,
        application="bert",
        submission_time_s=0.0,
        total_steps=10000,
        min_replicas=1,
        max_replicas=max(1, replicas),
        configurations=(
            JobConfiguration(
                configuration_id=configuration_id,
                gpu_type=gpu_type,
                replicas=replicas,
                gpu_milli_per_replica=gpu_milli,
                gpu_memory_mib_per_replica=gpu_memory_mib,
                cpu_millicores_per_replica=cpu_millicores,
                memory_mib_per_replica=memory_mib,
                global_batch_size=128 * replicas,
                local_batch_size=128,
                predicted_throughput_steps_per_second=10.0,
                predicted_goodput_samples_per_second=1000.0,
            ),
        ),
    )


def make_placement(
    replica_index: int = 0,
    *,
    node_id: str = "node-1",
    gpu_device_id: str | None = "gpu-0",
    gpu_milli: int = 500,
    cpu_millicores: int = 2000,
    memory_mib: int = 4096,
) -> ReplicaPlacement:
    return ReplicaPlacement(
        replica_index=replica_index,
        node_id=node_id,
        gpu_device_id=gpu_device_id,
        gpu_milli=gpu_milli,
        cpu_millicores=cpu_millicores,
        memory_mib=memory_mib,
    )


def make_allocation(
    job_id: str = "job-1",
    *,
    allocation_id: str = "allocation-1",
    configuration_id: str = "config-1",
    placements: tuple[ReplicaPlacement, ...] | None = None,
) -> Allocation:
    if placements is None:
        placements = (make_placement(),)

    return Allocation(
        allocation_id=allocation_id,
        job_id=job_id,
        configuration_id=configuration_id,
        timestamp_s=60.0,
        placements=placements,
        expected_throughput_steps_per_second=10.0,
        expected_goodput_samples_per_second=1000.0,
    )


def test_find_gpu_device() -> None:
    node = make_cluster().nodes[0]

    assert find_gpu_device(node, "gpu-0") == node.gpus[0]
    assert find_gpu_device(node, "missing") is None


def test_valid_allocation_passes_validation() -> None:
    validate_allocation(
        make_allocation(),
        make_job(),
        make_cluster(),
    )


def test_single_allocation_cannot_exceed_device_gpu_memory() -> None:
    with pytest.raises(AllocationValidationError, match="GPU memory capacity"):
        validate_allocation(
            make_allocation(),
            make_job(gpu_memory_mib=40961),
            make_cluster(),
        )


def test_shared_gpu_memory_is_checked_across_allocations() -> None:
    first = make_job("job-1", gpu_memory_mib=25000)
    second = make_job("job-2", gpu_memory_mib=25000)
    first_allocation = make_allocation("job-1")
    second_allocation = make_allocation(
        "job-2", allocation_id="allocation-2"
    )
    cluster = make_cluster()

    validate_allocation(first_allocation, first, cluster)
    validate_allocation(second_allocation, second, cluster)
    with pytest.raises(
        AllocationValidationError,
        match="combined GPU memory capacity",
    ):
        validate_active_allocations(
            (first_allocation, second_allocation),
            {"job-1": first, "job-2": second},
            cluster,
        )


def test_allocation_rejects_job_mismatch() -> None:
    with pytest.raises(
        AllocationValidationError,
        match="does not match",
    ):
        validate_allocation(
            make_allocation(job_id="job-1"),
            make_job(job_id="job-2"),
            make_cluster(),
        )


def test_allocation_rejects_unknown_configuration() -> None:
    with pytest.raises(
        AllocationValidationError,
        match="unknown configuration ID",
    ):
        validate_allocation(
            make_allocation(configuration_id="missing"),
            make_job(),
            make_cluster(),
        )


def test_allocation_rejects_replica_count_mismatch() -> None:
    with pytest.raises(
        AllocationValidationError,
        match="configuration requires 2",
    ):
        validate_allocation(
            make_allocation(),
            make_job(replicas=2),
            make_cluster(),
        )


def test_allocation_rejects_unknown_node() -> None:
    allocation = make_allocation(
        placements=(make_placement(node_id="missing"),)
    )

    with pytest.raises(
        AllocationValidationError,
        match="unknown node ID",
    ):
        validate_allocation(allocation, make_job(), make_cluster())


def test_allocation_rejects_unknown_gpu_device() -> None:
    allocation = make_allocation(
        placements=(make_placement(gpu_device_id="missing"),)
    )

    with pytest.raises(
        AllocationValidationError,
        match="unknown GPU device",
    ):
        validate_allocation(allocation, make_job(), make_cluster())


def test_allocation_rejects_gpu_type_mismatch() -> None:
    allocation = make_allocation(
        placements=(make_placement(gpu_device_id="gpu-1"),)
    )

    with pytest.raises(
        AllocationValidationError,
        match="configuration requires",
    ):
        validate_allocation(allocation, make_job(), make_cluster())


def test_allocation_rejects_resource_mismatch() -> None:
    allocation = make_allocation(
        placements=(make_placement(cpu_millicores=3000),)
    )

    with pytest.raises(
        AllocationValidationError,
        match="CPU reservation",
    ):
        validate_allocation(allocation, make_job(), make_cluster())


def test_allocation_rejects_node_capacity_overflow() -> None:
    job = make_job(cpu_millicores=9000)
    allocation = make_allocation(
        placements=(make_placement(cpu_millicores=9000),)
    )

    with pytest.raises(
        AllocationValidationError,
        match="CPU capacity exceeded",
    ):
        validate_allocation(allocation, job, make_cluster())


def test_allocation_rejects_gpu_capacity_overflow() -> None:
    job = make_job(gpu_milli=1000)
    allocation = make_allocation(
        placements=(make_placement(gpu_milli=1000),)
    )
    cluster = make_cluster(gpu_capacity_milli=500)

    with pytest.raises(
        AllocationValidationError,
        match="GPU capacity exceeded",
    ):
        validate_allocation(allocation, job, cluster)


def test_active_allocations_reject_combined_gpu_overflow() -> None:
    first_job = make_job("job-1", gpu_milli=600)
    second_job = make_job("job-2", gpu_milli=600)
    first_allocation = make_allocation(
        "job-1",
        allocation_id="allocation-1",
        placements=(make_placement(gpu_milli=600),),
    )
    second_allocation = make_allocation(
        "job-2",
        allocation_id="allocation-2",
        placements=(make_placement(gpu_milli=600),),
    )

    with pytest.raises(
        AllocationValidationError,
        match="combined GPU capacity exceeded",
    ):
        validate_active_allocations(
            (first_allocation, second_allocation),
            {
                first_job.job_id: first_job,
                second_job.job_id: second_job,
            },
            make_cluster(),
        )


def test_active_allocations_reject_combined_cpu_overflow() -> None:
    first_job = make_job(
        "job-1",
        gpu_type=None,
        gpu_milli=0,
        cpu_millicores=5000,
    )
    second_job = make_job(
        "job-2",
        gpu_type=None,
        gpu_milli=0,
        cpu_millicores=5000,
    )
    first_placement = make_placement(
        gpu_device_id=None,
        gpu_milli=0,
        cpu_millicores=5000,
    )
    second_placement = make_placement(
        gpu_device_id=None,
        gpu_milli=0,
        cpu_millicores=5000,
    )

    with pytest.raises(
        AllocationValidationError,
        match="combined CPU capacity exceeded",
    ):
        validate_active_allocations(
            (
                make_allocation(
                    "job-1",
                    allocation_id="allocation-1",
                    placements=(first_placement,),
                ),
                make_allocation(
                    "job-2",
                    allocation_id="allocation-2",
                    placements=(second_placement,),
                ),
            ),
            {
                first_job.job_id: first_job,
                second_job.job_id: second_job,
            },
            make_cluster(),
        )


def test_active_allocations_reject_duplicate_allocation_id() -> None:
    first_job = make_job("job-1")
    second_job = make_job("job-2")

    with pytest.raises(
        AllocationValidationError,
        match="duplicate allocation ID",
    ):
        validate_active_allocations(
            (
                make_allocation(
                    "job-1",
                    allocation_id="duplicate",
                ),
                make_allocation(
                    "job-2",
                    allocation_id="duplicate",
                ),
            ),
            {
                first_job.job_id: first_job,
                second_job.job_id: second_job,
            },
            make_cluster(),
        )


def test_active_allocations_reject_multiple_allocations_per_job() -> None:
    job = make_job()

    with pytest.raises(
        AllocationValidationError,
        match="multiple active allocations",
    ):
        validate_active_allocations(
            (
                make_allocation(allocation_id="allocation-1"),
                make_allocation(allocation_id="allocation-2"),
            ),
            {job.job_id: job},
            make_cluster(),
        )


def test_active_allocations_reject_unknown_job() -> None:
    with pytest.raises(
        AllocationValidationError,
        match="unknown allocated job ID",
    ):
        validate_active_allocations(
            (make_allocation(job_id="missing"),),
            {},
            make_cluster(),
        )
