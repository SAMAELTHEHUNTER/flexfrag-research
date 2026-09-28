import pytest
from pydantic import ValidationError

from flexfrag.contracts import Allocation, ReplicaPlacement


def make_placement(
    replica_index: int = 0,
    *,
    node_id: str = "node-1",
    gpu_device_id: str | None = "gpu-0",
    cpu_millicores: int = 4000,
    memory_mib: int = 16384,
    gpu_milli: int = 1000,
) -> ReplicaPlacement:
    return ReplicaPlacement(
        replica_index=replica_index,
        node_id=node_id,
        gpu_device_id=gpu_device_id,
        cpu_millicores=cpu_millicores,
        memory_mib=memory_mib,
        gpu_milli=gpu_milli,
    )


def make_allocation(
    placements: tuple[ReplicaPlacement, ...] | None = None,
) -> Allocation:
    if placements is None:
        placements = (make_placement(),)

    return Allocation(
        allocation_id="allocation-1",
        job_id="job-1",
        configuration_id="a100-1",
        timestamp_s=120.0,
        placements=placements,
        expected_throughput_steps_per_second=10.5,
        expected_goodput_samples_per_second=1200.0,
        migration_cost_s=4.0,
        restart_cost_s=6.0,
        generation=2,
    )


def test_allocation_resource_totals() -> None:
    allocation = make_allocation(
        placements=(
            make_placement(0, gpu_milli=500),
            make_placement(
                1,
                gpu_device_id="gpu-1",
                gpu_milli=500,
            ),
        )
    )

    assert allocation.replica_count == 2
    assert allocation.total_cpu_millicores == 8000
    assert allocation.total_memory_mib == 32768
    assert allocation.total_gpu_milli == 1000
    assert allocation.total_transition_cost_s == 10.0


def test_fractional_gpu_placement_is_valid() -> None:
    placement = make_placement(gpu_milli=250)

    assert placement.gpu_device_id == "gpu-0"
    assert placement.gpu_milli == 250


def test_cpu_only_placement_is_valid() -> None:
    placement = make_placement(
        gpu_device_id=None,
        gpu_milli=0,
    )

    assert placement.gpu_device_id is None
    assert placement.gpu_milli == 0


def test_cpu_only_placement_rejects_gpu_device() -> None:
    with pytest.raises(ValidationError, match="CPU-only"):
        make_placement(
            gpu_device_id="gpu-0",
            gpu_milli=0,
        )


def test_gpu_placement_requires_gpu_device() -> None:
    with pytest.raises(
        ValidationError,
        match="must specify a GPU device",
    ):
        make_placement(
            gpu_device_id=None,
            gpu_milli=500,
        )


def test_allocation_rejects_duplicate_replica_indices() -> None:
    placements = (
        make_placement(0),
        make_placement(0, gpu_device_id="gpu-1"),
    )

    with pytest.raises(
        ValidationError,
        match="duplicate replica indices",
    ):
        make_allocation(placements)


def test_allocation_rejects_noncontiguous_replica_indices() -> None:
    placements = (
        make_placement(0),
        make_placement(2, gpu_device_id="gpu-1"),
    )

    with pytest.raises(
        ValidationError,
        match="contiguous and start at zero",
    ):
        make_allocation(placements)


def test_allocation_requires_at_least_one_placement() -> None:
    with pytest.raises(ValidationError):
        make_allocation(())


def test_allocation_rejects_negative_transition_cost() -> None:
    with pytest.raises(ValidationError):
        Allocation(
            allocation_id="allocation-1",
            job_id="job-1",
            configuration_id="a100-1",
            timestamp_s=120.0,
            placements=(make_placement(),),
            expected_throughput_steps_per_second=10.5,
            expected_goodput_samples_per_second=1200.0,
            migration_cost_s=-1.0,
        )


def test_allocation_json_round_trip() -> None:
    allocation = make_allocation(
        placements=(
            make_placement(0, gpu_milli=500),
            make_placement(
                1,
                node_id="node-2",
                gpu_device_id="gpu-3",
                gpu_milli=500,
            ),
        )
    )

    restored = Allocation.model_validate_json(
        allocation.model_dump_json()
    )

    assert restored == allocation
