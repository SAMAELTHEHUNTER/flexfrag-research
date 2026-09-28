import pytest
from pydantic import ValidationError

from flexfrag.contracts import ClusterSpec, GPUDeviceSpec, NodeSpec


def make_gpu(
    device_id: str,
    *,
    gpu_type: str = "A100",
    capacity_milli: int = 1000,
) -> GPUDeviceSpec:
    return GPUDeviceSpec(
        device_id=device_id,
        gpu_type=gpu_type,
        memory_mib=40960,
        capacity_milli=capacity_milli,
    )


def test_cluster_totals_and_lookup() -> None:
    node_a = NodeSpec(
        node_id="node-a",
        rack_id="rack-1",
        cpu_millicores=64000,
        memory_mib=262144,
        gpus=(
            make_gpu("gpu-0"),
            make_gpu("gpu-1", capacity_milli=500),
        ),
    )
    node_b = NodeSpec(
        node_id="node-b",
        rack_id="rack-2",
        cpu_millicores=32000,
        memory_mib=131072,
        gpus=(make_gpu("gpu-0", gpu_type="V100"),),
    )

    cluster = ClusterSpec(
        cluster_id="test-cluster",
        nodes=(node_a, node_b),
    )

    assert cluster.total_cpu_millicores == 96000
    assert cluster.total_memory_mib == 393216
    assert cluster.gpu_count == 3
    assert cluster.total_gpu_capacity_milli == 2500
    assert cluster.node_by_id("node-b") == node_b


def test_identifiers_are_trimmed() -> None:
    gpu = make_gpu(" gpu-0 ")
    node = NodeSpec(
        node_id=" node-a ",
        cpu_millicores=1000,
        memory_mib=1024,
        gpus=(gpu,),
    )

    assert gpu.device_id == "gpu-0"
    assert node.node_id == "node-a"


def test_blank_identifier_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make_gpu("   ")


def test_invalid_gpu_capacity_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make_gpu("gpu-0", capacity_milli=1001)


def test_duplicate_gpu_device_ids_are_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate GPU device IDs"):
        NodeSpec(
            node_id="node-a",
            cpu_millicores=1000,
            memory_mib=1024,
            gpus=(make_gpu("gpu-0"), make_gpu("gpu-0")),
        )


def test_duplicate_node_ids_are_rejected() -> None:
    node = NodeSpec(
        node_id="node-a",
        cpu_millicores=1000,
        memory_mib=1024,
    )

    with pytest.raises(ValidationError, match="duplicate node IDs"):
        ClusterSpec(
            cluster_id="test-cluster",
            nodes=(node, node),
        )


def test_empty_cluster_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ClusterSpec(cluster_id="test-cluster", nodes=())


def test_unknown_node_lookup_raises_key_error() -> None:
    cluster = ClusterSpec(
        cluster_id="test-cluster",
        nodes=(
            NodeSpec(
                node_id="node-a",
                cpu_millicores=1000,
                memory_mib=1024,
            ),
        ),
    )

    with pytest.raises(KeyError, match="missing-node"):
        cluster.node_by_id("missing-node")


def test_cluster_json_round_trip() -> None:
    cluster = ClusterSpec(
        cluster_id="test-cluster",
        nodes=(
            NodeSpec(
                node_id="node-a",
                cpu_millicores=64000,
                memory_mib=262144,
                gpus=(make_gpu("gpu-0"),),
            ),
        ),
    )

    restored = ClusterSpec.model_validate_json(cluster.model_dump_json())

    assert restored == cluster
